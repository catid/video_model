#!/usr/bin/env python3
"""Stage-2 sVOS `CorrGDN2-128M` Iso-Active MoE Runner (`SPEC_VIDEO_MOE.md §2, §5–§8`).

Supports all ranked iso-active (`128.23M`) Stage-2 sVOS arms on `CorrGDN2-128M` (`D=1024, L=8`,
Block `0` dense `VOSMLP`, Blocks `1..7` ReLU^2 MoE, `17/17` orig `nn.GroupNorm`, `0` `RMSNorm2D`):
  - `V0`      : Dense `CorrGDN2-128M` (`d_ff=5376`, `128.23M` total/active)
  - `V1`      : Fine-Grained MoE (`N'=128, k'=12, d_e=256, I_s=2240`, `553.95M` total)
  - `V2`      : `LatentMoE alpha=4` (`E=512, k=48, l=256, d_e=256, I_s=1792`, `553.95M`)
  - `V2b`     : `LatentMoE-aligned` (`latent_norm=True, latent_scale=2.0`, `553.96M`)
  - `V3`      : Primary `GMoE-G4 N'=128` (`4x128 / 4x12, d_sub=256, I_s=1216`, `553.96M`)
  - `V3_n256` : Full-routing `GMoE-G4 N'=256` control (`4x256 / 4x12, I_s=1152`, `1023.72M`)
  - `A1`      : Ranked #1 **`GMoE-G4-FS`** (`N'=256, M=32, I_s=1152`, `1023.72M`, `0` extra params,
                matches `Dense-128M` per-frame latency at `512^2` & `640^2`!)
  - `A2`      : Ranked #2 **`GMoE-G4 + Zero-Experts`** (`128 FFN + 128 zero/grp`, target `8/12`
                nonzero, `-1/3` routed FLOPs, `fg/bg/boundary` zero-pick diagnostic!)
  - `V5_g8`   : `GMoE-G8 N'=128` (`8x128 / 8x12, d_sub=128, I_s=1216`, `553.96M`)

Modes:
  - `--dry-run`: `$0` meta-device audit (exact param counts, `#831` optimizer partition invariants,
    `17/17` orig `GroupNorm`, and analytical B300/GB300 per-frame roofline!). Zero GPU needed.
  - `--bench-opt`: Short `<20s` GPU micro-benchmark comparing `BatchedExpertNorMuon` (FP32/BF16 mom,
    eager/CG, PE-6/AOL-5) vs `AdamW(fused=True)` on `554M` & `1.02B` + Triton 0-spill/SMEM audit!
  - `--smoke`: 4-step end-to-end training & routing-bias verification (CPU or CUDA).
  - `--train`: Iso-time (`--budget-s 180` or `600`) sVOS training + Dual-Val / Eval-v3 / T=16 +
    optional `A3` eval-only sticky-subset (`--a3-eval-sticky-k 1,4,8`) & static-patch reuse sweep!

Strict Policy Compliance:
  - Zero edits to `b300_400m_scratch/`, `hyena_attn_128m/`, or peer files.
  - All scratch/JSON artifacts live under `/dev/shm/moe_2611_36205/` (`0` `/home` checkpoints).
  - Always `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1` + `gpu_lock.sh` for GPU runs.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gc
import json
import math
import os
import re
import shutil
import statistics
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn

from second_opt.vos.models import RMSNorm2D, build_vos_model

from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import (
    DEFAULT_PROP_BIAS_RATE,
    VALID_BIAS_MODES,
    VALID_FS_SELECTORS,
    VALID_ZERO_EXPERT_MODES,
    VIDEO_MOE_ARMS,
    VideoGroupedMoE,
    VideoMoEArmSpec,
    _is_bool_like,
    _validate_bias_mode,
    _validate_fs_selector,
    _validate_routed_scale,
    _validate_router_zloss,
    _validate_zero_expert_mode,
    clear_all_moe_pending_counts,
    clear_moe_bf16_eval_banks,
    collect_moe_aux_loss,
    collect_moe_routing_stats,
    compute_fg_vs_bg_subset_miss_stats,
    compute_fg_vs_bg_zero_expert_stats,
    compute_moe_param_breakdown,
    iter_moe_ffn_modules,
    patch_corrgdn2_with_moe_ffn,
    recommended_routed_scale,
    refresh_moe_bf16_eval_banks,
    resolve_video_moe_arm,
    set_a3_eval_mode,
    set_all_moe_valid_frame_mask,
    update_all_moe_biases,
)
from gb300_frontier_archs.moe_video.expert_normuon import (
    BatchedExpertNorMuon,
    HybridMoEVOSOptimizer,
    benchmark_expert_optimizers,
    create_moe_vos_optimizer,
    get_expert_normuon_compiled_kernels,
    partition_moe_vos_model,
)

DEFAULT_SHM_DIR = Path("/dev/shm/moe_2611_36205/stage2_svos")
DEFAULT_EVAL_BLOCKLIST = Path("/models/video_scaleup/manifests/eval_blocklist.json")
EXPECTED_ORIG_GROUPNORM = 17  # corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8 has 17 orig nn.GroupNorm

_EVAL_SAV_RE = re.compile(r"sav_(\d{6})(?!\d)", re.IGNORECASE)
_EVAL_UUID_RE = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
    re.IGNORECASE,
)
_EVAL_YTID_11_RE = re.compile(r"[A-Za-z0-9_-]{11}")
_EVAL_TN_SEG_RE = re.compile(r"([A-Za-z0-9_-]{11})_[0-9]+")
_EVAL_OPENVID_YT_RE = re.compile(r"^(?:v_|yt_)?([A-Za-z0-9_-]{11})(?:_|$)")
_EVAL_STRIP_SUFFIX_RES = tuple(
    re.compile(p)
    for p in (
        r"\.(mp4|avi|mov|mkv|webm|jpg|png)$",
        r"_ext[12]$",
        r"-seg\d+_\d+$",
        r"_seg\d+(_\d+)?$",
        r"_source_\d+$",
        r"_\d+_\d+to\d+$",
        r"_c\d{3}$",
        r"_(clip|obj|t|tr|track|f)\d+$",
        r"_trimmed$",
    )
)

# #1359 [P0] #2: Exact 16-dataset forbidden floor mirroring `hnet_video/scaleup/blocklist.py:FORBIDDEN_DATASETS`!
_FORBIDDEN_DATASETS_FLOOR: frozenset[str] = frozenset({
    "finevideo",
    "vost",
    "ego4d",
    "epic_kitchens",
    "visor",
    "ava_videos",
    "imagenet_vid",
    "ytvis2021",
    "ytvos2019",
    "uvo",
    "vipseg",
    "got10k",
    "vasttrack",
    "ovtb",
    "mot17",
    "mot20",
})

# Verified case-sensitive LVOS v2 -> LaSOT Protocol II test originals (`lvos_lasot_test_aliases.json`)
_LVOS_LASOT_TEST_ALIASES_BUILTIN: dict[str, str] = {
    "0qiJ95fE": "car-6",
    "2K6Fl595": "licenseplate-13",
    "4QfDSwLI": "umbrella-17",
    "65DBEapy": "motorcycle-9",
    "73odGVzM": "sheep-7",
    "8O5opvsQ": "giraffe-10",
    "9AjqzjeF": "swing-17",
    "EZJnoj9u": "bicycle-18",
    "IgnZEtEk": "boat-12",
    "KVfDKpDH": "lion-1",
    "LuW1amTA": "tiger-18",
    "M2yxKpVR": "swing-10",
    "Rmwyr11U": "kangaroo-14",
    "XfbRshfV": "book-11",
    "Yprjyg9u": "airplane-9",
    "a67jsI9o": "boat-4",
    "bGscYB9F": "skateboard-3",
    "et9PpeEO": "boat-17",
    "rLXm1lSX": "boat-3",
    "rUOsJ0qK": "surfboard-4",
    "urruYOTY": "lion-20",
    "w5XzZXEE": "swing-14",
    "wAHVI3BV": "tiger-12",
    "yzDaKIdv": "kite-6",
}

_SCALEUP_BLOCKLIST_DIRS: tuple[Path, ...] = (
    Path("/home/catid/video/autolabel_video/hnet_video/scaleup"),
    Path("/home/catid/hnet/video/scaleup"),
)


def _norm_eval_stem(video: str) -> str:
    """Mirror `audit_train_val_leakage.norm_stem` for canonical `eval_blocklist.json` matching (#1262 [P0])."""
    base = str(video).strip().rstrip("/").rsplit("/", 1)[-1].lower()
    changed = True
    while changed:
        changed = False
        for rx in _EVAL_STRIP_SUFFIX_RES:
            nb = rx.sub("", base)
            if nb != base and nb:
                base, changed = nb, True
    return base


def _eval_xsvid_stem(video: str) -> str:
    return re.sub(r"_\d+$", "", video.strip())


def _eval_xsvid_root_flight_prefix(video: str) -> str:
    base = video.strip().rsplit("/", 1)[-1].lower()
    base = re.sub(r"\.(?:mp4|mov|mkv|webm|avi)$", "", base)
    if not re.fullmatch(r"dji_\d+", base):
        base = _eval_xsvid_stem(base)
    return re.sub(r"(?:[-_]seg\d+|[-_]?part\d+|_source)(?:[_-].*)?$", "", base)


def _eval_xsvid_root_pattern(roots: frozenset[str]) -> re.Pattern[str] | None:
    if not roots:
        return None
    alternatives = "|".join(re.escape(r) for r in sorted(roots, key=lambda s: (-len(s), s)))
    return re.compile(rf"(?:^|[^a-z0-9])({alternatives})(?:$|[^0-9])", re.IGNORECASE)


def _eval_sportsmot_stem(video: str) -> str:
    return re.sub(r"_c\d+$", "", video.strip())


def _eval_trackingnet_youtube_id(video: str) -> str:
    tail = video.strip().rsplit("/", 1)[-1]
    seg = _EVAL_TN_SEG_RE.fullmatch(tail)
    return seg.group(1) if seg else tail


def _eval_lasot_alias(dataset_low: str, video: str) -> str | None:
    parts = video.replace("\\", "/").casefold().split("/")
    if dataset_low in ("burst", "tao"):
        if not parts or parts.pop(0) != "lasot":
            return None
    elif dataset_low != "lasot":
        return None
    if not parts:
        return None
    seq = re.sub(r"\.(?:mp4|mov|mkv|avi)$", "", parts[-1])
    if len(parts) == 1 or (len(parts) == 2 and parts[0] == seq.rpartition("-")[0]):
        return seq
    return None


def _load_optional_scaleup_aliases(eval_bl_dir: Path) -> tuple[dict[str, str], frozenset[str]]:
    """Load verified LVOS->LaSOT aliases and LaSOT Protocol II test sequences if present on disk."""
    lvos_aliases = dict(_LVOS_LASOT_TEST_ALIASES_BUILTIN)
    lasot_seqs: set[str] = {s.casefold() for s in lvos_aliases.values()}
    for cand_dir in (eval_bl_dir, *_SCALEUP_BLOCKLIST_DIRS):
        lvos_p = cand_dir / "lvos_lasot_test_aliases.json"
        if lvos_p.is_file():
            try:
                loaded = json.loads(lvos_p.read_text())
                if isinstance(loaded, dict):
                    for k, v in loaded.items():
                        if isinstance(k, str) and isinstance(v, str):
                            lvos_aliases[k] = v
                            lasot_seqs.add(v.casefold())
            except Exception:
                pass
        lasot_p = cand_dir / "lasot_protocol_ii_test.txt"
        if lasot_p.is_file():
            try:
                for ln in lasot_p.read_text().splitlines():
                    s = ln.strip()
                    if s:
                        lasot_seqs.add(s.casefold())
            except Exception:
                pass
    return lvos_aliases, frozenset(lasot_seqs)


def _load_eval_blocklist(path: str | Path = DEFAULT_EVAL_BLOCKLIST) -> dict[str, Any]:
    """Fail-closed loader for canonical `eval_blocklist.json` mirroring `BlocklistIndex` (#1262 [P0], #1359 [P0] #2)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Canonical eval_blocklist.json not found: {p}")
    raw = json.loads(p.read_text())
    if not isinstance(raw, dict) or not isinstance(raw.get("blocked_videos"), dict) or not isinstance(raw.get("blocked_stems"), dict):
        raise ValueError(f"Malformed eval_blocklist.json (missing dict 'blocked_videos'/'blocked_stems'): {p}")

    # #1359 [P0] #2: Always enforce `forbidden_datasets` (JSON list UNION 16-dataset floor, case-insensitive)!
    forbidden_ds: set[str] = set(_FORBIDDEN_DATASETS_FLOOR)
    raw_forb = raw.get("forbidden_datasets")
    if raw_forb is not None:
        if not isinstance(raw_forb, list) or any(not isinstance(d, str) for d in raw_forb):
            raise ValueError(f"Malformed eval_blocklist.json: forbidden_datasets must be a list[str]: {p}")
        for d in raw_forb:
            ds_f = d.strip().lower()
            if ds_f:
                forbidden_ds.add(ds_f)

    bl_pairs: set[str] = set()
    bl_pairs_lower: set[str] = set()
    videos_by_ds: dict[str, set[str]] = {}
    videos_by_ds_lower: dict[str, set[str]] = {}
    for ds, vids in raw["blocked_videos"].items():
        if not isinstance(vids, list):
            raise ValueError(
                f"Malformed eval_blocklist.json: blocked_videos[{ds!r}] must be a list, got {type(vids).__name__}"
            )
        ds_s = str(ds).strip()
        ds_low = ds_s.lower()
        ds_bucket = videos_by_ds.setdefault(ds_low, set())
        ds_bucket_low = videos_by_ds_lower.setdefault(ds_low, set())
        for v in vids:
            if not isinstance(v, str):
                raise ValueError(
                    f"Malformed eval_blocklist.json: blocked_videos[{ds!r}] entries must be str, got {type(v).__name__}"
                )
            v_s = v.strip()
            ds_bucket.add(v_s)
            ds_bucket_low.add(v_s.lower())
            p_ex = f"{ds_s}:{v_s}"
            p_st = f"{ds_s}:{_norm_eval_stem(v_s)}"
            bl_pairs.add(p_ex)
            bl_pairs.add(p_st)
            bl_pairs_lower.add(p_ex.lower())
            bl_pairs_lower.add(p_st.lower())

    bl_stems: set[str] = set()
    stems_by_key: dict[str, list[str]] = {}
    for k_st, vals in raw["blocked_stems"].items():
        if not isinstance(vals, list):
            raise ValueError(
                f"Malformed eval_blocklist.json: blocked_stems[{k_st!r}] must be a list, got {type(vals).__name__}"
            )
        k_str = str(k_st)
        cleaned: list[str] = []
        for v in vals:
            if not isinstance(v, str):
                raise ValueError(
                    f"Malformed eval_blocklist.json: blocked_stems[{k_st!r}] entries must be str, got {type(v).__name__}"
                )
            vs = v.strip()
            cleaned.append(vs)
            bl_stems.add(vs.lower())
        stems_by_key[k_str] = cleaned

    # Mirror `BlocklistIndex.__init__` dataset-specific stem/alias tables
    xsvid_stems = frozenset(s.lower() for s in stems_by_key.get("xsvid_v2", ()))
    xsvid_roots = frozenset(
        root for s in xsvid_stems if len(root := _eval_xsvid_root_flight_prefix(s)) >= 4
    )
    xsvid_pattern = _eval_xsvid_root_pattern(xsvid_roots)
    sportsmot_stems = frozenset(s.lower() for s in stems_by_key.get("sportsmot", ()))

    tn_ytids: set[str] = set(stems_by_key.get("trackingnet_youtube_ids", ()))
    for ns in ("trackingnet", "trackingnet_b2"):
        for vid in videos_by_ds.get(ns, ()):
            src = _eval_trackingnet_youtube_id(vid)
            if _EVAL_YTID_11_RE.fullmatch(src):
                tn_ytids.add(src)
    tn_ytids_lower = frozenset(t.lower() for t in tn_ytids)

    argo_uuids = frozenset(u.lower() for u in stems_by_key.get("argoverse_uuids", ()))
    lvos_lasot, lasot_seqs_base = _load_optional_scaleup_aliases(p.parent)
    lasot_sequences = frozenset(
        lasot_seqs_base | {s.casefold() for s in videos_by_ds.get("lasot", ())}
    )

    return {
        "path": str(p),
        "forbidden_datasets": frozenset(forbidden_ds),
        "pairs": bl_pairs,
        "pairs_lower": bl_pairs_lower,
        "stems": bl_stems,
        "videos_by_ds": {k: frozenset(v) for k, v in videos_by_ds.items()},
        "videos_by_ds_lower": {k: frozenset(v) for k, v in videos_by_ds_lower.items()},
        "xsvid_stems": xsvid_stems,
        "xsvid_pattern": xsvid_pattern,
        "sportsmot_stems": sportsmot_stems,
        "tn_ytids": frozenset(tn_ytids),
        "tn_ytids_lower": tn_ytids_lower,
        "argo_uuids": argo_uuids,
        "lvos_lasot": lvos_lasot,
        "lasot_sequences": lasot_sequences,
    }


def _is_non_train_split(split: Any) -> bool:
    """Return True if an explicit non-empty split value is anything other than `'train'` (`#1392 [P0] #2b`)."""
    if split is None:
        return False
    sp = str(split).strip().lower()
    return bool(sp) and sp != "train"


def _is_eval_pair_blocklisted(
    eval_bl: dict[str, Any],
    ds_s: str,
    vid_s: str,
) -> bool:
    """Single `(dataset, video)` pair check mirroring `BlocklistIndex.check` (`#1359 [P0] #2`, `#1392 [P0] #2a`)."""
    ds_low = ds_s.lower()
    forbidden_ds = eval_bl.get("forbidden_datasets", _FORBIDDEN_DATASETS_FLOOR)
    if ds_low and ds_low in forbidden_ds:
        return True
    if not vid_s:
        return False

    pairs = eval_bl["pairs"]
    pairs_low = eval_bl["pairs_lower"]
    stems = eval_bl["stems"]
    videos_by_ds = eval_bl.get("videos_by_ds", {})
    videos_by_ds_low = eval_bl.get("videos_by_ds_lower", {})
    tn_ytids = eval_bl.get("tn_ytids", frozenset())
    tn_ytids_low = eval_bl.get("tn_ytids_lower", frozenset())
    argo_uuids = eval_bl.get("argo_uuids", frozenset())

    vid_low = vid_s.lower()
    # 2. Forbidden sub-sources & LVOS->LaSOT test originals (`blocklist.py:515-520`)
    if ds_low == "pvsg" and vid_low.startswith(("ego4d/", "epic_kitchen/")):
        return True
    if ds_low in ("burst", "tao") and vid_low.startswith(("ava/", "hacs/")):
        return True
    if ds_low == "lvos_v2":
        lvos_lasot = eval_bl.get("lvos_lasot", _LVOS_LASOT_TEST_ALIASES_BUILTIN)
        tail_lvos = vid_s.rsplit("/", 1)[-1]
        tail_lvos_bare = re.sub(r"\.(?:mp4|mov|mkv|avi|webm)$", "", tail_lvos, flags=re.IGNORECASE)
        if vid_s in lvos_lasot or tail_lvos in lvos_lasot or tail_lvos_bare in lvos_lasot:
            return True

    # 3. Exact & normalized pair / stem lookup
    st = _norm_eval_stem(vid_s)
    ex = f"{ds_s}:{vid_s}"
    ds_st = f"{ds_s}:{st}"
    if ex in pairs or ds_st in pairs or ex.lower() in pairs_low or ds_st.lower() in pairs_low:
        return True
    if st and st in stems:
        return True

    ds_set = videos_by_ds.get(ds_low, frozenset())
    ds_set_low = videos_by_ds_low.get(ds_low, frozenset())
    if vid_s in ds_set or vid_low in ds_set_low:
        return True

    # 4. Dataset-specific alias rules (`blocklist.py:526-588`)
    if ds_low == "personpath22":
        alt = vid_low[:-4] if vid_low.endswith(".mp4") else f"{vid_low}.mp4"
        if alt in ds_set_low:
            return True
    elif ds_low == "xsvid_v2":
        xs_st = _eval_xsvid_stem(vid_s).lower()
        if xs_st in eval_bl.get("xsvid_stems", frozenset()):
            return True
        xs_pat = eval_bl.get("xsvid_pattern")
        if xs_pat is not None and xs_pat.search(vid_s):
            return True
    elif ds_low == "sportsmot":
        sm_st = _eval_sportsmot_stem(vid_s)
        if sm_st.lower() in eval_bl.get("sportsmot_stems", frozenset()):
            return True
        ytid = sm_st[2:] if sm_st.startswith("v_") and len(sm_st) >= 13 else ""
        if ytid and (ytid in tn_ytids or ytid.lower() in tn_ytids_low):
            return True
    elif ds_low in ("trackingnet", "trackingnet_b2"):
        ytid = _eval_trackingnet_youtube_id(vid_s)
        if ytid in tn_ytids or ytid.lower() in tn_ytids_low:
            return True
        if ds_low == "trackingnet_b2" and (
            vid_s in videos_by_ds.get("trackingnet", frozenset())
            or vid_low in videos_by_ds_low.get("trackingnet", frozenset())
        ):
            return True
    elif ds_low == "openvid_hd":
        m_yt = _EVAL_OPENVID_YT_RE.match(vid_s.rsplit("/", 1)[-1])
        if m_yt and (m_yt.group(1) in tn_ytids or m_yt.group(1).lower() in tn_ytids_low):
            return True
    elif ds_low in ("argoverse_hd", "burst", "tao"):
        if ds_low in ("burst", "tao"):
            tail = vid_s.rsplit("/", 1)[-1]
            for cand_yt in (tail, tail.rsplit("_", 1)[0], tail[2:] if tail.startswith("v_") else ""):
                if len(cand_yt) == 11 and (cand_yt in tn_ytids or cand_yt.lower() in tn_ytids_low):
                    return True
            if vid_low.startswith("bdd/"):
                bdd_id = vid_low.split("/", 1)[1]
                if bdd_id in videos_by_ds_low.get("bdd100k_mot", frozenset()):
                    return True
            if vid_low.startswith("lasot/"):
                lasot_id = vid_low.split("/", 1)[1]
                if lasot_id in videos_by_ds_low.get("lasot", frozenset()):
                    return True
    elif ds_low == "vidor":
        vid_norm = f"{vid_s[:4]}/{vid_s[5:]}" if (len(vid_s) > 5 and vid_s[4] == "_" and "/" not in vid_s) else vid_s
        if vid_norm in ds_set or vid_norm.lower() in ds_set_low:
            return True
        if "/" in vid_norm and not vid_norm.lower().startswith("vidor/"):
            folder, v_id = vid_norm.split("/", 1)
            pv_alias = f"vidor/{folder}_{v_id}".lower()
            if pv_alias in videos_by_ds_low.get("pvsg", frozenset()):
                return True
    elif ds_low == "pvsg" and vid_low.startswith("vidor/"):
        rest = vid_low[len("vidor/"):]
        if "_" in rest and "/" not in rest:
            folder, v_id = rest.split("_", 1)
            if f"{folder}/{v_id}" in videos_by_ds_low.get("vidor", frozenset()):
                return True

    if ds_low in ("lasot", "burst", "tao"):
        seq = _eval_lasot_alias(ds_low, vid_s)
        if seq is not None and seq in eval_bl.get("lasot_sequences", frozenset()):
            return True

    # 5. SAV IDs & canonical UUIDs (checked against stems, argo_uuids, AND pairs_lower!)
    m_sav = _EVAL_SAV_RE.search(vid_s)
    if m_sav:
        sav_tok = f"sav_{m_sav.group(1)}"
        if sav_tok in stems or f"sav:{sav_tok}" in pairs_low or f"{ds_low}:{sav_tok}" in pairs_low:
            return True
    for m_u in _EVAL_UUID_RE.finditer(vid_low):
        u_tok = m_u.group(0)
        if (
            u_tok in stems
            or u_tok in argo_uuids
            or f"{ds_low}:{u_tok}" in pairs_low
            or f"argoverse_hd:{u_tok}" in pairs_low
            or f"burst:{u_tok}" in pairs_low
            or f"tao:{u_tok}" in pairs_low
        ):
            return True
    for tok in re.split(r"[/_]", vid_low):
        if len(tok) >= 30 and tok in stems:
            return True
    return False


def _is_eval_blocklisted(
    eval_bl: dict[str, Any],
    dataset: str,
    video: str,
    recording_key: str,
    clip_id: str,
    *,
    split: Any = None,
) -> bool:
    """Full `BlocklistIndex`-parity eval firewall (`#1262 [P0]`, `#1312 [P1] #3`, `#1359 [P0] #2`, `#1392 [P0] #2`)."""
    # #1392 [P0] #2b: Reject any explicit non-`'train'` split immediately (matches `BlocklistIndex.check`)!
    if _is_non_train_split(split):
        return True

    ds_s = str(dataset).strip()
    rk_s = str(recording_key).strip()
    vid_s = str(video).strip()

    pairs = eval_bl["pairs"]
    pairs_low = eval_bl["pairs_lower"]
    stems = eval_bl["stems"]
    argo_uuids = eval_bl.get("argo_uuids", frozenset())

    if rk_s and (rk_s in pairs or rk_s.lower() in pairs_low):
        return True

    # #1392 [P0] #2a: Evaluate BOTH `(dataset, video)` AND `(rk_ds, rk_vid)` independently whenever `":" in rk_s`
    # so wrapper datasets carrying a forbidden/eval `recording_key` namespace (e.g. `burst` + `ava_videos:clip17`) are ALWAYS blocked!
    cand_pairs: list[tuple[str, str]] = []
    ds_lows: set[str] = set()
    if ds_s or vid_s:
        cand_pairs.append((ds_s, vid_s))
        if ds_s:
            ds_lows.add(ds_s.lower())
    if ":" in rk_s:
        rk_ds, rk_vid = rk_s.split(":", 1)
        rk_ds, rk_vid = rk_ds.strip(), rk_vid.strip()
        if rk_ds:
            ds_lows.add(rk_ds.lower())
        cand_pairs.append((rk_ds, rk_vid))
        if ds_s and rk_vid and rk_vid != vid_s:
            cand_pairs.append((ds_s, rk_vid))
        if rk_ds and vid_s and vid_s != rk_vid:
            cand_pairs.append((rk_ds, vid_s))

    seen_pairs: set[tuple[str, str]] = set()
    for p_ds, p_vid in cand_pairs:
        if (p_ds, p_vid) in seen_pairs:
            continue
        seen_pairs.add((p_ds, p_vid))
        if _is_eval_pair_blocklisted(eval_bl, p_ds, p_vid):
            return True

    if clip_id:
        cid_low = str(clip_id).lower()
        m_sav_c = _EVAL_SAV_RE.search(cid_low)
        if m_sav_c:
            sav_tok_c = f"sav_{m_sav_c.group(1)}"
            if sav_tok_c in stems or f"sav:{sav_tok_c}" in pairs_low or any(
                f"{dl}:{sav_tok_c}" in pairs_low for dl in ds_lows
            ):
                return True
        # #1359 [P0] #2: Check `clip_id` UUIDs against BOTH `stems`/`argo_uuids` AND `pairs_lower`!
        for m_u in _EVAL_UUID_RE.finditer(cid_low):
            u_tok_c = m_u.group(0)
            if (
                u_tok_c in stems
                or u_tok_c in argo_uuids
                or any(f"{dl}:{u_tok_c}" in pairs_low for dl in ds_lows)
                or f"argoverse_hd:{u_tok_c}" in pairs_low
                or f"burst:{u_tok_c}" in pairs_low
                or f"tao:{u_tok_c}" in pairs_low
            ):
                return True
        for tok in re.split(r"[:/_]", cid_low):
            if len(tok) >= 30 and tok in stems:
                return True
    return False


# =============================================================================
# 1. Analytical B300 / GB300 Single-Frame Roofline Model (`SPEC_VIDEO_MOE.md §3, §8.2`)
# =============================================================================


def compute_single_frame_roofline(
    spec: VideoMoEArmSpec,
    param_info: dict[str, Any],
    *,
    peak_bf16_tflops: float = 2250.0,
    peak_nvfp4_tflops: float = 9000.0,
    hbm_bw_tb_s: float = 8.0,
) -> dict[str, Any]:
    """Compute B300/GB300 analytical single-frame (`B=1, T=1`) roofline for `512^2`, `640^2`, `1080p`.

    Uses `SPEC_VIDEO_MOE.md §8.2` coupon-collector & `GMoE-FS` `M`-subset read-bytes model:
      - Dense: reads `active_params`
      - Full routing: reads `non_routed + routed * (1 - (1 - k'/N')^{N_tok})`
      - `GMoE-FS` (`M`): reads at most `non_routed + routed * (M / N')`, independent of `N'`!
      - NVFP4 bytes/param = `0.5625 B` (`4.5` bits incl. block-16 FP8 scales); BF16 = `2.0 B`.
    """
    active_p = float(param_info["active_params"])
    total_p = float(param_info["total_params"])
    routed_p = float(param_info["routed_params"])
    non_routed_p = total_p - routed_p

    # Exact CorrGDN2 patch-16 (stride=16, padding=0) spatial tokens + 8 prefix tokens (4 anchors + 4 registers)
    resolutions = {
        "512x512": (512 // 16) * (512 // 16) + 8,      # 1,032 tokens/frame (32x32 + 8)
        "640x640": (640 // 16) * (640 // 16) + 8,      # 1,608 tokens/frame (40x40 + 8)
        "1080p": (1080 // 16) * (1920 // 16) + 8,      # 8,048 tokens/frame (67x120 + 8)
    }

    per_res: dict[str, Any] = {}
    for res_name, n_tok in resolutions.items():
        if spec.arch_kind == "dense" or routed_p <= 0:
            touched_frac = 0.0
            params_read = active_p
            tok_per_exp = None
        else:
            if spec.frame_subset_m is not None:
                # Frame-subset cap: at most M / N'_real of routed bank read per frame!
                eff_n = float(spec.frame_subset_m)
                eff_k = float(spec.target_nonzero if (spec.num_zero_experts > 0 and spec.target_nonzero) else spec.top_k)
                inner_touch = 1.0 - ((1.0 - min(eff_k / eff_n, 1.0)) ** n_tok)
                touched_frac = (eff_n / float(spec.experts_per_group)) * inner_touch
                tok_per_exp = round(n_tok * eff_k / eff_n, 1)
            else:
                eff_n = float(spec.experts_per_group)
                eff_k = float(spec.target_nonzero if (spec.num_zero_experts > 0 and spec.target_nonzero) else spec.top_k)
                touched_frac = 1.0 - ((1.0 - min(eff_k / eff_n, 1.0)) ** n_tok)
                tok_per_exp = round(n_tok * eff_k / eff_n, 1)
            params_read = non_routed_p + routed_p * touched_frac

        # Forward matmul FLOPs approx `2 * active_p * n_tok`
        flops = 2.0 * active_p * n_tok
        bf16_compute_us = (flops / (peak_bf16_tflops * 1e12)) * 1e6
        bf16_bw_us = (params_read * 2.0 / (hbm_bw_tb_s * 1e12)) * 1e6
        nvfp4_compute_us = (flops / (peak_nvfp4_tflops * 1e12)) * 1e6
        nvfp4_bw_us = (params_read * 0.5625 / (hbm_bw_tb_s * 1e12)) * 1e6

        per_res[res_name] = {
            "tokens_per_frame": n_tok,
            "params_read_m": round(params_read / 1e6, 2),
            "routed_touched_frac": round(touched_frac, 4),
            "tok_per_active_expert": tok_per_exp,
            "bf16_us": round(max(bf16_compute_us, bf16_bw_us), 2),
            "nvfp4_us": round(max(nvfp4_compute_us, nvfp4_bw_us), 2),
            "bf16_regime": "compute" if bf16_compute_us >= bf16_bw_us else "bandwidth",
            "nvfp4_regime": "compute" if nvfp4_compute_us >= nvfp4_bw_us else "bandwidth",
        }

    # L2 working set for Frame-Subset MoE (`L_moe * G * M` NVFP4 experts; 63 MiB for A1 & A1_latent_fs!)
    l2_working_set_mb: float | None = None
    if spec.arch_kind in ("gmoe", "latent", "fg") and spec.frame_subset_m is not None:
        l_moe = 8 - spec.first_k_dense
        bytes_per_expert_nvfp4 = 2.0 * spec.latent_dim * spec.expert_ffn * 0.5625
        l2_working_set_mb = round((l_moe * spec.groups * spec.frame_subset_m * bytes_per_expert_nvfp4) / (1024**2), 2)

    return {
        "arm": spec.name,
        "l2_expert_working_set_nvfp4_mb": l2_working_set_mb,
        "resolutions": per_res,
    }


# =============================================================================
# 2. Model Builder & Compliance Audit
# =============================================================================


def build_corrgdn2_128m_moe_model(
    spec: VideoMoEArmSpec,
    *,
    img_size: int = 512,
    device: str | torch.device = "meta",
    use_ptr_dist_bank: bool | None = None,
    expert_backend: str = "auto",
) -> tuple[nn.Module, dict[str, Any]]:
    """Build `CorrGDN2-128M` (`D=1024, L=8, d_ff=5376`) and swap Blocks `1..7` to `spec`'s MoE FFN."""
    dev = torch.device(device)
    ptr_flag = spec.use_ptr_dist_bank if use_ptr_dist_bank is None else bool(use_ptr_dist_bank)
    model_kw: dict[str, Any] = {
        "img_size": int(img_size),
        "d_model": int(spec.d_model),
        "d_ff": int(spec.d_ff_dense),
        "use_ptr_dist_bank": ptr_flag,
    }
    if ptr_flag:
        model_kw["ptr_dist_k_fg"] = 4
        model_kw["ptr_dist_k_neg"] = 4

    if dev.type == "meta":
        with torch.device("meta"):
            model = build_vos_model(spec.preset, **model_kw)
    else:
        model = build_vos_model(spec.preset, **model_kw).to(dev)

    patch_info = patch_corrgdn2_with_moe_ffn(model, spec, expert_backend=expert_backend)
    return model, patch_info


def audit_moe_model_and_partition(
    model: nn.Module,
    spec: VideoMoEArmSpec,
    *,
    check_spec_budget: bool = True,
) -> dict[str, Any]:
    """Run full compliance & `#831` optimizer partition audit on a meta or live model."""
    gn_cnt = sum(1 for m in model.modules() if isinstance(m, nn.GroupNorm))
    rmsnorm2d_cnt = sum(1 for m in model.modules() if isinstance(m, RMSNorm2D))
    if gn_cnt != EXPECTED_ORIG_GROUPNORM:
        raise AssertionError(f"Expected {EXPECTED_ORIG_GROUPNORM} orig nn.GroupNorm, got {gn_cnt}")
    if rmsnorm2d_cnt != 0:
        raise AssertionError(f"Expected 0 RMSNorm2D, got {rmsnorm2d_cnt}")

    # Hard `#831` §7.2 contract: no MoE block exposes direct w1/w2/w3!
    for bi, moe_m in iter_moe_ffn_modules(model):
        for attr in ("w1", "w2", "w3"):
            if hasattr(moe_m, attr):
                raise AssertionError(f"Block {bi} MoE violates #831 §7.2: exposes direct {attr!r}")

    moe_part = partition_moe_vos_model(model)
    param_info = compute_moe_param_breakdown(model, spec)
    roofline = compute_single_frame_roofline(spec, param_info)

    if check_spec_budget and not spec.use_ptr_dist_bank:
        tot_err = abs(param_info["total_m"] - spec.expected_total_m) / max(spec.expected_total_m, 1.0)
        act_err = abs(param_info["active_m"] - spec.expected_active_m) / max(spec.expected_active_m, 1.0)
        if tot_err > 0.002:
            raise AssertionError(
                f"Arm {spec.name} total_m={param_info['total_m']}M deviates >0.2% from spec {spec.expected_total_m}M"
            )
        if act_err > 0.002:
            raise AssertionError(
                f"Arm {spec.name} active_m={param_info['active_m']}M deviates >0.2% from spec {spec.expected_active_m}M"
            )

    from gb300_frontier_archs.moe_video.expert_normuon import _is_trunk_block_mlp_leak

    return {
        "arm": spec.name,
        "short": spec.short,
        "groupnorm_count": gn_cnt,
        "rmsnorm2d_count": rmsnorm2d_cnt,
        "params": param_info,
        "partition": moe_part.summary(),
        "roofline": roofline,
        "embedding_mlp_leaks": sum(1 for nm, _ in moe_part.embedding_params if _is_trunk_block_mlp_leak(nm)),
        "matrix_router_leaks": sum(1 for s in moe_part.matrix_params if ".router" in s.name.lower()),
    }


DEFAULT_WAKEUP_ROUTER_LR: float = 3.0e-3
DEFAULT_WAKEUP_ROUTER_EPS: float = 1.0e-16


def _apply_arm_overrides(
    spec: VideoMoEArmSpec,
    *,
    norm_affine: bool | None = None,
    bias_mode: str | None = None,
    bias_rate: float | None = None,
    router_wakeup: bool = False,
    aux_coef: float | None = None,
    routed_scale: float | None = None,
    router_zloss: float | None = None,
    fs_selector: str | None = None,
    fs_fg_slots: int | None = None,
    zero_expert_mode: str | None = None,
) -> VideoMoEArmSpec:
    updates: dict[str, Any] = {}
    if norm_affine is not None:
        updates["norm_affine"] = bool(norm_affine)
        updates["latent_norm_affine"] = bool(norm_affine)
    if router_wakeup:
        # #1223/#1225/#1231 + #1275 Stage-2 Router Wakeup (explicit flags below still override!).
        # Per #1273/#1275: default `routed_scale = 1.0` (spec default, NOT `N_slots/top_k`), because
        # `gamma=32` diverged GMoE on text pilots; callers can opt in explicitly via `--routed-scale`.
        updates["bias_mode"] = "prop"
        updates["bias_rate"] = DEFAULT_PROP_BIAS_RATE
        updates["frame_bias_rate"] = DEFAULT_PROP_BIAS_RATE
        updates["aux_coef_base"] = 0.0
    if bias_mode is not None:
        bm = _validate_bias_mode(bias_mode)
        updates["bias_mode"] = bm
        if bm == "prop" and bias_rate is None:
            updates["bias_rate"] = DEFAULT_PROP_BIAS_RATE
            updates["frame_bias_rate"] = DEFAULT_PROP_BIAS_RATE
        elif bm == "sign" and router_wakeup and bias_rate is None:
            updates["bias_rate"] = spec.bias_rate
            updates["frame_bias_rate"] = spec.frame_bias_rate
    if bias_rate is not None:
        updates["bias_rate"] = float(bias_rate)
        updates["frame_bias_rate"] = float(bias_rate)
    if aux_coef is not None:
        updates["aux_coef_base"] = float(aux_coef)
    if routed_scale is not None:
        updates["routed_scale"] = _validate_routed_scale(routed_scale)
    if router_zloss is not None:
        updates["router_zloss"] = _validate_router_zloss(router_zloss)
    if fs_selector is not None:
        updates["fs_selector"] = _validate_fs_selector(fs_selector)
    if fs_fg_slots is not None:
        updates["fs_fg_slots"] = int(fs_fg_slots)
    if zero_expert_mode is not None:
        updates["zero_expert_mode"] = _validate_zero_expert_mode(zero_expert_mode)
    return dataclasses.replace(spec, **updates) if updates else spec


def _resolve_router_opt_hparams(
    *,
    router_wakeup: bool = False,
    router_lr: float | None = None,
    router_eps: float | None = None,
) -> tuple[float | None, float | None]:
    eff_lr = router_lr if router_lr is not None else (DEFAULT_WAKEUP_ROUTER_LR if router_wakeup else None)
    eff_eps = router_eps if router_eps is not None else (DEFAULT_WAKEUP_ROUTER_EPS if router_wakeup else None)
    # #1262 [P2] #5 + #1359 [P2]: Validate `router_lr` / `router_eps` eagerly across ALL modes (rejecting bool-like)!
    if eff_lr is not None:
        if _is_bool_like(eff_lr):
            raise ValueError(f"router_lr must be a finite float >= 0, got bool {eff_lr!r}")
        lr_f = float(eff_lr)
        if not (math.isfinite(lr_f) and lr_f >= 0.0):
            raise ValueError(f"router_lr must be finite and >= 0, got {eff_lr!r}")
        eff_lr = lr_f
    if eff_eps is not None:
        if _is_bool_like(eff_eps):
            raise ValueError(f"router_eps must be a positive finite float, got bool {eff_eps!r}")
        eps_f = float(eff_eps)
        if not (math.isfinite(eps_f) and eps_f > 0.0):
            raise ValueError(f"router_eps must be positive and finite, got {eff_eps!r}")
        eff_eps = eps_f
    return eff_lr, eff_eps


def quarantine_vos_train_dataset(
    train_ds: Any,
    *,
    manifest_path: str | Path | None = None,
    blocklist_path: str | Path | None = None,
    eval_blocklist_path: str | Path | None = None,
) -> dict[str, Any]:
    """Hard cross-dataset + canonical `eval_blocklist.json` eval-leakage quarantine (`#1100 [P0]`, `#1262 [P0]/[P1]`).

    Enforces BOTH `cross_dataset_leak_blocklist.json` AND canonical `/models/video_scaleup/manifests/eval_blocklist.json`
    (fail-closed if either blocklist or any shard `meta.json` is missing/malformed), matches manifest rows by
    physical `(resolved_shard_dir, local_row)` identity (immune to `exclude_recording_keys` prefiltering and empty
    `recording_key`/renamed `clip_id`!), drops every blocked clip & sibling edge BEFORE `DistributedVOSLoader`,
    and re-scans to raise `RuntimeError` if ANY blocked clip survives or `len(train_ds) == 0`.
    """
    from gb300_frontier_archs.data_hygiene.cross_dataset_leak_quarantine import (
        DEFAULT_BLOCKLIST,
        is_blocked,
        load_blocklist,
        window_of_clip_id,
    )

    bl_path = Path(blocklist_path if blocklist_path is not None else DEFAULT_BLOCKLIST)
    if not bl_path.exists():
        raise FileNotFoundError(f"Cross-dataset leak blocklist not found: {bl_path}")
    raw_bl = json.loads(bl_path.read_text())
    if (
        not isinstance(raw_bl, dict)
        or not isinstance(raw_bl.get("blocked_train_videos"), list)
        or not isinstance(raw_bl.get("blocked_train_windows"), list)
    ):
        raise ValueError("Malformed cross_dataset_leak_blocklist.json: blocked_train_videos/windows must be lists")
    # #1359 [P0] #2: Strictly validate inner record types AND build case-insensitive dataset-namespace index!
    cross_videos_ci: set[tuple[str, str]] = set()
    cross_recs_ci: set[str] = set()
    cross_wins_ci: set[str] = set()
    for idx_v, rec_v in enumerate(raw_bl["blocked_train_videos"]):
        if not isinstance(rec_v, dict):
            raise ValueError(
                f"Malformed cross_dataset_leak_blocklist.json: blocked_train_videos[{idx_v}] must be dict, "
                f"got {type(rec_v).__name__}"
            )
        for req_k in ("dataset", "video", "recording_key"):
            if not isinstance(rec_v.get(req_k), str):
                raise ValueError(
                    f"Malformed cross_dataset_leak_blocklist.json: blocked_train_videos[{idx_v}][{req_k!r}] "
                    f"must be str, got {type(rec_v.get(req_k)).__name__}"
                )
        ds_ci = rec_v["dataset"].strip().lower()
        vid_v = rec_v["video"].strip()
        rk_v = rec_v["recording_key"].strip()
        cross_videos_ci.add((ds_ci, vid_v))
        cross_videos_ci.add((ds_ci, vid_v.lower()))
        if ":" in rk_v:
            rk_ds, rk_rest = rk_v.split(":", 1)
            cross_recs_ci.add(f"{rk_ds.strip().lower()}:{rk_rest.strip()}")
        cross_recs_ci.add(rk_v.lower())
    for idx_w, win_w in enumerate(raw_bl["blocked_train_windows"]):
        if not isinstance(win_w, str):
            raise ValueError(
                f"Malformed cross_dataset_leak_blocklist.json: blocked_train_windows[{idx_w}] must be str, "
                f"got {type(win_w).__name__}"
            )
        w_tail = win_w.split(":", 1)[1] if ":" in win_w else win_w
        cross_wins_ci.add(w_tail.lower())

    bl = load_blocklist(bl_path)

    def _cross_is_blocked(ds_name: str, vid_name: str, rk_name: str, cid_name: str) -> bool:
        if is_blocked(bl, ds_name, vid_name, rk_name, cid_name):
            return True
        ds_low = str(ds_name).strip().lower()
        vid_s = str(vid_name).strip()
        rk_s = str(rk_name).strip()
        if not ds_low and ":" in rk_s:
            ds_low = rk_s.split(":", 1)[0].strip().lower()
        if not vid_s and ":" in rk_s:
            vid_s = rk_s.split(":", 1)[1].strip()
        if ds_low and vid_s and ((ds_low, vid_s) in cross_videos_ci or (ds_low, vid_s.lower()) in cross_videos_ci):
            return True
        if rk_s:
            if ":" in rk_s:
                rk_ds, rk_rest = rk_s.split(":", 1)
                if f"{rk_ds.strip().lower()}:{rk_rest.strip()}" in cross_recs_ci:
                    return True
            if rk_s.lower() in cross_recs_ci:
                return True
        if cid_name and window_of_clip_id(cid_name).lower() in cross_wins_ci:
            return True
        return False

    eval_bl = _load_eval_blocklist(
        eval_blocklist_path if eval_blocklist_path is not None else DEFAULT_EVAL_BLOCKLIST
    )
    mp_raw = manifest_path if manifest_path is not None else getattr(train_ds, "manifest_path", None)
    mp = Path(mp_raw) if mp_raw is not None else None

    # #1147 [P1] #3 + #1262 [P0]/[P1] #1: Walk every shard in `mp`, recording physical `(resolved_shard_dir, local_row)`,
    # `(nonempty_shard_idx, local_row)`, global flat index, and `clip_id` for every blocked entry — fail closed!
    manifest_blocked_cids: set[str] = set()
    manifest_blocked_pos: set[int] = set()
    manifest_blocked_phys: set[tuple[str, int]] = set()
    manifest_blocked_shard_local: set[tuple[int, int]] = set()
    manifest_shard_lens: list[int] = []
    manifest_total_clips = 0
    if mp is not None:
        if not mp.exists():
            raise FileNotFoundError(f"Cross-dataset leak quarantine manifest not found: {mp}")
        m_data = json.loads(mp.read_text())
        if not isinstance(m_data, dict) or "shards" not in m_data:
            raise ValueError(f"Cross-dataset leak quarantine malformed manifest (missing 'shards'): {mp}")
        m_split = m_data.get("split")
        # #1392 [P0] #2b: Refuse explicit non-`'train'` manifest split immediately!
        if _is_non_train_split(m_split):
            raise ValueError(f"Refusing non-train manifest split={m_split!r} in {mp}")
        base_root = Path(m_data.get("cache_root", mp.parent))
        for s_entry in m_data["shards"]:
            n_c_raw = s_entry.get("num_clips")
            if n_c_raw is not None and int(n_c_raw) <= 0:
                continue
            s_split = s_entry.get("split")
            s_dir_str: str | None = None
            if "path" in s_entry:
                rel = Path(s_entry["path"])
                s_dir = rel if rel.is_absolute() else (base_root / rel)
                s_dir_str = str(s_dir.resolve())
            meta_clips = s_entry.get("clips")
            meta_split = None
            phys_clips: list[Any] | None = None
            if s_dir_str is not None:
                meta_path = Path(s_dir_str) / "meta.json"
                if meta_clips is None and not meta_path.exists():
                    raise FileNotFoundError(f"Cross-dataset leak quarantine missing shard meta.json: {meta_path}")
                # #1424: Always inspect physical `meta.json` when present on disk even if inline `clips` is also supplied!
                if meta_path.exists():
                    meta_obj = json.loads(meta_path.read_text())
                    if isinstance(meta_obj, dict):
                        meta_split = meta_obj.get("split")
                        if isinstance(meta_obj.get("clips"), list):
                            phys_clips = meta_obj["clips"]
                    if meta_clips is None:
                        if phys_clips is None:
                            raise ValueError(f"Cross-dataset leak quarantine malformed shard meta.json: {meta_path}")
                        meta_clips = phys_clips
                    elif phys_clips is not None and len(phys_clips) != len(meta_clips):
                        raise ValueError(
                            f"Cross-dataset leak quarantine inline vs physical meta.json clip count mismatch: "
                            f"{len(meta_clips)} != {len(phys_clips)} ({meta_path})"
                        )
            elif meta_clips is None:
                raise ValueError(f"Shard entry missing both inline 'clips' and 'path' in {mp}")
            if n_c_raw is not None and len(meta_clips) != int(n_c_raw):
                raise ValueError(
                    f"Cross-dataset leak quarantine shard clip count mismatch: {len(meta_clips)} != {int(n_c_raw)}"
                )
            if not meta_clips:
                continue
            ne_s_idx = len(manifest_shard_lens)
            manifest_shard_lens.append(len(meta_clips))
            shard_non_train = _is_non_train_split(s_split) or _is_non_train_split(meta_split)
            for local_row, cinfo in enumerate(meta_clips):
                g_pos = manifest_total_clips
                manifest_total_clips += 1
                c_ds = str(cinfo.get("dataset", ""))
                c_vid = str(cinfo.get("video", ""))
                c_rk = str(cinfo.get("recording_key", ""))
                c_cid = str(cinfo.get("clip_id", ""))
                c_split = cinfo.get("split")
                pinfo = (
                    phys_clips[local_row]
                    if (phys_clips is not None and phys_clips is not meta_clips and isinstance(phys_clips[local_row], dict))
                    else None
                )
                p_blocked = False
                if pinfo is not None:
                    p_ds = str(pinfo.get("dataset", ""))
                    p_vid = str(pinfo.get("video", ""))
                    p_rk = str(pinfo.get("recording_key", ""))
                    p_cid = str(pinfo.get("clip_id", ""))
                    p_split = pinfo.get("split")
                    p_blocked = (
                        _is_non_train_split(p_split)
                        or _cross_is_blocked(p_ds, p_vid, p_rk, p_cid)
                        or _is_eval_blocklisted(eval_bl, p_ds, p_vid, p_rk, p_cid, split=p_split)
                    )
                if (
                    shard_non_train
                    or p_blocked
                    or _is_non_train_split(c_split)
                    or _cross_is_blocked(c_ds, c_vid, c_rk, c_cid)
                    or _is_eval_blocklisted(eval_bl, c_ds, c_vid, c_rk, c_cid, split=c_split)
                ):
                    manifest_blocked_pos.add(g_pos)
                    manifest_blocked_shard_local.add((ne_s_idx, local_row))
                    if s_dir_str is not None:
                        manifest_blocked_phys.add((s_dir_str, local_row))
                    if c_cid:
                        manifest_blocked_cids.add(c_cid)
                    if pinfo is not None and pinfo.get("clip_id"):
                        manifest_blocked_cids.add(str(pinfo["clip_id"]))

    n_orig = int(len(train_ds))
    ds_top_split = getattr(train_ds, "split", None)
    if _is_non_train_split(ds_top_split):
        raise ValueError(f"Refusing non-train dataset split={ds_top_split!r} in quarantine_vos_train_dataset")
    ds_row_splits = getattr(train_ds, "splits", None)
    use_pos_blocked = bool(mp is not None and manifest_total_clips == n_orig)
    ds_shards = getattr(train_ds, "shards", None)
    ds_shard_dirs: list[str] | None = None
    if isinstance(ds_shards, (list, tuple)) and all(hasattr(s, "shard_dir") for s in ds_shards):
        ds_shard_dirs = [str(Path(s.shard_dir).resolve()) for s in ds_shards]
    has_shard_local = hasattr(train_ds, "shard_ids") and hasattr(train_ds, "local_ids")
    # #1359 [P1] #7a: Fail closed on prefiltered/compacted datasets lacking physical `shards[*].shard_dir`
    # when `len(train_ds) != manifest_total_clips` (positional fallback can drop clean rows & miss blocked rows!).
    if mp is not None and ds_shard_dirs is None and n_orig != manifest_total_clips:
        raise ValueError(
            f"Cannot safely quarantine prefiltered/compacted train_ds (len={n_orig}) against manifest "
            f"{mp} (manifest_total_clips={manifest_total_clips}) without physical train_ds.shards[*].shard_dir!"
        )
    # Only use fallback `(s_id, l_id)` matching without `shard_dir` when dataset shard/local ids match uncompacted manifest layout
    use_shard_local_fallback = bool(
        has_shard_local
        and ds_shard_dirs is None
        and manifest_blocked_shard_local
        and n_orig == manifest_total_clips
        and n_orig > 0
        and all(
            0 <= int(train_ds.shard_ids[i]) < len(manifest_shard_lens)
            and 0 <= int(train_ds.local_ids[i]) < manifest_shard_lens[int(train_ds.shard_ids[i])]
            for i in range(n_orig)
        )
    )

    def _clip_is_blocked(idx: int, orig_pos: int | None = None) -> bool:
        cur_splits = getattr(train_ds, "splits", None)
        row_split = cur_splits[idx] if (cur_splits is not None and idx < len(cur_splits)) else None
        if _is_non_train_split(row_split):
            return True
        if has_shard_local:
            s_id = int(train_ds.shard_ids[idx])
            l_id = int(train_ds.local_ids[idx])
            if ds_shard_dirs is not None and manifest_blocked_phys and 0 <= s_id < len(ds_shard_dirs):
                if (ds_shard_dirs[s_id], l_id) in manifest_blocked_phys:
                    return True
            elif use_shard_local_fallback and (s_id, l_id) in manifest_blocked_shard_local:
                return True
        cid = str(train_ds.clip_ids[idx])
        rk = str(train_ds.recording_keys[idx])
        ds_id = int(train_ds.dataset_ids[idx])
        ds_name = str(train_ds.dataset_names[ds_id]) if 0 <= ds_id < len(train_ds.dataset_names) else ""
        vid = rk.split(":", 1)[1] if ":" in rk else ""
        return (
            (orig_pos is not None and orig_pos in manifest_blocked_pos)
            or (cid in manifest_blocked_cids)
            or _cross_is_blocked(ds_name, vid, rk, cid)
            or _is_eval_blocklisted(eval_bl, ds_name, vid, rk, cid, split=row_split)
        )

    dropped_indices: set[int] = set()
    dropped_cids: list[str] = []
    for i in range(n_orig):
        if _clip_is_blocked(i, i if use_pos_blocked else None):
            dropped_indices.add(i)
            dropped_cids.append(str(train_ds.clip_ids[i]))

    keep_idx = [i for i in range(n_orig) if i not in dropped_indices]
    if dropped_indices:
        if not keep_idx:
            raise RuntimeError("Cross-dataset leak quarantine dropped 100% of training clips!")
        keep_arr = np.asarray(keep_idx, dtype=np.int64)
        train_ds.shard_ids = train_ds.shard_ids[keep_arr]
        train_ds.local_ids = train_ds.local_ids[keep_arr]
        train_ds.dataset_ids = train_ds.dataset_ids[keep_arr]
        train_ds.sample_weights = train_ds.sample_weights[keep_arr]
        train_ds.clip_ids = [train_ds.clip_ids[i] for i in keep_idx]
        train_ds.recording_keys = [train_ds.recording_keys[i] for i in keep_idx]
        if hasattr(train_ds, "splits") and train_ds.splits is not None:
            train_ds.splits = [train_ds.splits[i] for i in keep_idx]
        if hasattr(train_ds, "_sib_offsets") and hasattr(train_ds, "_sib_indices"):
            old_to_new = {old_i: new_i for new_i, old_i in enumerate(keep_idx)}
            old_offs = train_ds._sib_offsets
            old_sibs = train_ds._sib_indices
            new_offs = np.zeros((len(keep_idx) + 1,), dtype=np.int32)
            new_sibs: list[int] = []
            n_with = 0
            for new_i, old_i in enumerate(keep_idx):
                new_offs[new_i] = len(new_sibs)
                lo, hi = int(old_offs[old_i]), int(old_offs[old_i + 1])
                kept_s = [
                    old_to_new[int(old_sibs[pos])]
                    for pos in range(lo, hi)
                    if int(old_sibs[pos]) in old_to_new
                ]
                if kept_s:
                    n_with += 1
                    new_sibs.extend(kept_s)
            new_offs[len(keep_idx)] = len(new_sibs)
            train_ds._sib_offsets = new_offs
            train_ds._sib_indices = np.asarray(new_sibs, dtype=np.int32)
            train_ds._num_clips_with_siblings = n_with

    # Hard post-condition verification: ZERO blocked clips may remain!
    n_rem = int(len(train_ds))
    if n_rem <= 0:
        raise RuntimeError("Training dataset is empty after cross-dataset leak quarantine!")
    for i in range(n_rem):
        if _clip_is_blocked(i, keep_idx[i] if use_pos_blocked else None):
            raise RuntimeError(
                f"Quarantine invariant violation: blocked clip {train_ds.clip_ids[i]!r} survived filtering!"
            )

    return {
        "manifest": str(mp) if mp is not None else None,
        "eval_blocklist": str(eval_bl["path"]),
        "orig_clips": n_orig,
        "quarantined_clips": len(dropped_indices),
        "remaining_clips": n_rem,
        "dropped_clip_ids": dropped_cids,
    }


def run_dry_run_audit(
    arm_names: list[str],
    *,
    norm_affine: bool | None = None,
    bias_mode: str | None = None,
    bias_rate: float | None = None,
    router_wakeup: bool = False,
    aux_coef: float | None = None,
    routed_scale: float | None = None,
    router_zloss: float | None = None,
    router_lr: float | None = None,
    router_eps: float | None = None,
    fs_selector: str | None = None,
    fs_fg_slots: int | None = None,
    zero_expert_mode: str | None = None,
    out_json: Path | None = None,
) -> list[dict[str, Any]]:
    """Run `$0` meta-device audit across requested arms and print summary table."""
    # #1262 [P2] #5: Validate router optimizer hparams eagerly even on `$0` meta dry-run!
    _resolve_router_opt_hparams(router_wakeup=router_wakeup, router_lr=router_lr, router_eps=router_eps)
    reports: list[dict[str, Any]] = []
    for raw_name in arm_names:
        spec = _apply_arm_overrides(
            resolve_video_moe_arm(raw_name),
            norm_affine=norm_affine,
            bias_mode=bias_mode,
            bias_rate=bias_rate,
            router_wakeup=router_wakeup,
            aux_coef=aux_coef,
            routed_scale=routed_scale,
            router_zloss=router_zloss,
            fs_selector=fs_selector,
            fs_fg_slots=fs_fg_slots,
            zero_expert_mode=zero_expert_mode,
        )
        model, _ = build_corrgdn2_128m_moe_model(spec, img_size=512, device="meta", use_ptr_dist_bank=False)
        rep = audit_moe_model_and_partition(model, spec, check_spec_budget=True)
        reports.append(rep)
        del model

    header = (
        f"{'Arm':13s} | {'TotalM':>8s} | {'ActM':>7s} | {'Ratio':>6s} | {'ExpBnk':>6s} | {'Rtr':>3s} | "
        f"{'512_BF16':>8s} | {'512_FP4':>7s} | {'640_BF16':>8s} | {'L2_MB':>6s} | {'Leaks':>5s}"
    )
    print(header)
    print("-" * len(header))
    for r in reports:
        p = r["params"]
        pt = r["partition"]
        rf = r["roofline"]
        r512 = rf["resolutions"]["512x512"]
        r640 = rf["resolutions"]["640x640"]
        l2_s = f"{rf['l2_expert_working_set_nvfp4_mb']:.1f}" if rf["l2_expert_working_set_nvfp4_mb"] is not None else "-"
        leaks = r["embedding_mlp_leaks"] + r["matrix_router_leaks"]
        print(
            f"{r['arm']:13s} | {p['total_m']:8.2f} | {p['active_m']:7.2f} | {p['capacity_ratio']:5.2f}x | "
            f"{pt['expert_bank_count']:6d} | {pt['moe_router_count']:3d} | "
            f"{r512['bf16_us']:7.1f}u | {r512['nvfp4_us']:6.1f}u | {r640['bf16_us']:7.1f}u | "
            f"{l2_s:>6s} | {leaks:5d}"
        )

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(reports, indent=2))
    return reports


# =============================================================================
# 3. Triton Spill & SMEM Hardware Audit (`0` Spills, `SMEM <= 99 KiB`)
# =============================================================================


def audit_expert_normuon_triton_kernels() -> dict[str, Any]:
    """Inspect every compiled `BatchedExpertNorMuon` Triton kernel for `0` spills & `SMEM <= 99 KiB`.

    Walks Triton 3.9+ `device_caches` (and legacy `cache`), invokes `_init_handles()` so `n_spills`
    and `n_regs` are populated, and requires `compiled_entries > 0` for `passed_hw_gate=True`.
    """
    kernels = get_expert_normuon_compiled_kernels()
    entries: list[dict[str, Any]] = []
    unmeasured_kernels: list[str] = []
    max_spills = 0
    max_smem_bytes = 0

    for kname, jitted in sorted(kernels.items()):
        compiled_objs: list[Any] = []
        dev_caches = getattr(jitted, "device_caches", None)
        if isinstance(dev_caches, dict):
            for dev_entry in dev_caches.values():
                sub = dev_entry[0] if isinstance(dev_entry, (tuple, list)) and len(dev_entry) > 0 else dev_entry
                if isinstance(sub, dict):
                    compiled_objs.extend(sub.values())
        legacy_cache = getattr(jitted, "cache", None)
        if not compiled_objs and isinstance(legacy_cache, dict):
            for sub in legacy_cache.values():
                if isinstance(sub, dict):
                    compiled_objs.extend(sub.values())
                else:
                    compiled_objs.append(sub)

        if not compiled_objs:
            # #1262 [P2] #9: Never silently ignore a registered kernel whose compiled cache is empty!
            unmeasured_kernels.append(kname)
            entries.append(
                {
                    "kernel": kname,
                    "n_spills": None,
                    "n_regs": None,
                    "shared_bytes": None,
                    "shared_kib": None,
                    "measurement_error": True,
                }
            )
            continue

        for compiled in compiled_objs:
            init_ok = True
            init_fn = getattr(compiled, "_init_handles", None)
            if callable(init_fn):
                try:
                    init_fn()
                except Exception:
                    init_ok = False
            meta = getattr(compiled, "metadata", None)
            raw_spills = getattr(compiled, "n_spills", getattr(meta, "n_spills", None))
            raw_smem = getattr(meta, "shared", None) if meta is not None else None
            if (not init_ok) or raw_spills is None or raw_smem is None:
                entries.append(
                    {
                        "kernel": kname,
                        "n_spills": None,
                        "n_regs": getattr(compiled, "n_regs", None),
                        "shared_bytes": None,
                        "shared_kib": None,
                        "measurement_error": True,
                    }
                )
                continue
            n_spills = int(raw_spills)
            smem = int(raw_smem)
            # #1262 [P2] #9: Reject sentinel negative values (`n_spills < 0` or `smem < 0`) as measurement errors!
            if n_spills < 0 or smem < 0:
                entries.append(
                    {
                        "kernel": kname,
                        "n_spills": n_spills,
                        "n_regs": getattr(compiled, "n_regs", None),
                        "shared_bytes": smem,
                        "shared_kib": round(smem / 1024.0, 2),
                        "measurement_error": True,
                    }
                )
                continue
            n_regs = int(getattr(compiled, "n_regs", 0) or 0)
            max_spills = max(max_spills, n_spills)
            max_smem_bytes = max(max_smem_bytes, smem)
            entries.append(
                {
                    "kernel": kname,
                    "n_spills": n_spills,
                    "n_regs": n_regs,
                    "shared_bytes": smem,
                    "shared_kib": round(smem / 1024.0, 2),
                    "measurement_error": False,
                }
            )
    any_err = any(e.get("measurement_error", False) for e in entries)
    return {
        "compiled_entries": len(entries),
        "unmeasured_kernels": unmeasured_kernels,
        "max_spills": max_spills,
        "max_smem_kib": round(max_smem_bytes / 1024.0, 2),
        "passed_hw_gate": (
            (len(entries) > 0)
            and (len(unmeasured_kernels) == 0)
            and (not any_err)
            and (max_spills == 0)
            and (max_smem_bytes <= 99 * 1024)
        ),
        "entries": entries,
    }


def run_bench_opt(
    *,
    device: str = "cuda",
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Run `<20s` optimizer scaling benchmark on `554M` (`N'=128`) & `1.02B` (`N'=256`) expert banks."""
    r_554m = benchmark_expert_optimizers(
        num_layers=7, num_experts=512, m=256, n=256, warmup=4, iters=15, device=device, chunk_size=512
    )
    r_1024m = benchmark_expert_optimizers(
        num_layers=7, num_experts=1024, m=256, n=256, warmup=4, iters=15, device=device, chunk_size=512
    )
    r_g8 = benchmark_expert_optimizers(
        num_layers=7, num_experts=1024, m=256, n=128, warmup=4, iters=15, device=device, chunk_size=512
    )
    hw_audit = audit_expert_normuon_triton_kernels()
    payload = {
        "v3_554m_n128": r_554m,
        "a1_1024m_n256": r_1024m,
        "v5_554m_g8_n128": r_g8,
        "triton_hw_audit": hw_audit,
    }
    for tag, res in (("V3 554M (7x512x2x256x256)", r_554m), ("A1 1.02B (7x1024x2x256x256)", r_1024m), ("V5_g8 554M (7x1024x2x256x128)", r_g8)):
        print(f"\n=== {tag} ===")
        for row in res["results"]:
            print(
                f"  {row['name']:36s}: {row['step_ms']:7.3f} ms/step "
                f"(8-GPU ZeRO-1 proj: {row['proj_8gpu_zero1_ms']:6.3f} ms) | "
                f"state={row['state_gib']:.3f} GiB | peak={row['peak_gib']:.3f} GiB | cg={row['cg_captures']}"
            )
    print(
        f"\nTriton HW Audit: entries={hw_audit['compiled_entries']}, "
        f"max_spills={hw_audit['max_spills']}, max_smem={hw_audit['max_smem_kib']:.2f} KiB, "
        f"PASS={hw_audit['passed_hw_gate']}"
    )
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2))
    return payload


# =============================================================================
# 4. Synthetic Smoke & Stage-2 sVOS Training Loop
# =============================================================================


def _compute_horizon_mlp_wd(total_steps: int, *, base_steps: int = 2550, base_wd: float = 0.043) -> float:
    """Gen-9 Horizon-Law `mlp_wd = 109.9 / T` clamped safely for smoke tests."""
    return min(0.25, max(0.005, 109.9 / max(float(total_steps), 100.0)))


def _set_optimizer_lr_scale(opt: HybridMoEVOSOptimizer, scale: float) -> None:
    s = float(scale)
    for g in opt.param_groups:
        g["lr"] = float(g.get("base_lr", g["lr"])) * s


class MoEHexaAveragerAdapter:
    """Self-contained `DualAveragerTracker`-compatible wrapper around `HexaPowerEMASWA` (`ema + swa + blend`)."""

    def __init__(
        self,
        hexa: Any,
        *,
        model: nn.Module | None = None,
        blend_pair: tuple[str, str, float] = ("ema_0.030", "swa_95", 0.5),
    ) -> None:
        self.hexa = hexa
        self.model = model
        self.blend_a = str(blend_pair[0])
        self.blend_b = str(blend_pair[1])
        self.blend_alpha = float(blend_pair[2])
        self.blend_tag = f"blend_{self.blend_a}_{self.blend_b}"

    def active_tags(self) -> list[str]:
        keys = list(self.hexa.available_keys())
        if self.blend_a in keys and self.blend_b in keys:
            keys.append(self.blend_tag)
        return keys

    @contextlib.contextmanager
    def swap_in_tag(self, tag: str) -> Iterator[bool]:
        t = str(tag)
        keys = set(self.hexa.available_keys())
        if t == self.blend_tag:
            if self.blend_a not in keys or self.blend_b not in keys:
                yield False
                return
            with self.hexa.blend_eval_context(self.blend_a, self.blend_b, alpha=self.blend_alpha):
                if self.model is not None:
                    refresh_moe_bf16_eval_banks(self.model)
                try:
                    yield True
                finally:
                    if self.model is not None:
                        clear_moe_bf16_eval_banks(self.model)
            return
        if t not in keys:
            yield False
            return
        with self.hexa.eval_context(t):
            if self.model is not None:
                refresh_moe_bf16_eval_banks(self.model)
            try:
                yield True
            finally:
                if self.model is not None:
                    clear_moe_bf16_eval_banks(self.model)


def run_smoke_test(
    arm_name: str,
    *,
    opt_mode: str = "expert_normuon",
    device: str = "cuda",
    steps: int = 4,
    img_size: int = 128,
    num_frames: int = 4,
    batch_size: int = 1,
    expert_momentum_bf16: bool = False,
    norm_affine: bool | None = None,
    bias_mode: str | None = None,
    bias_rate: float | None = None,
    router_wakeup: bool = False,
    aux_coef: float | None = None,
    routed_scale: float | None = None,
    router_zloss: float | None = None,
    router_lr: float | None = None,
    router_eps: float | None = None,
    fs_selector: str | None = None,
    fs_fg_slots: int | None = None,
    zero_expert_mode: str | None = None,
) -> dict[str, Any]:
    """Run an end-to-end multi-step training smoke verifying loss, grads, routing, & bias updates."""
    spec = _apply_arm_overrides(
        resolve_video_moe_arm(arm_name),
        norm_affine=norm_affine,
        bias_mode=bias_mode,
        bias_rate=bias_rate,
        router_wakeup=router_wakeup,
        aux_coef=aux_coef,
        routed_scale=routed_scale,
        router_zloss=router_zloss,
        fs_selector=fs_selector,
        fs_fg_slots=fs_fg_slots,
        zero_expert_mode=zero_expert_mode,
    )
    eff_r_lr, eff_r_eps = _resolve_router_opt_hparams(
        router_wakeup=router_wakeup, router_lr=router_lr, router_eps=router_eps
    )
    dev = torch.device(device)
    torch.manual_seed(42)

    model, patch_info = build_corrgdn2_128m_moe_model(
        spec,
        img_size=img_size,
        device=dev,
        use_ptr_dist_bank=False,
        expert_backend="reference" if dev.type == "cpu" else "auto",
    )
    if dev.type == "cuda" and hasattr(model, "enable_channels_last_conv"):
        model.enable_channels_last_conv()
    audit = audit_moe_model_and_partition(model, spec, check_spec_budget=True)

    opt = create_moe_vos_optimizer(
        model,
        expert_opt_mode=opt_mode,
        mlp_wd=_compute_horizon_mlp_wd(max(steps, 1000)),
        router_lr=eff_r_lr,
        router_eps=eff_r_eps,
        expert_momentum_dtype=torch.bfloat16 if expert_momentum_bf16 else torch.float32,
        expert_use_cudagraph=(dev.type == "cuda"),
    )

    model.train()
    losses: list[float] = []
    aux_losses: list[float] = []
    step_ms_list: list[float] = []
    fg_bg_stats: dict[str, float] | None = None
    fg_bg_miss_stats: dict[str, float] | None = None

    use_amp = dev.type == "cuda"
    for st in range(1, steps + 1):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        frames = torch.randn(batch_size, num_frames, 3, img_size, img_size, device=dev)
        prompt = torch.zeros(batch_size, 1, img_size, img_size, device=dev)
        prompt[:, :, img_size // 4 : (3 * img_size) // 4, img_size // 4 : (3 * img_size) // 4] = 1.0
        target = prompt.unsqueeze(1).expand(batch_size, num_frames, 1, img_size, img_size).contiguous()

        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model(frames, prompt)
            logits = out["mask_logits"] if isinstance(out, dict) else out
            task_loss = nn.functional.binary_cross_entropy_with_logits(logits.float(), target.float())
            moe_aux = collect_moe_aux_loss(model, device=dev)
            loss = task_loss + moe_aux

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at smoke step {st}: task={task_loss.item()}, aux={moe_aux.item()}")
        loss.backward()

        # Verify gradients flow to expert banks and routers
        if st == 1 and opt.moe_partition.expert_bank_params:
            has_exp_grad = any(
                s.param.grad is not None and float(s.param.grad.abs().max().item()) > 0.0
                for s in opt.moe_partition.expert_bank_params
            )
            has_rtr_grad = any(
                p.grad is not None and float(p.grad.abs().max().item()) > 0.0
                for _, p in opt.moe_partition.moe_router_params
            )
            if not has_exp_grad:
                raise AssertionError("Zero gradient reached 3D expert banks!")
            if not has_rtr_grad:
                raise AssertionError("Zero gradient reached MoE routers!")

        opt.update_expert_load_counts(model)
        opt.step()
        update_all_moe_biases(model, ddp_all_reduce=False)

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        step_ms_list.append((time.perf_counter() - t0) * 1000.0)
        losses.append(float(loss.item()))
        aux_losses.append(float(moe_aux.item()))

        if st == steps and spec.num_zero_experts > 0:
            fg_bg_stats = compute_fg_vs_bg_zero_expert_stats(model, target)
        if st == steps and spec.frame_subset_m is not None:
            fg_bg_miss_stats = compute_fg_vs_bg_subset_miss_stats(model, target)

    routing_stats = collect_moe_routing_stats(model)

    # Also test A3 eval-only hooks cleanly on A1 (or any GMoE-FS arm)
    a3_eval_check: dict[str, Any] | None = None
    if spec.frame_subset_m is not None:
        model.eval()
        a3_eval_check = {}
        frames_e = torch.randn(1, num_frames, 3, img_size, img_size, device=dev)
        prompt_e = torch.zeros(1, 1, img_size, img_size, device=dev)
        prompt_e[:, :, img_size // 4 : img_size // 2, img_size // 4 : img_size // 2] = 1.0
        for k_sticky in (1, 4):
            set_a3_eval_mode(model, sticky_subset_k=k_sticky, sticky_hysteresis=0.05 if k_sticky > 1 else 0.0)
            with torch.no_grad(), torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
                _ = model(frames_e, prompt_e)
            rs_k = collect_moe_routing_stats(model)
            a3_eval_check[f"sticky_k{k_sticky}"] = {
                "mean_subset_miss_rate": rs_k["mean_subset_miss_rate"],
                "mean_max_vio": rs_k["mean_max_vio"],
            }
        set_a3_eval_mode(model, sticky_subset_k=1, sticky_hysteresis=0.0, eval_static_patch_tau=0.0)

    del opt, model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "arm": spec.name,
        "opt_mode": opt_mode,
        "device": str(dev),
        "steps": steps,
        "losses": [round(x, 5) for x in losses],
        "aux_losses": [round(x, 6) for x in aux_losses],
        "median_step_ms": round(statistics.median(step_ms_list), 2),
        "routing_stats": routing_stats,
        "fg_bg_zero_stats": fg_bg_stats,
        "fg_bg_subset_miss_stats": fg_bg_miss_stats,
        "a3_eval_check": a3_eval_check,
        "audit": audit,
        "patch_info": patch_info,
    }


def run_stage2_svos_train(
    arm_name: str,
    *,
    opt_mode: str = "expert_normuon",
    device: str = "cuda",
    budget_s: float = 180.0,
    max_steps: int | None = None,
    seed: int = 42,
    use_ptr_dist_bank: bool | None = None,
    expert_momentum_bf16: bool = True,
    expert_load_damping_power: float = 0.0,
    norm_affine: bool | None = None,
    bias_mode: str | None = None,
    bias_rate: float | None = None,
    router_wakeup: bool = False,
    aux_coef: float | None = None,
    routed_scale: float | None = None,
    router_zloss: float | None = None,
    router_lr: float | None = None,
    router_eps: float | None = None,
    fs_selector: str | None = None,
    fs_fg_slots: int | None = None,
    zero_expert_mode: str | None = None,
    prewarm_steps: int = 2,
    a3_eval_sticky_ks: tuple[int, ...] = (1, 4, 8),
    a3_eval_static_taus: tuple[float, ...] = (0.0,),
    run_eval_v3: bool = True,
    run_t16: bool = True,
    out_dir: Path = DEFAULT_SHM_DIR,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Full iso-time Stage-2 `CorrGDN2-128M` sVOS training & Dual-Val / Eval-v3 / T=16 / A3 evaluation.

    All temporary state & outputs stay strictly under `/dev/shm/moe_2611_36205/` (`try/finally` cleanup).
    """
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise RuntimeError(
            "run_stage2_svos_train is currently single-GPU only (WORLD_SIZE > 1 rejected until full DDP "
            "loader/all-reduce wiring is enabled)."
        )
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"run_stage2_svos_train requires a CUDA device, got device={device!r}.")
    from second_opt.vos.data import DistributedVOSLoader, VOSMemmapDataset
    from second_opt.vos.train_vos import VOSLoss

    from gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 import VOSLossGen9V2
    from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip, attach_clip_scale_to_optimizer
    from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import build_gen9_hexa_ema_swa
    from gb300_frontier_archs.gen8a_frontier.gen8b_r14_horizon_runner import GEN8B_BASE_AUG
    from gb300_frontier_archs.gen8a_frontier.r14_augment_and_tta import R14VOSBatchPrefetcher
    from gb300_frontier_archs.gen9_frontier.eval_v3_and_recipe_cure import evaluate_gen9_eval_v3_manifest
    try:
        from gb300_frontier_archs.gen9_frontier.arch_pillars import (
            patch_siren_640_coord_step,
            unpatch_siren_640_coord_step,
        )
    except Exception:
        patch_siren_640_coord_step = None  # type: ignore[assignment]
        unpatch_siren_640_coord_step = None  # type: ignore[assignment]
    from gb300_frontier_archs.synthetic_t16.evaluator import evaluate_long_horizon_t16
    from gb300_frontier_archs.transfer_ablations.dual_val import (
        DEFAULT_CUSTOM_VAL_MANIFEST,
        DEFAULT_PRIMARY_VAL_MANIFEST,
        CachedVOSValSplit,
        evaluate_full_dual_val,
    )
    from gb300_frontier_archs.transfer_ablations.recipes import DEFAULT_TRAIN_MANIFEST
    from gb300_frontier_archs.transfer_ablations.schedules import SCHEDULE_PRESETS, compute_lr_scale

    spec = _apply_arm_overrides(
        resolve_video_moe_arm(arm_name),
        norm_affine=norm_affine,
        bias_mode=bias_mode,
        bias_rate=bias_rate,
        router_wakeup=router_wakeup,
        aux_coef=aux_coef,
        routed_scale=routed_scale,
        router_zloss=router_zloss,
        fs_selector=fs_selector,
        fs_fg_slots=fs_fg_slots,
        zero_expert_mode=zero_expert_mode,
    )
    eff_r_lr, eff_r_eps = _resolve_router_opt_hparams(
        router_wakeup=router_wakeup, router_lr=router_lr, router_eps=router_eps
    )
    ptr_flag = spec.use_ptr_dist_bank if use_ptr_dist_bank is None else bool(use_ptr_dist_bank)

    run_ts = int(time.time())
    run_scratch = out_dir / f"tmp_{spec.short}_{opt_mode}_s{seed}_{run_ts}"
    run_scratch.mkdir(parents=True, exist_ok=True)
    prefetcher = None

    try:
        # #1100 [P0]: Build & strictly quarantine train_ds BEFORE creating loader/prefetcher (drops all
        # blocklisted eval-overlap clips & sibling edges so they can NEVER enter batches/routers/aux loss!).
        train_ds = VOSMemmapDataset(DEFAULT_TRAIN_MANIFEST, load_siblings=True)
        quarantine_info = quarantine_vos_train_dataset(train_ds, manifest_path=DEFAULT_TRAIN_MANIFEST)

        est_total_steps = max_steps if max_steps is not None else max(100, int(round(budget_s / 0.145)))
        mlp_wd = _compute_horizon_mlp_wd(est_total_steps)
        base_criterion = VOSLoss(loss_version="v2")
        criterion = VOSLossGen9V2(base_criterion, device=dev).to(dev)
        sched_cfg = SCHEDULE_PRESETS.get("cos_wsd_30_d2z", next(iter(SCHEDULE_PRESETS.values())))

        def _build_fresh_train_state() -> tuple[nn.Module, dict[str, Any], dict[str, Any], HybridMoEVOSOptimizer, FusedGPUZClip, Any]:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            m, p_info = build_corrgdn2_128m_moe_model(
                spec,
                img_size=512,
                device=dev,
                use_ptr_dist_bank=ptr_flag,
                expert_backend="auto",
            )
            # #1075/#1076: Eliminate ~5.1 ms/step NCHW<->NHWC conv transposes in stems/decoders/corr subtrees!
            if hasattr(m, "enable_channels_last_conv"):
                m.enable_channels_last_conv()
            aud = audit_moe_model_and_partition(m, spec, check_spec_budget=(not ptr_flag))
            o = create_moe_vos_optimizer(
                m,
                expert_opt_mode=opt_mode,
                mlp_wd=mlp_wd,
                router_lr=eff_r_lr,
                router_eps=eff_r_eps,
                expert_momentum_dtype=torch.bfloat16 if expert_momentum_bf16 else torch.float32,
                expert_load_damping_power=expert_load_damping_power,
                expert_use_cudagraph=True,
            )
            o.set_profile_timings(False)
            # Note: apply_scale=True on FusedGPUZClip when expert_opt is standard AdamW (doesn't read clip_scale_ptr);
            # zero-sync fused clip_scale_ptr when expert_opt is BatchedExpertNorMuon!
            use_ptr = isinstance(o.expert_opt, BatchedExpertNorMuon) or o.expert_opt is None
            zc = FusedGPUZClip(
                dev,
                zmax=2.5,
                max_norm=1.0,
                apply_scale=(not use_ptr),
                guard_nonfinite=True,
            )
            if use_ptr:
                # #903 [P1] #2: Bind clip_scale on BOTH base_opt (via helper) AND expert_opt (via hybrid setter)!
                attach_clip_scale_to_optimizer(o.base_opt, zc)
                o.set_fused_clip_scale(zc.clip_scale)
            em = build_gen9_hexa_ema_swa(m, preset="gen9_cd10")
            return m, p_info, aud, o, zc, em

        # #1100 [P1] #1: Prewarm Triton JIT / autotune / cuDNN kernels on disposable state BEFORE starting
        # the 180s iso-time clock, then rebuild clean identical-seed model/opt/zclip/ema/loader!
        # #1100/#1147 [P1] #1: Disposable prewarm inside its own lexical scope so ZERO warmup locals
        # (`w_out`, `w_tloss`, `w_loss`, autograd graph, or warmup params/grads) can leak into the 180s run!
        if int(prewarm_steps) > 0:
            def _run_disposable_prewarm() -> None:
                w_model, _, _, w_opt, w_zclip, w_ema = _build_fresh_train_state()
                w_model.train()
                syn_frames = torch.randn(4, 8, 3, 512, 512, device=dev, dtype=torch.bfloat16)
                syn_prompt = torch.zeros(4, 1, 512, 512, device=dev, dtype=torch.float32)
                syn_prompt[:, :, 128:384, 128:384] = 1.0
                syn_target = syn_prompt.unsqueeze(1).expand(4, 8, 1, 512, 512).contiguous()
                syn_ignore = torch.zeros(4, 8, 1, 512, 512, device=dev, dtype=torch.bool)
                for w_st in range(1, int(prewarm_steps) + 1):
                    w_opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        w_out = w_model(syn_frames, syn_prompt, return_aux=True)
                        w_tloss, _ = criterion(
                            w_out["mask_logits"],
                            syn_target,
                            occ_logits=w_out.get("occ_logits"),
                            aux_mask_logits=w_out.get("aux_mask_logits"),
                            # #1147 [P2]: Exercise BOTH ignore_pixel_mask=bool (step 1) & None (step 2)
                            # so `g9_flicker_fwd_r3_ig1` also prewarms before `t_start`!
                            ignore_pixel_mask=(syn_ignore if w_st == 1 else None),
                            return_metrics=False,
                        )
                        w_loss = w_tloss + collect_moe_aux_loss(w_model, device=dev)
                    w_loss.backward()
                    _ = w_zclip.clip(w_model.parameters())
                    w_opt.update_expert_load_counts(w_model)
                    _ = w_opt.step_async(ema=w_ema, ema_step=w_st, ema_progress=0.0)()
                    update_all_moe_biases(w_model, ddp_all_reduce=False)
                torch.cuda.synchronize(dev)

            _run_disposable_prewarm()
            gc.collect()
            torch.cuda.empty_cache()

        model, patch_info, audit, opt, zclip, ema = _build_fresh_train_state()
        train_loader = DistributedVOSLoader(train_ds, batch_size=4, rank=0, world_size=1, seed=seed)
        prefetcher = R14VOSBatchPrefetcher(
            train_loader,
            dev,
            **dict(GEN8B_BASE_AUG),
        )

        model.train()
        torch.cuda.synchronize(dev)
        t_start = time.perf_counter()
        step = 0
        skipped_nonfinite = 0
        consec_nonfinite = 0
        step_times_ms: list[float] = []
        last_fg_bg: dict[str, float] | None = None
        last_fg_bg_miss: dict[str, float] | None = None
        last_target_masks: torch.Tensor | None = None
        last_token_zero_fracs: list[torch.Tensor | None] | None = None
        last_token_subset_misses: list[torch.Tensor | None] | None = None
        sched_grid = 1000

        while True:
            elapsed = time.perf_counter() - t_start
            if max_steps is not None and step >= max_steps:
                break
            if max_steps is None and elapsed >= budget_s:
                break

            next_step = step + 1
            if max_steps is not None:
                progress = min(1.0, next_step / max(max_steps, 1))
                lr_sc = compute_lr_scale(sched_cfg, min(next_step, max_steps), max_steps)
            else:
                # #909 [P1] #6 & #988 [P2]: Continuous wall-clock progress schedule (no sub-second clamp to 1.0)!
                progress = min(1.0, elapsed / max(float(budget_s), 1e-6))
                sched_step = 1 + int(round(progress * (sched_grid - 1)))
                lr_sc = compute_lr_scale(sched_cfg, sched_step, sched_grid)
            _set_optimizer_lr_scale(opt, lr_sc)

            batch = prefetcher.next_batch()
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # #909 [P1] #3 + #1359 [P1] #7b: Pass return_aux=True AND valid_frame_mask to MoE aux/z-loss!
                set_all_moe_valid_frame_mask(model, batch.valid_frame_mask)
                try:
                    out = model(batch.frames, batch.prompt_mask, return_aux=True)
                finally:
                    set_all_moe_valid_frame_mask(model, None)
                task_loss, _loss_metrics = criterion(
                    out["mask_logits"],
                    batch.target_masks,
                    occ_logits=out.get("occ_logits"),
                    aux_mask_logits=out.get("aux_mask_logits"),
                    ignore_pixel_mask=batch.ignore_pixel_mask,
                    distractor_mask=batch.distractor_mask,
                    valid_frame_mask=batch.valid_frame_mask,
                    sample_weights=batch.sample_weights,
                    return_metrics=False,
                )
                moe_aux = collect_moe_aux_loss(model, device=dev)
                total_loss = task_loss + moe_aux

            total_loss.backward()
            grad_norm = zclip.clip(model.parameters())
            # #909 [P1] #4: Skip optimizer/EMA/bias completely on nonfinite grad norm!
            if not torch.isfinite(grad_norm):
                skipped_nonfinite += 1
                consec_nonfinite += 1
                clear_all_moe_pending_counts(model)
                opt.zero_grad(set_to_none=True)
                if consec_nonfinite > 5:
                    raise FloatingPointError(
                        f"Aborting after {consec_nonfinite} consecutive nonfinite global gradient norms"
                    )
                continue
            consec_nonfinite = 0
            step = next_step
            opt.update_expert_load_counts(model)
            resolve = opt.step_async(ema=ema, ema_step=step, ema_progress=progress)
            _ = resolve()
            update_all_moe_biases(model, ddp_all_reduce=False)
            step_times_ms.append((time.perf_counter() - t0) * 1000.0)
            if spec.num_zero_experts > 0 or spec.frame_subset_m is not None:
                # Retain GPU tensor refs ONLY (0 D2H syncs inside the timed 180s loop, #1100 [P1] #1;
                # snapshot detached per-token telemetry on finite steps ONLY, #1134/#1147 [P2]!)
                last_target_masks = batch.target_masks
                if spec.num_zero_experts > 0:
                    last_token_zero_fracs = [
                        (tz.detach() if isinstance(tz, torch.Tensor) else None)
                        for _bi, moe_m in iter_moe_ffn_modules(model)
                        for tz in (getattr(moe_m, "last_token_zero_frac", None),)
                    ]
                if spec.frame_subset_m is not None:
                    last_token_subset_misses = [
                        (tm.detach() if isinstance(tm, torch.Tensor) else None)
                        for _bi, moe_m in iter_moe_ffn_modules(model)
                        for tm in (getattr(moe_m, "last_token_subset_miss", None),)
                    ]

        torch.cuda.synchronize(dev)
        train_wall_s = time.perf_counter() - t_start
        if spec.num_zero_experts > 0 and last_target_masks is not None:
            last_fg_bg = compute_fg_vs_bg_zero_expert_stats(
                model, last_target_masks, token_zero_fracs=last_token_zero_fracs
            )
        if spec.frame_subset_m is not None and last_target_masks is not None:
            last_fg_bg_miss = compute_fg_vs_bg_subset_miss_stats(
                model, last_target_masks, token_subset_misses=last_token_subset_misses
            )
        routing_stats = collect_moe_routing_stats(model)

        # Dual-Val evaluation on live weights + ALL Hexa EMA/SWA/blend shadows (#909 [P1] #7, #1262 [P1] #5)
        pri_val = CachedVOSValSplit(DEFAULT_PRIMARY_VAL_MANIFEST, batch_size=16)
        cust_val = CachedVOSValSplit(DEFAULT_CUSTOM_VAL_MANIFEST, batch_size=16)
        averagers = MoEHexaAveragerAdapter(ema, model=model)
        model.eval()
        refresh_moe_bf16_eval_banks(model)
        try:
            eval_res = evaluate_full_dual_val(
                model,
                criterion=criterion,
                primary_split=pri_val,
                custom_split=cust_val,
                averagers=averagers,
                device=dev,
            )

            # #984 [P1]: Swap in best Hexa EMA/SWA/blend shadow (`best_pri_tag`/`best_cust_tag`) for Eval-v3 & T=16,
            # and apply reversible 640^2 SIREN coord_step patch strictly around Eval-v3 MS640!
            headline = eval_res.get("headline") or {}
            best_pri_tag = str(headline.get("best_pri_hmm_tag", "live"))
            best_cust_tag = str(headline.get("best_cust_raw_tag", "live"))
            active_tags = set(averagers.active_tags())

            def _run_with_tag(tag: str, fn: Any) -> Any:
                if tag != "live" and tag in active_tags:
                    with averagers.swap_in_tag(tag) as swapped:
                        if swapped:
                            return fn()
                return fn()

            # Eval-v3 & Long-Horizon T=16 evaluation (#909 [P1] #7, #984 [P1])
            eval_v3_res: dict[str, Any] | None = None
            if run_eval_v3:
                siren_patched = False
                if patch_siren_640_coord_step is not None:
                    patch_siren_640_coord_step(model)
                    siren_patched = True
                try:
                    eval_v3_res = {
                        "best_pri_tag": best_pri_tag,
                        "best_cust_tag": best_cust_tag,
                        "primary": _run_with_tag(
                            best_pri_tag,
                            lambda: evaluate_gen9_eval_v3_manifest(
                                model,
                                DEFAULT_PRIMARY_VAL_MANIFEST,
                                device=dev,
                                eval_v3_ms640_tta=bool(siren_patched),
                            ),
                        ),
                        "custom": _run_with_tag(
                            best_cust_tag,
                            lambda: evaluate_gen9_eval_v3_manifest(
                                model,
                                DEFAULT_CUSTOM_VAL_MANIFEST,
                                device=dev,
                                eval_v3_ms640_tta=bool(siren_patched),
                            ),
                        ),
                    }
                finally:
                    if siren_patched and unpatch_siren_640_coord_step is not None:
                        unpatch_siren_640_coord_step(model)

            t16_res: dict[str, Any] | None = None
            if run_t16:
                t16_res = _run_with_tag(
                    best_pri_tag,
                    lambda: evaluate_long_horizon_t16(model, pri_val, device=dev),
                )

            # Optional A3 eval-only sticky-subset & static-patch reuse sweep on A1 checkpoint (passing averagers!)
            a3_results: dict[str, Any] = {}
            if spec.frame_subset_m is not None:
                for k_st in a3_eval_sticky_ks:
                    for tau in a3_eval_static_taus:
                        set_a3_eval_mode(
                            model,
                            sticky_subset_k=k_st,
                            sticky_hysteresis=0.05 if k_st > 1 else 0.0,
                            eval_static_patch_tau=tau,
                        )
                        tag = f"K{k_st}_tau{tau:g}"
                        a3_eval = evaluate_full_dual_val(
                            model,
                            criterion=criterion,
                            primary_split=pri_val,
                            custom_split=cust_val,
                            averagers=averagers,
                            device=dev,
                        )
                        a3_results[tag] = {
                            "dual_val": a3_eval,
                            "last_custom_batch_routing": collect_moe_routing_stats(model),
                        }
                set_a3_eval_mode(model, sticky_subset_k=1, sticky_hysteresis=0.0, eval_static_patch_tau=0.0)
        finally:
            clear_moe_bf16_eval_banks(model)

        result = {
            "arm": spec.name,
            "short": spec.short,
            "opt_mode": opt_mode,
            "bias_mode": spec.bias_mode,
            "bias_rate": spec.bias_rate,
            "aux_coef_base": spec.aux_coef_base,
            "routed_scale": spec.routed_scale,
            "router_zloss": spec.router_zloss,
            "fs_selector": spec.fs_selector,
            "fs_fg_slots": spec.fs_fg_slots,
            "zero_expert_mode": spec.zero_expert_mode,
            "router_wakeup": bool(router_wakeup),
            "router_lr": eff_r_lr,
            "router_eps": eff_r_eps,
            "seed": seed,
            "use_ptr_dist_bank": ptr_flag,
            "leak_quarantine": quarantine_info,
            "steps": step,
            "skipped_nonfinite_steps": skipped_nonfinite,
            "train_wall_s": round(train_wall_s, 2),
            "median_step_ms": round(statistics.median(step_times_ms), 2) if step_times_ms else 0.0,
            "audit": audit,
            "patch_info": patch_info,
            "routing_stats": routing_stats,
            "fg_bg_zero_stats": last_fg_bg,
            "fg_bg_subset_miss_stats": last_fg_bg_miss,
            "dual_val": eval_res,
            "eval_v3": eval_v3_res,
            "t16_eval": t16_res,
            "a3_eval": a3_results,
            "triton_hw_audit": audit_expert_normuon_triton_kernels(),
        }
        if out_json is not None:
            out_file = out_json
            out_file.parent.mkdir(parents=True, exist_ok=True)
        else:
            out_dir.mkdir(parents=True, exist_ok=True)
            horizon_tag = f"{max_steps}st" if max_steps is not None else f"{budget_s:g}s"
            out_file = out_dir / f"result_{spec.short}_{opt_mode}_{horizon_tag}_s{seed}_{run_ts}.json"
        out_file.write_text(json.dumps(result, indent=2, default=str))
        return result
    finally:
        if prefetcher is not None and hasattr(prefetcher, "close"):
            prefetcher.close()
        shutil.rmtree(run_scratch, ignore_errors=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# =============================================================================
# 5. CLI Entrypoint
# =============================================================================


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage-2 sVOS CorrGDN2-128M Iso-Active MoE Runner")
    p.add_argument(
        "--arm",
        type=str,
        default="all",
        help="Arm name (V0..V5_g8, A1, A1_fg, A1_fg_blend, A2, A2_id, V2b_n1024, A1_latent_fs, A1_latent_fg, or 'all').",
    )
    p.add_argument(
        "--opt-mode",
        type=str,
        default="expert_normuon",
        choices=("expert_normuon", "expert_adamw", "cautious_adamw"),
    )
    p.add_argument("--dry-run", action="store_true", help="$0 meta-device param + #831 partition + roofline audit.")
    p.add_argument("--bench-opt", action="store_true", help="Short <20s GPU expert optimizer scaling micro-benchmark.")
    p.add_argument("--smoke", action="store_true", help="4-step end-to-end training & routing smoke test.")
    p.add_argument("--train", action="store_true", help="Run Stage-2 sVOS iso-time training + Dual-Val + A3 eval.")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--budget-s", type=float, default=180.0)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--smoke-steps", type=int, default=4)
    p.add_argument("--smoke-img-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use-ptr-dist-bank", action="store_true", default=None, help="Enable PtrBank (+0.045M) on --train.")
    p.add_argument(
        "--expert-momentum-bf16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Store BatchedExpertNorMuon momentum in BF16 (default True; pass --no-expert-momentum-bf16 for FP32).",
    )
    p.add_argument(
        "--norm-affine",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable learnable inner/latent RMSNorm gain (default False per #1009 to lock z̃_g RMS at sqrt(G)).",
    )
    p.add_argument(
        "--bias-mode",
        type=str,
        default=None,
        choices=VALID_BIAS_MODES,
        help="Loss-free bias controller: 'sign' (DeepSeek-V3 default) or 'prop' (LongCat-Flash arXiv:2509.01322 #1098).",
    )
    p.add_argument(
        "--bias-rate",
        type=float,
        default=None,
        help="Override loss-free bias update rate (defaults to spec u for 'sign', 0.01 for 'prop').",
    )
    p.add_argument(
        "--router-wakeup",
        action="store_true",
        help="Enable #1223/#1225/#1275 Stage-2 Router Wakeup (aux_coef=0, prop u=0.01, router_lr=3e-3, eps=1e-16, routed_scale=1.0 default; override via --routed-scale).",
    )
    p.add_argument("--aux-coef", type=float, default=None, help="Override base aux load-balance loss coefficient.")
    p.add_argument("--routed-scale", type=float, default=None, help="Override LongCat Eq. 4 routed gate multiplier gamma.")
    p.add_argument(
        "--router-zloss",
        type=float,
        default=None,
        help="Optional N-centered ST-MoE router z-loss coef * mean((logsumexp(logits_fp32) - ln(N_router))^2) (#1278/#1292/#1319, default 0.0).",
    )
    p.add_argument("--router-lr", type=float, default=None, help="Override MoE router AdamW learning rate.")
    p.add_argument("--router-eps", type=float, default=None, help="Override MoE router AdamW eps (e.g. 1e-16).")
    p.add_argument(
        "--fs-selector",
        type=str,
        default=None,
        choices=VALID_FS_SELECTORS,
        help="Override Frame-Subset selector ('mean', 'prompt_blend', 'prompt_union', 'prompt_p95_union', 'q99_union').",
    )
    p.add_argument("--fs-fg-slots", type=int, default=None, help="Override reserved FG slots M_fg for union FS selectors.")
    p.add_argument(
        "--zero-expert-mode",
        type=str,
        default=None,
        choices=VALID_ZERO_EXPERT_MODES,
        help="Override A2 zero-expert mode: 'zero' (legacy 0 output) or 'identity' (LongCat/GMoE E(z)=z).",
    )
    p.add_argument("--prewarm-steps", type=int, default=2, help="Disposable prewarm steps before iso-time clock.")
    p.add_argument("--expert-load-damping", type=float, default=0.0)
    p.add_argument("--a3-eval-sticky-k", type=str, default="1,4,8")
    p.add_argument("--a3-eval-static-tau", type=str, default="0.0")
    p.add_argument("--skip-eval-v3", action="store_true")
    p.add_argument("--skip-t16", action="store_true")
    p.add_argument("--out-json", type=str, default="")
    ns = p.parse_args(argv)
    # #1259 [P2] #1 + #1312 [P2]: Keep `ns.bias_mode` as `None` when `--bias-mode` is omitted
    # (`_apply_arm_overrides` supplies `"prop"` when `router_wakeup=True` and preserves arm defaults otherwise).
    # #1262 [P2] #5: Validate `--router-lr` & `--router-eps` eagerly at CLI parse time across all modes!
    _resolve_router_opt_hparams(
        router_wakeup=bool(ns.router_wakeup),
        router_lr=ns.router_lr,
        router_eps=ns.router_eps,
    )
    return ns


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out_json = Path(args.out_json) if args.out_json else None
    override_kw: dict[str, Any] = {
        "norm_affine": args.norm_affine,
        "bias_mode": args.bias_mode,
        "bias_rate": args.bias_rate,
        "router_wakeup": args.router_wakeup,
        "aux_coef": args.aux_coef,
        "routed_scale": args.routed_scale,
        "router_zloss": args.router_zloss,
        "fs_selector": args.fs_selector,
        "fs_fg_slots": args.fs_fg_slots,
        "zero_expert_mode": args.zero_expert_mode,
    }

    if args.dry_run:
        arms = list(VIDEO_MOE_ARMS.keys()) if args.arm.lower() == "all" else [a.strip() for a in args.arm.split(",")]
        run_dry_run_audit(
            arms,
            router_lr=args.router_lr,
            router_eps=args.router_eps,
            **override_kw,
            out_json=out_json,
        )
        return

    if args.bench_opt:
        run_bench_opt(device=args.device, out_json=out_json)
        return

    if args.smoke:
        arm_one = "A1" if args.arm.lower() == "all" else args.arm
        res = run_smoke_test(
            arm_one,
            opt_mode=args.opt_mode,
            device=args.device,
            steps=args.smoke_steps,
            img_size=args.smoke_img_size,
            expert_momentum_bf16=args.expert_momentum_bf16,
            router_lr=args.router_lr,
            router_eps=args.router_eps,
            **override_kw,
        )
        print(json.dumps(res, indent=2, default=str))
        if out_json is not None:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(res, indent=2, default=str))
        return

    if args.train:
        if args.arm.lower() == "all":
            raise ValueError("--train requires a single specific --arm (e.g. V0, V3, A1, A1_fg, A2_id, A1_latent_fs).")
        if torch.device(args.device).type != "cuda":
            raise ValueError(f"--train currently requires a CUDA device, got --device {args.device!r}.")
        sticky_ks = tuple(int(x) for x in args.a3_eval_sticky_k.split(",") if x.strip())
        static_taus = tuple(float(x) for x in args.a3_eval_static_tau.split(",") if x.strip())
        res = run_stage2_svos_train(
            args.arm,
            opt_mode=args.opt_mode,
            device=args.device,
            budget_s=args.budget_s,
            max_steps=args.max_steps,
            seed=args.seed,
            use_ptr_dist_bank=args.use_ptr_dist_bank,
            expert_momentum_bf16=args.expert_momentum_bf16,
            expert_load_damping_power=args.expert_load_damping,
            router_lr=args.router_lr,
            router_eps=args.router_eps,
            prewarm_steps=args.prewarm_steps,
            a3_eval_sticky_ks=sticky_ks,
            a3_eval_static_taus=static_taus,
            run_eval_v3=(not args.skip_eval_v3),
            run_t16=(not args.skip_t16),
            out_json=out_json,
            **override_kw,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "dual_val"}, indent=2, default=str))
        return

    # Default to dry-run if no mode flag was specified
    arms = list(VIDEO_MOE_ARMS.keys()) if args.arm.lower() == "all" else [a.strip() for a in args.arm.split(",")]
    run_dry_run_audit(
        arms,
        router_lr=args.router_lr,
        router_eps=args.router_eps,
        **override_kw,
        out_json=out_json,
    )


if __name__ == "__main__":
    main()
