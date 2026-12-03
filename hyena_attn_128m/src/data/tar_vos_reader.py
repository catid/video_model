"""Zero-Extraction `os.pread` USTAR TAR + On-The-Fly COCO RLE Reader for `labeled_video_release`.

Reads `train_v2` (`ustar_tar`) and `exp_4k_v1` (`scheme_d1_4k`) directly from restored TAR
shards and `.jsonl` + `.idx.npy` indexes with:
  - ZERO extracted JPEGs/PNGs on disk
  - Worker-local lazy read-only file descriptors (`os.open(..., os.O_RDONLY)` + `os.pread`),
    safe under both `fork` (PID-checked) and `spawn` (`__getstate__` drops open FDs)
  - Selective on-the-fly COCO RLE decoding: decodes ONLY the `<= max_objects` selected tracks
    on the `T` sampled frames (avoiding wasting CPU on 30+ unselected tracks!)
  - Strict painter's-order compositing (descending mask area), void-255 handling for
    `ignore`-tier observations / `mask_ignore_rings` during training, and 0 void pixels in val.
"""

from __future__ import annotations

import io
import json
import math
import os
import random
import threading
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image

from src.data.rle import decode_coco_rle


def load_jsonl_spans(jsonl_path: Path, idx_path: Optional[Path] = None) -> List[Tuple[int, int]]:
    """Load `(byte_offset, byte_length)` spans from `.idx.npy` or raw JSONL newline scan."""
    fsize = jsonl_path.stat().st_size
    if fsize == 0:
        return []
    if idx_path is None:
        cand_a = jsonl_path.with_suffix(".idx.npy")
        cand_b = Path(str(jsonl_path) + ".idx.npy")
        if cand_a.is_file():
            idx_path = cand_a
        elif cand_b.is_file():
            idx_path = cand_b

    if idx_path is not None and idx_path.is_file():
        arr = np.load(idx_path, allow_pickle=False)
        n = int(arr.shape[0])
        spans: List[Tuple[int, int]] = []
        if arr.dtype.names and "offset" in arr.dtype.names:
            sz_field = "size" if "size" in arr.dtype.names else ("length" if "length" in arr.dtype.names else None)
            for i in range(n):
                off = int(arr[i]["offset"])
                if sz_field is not None:
                    ln = int(arr[i][sz_field])
                else:
                    end = int(arr[i + 1]["offset"]) if (i + 1) < n else fsize
                    ln = end - off
                if ln > 0:
                    spans.append((off, ln))
            return spans
        if arr.ndim == 2 and arr.shape[1] >= 2:
            return [(int(arr[i, 0]), int(arr[i, 1])) for i in range(n) if int(arr[i, 1]) > 0]
        for i in range(n):
            off = int(arr[i])
            end = int(arr[i + 1]) if (i + 1) < n else fsize
            if end > off:
                spans.append((off, end - off))
        return spans

    spans = []
    offset = 0
    with jsonl_path.open("rb") as fh:
        for line in fh:
            ln = len(line)
            if line.strip():
                spans.append((offset, ln))
            offset += ln
    return spans


def decode_coco_rle_roi(
    rle: Mapping[str, Any] | str | bytes,
    full_h: int,
    full_w: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> np.ndarray:
    """Decode only the `[y0:y1, x0:x1]` sub-window of a `(full_h, full_w)` COCO RLE (0 full-4K alloc)."""
    fh, fw = int(full_h), int(full_w)
    cx0 = max(0, min(fw, int(x0)))
    cy0 = max(0, min(fh, int(y0)))
    cx1 = max(cx0, min(fw, int(x1)))
    cy1 = max(cy0, min(fh, int(y1)))
    out_h, out_w = cy1 - cy0, cx1 - cx0
    out = np.zeros((out_h, out_w), dtype=np.bool_)
    if out_h == 0 or out_w == 0 or fh == 0 or fw == 0 or not rle:
        return out

    counts_raw = rle["counts"] if isinstance(rle, Mapping) else rle
    if isinstance(counts_raw, bytes):
        text = counts_raw.decode("ascii")
    elif isinstance(counts_raw, str):
        text = counts_raw
    else:
        # Uncompressed integer run list
        runs = [int(v) for v in counts_raw]
        return _fill_roi_from_runs(runs, fh, fw, cx0, cy0, cx1, cy1)

    runs = []
    pos = 0
    n = len(text)
    while pos < n:
        value = 0
        shift = 0
        more = True
        while more:
            char = ord(text[pos]) - 48
            value |= (char & 0x1F) << shift
            more = bool(char & 0x20)
            pos += 1
            shift += 5
            if not more and (char & 0x10):
                value |= -1 << shift
        if len(runs) > 2:
            value += runs[-2]
        runs.append(value)

    return _fill_roi_from_runs(runs, fh, fw, cx0, cy0, cx1, cy1)


def _fill_roi_from_runs(
    runs: Sequence[int],
    fh: int,
    fw: int,
    cx0: int,
    cy0: int,
    cx1: int,
    cy1: int,
) -> np.ndarray:
    out_h, out_w = cy1 - cy0, cx1 - cx0
    out = np.zeros((out_h, out_w), dtype=np.bool_)
    p_min = cx0 * fh
    p_max = cx1 * fh
    idx = 0
    val = 0
    for run in runs:
        nxt = idx + run
        if val == 1 and run > 0 and nxt > p_min and idx < p_max:
            a = idx if idx > p_min else p_min
            b = nxt if nxt < p_max else p_max
            col_start = a // fh
            col_end = (b - 1) // fh
            if col_start == col_end:
                ry0 = max(cy0, a - col_start * fh) - cy0
                ry1 = min(cy1, b - col_start * fh) - cy0
                if ry1 > ry0:
                    out[ry0:ry1, col_start - cx0] = True
            else:
                ry0_first = max(cy0, a - col_start * fh) - cy0
                if out_h > ry0_first:
                    out[ry0_first:out_h, col_start - cx0] = True
                if col_end > col_start + 1:
                    out[:, (col_start + 1 - cx0) : (col_end - cx0)] = True
                ry1_last = min(cy1, b - col_end * fh) - cy0
                if ry1_last > 0:
                    out[0:ry1_last, col_end - cx0] = True
        idx = nxt
        val ^= 1
    return out


def _occ_box_overlaps_canvas(
    box_xywh: Any,
    full_w: int,
    full_h: int,
    out_w: int,
    out_h: int,
) -> bool:
    """Return True iff `[x, y, w, h]` projects to a non-empty clamped box inside `(out_w, out_h)`."""
    if not isinstance(box_xywh, Sequence) or isinstance(box_xywh, (str, bytes)) or len(box_xywh) < 4:
        return False
    try:
        bx = float(box_xywh[0])
        by = float(box_xywh[1])
        bw = float(box_xywh[2])
        bh = float(box_xywh[3])
    except (TypeError, ValueError):
        return False
    if not (np.isfinite(bx) and np.isfinite(by) and np.isfinite(bw) and np.isfinite(bh)):
        return False
    if bw <= 0.0 or bh <= 0.0 or out_w <= 0 or out_h <= 0:
        return False
    sx = float(out_w) / float(max(int(full_w), 1))
    sy = float(out_h) / float(max(int(full_h), 1))
    x0 = max(0, min(int(out_w), int(np.floor(bx * sx))))
    y0 = max(0, min(int(out_h), int(np.floor(by * sy))))
    x1 = max(0, min(int(out_w), int(np.ceil((bx + bw) * sx))))
    y1 = max(0, min(int(out_h), int(np.ceil((by + bh) * sy))))
    return (x1 > x0) and (y1 > y0)


_EMPTY_INT_SET: frozenset[int] = frozenset()


def _track_unknown_void_set(tr: Mapping[str, Any]) -> Set[int] | frozenset[int]:
    """Return integer frame-index set from P0-5 `tr['unknown_void_frames']` (zero-alloc empty fast path)."""
    uv = tr.get("unknown_void_frames")
    if not uv:
        return _EMPTY_INT_SET
    out: Set[int] = set()
    for fn in uv:
        try:
            out.add(int(fn))
        except (TypeError, ValueError):
            continue
    return out


def _compute_surviving_occ_uncertain(
    chosen_tracks: Sequence[Tuple[int, float, int, Mapping[str, Any], Dict[int, int]]],
    surviving: Sequence[int],
    frame_indices: Sequence[int],
    raw_masks: Sequence[np.ndarray],
    *,
    allow_void_ignore: bool,
    val_mode: bool,
    full_w: int,
    full_h: int,
    out_w: int,
    out_h: int,
    decode_to_out: Any,
    out_slot_mask_ignore: Optional[List[np.ndarray]] = None,
) -> np.ndarray:
    """Compute exact per-`(frame, surviving_obj)` boolean `occ_uncertain [T, K]` and optional `slot_mask_ignore [T, K]`.

    - `occ_uncertain[ti, k]` is `True` strictly when surviving track `k` has `0` unvoided positive
      pixels on frame `ti` AND EITHER:
        (a) has a localized void-eligible observation in `tr["frames"]` (`hard_positive`/`soft_positive`/
            `ignore` painted localized void `255` via box/RLE), OR
        (b) has `int(fn) in tr["unknown_void_frames"]` (P0-5 uncertified / unlocalized void frame).
    - `slot_mask_ignore[ti, k]` is `True` strictly when surviving track `k` has `0` unvoided positive
      pixels on frame `ti` AND `int(fn) in tr["unknown_void_frames"]` WITHOUT any localized `void_255`
      box/RLE painted onto the canvas (so full-frame background `0` cannot be trusted for slot `k`
      without painting the whole `H x W` frame `255` over co-present sibling slots `k' != k`!).
    - Both are strictly `False` on `verified_absent`/`absent` frames, on visible masked frames, and
      whenever `val_mode=True` or `allow_void_ignore=False`. Immune to `camera_affine`/`zoom_out`
      border `255` padding.
    """
    t_len = len(frame_indices)
    k_surv = len(surviving)
    occ_unc = np.zeros((t_len, k_surv), dtype=np.bool_)
    slot_ign = np.zeros((t_len, k_surv), dtype=np.bool_)
    if (not allow_void_ignore) or val_mode or k_surv == 0:
        if out_slot_mask_ignore is not None:
            out_slot_mask_ignore.append(slot_ign)
        return occ_unc

    for k_idx, old_oid in enumerate(surviving):
        _, _, _, tr, fmap = chosen_tracks[old_oid - 1]
        tiers = tr.get("tiers") or ()
        boxes = tr.get("boxes") or ()
        masks = tr.get("masks") or ()
        uv_set = _track_unknown_void_set(tr)
        for ti, fn in enumerate(frame_indices):
            if bool((raw_masks[ti] == old_oid).any()):
                continue
            fn_int = int(fn)
            in_uv = fn_int in uv_set
            pos_i = fmap.get(fn)
            if pos_i is None:
                if in_uv:
                    occ_unc[ti, k_idx] = True
                    slot_ign[ti, k_idx] = True
                continue
            tier = str(tiers[pos_i]) if pos_i < len(tiers) else "hard_positive"
            has_localized_void = False
            if tier in ("hard_positive", "soft_positive", "ignore"):
                b_xywh = boxes[pos_i] if pos_i < len(boxes) else None
                m_rle = masks[pos_i] if pos_i < len(masks) else None
                has_box = _occ_box_overlaps_canvas(b_xywh, full_w, full_h, out_w, out_h)
                if in_uv or (not _is_positive_mask_obs(tr, pos_i)):
                    if has_box:
                        occ_unc[ti, k_idx] = True
                        has_localized_void = True
                    elif m_rle and bool(decode_to_out(m_rle, b_xywh).any()):
                        occ_unc[ti, k_idx] = True
                        has_localized_void = True
                elif has_box and m_rle:
                    # Rare case: positive-tier RLE decoded to 0 px on output canvas (empty placeholder
                    # or vanished on 4K nearest downscale) vs real mask 100%-occluded by a foreground
                    # track in painter's order.
                    if not bool(decode_to_out(m_rle, b_xywh).any()):
                        occ_unc[ti, k_idx] = True
                        has_localized_void = True
            if in_uv and not has_localized_void:
                occ_unc[ti, k_idx] = True
                slot_ign[ti, k_idx] = True
    if out_slot_mask_ignore is not None:
        out_slot_mask_ignore.append(slot_ign)
    return occ_unc


def load_tar_clip_rgb_masks_and_occ_uncertain(
    pool: "PreadFilePool",
    video_meta: Mapping[str, Any],
    vroot: Path,
    frame_indices: Sequence[int],
    *,
    max_objects: Optional[int] = None,
    rng: Optional[random.Random] = None,
    allow_void_ignore: bool = True,
    val_mode: bool = False,
    min_mask_pixels: int = 16,
    exclude_nested_part_whole: Optional[bool] = None,
    out_distractor_masks: Optional[List[np.ndarray]] = None,
    out_excluded_lineage_masks: Optional[List[np.ndarray]] = None,
    out_selected_track_ids: Optional[List[List[str]]] = None,
) -> Tuple[List[Image.Image], List[np.ndarray], List[int], Dict[int, int], np.ndarray]:
    """Convenience 5-tuple wrapper returning `(rgbs, masks, oids, first_map, occ_uncertain [T, K])`."""
    occ_buf: List[np.ndarray] = []
    rgbs, masks, oids, first_map = load_tar_clip_rgb_and_masks(
        pool,
        video_meta,
        vroot,
        frame_indices,
        max_objects=max_objects,
        rng=rng,
        allow_void_ignore=allow_void_ignore,
        val_mode=val_mode,
        min_mask_pixels=min_mask_pixels,
        out_occ_uncertain=occ_buf,
        exclude_nested_part_whole=exclude_nested_part_whole,
        out_distractor_masks=out_distractor_masks,
        out_excluded_lineage_masks=out_excluded_lineage_masks,
        out_selected_track_ids=out_selected_track_ids,
    )
    occ_unc = occ_buf[0] if occ_buf else np.zeros((len(frame_indices), len(oids)), dtype=np.bool_)
    return rgbs, masks, oids, first_map, occ_unc


class PreadFilePool:
    """Process-local, thread-safe read-only `os.pread` file-descriptor pool (fork & spawn safe)."""

    def __init__(self, max_open_fds: int = 64) -> None:
        self._max_open_fds = max(8, int(max_open_fds))
        self._lock = threading.RLock()
        self._pid: int = os.getpid()
        self._fds: Dict[str, int] = {}

    def __getstate__(self) -> Dict[str, Any]:
        return {"_max_open_fds": self._max_open_fds}

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self._max_open_fds = int(state.get("_max_open_fds", 64))
        self._lock = threading.RLock()
        self._pid = os.getpid()
        self._fds = {}

    def _ensure_pid(self) -> None:
        cur = os.getpid()
        if cur != self._pid:
            # Never close parent-inherited FDs abruptly if shared? Actually closing our own copies is safe.
            for fd in self._fds.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._fds = {}
            self._pid = cur

    def _get_fd(self, path: Path) -> int:
        key = str(path)
        with self._lock:
            self._ensure_pid()
            fd = self._fds.get(key)
            if fd is not None:
                return fd
            if len(self._fds) >= self._max_open_fds:
                old_k, old_fd = next(iter(self._fds.items()))
                del self._fds[old_k]
                try:
                    os.close(old_fd)
                except OSError:
                    pass
            fd = os.open(key, os.O_RDONLY)
            self._fds[key] = fd
            return fd

    def pread_bytes(self, path: Path, offset: int, size: int) -> bytes:
        fd = self._get_fd(path)
        data = os.pread(fd, int(size), int(offset))
        if len(data) != int(size):
            raise IOError(f"Short os.pread on {path} at offset={offset}: got {len(data)} != {size}")
        return data

    def read_jsonl_record(self, jsonl_path: Path, offset: int, size: int) -> Dict[str, Any]:
        raw = self.pread_bytes(jsonl_path, offset, size)
        return json.loads(raw)

    def read_jpeg_pil(self, tar_path: Path, offset: int, size: int) -> Image.Image:
        jb = self.pread_bytes(tar_path, offset, size)
        with Image.open(io.BytesIO(jb)) as im:
            return im.convert("RGB")

    def close(self) -> None:
        with self._lock:
            for fd in self._fds.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._fds.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _is_positive_tier_obs(tr: Mapping[str, Any], pos_i: int) -> bool:
    """Return True iff track observation `pos_i` has a positive supervision tier (`hard_positive`/`soft_positive`)."""
    tiers = tr.get("tiers") or ()
    tier = str(tiers[pos_i]) if pos_i < len(tiers) else "hard_positive"
    return tier in ("hard_positive", "soft_positive")


def _is_void_eligible_tier_obs(tr: Mapping[str, Any], pos_i: int) -> bool:
    """Return True iff observation `pos_i` of a selected track should paint void `255` when unmasked.

    Covers `hard_positive`, `soft_positive`, and `ignore` (e.g., partial/ambiguous visible-box
    frames across `pillar_a_sav`, `autolabel_v2`, and `autolabel_4k`), while keeping genuinely
    absent tiers (`verified_absent`, `absent`, `negative`, `background`) strictly pure background `0`.
    """
    tiers = tr.get("tiers") or ()
    tier = str(tiers[pos_i]) if pos_i < len(tiers) else "hard_positive"
    return tier in ("hard_positive", "soft_positive", "ignore")


def _is_positive_mask_obs(tr: Mapping[str, Any], pos_i: int) -> bool:
    """Return True iff track observation `pos_i` is a valid positive mask observation (not ignore/box-only)."""
    if not _is_positive_tier_obs(tr, pos_i):
        return False
    masks = tr.get("masks") or ()
    if pos_i >= len(masks) or not masks[pos_i]:
        return False
    msw = tr.get("mask_supervision_weights")
    if isinstance(msw, Sequence) and pos_i < len(msw):
        if float(msw[pos_i]) <= 0.0:
            return False
    return True


def _is_ignore_mask_obs(tr: Mapping[str, Any], pos_i: int) -> bool:
    tiers = tr.get("tiers") or ()
    tier = str(tiers[pos_i]) if pos_i < len(tiers) else "hard_positive"
    masks = tr.get("masks") or ()
    return tier == "ignore" and pos_i < len(masks) and bool(masks[pos_i])


def _box_xywh_to_out_xyxy(
    box_xywh: Any,
    full_w: int,
    full_h: int,
    out_w: int,
    out_h: int,
) -> Optional[Tuple[int, int, int, int]]:
    """Project a native `[x, y, w, h]` box onto clamped `(x0, y0, x1, y1)` in `(out_w, out_h)` canvas coords."""
    if not isinstance(box_xywh, Sequence) or isinstance(box_xywh, (str, bytes)) or len(box_xywh) < 4:
        return None
    try:
        bx = float(box_xywh[0])
        by = float(box_xywh[1])
        bw = float(box_xywh[2])
        bh = float(box_xywh[3])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(bx) and math.isfinite(by) and math.isfinite(bw) and math.isfinite(bh)):
        return None
    if bw <= 0.0 or bh <= 0.0 or out_w <= 0 or out_h <= 0:
        return None
    sx = float(out_w) / float(max(int(full_w), 1))
    sy = float(out_h) / float(max(int(full_h), 1))
    x0 = max(0, min(int(out_w), int(math.floor(bx * sx))))
    y0 = max(0, min(int(out_h), int(math.floor(by * sy))))
    x1 = max(0, min(int(out_w), int(math.ceil((bx + bw) * sx))))
    y1 = max(0, min(int(out_h), int(math.ceil((by + bh) * sy))))
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _track_frame_pos_map(tr: Mapping[str, Any]) -> Dict[int, int]:
    return {int(f): pos_i for pos_i, f in enumerate(tr.get("frames") or ())}


def _approx_box_area(tr: Mapping[str, Any], pos_i: int) -> float:
    boxes = tr.get("boxes") or ()
    if pos_i < len(boxes) and len(boxes[pos_i]) >= 4:
        return max(0.0, float(boxes[pos_i][2])) * max(0.0, float(boxes[pos_i][3]))
    return 1.0


def _normalize_track_id(raw_id: Any) -> Optional[str]:
    """Normalize a JSONL track identifier (`int`/`str`/int-valued `float`) to canonical `str`, or `None`."""
    if raw_id is None or isinstance(raw_id, bool):
        return None
    if isinstance(raw_id, (int, np.integer)):
        return str(int(raw_id))
    if isinstance(raw_id, (float, np.floating)):
        fv = float(raw_id)
        if not math.isfinite(fv) or not fv.is_integer():
            return None
        return str(int(fv))
    if isinstance(raw_id, str):
        s = raw_id.strip()
        if not s or s.lower() in ("none", "null", "nan"):
            return None
        return s
    return None


def _extract_track_id(tr: Mapping[str, Any], fallback_idx: int = 0) -> str:
    """Return canonical track ID (`track_id` -> `id` -> `fallback_idx + 1`)."""
    tid = _normalize_track_id(tr.get("track_id"))
    if tid is not None:
        return tid
    tid = _normalize_track_id(tr.get("id"))
    if tid is not None:
        return tid
    return str(int(fallback_idx) + 1)


def _extract_parent_track_ids(tr: Mapping[str, Any]) -> Tuple[str, ...]:
    """Extract all normalized enclosing parent track IDs from `parent_track_id`/`parent_track_ids`/`all_parent_track_ids`.

    Supports scalar `parent_track_id` (`int`/`str`) AND multi-parent `parent_track_ids`/`all_parent_track_ids`
    (list/tuple/set) for non-transitive / multi-parent DAGs (e.g., `pocket -> [jacket, person]`).
    """
    out: List[str] = []
    seen: Set[str] = set()
    for field in ("parent_track_id", "parent_track_ids", "all_parent_track_ids"):
        raw = tr.get(field)
        if raw is None:
            continue
        if isinstance(raw, (list, tuple, set, frozenset)):
            items = raw
        else:
            items = (raw,)
        for item in items:
            norm = _normalize_track_id(item)
            if norm is not None and norm not in seen:
                seen.add(norm)
                out.append(norm)
    return tuple(out)


def _is_void_region_ignore_track(tr: Mapping[str, Any]) -> bool:
    """Return True iff `tr` is a P0-3 `void_region=True` ignore track (never a foreground target slot)."""
    return bool(tr.get("void_region", False))


def _is_empty_parent_field(val: Any) -> bool:
    """Fast-path emptiness check that treats scalar `0` as non-empty (0-indexed SA-V IDs)."""
    return val is None or (isinstance(val, (list, tuple, set, frozenset, str)) and len(val) == 0)


def has_part_whole_hierarchy(tracks: Sequence[Mapping[str, Any]]) -> bool:
    """Fast O(N) check for any non-self `parent_track_id`/`parent_track_ids`/`all_parent_track_ids` link.

    Returns `False` immediately on legacy manifests (`v3_clean`, `v4_qa_full`) with zero graph allocations.
    """
    for tr_idx, tr in enumerate(tracks):
        raw_p = tr.get("parent_track_id")
        raw_ps = tr.get("parent_track_ids")
        raw_all_ps = tr.get("all_parent_track_ids")
        if (
            _is_empty_parent_field(raw_p)
            and _is_empty_parent_field(raw_ps)
            and _is_empty_parent_field(raw_all_ps)
        ):
            continue
        ptids = _extract_parent_track_ids(tr)
        if not ptids:
            continue
        tid = _extract_track_id(tr, tr_idx)
        alt_id = _normalize_track_id(tr.get("id"))
        for ptid in ptids:
            if ptid != tid and (alt_id is None or ptid != alt_id):
                return True
    return False


def build_part_whole_ancestry_maps(
    tracks: Sequence[Mapping[str, Any]],
) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]], Dict[str, Set[str]]]:
    """Build full transitive `(ancestors_of, descendants_of, related_of)` maps over ALL clip `tracks`.

    Operates over the entire clip track table (BEFORE visibility or `tier=="ignore"` filtering) so
    3-level+ chains (`grandparent -> parent -> child`) and multi-parent DAGs (`pocket -> [jacket, person]`)
    stay transitively linked even when intermediate nodes are absent or `ignore`-tier on sampled frames.

    Properties:
      - `related_of[tid] == ancestors_of[tid] | descendants_of[tid]` (strictly excluding `tid` itself).
      - Siblings sharing a common parent (`hat` & `backpack` under `person`) do NOT conflict with each other.
      - Disjoint sub-branch aunt/niece tracks do NOT conflict with each other.
      - Dangling parent IDs (referencing deleted tracks) are tracked safely without conflicting siblings.
      - Self-loops (`A -> A`) are ignored; corrupted cycles (`A -> B -> A`) terminate in O(V+E) and
        mark cycle members mutually conflicting without hanging.
    """
    primary_tids: List[str] = [_extract_track_id(tr, idx) for idx, tr in enumerate(tracks)]
    primary_set: Set[str] = set(primary_tids)

    # Optional aliasing if a record sets distinct `track_id` and `id` and a child points to `id`.
    alias_counts: Dict[str, int] = {}
    alias_candidate: Dict[str, str] = {}
    for idx, tr in enumerate(tracks):
        pt = primary_tids[idx]
        alt = _normalize_track_id(tr.get("id"))
        if alt is not None and alt != pt and alt not in primary_set:
            alias_counts[alt] = alias_counts.get(alt, 0) + 1
            alias_candidate[alt] = pt
    alias_to_primary: Dict[str, str] = {
        alt: pt for alt, pt in alias_candidate.items() if alias_counts.get(alt, 0) == 1
    }

    parents_raw: Dict[str, Set[str]] = {tid: set() for tid in primary_set}
    for idx, tr in enumerate(tracks):
        tid = primary_tids[idx]
        for raw_p in _extract_parent_track_ids(tr):
            p = alias_to_primary.get(raw_p, raw_p)
            if p != tid:
                parents_raw[tid].add(p)

    ancestors_of: Dict[str, Set[str]] = {tid: set() for tid in primary_set}
    descendants_of: Dict[str, Set[str]] = {tid: set() for tid in primary_set}

    for tid in primary_set:
        visited: Set[str] = {tid}
        stack: List[str] = list(parents_raw.get(tid, ()))
        ancs: Set[str] = set()
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            ancs.add(cur)
            for gp in parents_raw.get(cur, ()):
                if gp not in visited:
                    stack.append(gp)
        ancestors_of[tid] = ancs
        for anc in ancs:
            if anc in descendants_of:
                descendants_of[anc].add(tid)
            else:
                descendants_of[anc] = {tid}

    related_of: Dict[str, Set[str]] = {}
    for tid in primary_set:
        rel = ancestors_of[tid] | descendants_of.get(tid, set())
        rel.discard(tid)
        related_of[tid] = rel
    return ancestors_of, descendants_of, related_of


def build_part_whole_lineage_map(tracks: Sequence[Mapping[str, Any]]) -> Dict[str, Set[str]]:
    """Return symmetric transitive ancestor/descendant conflict sets (`tid -> ancestors | descendants`)."""
    _, _, related_of = build_part_whole_ancestry_maps(tracks)
    return related_of


def filter_non_nested_track_candidates(
    candidates: Sequence[Tuple[int, float, int, Mapping[str, Any], Dict[int, int]]],
    *,
    lineage_map: Mapping[str, Set[str]],
    limit: int,
) -> List[Tuple[int, float, int, Mapping[str, Any], Dict[int, int]]]:
    """Greedily filter ordered candidates to a pairwise non-nested antichain (<= `limit`, 0 RNG calls).

    Enforces exclusion across the ENTIRE `pool_limit` (`k_cap + overflow`) so an unselected child can
    never enter the painter's-order overflow pool and punch a Swiss-cheese hole into a selected parent.
    """
    selected: List[Tuple[int, float, int, Mapping[str, Any], Dict[int, int]]] = []
    selected_tids: Set[str] = set()
    forbidden_tids: Set[str] = set()
    cap = max(0, int(limit))
    for item in candidates:
        if len(selected) >= cap:
            break
        _, _, tr_idx, tr, _ = item
        tid = _extract_track_id(tr, tr_idx)
        if tid in selected_tids or tid in forbidden_tids:
            continue
        rel = lineage_map.get(tid)
        if rel and not rel.isdisjoint(selected_tids):
            continue
        selected.append(item)
        selected_tids.add(tid)
        if rel:
            forbidden_tids.update(rel)
    return selected


def select_peer_distractor_track_indices(
    tracks: Sequence[Mapping[str, Any]],
    *,
    surviving_tr_indices: Set[int],
    surviving_tids: Set[str],
    lineage_forbidden_tids: Set[str],
) -> List[int]:
    """Return indices of unselected non-nested peer/sibling tracks eligible for `distractor_masks`.

    Strictly excludes:
      - Selected surviving tracks (`surviving_tr_indices` / `surviving_tids`),
      - ALL ancestors & descendants of surviving tracks (`lineage_forbidden_tids`),
      - `void_region=True` ignore tracks.
    Retains all non-nested peer objects and non-nested sibling parts at full competitive pressure.
    """
    peer_indices: List[int] = []
    for tr_idx, tr in enumerate(tracks):
        if tr_idx in surviving_tr_indices:
            continue
        if _is_void_region_ignore_track(tr):
            continue
        tid = _extract_track_id(tr, tr_idx)
        if tid in surviving_tids or tid in lineage_forbidden_tids:
            continue
        peer_indices.append(tr_idx)
    return peer_indices


def load_tar_clip_rgb_and_masks(
    pool: PreadFilePool,
    video_meta: Mapping[str, Any],
    vroot: Path,
    frame_indices: Sequence[int],
    *,
    max_objects: Optional[int] = None,
    rng: Optional[random.Random] = None,
    allow_void_ignore: bool = True,
    val_mode: bool = False,
    min_mask_pixels: int = 16,
    out_occ_uncertain: Optional[List[np.ndarray]] = None,
    out_slot_mask_ignore: Optional[List[np.ndarray]] = None,
    exclude_nested_part_whole: Optional[bool] = None,
    out_distractor_masks: Optional[List[np.ndarray]] = None,
    out_excluded_lineage_masks: Optional[List[np.ndarray]] = None,
    out_selected_track_ids: Optional[List[List[str]]] = None,
) -> Tuple[List[Image.Image], List[np.ndarray], List[int], Dict[int, int]]:
    """Decode `frame_indices` RGBs and selective uint8 composited masks directly from TAR + JSONL.

    Supports both `ustar_tar` (`train_v2`) and `scheme_d1_4k` (`exp_4k_v1` via consistent context
    frame or active tile ROI compositing), Wave-27 `occ_uncertain`, and Wave-28 `W28-D1`:
      - Full transitive multi-parent `parent_track_id`/`parent_track_ids` DAG antichain sampling
        (enabled by default during training; zero extra RNG calls & bit-exact legacy fast path on
        clips without `parent_track_id`).
      - Optional `out_distractor_masks` (unselected non-nested peer & sibling masks strictly excluding
        ancestors/descendants of surviving tracks) and `out_excluded_lineage_masks` (unselected
        ancestor/descendant masks for lookalike-paste exclusion).
      - P0-3 `void_region=True` ignore tracks painted onto `fm == 0` as `void_255` (never eligible as
        foreground target slots; 0 void pixels in `val_mode` or `allow_void_ignore=False`).

    Returns:
      ``(rgb_pil_list, mask_np_list, selected_oids, first_frame_idx_map)``
    """
    jsonl_path = vroot / str(video_meta["jsonl_rel"])
    frames_dir = vroot / str(video_meta["frames_dir_rel"])
    rec = pool.read_jsonl_record(jsonl_path, int(video_meta["jsonl_offset"]), int(video_meta["jsonl_size"]))

    tar_path = frames_dir / str(rec["tar_shard"])
    full_h = int(rec["height"])
    full_w = int(rec["width"])
    layout = "scheme_d1_4k" if rec.get("tile_streams") else "ustar_tar"

    # 1. Decode RGB frames via zero-extraction os.pread
    rgb_list: List[Image.Image] = []
    if layout == "ustar_tar":
        fbi = rec["frame_byte_index"]
        for fn in frame_indices:
            off, sz = int(fbi[fn][0]), int(fbi[fn][1])
            rgb_list.append(pool.read_jpeg_pil(tar_path, off, sz))
        out_w, out_h = rgb_list[0].size
        roi_xyxy: Optional[Tuple[int, int, int, int]] = None
    else:
        # Scheme D1 4K: use consistent `ctx_byte_index` (e.g. 960x540) across all T frames so
        # camera geometry stays 100% consistent across time, and resize decoded masks with NEAREST!
        ctx_bidx = rec["ctx_byte_index"]
        for fn in frame_indices:
            off, sz = int(ctx_bidx[fn][0]), int(ctx_bidx[fn][1])
            rgb_list.append(pool.read_jpeg_pil(tar_path, off, sz))
        out_w, out_h = rgb_list[0].size
        roi_xyxy = None

    t_len = len(frame_indices)
    frame_set = set(int(f) for f in frame_indices)

    # 2. Select candidate positive tracks present on the sampled frames (NO RLE decoding yet!)
    tracks = rec.get("tracks") or ()
    pos_f0: List[Tuple[int, float, int, Mapping[str, Any], Dict[int, int]]] = []
    pos_later: List[Tuple[int, float, int, Mapping[str, Any], Dict[int, int]]] = []
    void_region_tracks: List[Tuple[Mapping[str, Any], Dict[int, int]]] = []

    f0_src = int(frame_indices[0])
    for tr_idx, tr in enumerate(tracks):
        if _is_void_region_ignore_track(tr):
            if allow_void_ignore and not val_mode:
                vr_fmap = _track_frame_pos_map(tr)
                if any(fn in vr_fmap for fn in frame_indices):
                    void_region_tracks.append((tr, vr_fmap))
            continue
        fmap = _track_frame_pos_map(tr)
        uv_set = _track_unknown_void_set(tr)
        # Check which clip positions 0..T-1 have positive masked observations (never pick unknown_void_frames!)
        clip_pos_ts = [
            ti
            for ti, fn in enumerate(frame_indices)
            if fn in fmap and (int(fn) not in uv_set) and _is_positive_mask_obs(tr, fmap[fn])
        ]
        if not clip_pos_ts:
            continue
        first_clip_t = clip_pos_ts[0]
        if t_len > 1 and first_clip_t >= t_len - 1:
            continue
        if val_mode and len(clip_pos_ts) < 2:
            continue
        areas = [_approx_box_area(tr, fmap[frame_indices[ti]]) for ti in clip_pos_ts]
        med_area = float(np.median(areas)) if areas else 1.0
        item = (len(clip_pos_ts), med_area, tr_idx, tr, fmap)
        if f0_src in fmap and (f0_src not in uv_set) and _is_positive_mask_obs(tr, fmap[f0_src]):
            pos_f0.append(item)
        else:
            pos_later.append(item)

    if val_mode or rng is None:
        # Deterministic ranking for validation: longest presence + largest area
        pos_f0.sort(key=lambda x: (-x[0], -x[1], x[2]))
        pos_later.sort(key=lambda x: (-x[0], -x[1], x[2]))
    else:
        # Randomized selection for training diversity (slightly over-select before checking non-empty masks)
        rng.shuffle(pos_f0)
        rng.shuffle(pos_later)

    k_cap = int(max_objects) if max_objects is not None else 254
    # Over-select slightly in training in case a chosen track's RLE decodes to 0 pixels (box-only placeholder)
    pool_limit = min(254, k_cap + (4 if not val_mode else 0))

    enforce_part_whole = (not val_mode) if exclude_nested_part_whole is None else bool(exclude_nested_part_whole)
    has_hierarchy = has_part_whole_hierarchy(tracks) if enforce_part_whole else False
    lineage_map: Dict[str, Set[str]] = build_part_whole_lineage_map(tracks) if has_hierarchy else {}

    ordered_candidates = pos_f0 + pos_later
    if enforce_part_whole and has_hierarchy:
        # Defer antichain commitment into the lazy RLE decode loop below so an empty/0-px RLE
        # (or 4K-vanished / last-frame-only) parent NEVER prematurely starves its valid relatives!
        chosen_tracks = ordered_candidates
    else:
        chosen_tracks = ordered_candidates[:pool_limit]

    # 3. Decode ONLY selected tracks' RLEs on the T sampled frames and composite in painter's order!
    # Note: for scheme_d1_4k (full_h != out_h), decode RLE inside its tight box ROI or full canvas
    # then project onto (out_h, out_w) via strict NEAREST so we never waste 4K allocations!
    def _decode_to_out(rle_val: Any, box_xywh: Optional[Sequence[float]] = None) -> np.ndarray:
        if (full_h, full_w) == (out_h, out_w):
            return decode_coco_rle(rle_val, height=full_h, width=full_w)
        # Fast ROI decode + NEAREST projection to context canvas (out_h, out_w)
        if box_xywh and len(box_xywh) >= 4 and float(box_xywh[2]) > 0 and float(box_xywh[3]) > 0:
            bx0 = max(0, int(np.floor(float(box_xywh[0]))) - 2)
            by0 = max(0, int(np.floor(float(box_xywh[1]))) - 2)
            bx1 = min(full_w, int(np.ceil(float(box_xywh[0]) + float(box_xywh[2]))) + 2)
            by1 = min(full_h, int(np.ceil(float(box_xywh[1]) + float(box_xywh[3]))) + 2)
            roi_m = decode_coco_rle_roi(rle_val, full_h, full_w, bx0, by0, bx1, by1)
            if not roi_m.any():
                return np.zeros((out_h, out_w), dtype=np.bool_)
            sx = float(out_w) / float(max(full_w, 1))
            sy = float(out_h) / float(max(full_h, 1))
            dx0 = max(0, min(out_w - 1, int(round(bx0 * sx))))
            dy0 = max(0, min(out_h - 1, int(round(by0 * sy))))
            dx1 = max(dx0 + 1, min(out_w, int(round(bx1 * sx))))
            dy1 = max(dy0 + 1, min(out_h, int(round(by1 * sy))))
            resized_roi = np.asarray(
                Image.fromarray(roi_m.astype(np.uint8) * 255, mode="L").resize((dx1 - dx0, dy1 - dy0), Image.NEAREST),
                dtype=np.uint8,
            ) > 0
            out_m = np.zeros((out_h, out_w), dtype=np.bool_)
            out_m[dy0:dy1, dx0:dx1] = resized_roi
            return out_m
        full_m = decode_coco_rle(rle_val, height=full_h, width=full_w)
        if not full_m.any():
            return np.zeros((out_h, out_w), dtype=np.bool_)
        return (
            np.asarray(
                Image.fromarray(full_m.astype(np.uint8) * 255, mode="L").resize((out_w, out_h), Image.NEAREST),
                dtype=np.uint8,
            )
            > 0
        )

    raw_masks: List[np.ndarray] = []
    # Wave-27 Missing-Mask & Ignore-Tier Void Guard: defer ALL surviving-track void masks/rings/boxes
    # until after k_cap LUT remapping so (1) unselected overflow pool tracks never paint void over
    # background, and (2) any dropped track pixels overlapping a surviving track's void mask/box
    # become void 255 (never leaking false background 0).
    frame_void_boxes: List[List[Tuple[int, int, int, int, int]]] = []
    frame_void_masks_by_slot: List[List[Tuple[int, np.ndarray]]] = []
    if enforce_part_whole and has_hierarchy:
        # Wave-28 Overflow-Free Lazy Antichain Compositing: iterate ordered candidates, skip
        # lineage-conflicting tracks BEFORE decoding RLE (0 wasted decodes, 0 extra RNG calls),
        # and commit `selected_tids`/`forbidden_tids` ONLY AFTER a track survives `vis_ts` checks!
        # Guarantees (1) empty/0-px/vanished-RLE parents never starve valid children, and (2) no
        # unselected `+4` overflow track (incl. untagged 0.40..0.75 mid-zone overlaps) ever carves
        # a Swiss-cheese hole into a surviving track.
        per_frame_clean: List[List[Tuple[int, int, np.ndarray]]] = [[] for _ in range(t_len)]
        frame_void_boxes = [[] for _ in range(t_len)]
        frame_void_masks_by_slot = [[] for _ in range(t_len)]
        active_tracks: List[Tuple[int, float, int, Mapping[str, Any], Dict[int, int]]] = []
        selected_tids: Set[str] = set()
        forbidden_tids: Set[str] = set()
        min_px_req = min_mask_pixels if val_mode else 1
        for item in chosen_tracks:
            if len(active_tracks) >= k_cap:
                break
            _, _, tr_idx, tr, fmap = item
            tid = _extract_track_id(tr, tr_idx)
            if tid in selected_tids or tid in forbidden_tids:
                continue
            rel = lineage_map.get(tid)
            if rel and not rel.isdisjoint(selected_tids):
                continue
            slot_i = len(active_tracks) + 1
            tr_clean: List[Tuple[int, int, np.ndarray]] = []  # (ti, area, m_bool)
            tr_vboxes: List[Tuple[int, int, int, int, int]] = []  # (ti, x0, y0, x1, y1)
            tr_vmasks: List[Tuple[int, np.ndarray]] = []  # (ti, bool_mask)
            vis_ts: List[int] = []
            boxes = tr.get("boxes") or ()
            masks = tr.get("masks") or ()
            rings = tr.get("mask_ignore_rings") or ()
            uv_set = _track_unknown_void_set(tr)
            for ti, fn in enumerate(frame_indices):
                pos_i = fmap.get(fn)
                if pos_i is None:
                    continue
                b_xywh = boxes[pos_i] if pos_i < len(boxes) else None
                m_rle = masks[pos_i] if pos_i < len(masks) else None
                if (int(fn) not in uv_set) and _is_positive_mask_obs(tr, pos_i) and m_rle:
                    m_bool = _decode_to_out(m_rle, b_xywh)
                    area = int(m_bool.sum())
                    if area >= 1:
                        tr_clean.append((ti, area, m_bool))
                        if area >= min_px_req:
                            vis_ts.append(ti)
                    elif allow_void_ignore and not val_mode:
                        xyxy = _box_xywh_to_out_xyxy(b_xywh, full_w, full_h, out_w, out_h)
                        if xyxy is not None:
                            tr_vboxes.append((ti, xyxy[0], xyxy[1], xyxy[2], xyxy[3]))
                    if allow_void_ignore and not val_mode and pos_i < len(rings) and rings[pos_i]:
                        rm = _decode_to_out(rings[pos_i], b_xywh)
                        if rm.any():
                            tr_vmasks.append((ti, rm))
                elif allow_void_ignore and not val_mode and _is_void_eligible_tier_obs(tr, pos_i):
                    used_mask = False
                    if m_rle:
                        im_bool = _decode_to_out(m_rle, b_xywh)
                        if im_bool.any():
                            tr_vmasks.append((ti, im_bool))
                            used_mask = True
                    if not used_mask:
                        xyxy = _box_xywh_to_out_xyxy(b_xywh, full_w, full_h, out_w, out_h)
                        if xyxy is not None:
                            tr_vboxes.append((ti, xyxy[0], xyxy[1], xyxy[2], xyxy[3]))

            if not vis_ts:
                continue
            if t_len > 1 and vis_ts[0] >= t_len - 1:
                continue
            if val_mode and len(vis_ts) < 2:
                continue
            active_tracks.append(item)
            selected_tids.add(tid)
            if rel:
                forbidden_tids.update(rel)
            for ti, area, m_bool in tr_clean:
                per_frame_clean[ti].append((area, slot_i, m_bool))
            for ti, x0, y0, x1, y1 in tr_vboxes:
                frame_void_boxes[ti].append((slot_i, x0, y0, x1, y1))
            for ti, vm in tr_vmasks:
                frame_void_masks_by_slot[ti].append((slot_i, vm))

        chosen_tracks = active_tracks
        for ti in range(t_len):
            canvas = np.zeros((out_h, out_w), dtype=np.uint8)
            clean_items = per_frame_clean[ti]
            clean_items.sort(key=lambda it: (-it[0], it[1]))
            for _area, temp_oid, m_bool in clean_items:
                canvas[m_bool] = temp_oid
            raw_masks.append(canvas)
    else:
        chosen_uv_sets = [_track_unknown_void_set(tr) for _, _, _, tr, _ in chosen_tracks]
        for ti, fn in enumerate(frame_indices):
            clean_items: List[Tuple[int, int, np.ndarray]] = []  # (area, temp_oid, bool_mask)
            cur_void_boxes: List[Tuple[int, int, int, int, int]] = []
            cur_void_masks_by_slot: List[Tuple[int, np.ndarray]] = []
            fn_int = int(fn)
            for slot_i, (_, _, _, tr, fmap) in enumerate(chosen_tracks, start=1):
                pos_i = fmap.get(fn)
                if pos_i is None:
                    continue
                boxes = tr.get("boxes") or ()
                b_xywh = boxes[pos_i] if pos_i < len(boxes) else None
                masks = tr.get("masks") or ()
                m_rle = masks[pos_i] if pos_i < len(masks) else None
                if (fn_int not in chosen_uv_sets[slot_i - 1]) and _is_positive_mask_obs(tr, pos_i) and m_rle:
                    m_bool = _decode_to_out(m_rle, b_xywh)
                    area = int(m_bool.sum())
                    if area >= 1:
                        clean_items.append((area, slot_i, m_bool))
                    elif allow_void_ignore and not val_mode:
                        # Positive-tier observation with valid box whose RLE decoded to 0 px -> void 255
                        xyxy = _box_xywh_to_out_xyxy(b_xywh, full_w, full_h, out_w, out_h)
                        if xyxy is not None:
                            cur_void_boxes.append((slot_i, xyxy[0], xyxy[1], xyxy[2], xyxy[3]))
                    if allow_void_ignore and not val_mode:
                        rings = tr.get("mask_ignore_rings") or ()
                        if pos_i < len(rings) and rings[pos_i]:
                            rm = _decode_to_out(rings[pos_i], b_xywh)
                            if rm.any():
                                cur_void_masks_by_slot.append((slot_i, rm))
                elif allow_void_ignore and not val_mode and _is_void_eligible_tier_obs(tr, pos_i):
                    # Selected track is visibly present (`hard_positive`/`soft_positive`/`ignore`) on
                    # frame `fn`, but lacks an active positive mask (`None`, `tier=="ignore"`, or
                    # `mask_supervision_weight<=0`). Paint tight RLE silhouette (if non-empty) or visible
                    # box as void `255` — NEVER pure background `0`! (`verified_absent`/`absent` stays `0`.)
                    used_mask = False
                    if m_rle:
                        im_bool = _decode_to_out(m_rle, b_xywh)
                        if im_bool.any():
                            cur_void_masks_by_slot.append((slot_i, im_bool))
                            used_mask = True
                    if not used_mask:
                        xyxy = _box_xywh_to_out_xyxy(b_xywh, full_w, full_h, out_w, out_h)
                        if xyxy is not None:
                            cur_void_boxes.append((slot_i, xyxy[0], xyxy[1], xyxy[2], xyxy[3]))

            canvas = np.zeros((out_h, out_w), dtype=np.uint8)
            # Painter's order: descending area -> smaller foreground objects painted cleanly on top
            clean_items.sort(key=lambda item: (-item[0], item[1]))
            for _area, temp_oid, m_bool in clean_items:
                canvas[m_bool] = temp_oid
            raw_masks.append(canvas)
            frame_void_boxes.append(cur_void_boxes)
            frame_void_masks_by_slot.append(cur_void_masks_by_slot)

    # 4. Filter to surviving non-empty tracks, enforce k_cap, and remap contiguously 1..K
    first_vis: Dict[int, int] = {}
    vis_count: Dict[int, int] = {}
    for ti, canvas in enumerate(raw_masks):
        vals, counts = np.unique(canvas, return_counts=True)
        for v, c in zip(vals.tolist(), counts.tolist()):
            if 0 < v < 255 and c >= (min_mask_pixels if val_mode else 1):
                if v not in first_vis:
                    first_vis[v] = ti
                vis_count[v] = vis_count.get(v, 0) + 1

    surviving: List[int] = []
    for temp_oid in range(1, len(chosen_tracks) + 1):
        if temp_oid not in first_vis:
            continue
        if t_len > 1 and first_vis[temp_oid] >= t_len - 1:
            continue
        if val_mode and vis_count.get(temp_oid, 0) < 2:
            continue
        surviving.append(temp_oid)
        if len(surviving) >= k_cap:
            break

    if out_occ_uncertain is not None or out_slot_mask_ignore is not None:
        occ_arr = _compute_surviving_occ_uncertain(
            chosen_tracks,
            surviving,
            frame_indices,
            raw_masks,
            allow_void_ignore=allow_void_ignore,
            val_mode=val_mode,
            full_w=full_w,
            full_h=full_h,
            out_w=out_w,
            out_h=out_h,
            decode_to_out=_decode_to_out,
            out_slot_mask_ignore=out_slot_mask_ignore,
        )
        if out_occ_uncertain is not None:
            out_occ_uncertain.append(occ_arr)

    lut = np.zeros(256, dtype=np.uint8)
    for new_oid, old_oid in enumerate(surviving, start=1):
        lut[old_oid] = new_oid
    if allow_void_ignore and not val_mode:
        lut[255] = 255

    final_masks = [lut[c] for c in raw_masks]
    if allow_void_ignore and not val_mode and surviving:
        surviving_set = set(surviving)
        for ti, fm in enumerate(final_masks):
            for slot_i, vm in frame_void_masks_by_slot[ti]:
                if slot_i in surviving_set:
                    fm[(fm == 0) & vm] = 255
            for slot_i, x0, y0, x1, y1 in frame_void_boxes[ti]:
                if slot_i in surviving_set:
                    roi = fm[y0:y1, x0:x1]
                    roi[roi == 0] = 255
    if allow_void_ignore and not val_mode and void_region_tracks:
        # P0-3: paint `void_region=True` ignore tracks (e.g. len==1 orphans, demoted ignore tracks,
        # static HUDs) strictly onto pure background `fm == 0` as `void_255` (never overwriting FG!).
        for ti, fn in enumerate(frame_indices):
            fm = final_masks[ti]
            for vr_tr, vr_fmap in void_region_tracks:
                pos_i = vr_fmap.get(fn)
                if pos_i is None or not _is_void_eligible_tier_obs(vr_tr, pos_i):
                    continue
                boxes = vr_tr.get("boxes") or ()
                b_xywh = boxes[pos_i] if pos_i < len(boxes) else None
                masks = vr_tr.get("masks") or ()
                m_rle = masks[pos_i] if pos_i < len(masks) else None
                used_mask = False
                if m_rle:
                    vm = _decode_to_out(m_rle, b_xywh)
                    if vm.any():
                        fm[(fm == 0) & vm] = 255
                        used_mask = True
                if not used_mask:
                    xyxy = _box_xywh_to_out_xyxy(b_xywh, full_w, full_h, out_w, out_h)
                    if xyxy is not None:
                        roi = fm[xyxy[1] : xyxy[3], xyxy[0] : xyxy[2]]
                        roi[roi == 0] = 255

    if (
        out_selected_track_ids is not None
        or out_distractor_masks is not None
        or out_excluded_lineage_masks is not None
    ):
        surviving_tr_indices: Set[int] = {chosen_tracks[old_oid - 1][2] for old_oid in surviving}
        surviving_tid_list: List[str] = [
            _extract_track_id(chosen_tracks[old_oid - 1][3], chosen_tracks[old_oid - 1][2])
            for old_oid in surviving
        ]
        surviving_tids: Set[str] = set(surviving_tid_list)
        if out_selected_track_ids is not None:
            out_selected_track_ids.append(surviving_tid_list)

        lineage_forbidden_tids: Set[str] = set()
        if enforce_part_whole and has_hierarchy and surviving_tids:
            for tid in surviving_tids:
                lineage_forbidden_tids.update(lineage_map.get(tid, ()))
            lineage_forbidden_tids.difference_update(surviving_tids)

        if out_distractor_masks is not None:
            dist_arr = np.zeros((t_len, out_h, out_w), dtype=np.bool_)
            peer_indices = select_peer_distractor_track_indices(
                tracks,
                surviving_tr_indices=surviving_tr_indices,
                surviving_tids=surviving_tids,
                lineage_forbidden_tids=lineage_forbidden_tids,
            )
            for p_idx in peer_indices:
                p_tr = tracks[p_idx]
                p_fmap = _track_frame_pos_map(p_tr)
                p_boxes = p_tr.get("boxes") or ()
                p_masks = p_tr.get("masks") or ()
                for ti, fn in enumerate(frame_indices):
                    pos_i = p_fmap.get(fn)
                    if pos_i is None or not _is_positive_mask_obs(p_tr, pos_i):
                        continue
                    m_rle = p_masks[pos_i] if pos_i < len(p_masks) else None
                    if not m_rle:
                        continue
                    b_xywh = p_boxes[pos_i] if pos_i < len(p_boxes) else None
                    m_bool = _decode_to_out(m_rle, b_xywh)
                    if m_bool.any():
                        dist_arr[ti] |= m_bool
            for ti in range(t_len):
                if dist_arr[ti].any():
                    dist_arr[ti] &= final_masks[ti] == 0
            out_distractor_masks.append(dist_arr)

        if out_excluded_lineage_masks is not None:
            excl_arr = np.zeros((t_len, out_h, out_w), dtype=np.bool_)
            if lineage_forbidden_tids:
                for tr_idx, tr in enumerate(tracks):
                    if tr_idx in surviving_tr_indices:
                        continue
                    tid = _extract_track_id(tr, tr_idx)
                    if tid not in lineage_forbidden_tids:
                        continue
                    e_fmap = _track_frame_pos_map(tr)
                    e_boxes = tr.get("boxes") or ()
                    e_masks = tr.get("masks") or ()
                    for ti, fn in enumerate(frame_indices):
                        pos_i = e_fmap.get(fn)
                        if pos_i is None or not _is_void_eligible_tier_obs(tr, pos_i):
                            continue
                        b_xywh = e_boxes[pos_i] if pos_i < len(e_boxes) else None
                        m_rle = e_masks[pos_i] if pos_i < len(e_masks) else None
                        used_mask = False
                        if m_rle:
                            m_bool = _decode_to_out(m_rle, b_xywh)
                            if m_bool.any():
                                excl_arr[ti] |= m_bool
                                used_mask = True
                        if not used_mask:
                            xyxy = _box_xywh_to_out_xyxy(b_xywh, full_w, full_h, out_w, out_h)
                            if xyxy is not None:
                                excl_arr[ti, xyxy[1] : xyxy[3], xyxy[0] : xyxy[2]] = True
                for ti in range(t_len):
                    if excl_arr[ti].any():
                        excl_arr[ti] &= final_masks[ti] == 0
            out_excluded_lineage_masks.append(excl_arr)

    final_oids = list(range(1, len(surviving) + 1))
    final_first_map = {new_oid: first_vis[old_oid] for new_oid, old_oid in enumerate(surviving, start=1)}
    return rgb_list, final_masks, final_oids, final_first_map
