#!/usr/bin/env python3
"""Task G22-B1: cleanroom `v13_rec_csr` video-shared CSR memmap shard format (writer + reader + long-recording sampler).

Upstream sVOS v1 shards (`build_vos_cache.write_vos_shard` -> `second_opt.vos.data.VOSMemmapDataset`) store one full
`(T, H, W, 3)` RGB clip PER TRACK, so a `sav_manual`-like video with 3-8 annotated objects stores its frames 3-8 times.
`v13_rec_csr` stores every unique (video, frame) RGB once and lets each track point at its frames through CSR tables.

Shard directory (`VideoSharedCSRShardWriter`, written into `<dir>.tmp` and published with one `os.replace`):
  rgb_frames.bin     4096-byte header (magic `V13RCSR1`, version, kind) + unique frames, video-major, each `H_v*W_v*3`
  masks_packed.bin   header + one bit-packed `(H_v, W_v // 8)` row per track-frame (`bitorder="little"`, upstream layout)
  ignore_packed.bin  header + bit-packed ignore rows, ONLY for tracks that have an ignore mask (separate from the
                     masks: FG and void never bleed into each other)
  index.npz          CSR tables (uncompressed `np.savez`): `vid_frame_ptr[V+1]`, `vid_hw[V,2]`, `frame_off[NF]` (absolute
                     byte offsets), `frame_src[NF]` (source frame index), `trk_vid[K]`, `trk_ptr[K+1]` (track -> rows),
                     `row_frame[R]` (row -> unique frame), `row_mask_off[R]`, `row_present[R]` / `row_valid[R]` (uint8
                     flags), `trk_ign_off[K]` (-1 = no ignore)
  meta.json          format / version / magic, per-file byte counts + SHA-256, video + clip records (upstream clip
                     fields: clip_id, dataset, video, track_id, frame_indices, recording_key, weight), storage stats
A dataset manifest (`write_v13_manifest`) lists the shards with their `meta.json` / `index.npz` SHA-256 and carries the
upstream fields (`T`, `H`, `W`, `split`, `version`, optional `exclude_recording_keys`); `<manifest>.sha256` locks it.

Reader `VideoSharedCSRDataset` is a drop-in for `VOSMemmapDataset`'s read API (`read_clip_into`, `read_clip_strided`,
`read_multi_object_into`, `read_multi_object_strided_into`, `read_distractor_into`, `read_distractor_strided_into`,
`advise_clip`, `__getitem__`, sibling CSR, `exclude_recording_keys` quarantine) -- bit-identical outputs to the upstream
reader over the track-duplicated v1 shards of the same data (tests).  All bulk reads are stateless `os.preadv` straight
into the caller's buffers on descriptors pinned from the G19-B `ShardFDLRUPool` (<= 512 open FDs across any number of
shards, `O_CLOEXEC`, fork-safe via `register_at_fork`, zero EBADF under concurrent eviction); index tables are loaded
once per shard (no mmap, no persistent FDs); `close()` returns every descriptor.

Hygiene: `FORBIDDEN_TOKENS` (upstream `build_vos_cache`) + Tier-1 purity exclusions (PVSG, VISOR, YouTube-VOS,
sav_auto, train_v2) are hard-blocked (ValueError) at write time AND again at open time: dataset names by upstream
substring semantics, video ids / shard paths / free-form meta by whole-token match on `[^a-z0-9]` boundaries (no false
hits on `caravan_01` or YouTube ids), `dataset:...` keys (clip ids, recording keys) by the dataset rule on the prefix +
the id rule on the rest; `exclude_recording_keys` is filtered at write time (no frame stored) and at open time.
Fork safety: the pool resets in the child (G19-B) and so does the reader's io-slot semaphore (`register_at_fork`).
`LongRecordingWindowSampler`: deterministic seeded T = 8 / 16 / 32 windows over long tracks, rank-sharded, resumable
mid-epoch (`state_dict` / `load_state_dict`), zero out-of-bounds / duplicate windows per epoch.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import sys
import threading
import weakref
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab.g19_phase6_hygiene_and_manifest import ShardFDLRUPool  # noqa: E402  (read-only)

FORMAT_NAME = "v13_rec_csr"
FORMAT_VERSION = 1
MAGIC = b"V13RCSR1"
HEADER_BYTES = 4096
KIND = {"rgb_frames.bin": 1, "masks_packed.bin": 2, "ignore_packed.bin": 3}
DATA_FILES = ("rgb_frames.bin", "masks_packed.bin", "ignore_packed.bin")
# upstream `b300_400m_scratch/scripts/build_vos_cache.py::FORBIDDEN_TOKENS` (tests assert equality)
FORBIDDEN_TOKENS = frozenset({"ego4d", "epic", "vost", "visor", "ava", "hacs", "box2mask_sam21l", "sam21", "sam2",
                              "imagenet_vid", "youtube_vis", "uvo", "vipseg", "youtube_vos", "got10k", "vasttrack", "saco",
                              "tao_amodal", "finevideo"})
TIER1_PURITY_TOKENS = frozenset({"pvsg", "visor", "youtube_vos", "youtubevos", "ytvos", "sav_auto", "train_v2"})
_SIBLING_TR_SUFFIX_RE = re.compile(r":tr\d+(?::.*)?$")          # == upstream data.py


def _norm(s: Any) -> str:
    return str(s).lower().replace("-", "_").replace(" ", "_")


_ALL_BLOCKED = tuple(sorted(FORBIDDEN_TOKENS | TIER1_PURITY_TOKENS))


def _id_tokens(s: Any) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", str(s).lower()) if t]


def _dataset_hit(name: Any) -> str | None:
    """Dataset names: upstream `is_forbidden_source` substring semantics (+ '-' / ' ' -> '_' normalisation, + Tier-1)."""
    low, n = str(name).lower(), _norm(name)
    for tok in _ALL_BLOCKED:
        if tok in n or tok in low:
            return f"token {tok!r} in dataset {str(name)!r}"
    return None


# separator-free spellings of every blocked token (+ aliases for common spellings of the same sources)
_ID_ALIASES = ("epickitchens", "ytvis")
_JOINED = tuple(sorted({re.sub(r"[^a-z0-9]", "", t) for t in _ALL_BLOCKED} | set(_ID_ALIASES), key=lambda t: (-len(t), t)))


def _joined_re(tok: str) -> str:
    # optional version suffix: `2019`, `v2`, `2b`, ... (after a token that already ends in a digit only `v<n>`)
    suf = r"(?:v\d+[a-z]?)?" if tok[-1].isdigit() else r"(?:v?\d+[a-z]?)?"
    return re.escape(tok) + suf


_ID_RE = re.compile("|".join(f"(?:{_joined_re(t)})" for t in _JOINED))


def _id_hit(field: Any) -> str | None:
    """Video ids / paths / free-form meta: a window of 1-3 consecutive `[^a-z0-9]`-delimited tokens, joined without
    separators, must equal a blocked token (or alias) optionally followed by a version suffix.  Hits `epic_kitchens/..`,
    `EPIC-KITCHENS`, `YouTube-VOS/x`, `.../train_v2/...`, `ytvos2019_abc`, `ego4dv2_clip`, `GOT-10k`, `sa-co`,
    `vast_track`, `ava2.2/x`; does not hit `caravan_01`, `savanna_lion`, `epicurean`, `train_v20` or YouTube ids like
    `GnWAVAt6iWp` (a blocked token must start at a token boundary and only a version may follow it)."""
    toks = _id_tokens(field)
    for w in (1, 2, 3):
        for i in range(len(toks) - w + 1):
            j = "".join(toks[i:i + w])
            if _ID_RE.fullmatch(j):
                return f"token {j!r} in {str(field)!r}"
    return None


def _key_hit(key: Any) -> str | None:
    """`dataset:rest` keys (recording keys, clip ids): dataset rule on the first `:` component, id rule on the rest
    (a key without `:` is treated as a plain id)."""
    ds, sep, rest = str(key).partition(":")
    if not sep:
        return _id_hit(ds)
    return _dataset_hit(ds) or _id_hit(rest)


def forbidden_reason(*, dataset: Any = None, ids: Sequence[Any] = (), keys: Sequence[Any] = ()) -> str | None:
    """First hit of a FORBIDDEN / Tier-1 purity token or None (dataset: substring; ids / paths: whole tokens;
    `dataset:...` keys: dataset rule on the prefix + id rule on the rest)."""
    if dataset is not None:
        why = _dataset_hit(dataset)
        if why:
            return why
    for f in ids:
        if f is not None and (why := _id_hit(f)):
            return why
    for k in keys:
        if k is not None and (why := _key_hit(k)):
            return why
    return None


def pack_bits(masks: np.ndarray) -> np.ndarray:
    """`(..., H, W)` -> `(..., H, W // 8)` uint8, `bitorder="little"` (== upstream `pack_bitmasks`; W % 8 == 0)."""
    arr = np.asarray(masks > 0, dtype=np.uint8)
    if arr.shape[-1] % 8:
        raise ValueError(f"mask width must be divisible by 8, got {arr.shape[-1]}")
    return np.ascontiguousarray(np.packbits(arr, axis=-1, bitorder="little"))


def _header(kind: int) -> bytes:
    h = bytearray(HEADER_BYTES)
    h[:8] = MAGIC
    h[8:12] = int(FORMAT_VERSION).to_bytes(4, "little")
    h[12:16] = int(kind).to_bytes(4, "little")
    return bytes(h)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(1 << 22)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _fsync_dir(d: Path) -> None:
    try:
        fd = os.open(str(d), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _atomic_write_bytes(path: Path, raw: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


# =============================================================================
# 1. Writer
# =============================================================================


class VideoSharedCSRShardWriter:
    """Streaming, atomic `v13_rec_csr` shard writer (bounded memory: frames / masks are appended as they arrive).

    `add_video(dataset, video, frames_rgb [F,H,W,3] uint8, frame_ids=None, recording_key=None) -> video_idx`
    `add_track(video_idx, track_id, positions, masks [L,H,W], valid [L], present [L], ignore=None, clip_id=None,
               weight=1.0, frame_indices=None, **extra_meta) -> clip_idx | None`.  A video whose recording key is in
    `exclude_recording_keys` is quarantined at write time: `add_video` returns -1 without storing a single frame and its
    tracks return None (counted in `meta.json`).  `positions` index the video's frames (any order / repeats allowed).
    `close()` writes `index.npz` + `meta.json`, fsyncs files + the tmp dir and publishes `<shard_dir>` with one
    `os.replace` (an existing shard is first renamed to `<shard>.old<pid>`; a crash between the two renames leaves the
    path absent with `.old<pid>` + the complete `.tmp` on disk -- loud and recoverable, never half-written)."""

    def __init__(self, shard_dir: str | Path, *, exclude_recording_keys: Iterable[str] = ()) -> None:
        self.shard_dir = Path(shard_dir)
        why = forbidden_reason(ids=(str(self.shard_dir),))
        if why:
            raise ValueError(f"v13_rec_csr writer: forbidden shard path ({why})")
        self.exclude = frozenset(str(k) for k in exclude_recording_keys)
        self.tmp = self.shard_dir.with_name(self.shard_dir.name + ".tmp")
        if self.tmp.exists():
            shutil.rmtree(self.tmp)
        self.tmp.mkdir(parents=True)
        self._fh = {n: open(self.tmp / n, "wb") for n in DATA_FILES}
        self._off = {}
        for n, fh in self._fh.items():
            fh.write(_header(KIND[n]))
            self._off[n] = HEADER_BYTES
        self.videos: list[dict[str, Any]] = []
        self.clips: list[dict[str, Any]] = []
        self.vid_frame_ptr = [0]
        self.vid_hw: list[tuple[int, int]] = []
        self.frame_off: list[int] = []
        self.frame_src: list[int] = []
        self.trk_vid: list[int] = []
        self.trk_ptr = [0]
        self.row_frame: list[int] = []
        self.row_mask_off: list[int] = []
        self.row_present: list[int] = []
        self.row_valid: list[int] = []
        self.trk_ign_off: list[int] = []
        self.n_excluded = 0
        self.n_excluded_videos = 0
        self._closed = False

    def _write(self, name: str, arr: np.ndarray) -> int:
        off = self._off[name]
        b = np.ascontiguousarray(arr).tobytes()
        self._fh[name].write(b)
        self._off[name] += len(b)
        return off

    def add_video(self, dataset: str, video: str, frames_rgb: np.ndarray, frame_ids: Sequence[int] | None = None,
                  recording_key: str | None = None) -> int:
        rk = str(recording_key) if recording_key is not None else f"{dataset}:{video}"
        why = forbidden_reason(dataset=dataset, ids=(video,), keys=(rk,))
        if why:
            raise ValueError(f"v13_rec_csr writer: forbidden video ({why})")
        if rk in self.exclude:                                # write-time quarantine: frames are never stored
            self.n_excluded_videos += 1
            return -1
        fr = np.asarray(frames_rgb)
        if fr.dtype != np.uint8 or fr.ndim != 4 or fr.shape[-1] != 3:
            raise ValueError(f"frames_rgb must be uint8 [F,H,W,3], got {fr.dtype} {fr.shape}")
        F_, H, W = int(fr.shape[0]), int(fr.shape[1]), int(fr.shape[2])
        if W % 8:
            raise ValueError(f"frame width must be divisible by 8, got {W}")
        ids = list(range(F_)) if frame_ids is None else [int(x) for x in frame_ids]
        if len(ids) != F_:
            raise ValueError("frame_ids length != number of frames")
        vi = len(self.videos)
        for f in range(F_):
            self.frame_off.append(self._write("rgb_frames.bin", fr[f]))
            self.frame_src.append(ids[f])
        self.vid_frame_ptr.append(len(self.frame_off))
        self.vid_hw.append((H, W))
        self.videos.append({"dataset": str(dataset), "video": str(video), "recording_key": rk, "n_frames": F_,
                            "H": H, "W": W})
        return vi

    def add_track(self, video_idx: int, track_id: int, positions: Sequence[int], masks: np.ndarray,
                  valid: Sequence[int], present: Sequence[int], *, ignore: np.ndarray | None = None,
                  clip_id: str | None = None, weight: float = 1.0, frame_indices: Sequence[int] | None = None,
                  **extra_meta: Any) -> int | None:
        if int(video_idx) == -1:                              # track of a quarantined (excluded) recording
            self.n_excluded += 1
            return None
        v = self.videos[int(video_idx)]
        H, W = self.vid_hw[int(video_idx)]
        pos = np.asarray(positions, dtype=np.int64)
        nf = v["n_frames"]
        if pos.ndim != 1 or len(pos) == 0 or int(pos.min()) < 0 or int(pos.max()) >= nf:
            raise ValueError(f"track positions out of range [0, {nf})")
        L = len(pos)
        cid = str(clip_id) if clip_id is not None else f"{v['dataset']}:{v['video']}:tr{int(track_id)}:f{int(pos[0])}"
        why = forbidden_reason(keys=(cid,), ids=tuple(x for x in extra_meta.values() if isinstance(x, str)))
        if why:
            raise ValueError(f"v13_rec_csr writer: forbidden clip ({why})")
        m = np.asarray(masks)
        if m.shape != (L, H, W):
            raise ValueError(f"masks shape {m.shape} != {(L, H, W)}")
        va, pr = np.asarray(valid, dtype=np.uint8).reshape(-1), np.asarray(present, dtype=np.uint8).reshape(-1)
        if len(va) != L or len(pr) != L:
            raise ValueError("valid / present length != track length")
        packed = pack_bits(m)
        base = self.vid_frame_ptr[int(video_idx)]
        row_bytes = H * (W // 8)
        m_off = self._write("masks_packed.bin", packed)
        for j in range(L):
            self.row_frame.append(base + int(pos[j]))
            self.row_mask_off.append(m_off + j * row_bytes)
        self.row_present.extend(int(x != 0) for x in pr)
        self.row_valid.extend(int(x != 0) for x in va)
        if ignore is not None:
            ig = np.asarray(ignore)
            if ig.shape != (L, H, W):
                raise ValueError(f"ignore shape {ig.shape} != {(L, H, W)}")
            self.trk_ign_off.append(self._write("ignore_packed.bin", pack_bits(ig)))
        else:
            self.trk_ign_off.append(-1)
        self.trk_vid.append(int(video_idx))
        self.trk_ptr.append(len(self.row_frame))
        fidx = [int(x) for x in frame_indices] if frame_indices is not None else [self.frame_src[base + int(p)] for p in pos]
        rec = {"clip_id": cid, "dataset": v["dataset"], "video": v["video"], "track_id": int(track_id),
               "frame_indices": fidx, "recording_key": v["recording_key"], "weight": float(weight),
               "video_idx": int(video_idx), "n_frames": int(L)}
        rec.update({k: val for k, val in extra_meta.items() if k not in rec})
        self.clips.append(rec)
        return len(self.clips) - 1

    def close(self) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("writer already closed")
        self._closed = True
        for fh in self._fh.values():
            fh.flush()
            os.fsync(fh.fileno())
            fh.close()
        idx = {"vid_frame_ptr": np.asarray(self.vid_frame_ptr, np.int64),
               "vid_hw": np.asarray(self.vid_hw, np.int32).reshape(-1, 2),
               "frame_off": np.asarray(self.frame_off, np.int64), "frame_src": np.asarray(self.frame_src, np.int64),
               "trk_vid": np.asarray(self.trk_vid, np.int32), "trk_ptr": np.asarray(self.trk_ptr, np.int64),
               "row_frame": np.asarray(self.row_frame, np.int64), "row_mask_off": np.asarray(self.row_mask_off, np.int64),
               "row_present": np.asarray(self.row_present, np.uint8), "row_valid": np.asarray(self.row_valid, np.uint8),
               "trk_ign_off": np.asarray(self.trk_ign_off, np.int64)}
        with open(self.tmp / "index.npz", "wb") as fh:
            np.savez(fh, **idx)
            fh.flush()
            os.fsync(fh.fileno())
        rgb_unique = sum(int(v["n_frames"]) * int(v["H"]) * int(v["W"]) * 3 for v in self.videos)
        rgb_dup = sum(int(np.prod(self.vid_hw[self.trk_vid[k]])) * 3 * (self.trk_ptr[k + 1] - self.trk_ptr[k])
                      for k in range(len(self.trk_vid)))
        files = {n: {"bytes": (self.tmp / n).stat().st_size, "sha256": _file_sha256(self.tmp / n)}
                 for n in DATA_FILES + ("index.npz",)}
        meta = {"format": FORMAT_NAME, "format_version": FORMAT_VERSION, "magic": MAGIC.decode(), "header_bytes": HEADER_BYTES,
                "mask_bitorder": "little", "rgb_layout": "HWC", "num_videos": len(self.videos), "num_clips": len(self.clips),
                "num_frames_unique": len(self.frame_off), "num_track_frames": len(self.row_frame),
                "rgb_bytes_unique": int(rgb_unique), "rgb_bytes_track_duplicated": int(rgb_dup),
                "num_excluded_at_write": int(self.n_excluded), "num_excluded_videos_at_write": int(self.n_excluded_videos),
                "exclude_recording_keys_at_write": sorted(self.exclude),
                "files": files, "videos": self.videos, "clips": self.clips}
        raw = json.dumps(meta, indent=1).encode()
        _atomic_write_bytes(self.tmp / "meta.json", raw)
        _fsync_dir(self.tmp)                                # directory entries durable before the publish rename
        old = None
        if self.shard_dir.exists():                         # never expose a half-written shard: move the old one
            old = self.shard_dir.with_name(self.shard_dir.name + f".old{os.getpid()}")
            shutil.rmtree(old, ignore_errors=True)
            os.replace(self.shard_dir, old)
        os.replace(self.tmp, self.shard_dir)
        if old is not None:
            shutil.rmtree(old, ignore_errors=True)
        _fsync_dir(self.shard_dir.parent)                   # durable rename
        return {"shard_dir": str(self.shard_dir), "num_clips": len(self.clips), "num_videos": len(self.videos),
                "meta_sha256": hashlib.sha256(raw).hexdigest(), "index_sha256": files["index.npz"]["sha256"],
                "rgb_bytes_unique": int(rgb_unique), "rgb_bytes_track_duplicated": int(rgb_dup),
                "num_excluded_at_write": int(self.n_excluded)}

    def __enter__(self) -> "VideoSharedCSRShardWriter":
        return self

    def __exit__(self, et: Any, ev: Any, tb: Any) -> None:
        if et is not None and not self._closed:
            for fh in self._fh.values():
                try:
                    fh.close()
                except Exception:  # noqa: BLE001
                    pass
            shutil.rmtree(self.tmp, ignore_errors=True)


def write_v13_manifest(manifest_path: str | Path, shard_results: Sequence[dict[str, Any]], *, t_len: int, height: int,
                       width: int, split: str = "train", version: str = "v13_rec_csr", cache_root: str | Path | None = None,
                       exclude_recording_keys: Iterable[str] | None = None) -> dict[str, Any]:
    """Atomic dataset manifest (+ `<manifest>.sha256` lock).  Shard paths are stored relative to `cache_root`."""
    mp_ = Path(manifest_path)
    root = Path(cache_root) if cache_root is not None else mp_.parent
    shards = []
    for r in shard_results:
        if int(r["num_clips"]) <= 0:
            continue
        sd = Path(r["shard_dir"]).resolve()
        try:
            rel = str(sd.relative_to(root.resolve()))
        except ValueError:
            rel = str(sd)
        shards.append({"path": rel, "num_clips": int(r["num_clips"]), "meta_sha256": r["meta_sha256"],
                       "index_sha256": r["index_sha256"]})
    data: dict[str, Any] = {"format": FORMAT_NAME, "format_version": FORMAT_VERSION, "version": version, "split": split,
                            "T": int(t_len), "H": int(height), "W": int(width), "cache_root": str(root.resolve()),
                            "shards": shards, "num_clips_raw": int(sum(s["num_clips"] for s in shards))}
    if exclude_recording_keys is not None:
        data["exclude_recording_keys"] = sorted(str(k) for k in exclude_recording_keys)
    raw = json.dumps(data, indent=1).encode()
    mp_.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_bytes(mp_, raw)
    _atomic_write_bytes(mp_.with_suffix(".sha256"), (hashlib.sha256(raw).hexdigest() + "\n").encode())
    return data


# =============================================================================
# 2. Reader
# =============================================================================


class _Shard:
    """One opened `v13_rec_csr` shard: index tables in RAM, bulk data via pooled `os.preadv` (no mmap, no held FDs)."""

    def __init__(self, shard_dir: Path, meta: dict[str, Any], *, verify_data: bool = False) -> None:
        self.dir = shard_dir
        self.meta = meta
        if meta.get("format") != FORMAT_NAME or int(meta.get("format_version", -1)) != FORMAT_VERSION or meta.get("magic") != MAGIC.decode():
            raise ValueError(f"{shard_dir}: not a {FORMAT_NAME} v{FORMAT_VERSION} shard")
        for n in DATA_FILES:
            p = shard_dir / n
            with open(p, "rb") as fh:
                h = fh.read(16)
            if h[:8] != MAGIC or int.from_bytes(h[8:12], "little") != FORMAT_VERSION or int.from_bytes(h[12:16], "little") != KIND[n]:
                raise ValueError(f"{p}: bad v13 header")
            if p.stat().st_size != int(meta["files"][n]["bytes"]):
                raise ValueError(f"{p}: size {p.stat().st_size} != meta {meta['files'][n]['bytes']}")
            if verify_data and _file_sha256(p) != meta["files"][n]["sha256"]:
                raise ValueError(f"{p}: SHA-256 mismatch")
        with np.load(shard_dir / "index.npz", allow_pickle=False) as z:
            for k in ("vid_frame_ptr", "vid_hw", "frame_off", "frame_src", "trk_vid", "trk_ptr", "row_frame", "row_mask_off",
                      "row_present", "row_valid", "trk_ign_off"):
                setattr(self, k, np.array(z[k]))
        self.rgb_path = str(shard_dir / "rgb_frames.bin")
        self.mask_path = str(shard_dir / "masks_packed.bin")
        self.ign_path = str(shard_dir / "ignore_packed.bin")
        self.paths = (self.rgb_path, self.mask_path, self.ign_path)


def _contig_runs(offs: np.ndarray, size: int) -> list[tuple[int, int, int]]:
    """[(i0, i1, off)]: maximal runs i0..i1-1 whose byte ranges are back-to-back (one preadv each)."""
    runs = []
    n = len(offs)
    i = 0
    while i < n:
        j = i + 1
        while j < n and int(offs[j]) == int(offs[j - 1]) + size:
            j += 1
        runs.append((i, j, int(offs[i])))
        i = j
    return runs


_LIVE_DATASETS: "weakref.WeakSet[VideoSharedCSRDataset]" = weakref.WeakSet()


def _datasets_after_fork_in_child() -> None:
    for d in list(_LIVE_DATASETS):
        try:
            d._io_sem = threading.BoundedSemaphore(d.io_slots)   # holders of the parent's slots do not exist here
        except Exception:  # noqa: BLE001 - never break a fork
            pass


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_datasets_after_fork_in_child)


class VideoSharedCSRDataset:
    """Drop-in reader for `v13_rec_csr` manifests with `VOSMemmapDataset`'s read API (bit-identical outputs).

    Clips = tracks (manifest order, minus `exclude_recording_keys`).  `read_clip_into` reads track positions 0..T-1
    (T = manifest `T`); `read_clip_strided` / `read_window_into` take arbitrary positions into the (possibly longer)
    track.  FD budget: at most `io_slots` pooled reads are in flight (semaphore) and the private pool is capped at
    `max_open_fds - io_slots`, so pool entries + descriptors being opened by in-flight misses never exceed
    `max_open_fds` process-wide (the pool alone may transiently open one fd per concurrent miss before evicting).  With
    an external `pool` the bound is `pool.max_open_fds + io_slots`."""

    def __init__(self, manifest_path: str | Path, *, verify_sha256: bool = False, verify_data: bool = False,
                 cache_root: str | Path | None = None, load_siblings: bool = False, max_siblings: int = 4,
                 pool: ShardFDLRUPool | None = None, max_open_fds: int = 512, io_slots: int = 16) -> None:
        self.manifest_path = Path(manifest_path).resolve()
        raw = self.manifest_path.read_bytes()
        self.manifest_sha256 = hashlib.sha256(raw).hexdigest()
        lock = self.manifest_path.with_suffix(".sha256")
        if verify_sha256 and lock.is_file() and lock.read_text().split()[0] != self.manifest_sha256:
            raise RuntimeError(f"manifest SHA-256 mismatch for {self.manifest_path}")
        data = json.loads(raw)
        if data.get("format") != FORMAT_NAME:
            raise ValueError(f"{self.manifest_path}: not a {FORMAT_NAME} manifest")
        self.manifest_version = str(data.get("version", "unknown"))
        self.split = str(data.get("split", "unknown"))
        self.t_len, self.height, self.width = int(data["T"]), int(data["H"]), int(data["W"])
        self.packed_w = self.width // 8
        self.load_siblings = bool(load_siblings)
        self.max_siblings = max(1, int(max_siblings))
        self.io_slots = max(1, int(io_slots))
        if pool is None and int(max_open_fds) <= self.io_slots:
            raise ValueError(f"max_open_fds ({max_open_fds}) must exceed io_slots ({self.io_slots})")
        self.pool = pool if pool is not None else ShardFDLRUPool(max_open_fds=int(max_open_fds) - self.io_slots)
        self._own_pool = pool is None
        self._io_sem = threading.BoundedSemaphore(self.io_slots)
        _LIVE_DATASETS.add(self)
        # relative shard paths: `cache_root=` if given, else the stored root, falling back to the manifest's own
        # directory when the cache tree was moved (bug-hunter #2799 P3-2)
        roots = [Path(cache_root).resolve()] if cache_root is not None else \
            [Path(data.get("cache_root", self.manifest_path.parent)).resolve(), self.manifest_path.parent]
        raw_ex = data.get("exclude_recording_keys")
        self.exclude_recording_keys: frozenset[str] = frozenset(str(k) for k in raw_ex) if raw_ex is not None else frozenset()
        self.shards: list[_Shard] = []
        self.num_clips_raw = 0
        self.num_clips_excluded = 0
        shard_ids, local_ids, dataset_ids, weights = [], [], [], []
        ds_to_id: dict[str, int] = {}
        self.dataset_names: list[str] = []
        self.clip_ids: list[str] = []
        self.recording_keys: list[str] = []
        self.track_len: list[int] = []
        sib_groups: dict[tuple, list[tuple[int, str]]] | None = {} if self.load_siblings else None
        for s_entry in data["shards"]:
            rel = Path(s_entry["path"])
            if rel.is_absolute():
                s_dir = rel
            else:
                s_dir = next((r / rel for r in roots if (r / rel / "meta.json").is_file()), roots[0] / rel)
            why = forbidden_reason(ids=(str(s_entry["path"]),))
            if why:
                raise ValueError(f"v13_rec_csr reader: forbidden shard path ({why})")
            meta_raw = (s_dir / "meta.json").read_bytes()
            if "meta_sha256" in s_entry and hashlib.sha256(meta_raw).hexdigest() != s_entry["meta_sha256"]:
                raise ValueError(f"{s_dir}/meta.json SHA-256 != manifest")
            if "index_sha256" in s_entry and _file_sha256(s_dir / "index.npz") != s_entry["index_sha256"]:
                raise ValueError(f"{s_dir}/index.npz SHA-256 != manifest")
            meta = json.loads(meta_raw)
            clips = meta["clips"]
            n_c = int(s_entry["num_clips"])
            if len(clips) != n_c:
                raise ValueError(f"shard {s_dir} meta clip count {len(clips)} != {n_c}")
            for v in meta["videos"]:
                why = forbidden_reason(dataset=v["dataset"], ids=(v["video"],), keys=(v["recording_key"],))
                if why:
                    raise ValueError(f"v13_rec_csr reader: forbidden video in {s_dir} ({why})")
            sh = _Shard(s_dir, meta, verify_data=verify_data)
            s_idx = len(self.shards)
            self.shards.append(sh)
            self.num_clips_raw += n_c
            bucket = s_dir.parent.name
            for loc_i, c in enumerate(clips):
                why = forbidden_reason(dataset=c["dataset"], ids=(c["video"],), keys=(c["clip_id"], c.get("recording_key")))
                if why:
                    raise ValueError(f"v13_rec_csr reader: forbidden clip in {s_dir} ({why})")
                ds = str(c["dataset"])
                rk = str(c.get("recording_key", f"{ds}:{c.get('video', '')}"))
                if rk in self.exclude_recording_keys:          # open-time quarantine
                    self.num_clips_excluded += 1
                    continue
                if ds not in ds_to_id:
                    ds_to_id[ds] = len(self.dataset_names)
                    self.dataset_names.append(ds)
                g = len(shard_ids)
                shard_ids.append(s_idx)
                local_ids.append(loc_i)
                dataset_ids.append(ds_to_id[ds])
                weights.append(float(c.get("weight", 1.0)))
                cid = str(c["clip_id"])
                self.clip_ids.append(cid)
                self.recording_keys.append(rk)
                self.track_len.append(int(sh.trk_ptr[loc_i + 1] - sh.trk_ptr[loc_i]))
                if sib_groups is not None and c.get("frame_indices"):
                    key = (bucket, ds, str(c.get("video", "")), _SIBLING_TR_SUFFIX_RE.sub("", cid),
                           tuple(int(x) for x in c["frame_indices"]))
                    sib_groups.setdefault(key, []).append((g, str(c.get("track_id", ""))))
        if raw_ex is not None and "num_clips" in data and len(shard_ids) != int(data["num_clips"]):
            raise ValueError(f"filtered clip count {len(shard_ids)} != manifest num_clips {data['num_clips']}")
        self.shard_ids = np.asarray(shard_ids, dtype=np.int32)
        self.local_ids = np.asarray(local_ids, dtype=np.int32)
        self.dataset_ids = np.asarray(dataset_ids, dtype=np.int32)
        self.sample_weights = np.asarray(weights, dtype=np.float32)
        self.track_len_arr = np.asarray(self.track_len, dtype=np.int64)
        n = len(shard_ids)
        self._sib_offsets = np.zeros((n + 1,), dtype=np.int32)
        self._sib_indices = np.empty((0,), dtype=np.int32)
        self._num_clips_with_siblings = 0
        if sib_groups is not None and n > 0:                  # == upstream CSR construction (same order / cap)
            per: list[list[int]] = [[] for _ in range(n)]
            for members in sib_groups.values():
                if len(members) <= 1:
                    continue
                for g_i, t_i in members:
                    s_i = per[g_i]
                    for g_j, t_j in members:
                        if g_j != g_i and t_j != t_i:
                            s_i.append(g_j)
                            if len(s_i) >= self.max_siblings:
                                break
            flat: list[int] = []
            cur = 0
            for i in range(n):
                self._sib_offsets[i] = cur
                if per[i]:
                    self._num_clips_with_siblings += 1
                    flat.extend(per[i])
                    cur += len(per[i])
            self._sib_offsets[n] = cur
            self._sib_indices = np.asarray(flat, dtype=np.int32)

    # ------------------------------------------------------------------------------------------ bookkeeping
    def __len__(self) -> int:
        return int(len(self.shard_ids))

    def dataset_counts(self) -> dict[str, int]:
        return {name: int(np.count_nonzero(self.dataset_ids == i)) for i, name in enumerate(self.dataset_names)}

    def sibling_group_sizes(self) -> np.ndarray:
        n = len(self)
        if n == 0:
            return np.empty((0,), dtype=np.int32)
        return (1 + (self._sib_offsets[1:n + 1] - self._sib_offsets[:n])).astype(np.int32)

    def sibling_coverage_stats(self) -> dict[str, Any]:
        n = len(self)
        f = (float(self._num_clips_with_siblings) / float(n)) if n > 0 else 0.0
        return {"load_siblings": self.load_siblings, "clips_with_siblings": int(self._num_clips_with_siblings),
                "total_clips": int(n), "coverage_frac": f, "coverage_pct": round(100.0 * f, 4)}

    def storage_stats(self) -> dict[str, int]:
        u = sum(int(s.meta["rgb_bytes_unique"]) for s in self.shards)
        d = sum(int(s.meta["rgb_bytes_track_duplicated"]) for s in self.shards)
        return {"rgb_bytes_unique": u, "rgb_bytes_track_duplicated": d,
                "num_frames_unique": sum(int(s.meta["num_frames_unique"]) for s in self.shards),
                "num_track_frames": sum(int(s.meta["num_track_frames"]) for s in self.shards),
                "num_videos": sum(int(s.meta["num_videos"]) for s in self.shards)}

    # ------------------------------------------------------------------------------------------ raw I/O
    def _pread_into(self, path: str, buf: np.ndarray, offset: int) -> None:
        """Fill the C-contiguous `buf` from `path` at `offset` (pinned pooled FD; short-read loop; EOF -> error)."""
        mv = memoryview(buf).cast("B")
        n = mv.nbytes
        got = 0
        with self._io_sem, self.pool.pinned(path) as fd:
            while got < n:
                k = os.preadv(fd, [mv[got:]], offset + got)
                if k <= 0:
                    raise EOFError(f"{path}: wanted {n} bytes at {offset}, got {got}")
                got += k

    def _rows_into(self, path: str, offs: np.ndarray, out: np.ndarray) -> None:
        """out[i] <- bytes at offs[i] (row size = out[0].nbytes), one `preadv` per contiguous run."""
        if len(offs) == 0:
            return
        if not out.flags.c_contiguous:
            tmp = np.empty(out.shape, dtype=out.dtype)
            self._rows_into(path, offs, tmp)
            np.copyto(out, tmp)
            return
        size = int(out[0].nbytes)
        for i0, i1, off in _contig_runs(offs, size):
            self._pread_into(path, out[i0:i1], off)

    def _loc(self, index: int) -> tuple[_Shard, int]:
        return self.shards[int(self.shard_ids[index])], int(self.local_ids[index])

    def _rows(self, sh: _Shard, k: int, positions: np.ndarray) -> np.ndarray:
        L = int(sh.trk_ptr[k + 1] - sh.trk_ptr[k])
        if len(positions) and (int(positions.min()) < 0 or int(positions.max()) >= L):
            raise IndexError(f"track positions out of range [0, {L})")
        return int(sh.trk_ptr[k]) + positions

    def _check_hw(self, sh: _Shard, k: int) -> tuple[int, int]:
        h, w = (int(x) for x in sh.vid_hw[int(sh.trk_vid[k])])
        if (h, w) != (self.height, self.width):
            raise ValueError(f"track video is {h}x{w}, dataset buffers are {self.height}x{self.width}")
        return h, w

    def read_masks_into(self, index: int, positions: np.ndarray, out: np.ndarray) -> None:
        sh, k = self._loc(index)
        self._check_hw(sh, k)
        self._rows_into(sh.mask_path, sh.row_mask_off[self._rows(sh, k, positions)], out)

    def read_window_into(self, index: int, positions: Sequence[int] | np.ndarray, rgb_out: np.ndarray,
                         mask_out: np.ndarray, valid_out: np.ndarray, present_out: np.ndarray, ignore_out: np.ndarray,
                         *, mask_repeats: bool = True) -> bool:
        """Read track `index` at `positions` (RGB from the video-shared frame store).  Returns `has_ignore`."""
        sh, k = self._loc(index)
        h, w = self._check_hw(sh, k)
        pos = np.asarray(positions, dtype=np.int64)
        rows = self._rows(sh, k, pos)
        self._rows_into(sh.rgb_path, sh.frame_off[sh.row_frame[rows]], rgb_out)
        self._rows_into(sh.mask_path, sh.row_mask_off[rows], mask_out)
        np.take(sh.row_valid, rows, out=valid_out)
        np.take(sh.row_present, rows, out=present_out)
        if mask_repeats and len(pos) > 1:                      # == upstream read_into_strided
            rep = np.zeros(len(pos), dtype=bool)
            rep[1:] = pos[1:] == pos[:-1]
            valid_out[rep] = 0
        ig = int(sh.trk_ign_off[k])
        if ig >= 0:
            row_b = h * (w // 8)
            self._rows_into(sh.ign_path, ig + pos * row_b, ignore_out)
            return True
        ignore_out.fill(0)
        return False

    # ------------------------------------------------------------------------------------------ upstream API
    def read_clip_into(self, index: int, rgb_out: np.ndarray, mask_out: np.ndarray, valid_out: np.ndarray,
                       present_out: np.ndarray, ignore_out: np.ndarray) -> tuple[bool, float, int]:
        has = self.read_window_into(index, np.arange(self.t_len), rgb_out, mask_out, valid_out, present_out, ignore_out,
                                    mask_repeats=False)
        return has, float(self.sample_weights[index]), int(self.dataset_ids[index])

    def read_clip_strided(self, index: int, frame_indices: Sequence[int] | np.ndarray, rgb_out: np.ndarray,
                          mask_out: np.ndarray, valid_out: np.ndarray, present_out: np.ndarray,
                          ignore_out: np.ndarray) -> tuple[bool, float, int]:
        has = self.read_window_into(index, frame_indices, rgb_out, mask_out, valid_out, present_out, ignore_out)
        return has, float(self.sample_weights[index]), int(self.dataset_ids[index])

    def _members(self, index: int, permute_slot0: bool, rng: np.random.Generator | None) -> list[int]:
        lo, hi = int(self._sib_offsets[index]), int(self._sib_offsets[index + 1])
        members = [index] + [int(self._sib_indices[p]) for p in range(lo, hi)]
        if permute_slot0 and len(members) > 1:
            g = rng if rng is not None else np.random.default_rng()
            order = g.permutation(len(members))
            members = [members[int(j)] for j in order]
        return members

    def _read_multi(self, index: int, positions: np.ndarray, strided: bool, k_max: int, rgb_out: np.ndarray,
                    masks_k_out: np.ndarray, valid_out: np.ndarray, present_k_out: np.ndarray, obj_valid_out: np.ndarray,
                    ignore_out: np.ndarray, distractor_out: np.ndarray | None, permute_slot0: bool,
                    rng: np.random.Generator | None) -> tuple[bool, bool, float, int]:
        k_cap = max(1, int(k_max))
        members = self._members(index, permute_slot0, rng)
        has_ign = self.read_window_into(members[0], positions, rgb_out, masks_k_out[0], valid_out, present_k_out[0],
                                        ignore_out, mask_repeats=strided)      # RGB read ONCE for all tracks
        obj_valid_out.fill(0)
        obj_valid_out[0] = 1
        n_fill = min(k_cap, len(members))
        for k in range(1, n_fill):
            sh, loc = self._loc(members[k])
            rows = self._rows(sh, loc, positions)
            self.read_masks_into(members[k], positions, masks_k_out[k])
            np.take(sh.row_present, rows, out=present_k_out[k])
            valid_out[:] = (valid_out != 0) & (np.take(sh.row_valid, rows) != 0)
            obj_valid_out[k] = 1
        if n_fill < k_cap:
            masks_k_out[n_fill:k_cap].fill(0)
            present_k_out[n_fill:k_cap].fill(0)
        has_dist = False
        if distractor_out is not None:
            if len(members) > k_cap:
                self.read_masks_into(members[k_cap], positions, distractor_out)
                tmp = np.empty_like(distractor_out)
                for m in members[k_cap + 1:]:
                    self.read_masks_into(m, positions, tmp)
                    np.bitwise_or(distractor_out, tmp, out=distractor_out)
                has_dist = True
            else:
                distractor_out.fill(0)
        return has_ign, has_dist, float(self.sample_weights[index]), int(self.dataset_ids[index])

    def read_multi_object_into(self, index: int, k_max: int, rgb_out: np.ndarray, masks_k_out: np.ndarray,
                               valid_out: np.ndarray, present_k_out: np.ndarray, obj_valid_out: np.ndarray,
                               ignore_out: np.ndarray, *, distractor_out: np.ndarray | None = None,
                               permute_slot0: bool = True, rng: np.random.Generator | None = None) -> tuple[bool, bool, float, int]:
        return self._read_multi(index, np.arange(self.t_len), False, k_max, rgb_out, masks_k_out, valid_out,
                                present_k_out, obj_valid_out, ignore_out, distractor_out, permute_slot0, rng)

    def read_multi_object_strided_into(self, index: int, frame_indices: Sequence[int] | np.ndarray, k_max: int,
                                       rgb_out: np.ndarray, masks_k_out: np.ndarray, valid_out: np.ndarray,
                                       present_k_out: np.ndarray, obj_valid_out: np.ndarray, ignore_out: np.ndarray, *,
                                       distractor_out: np.ndarray | None = None, permute_slot0: bool = True,
                                       rng: np.random.Generator | None = None) -> tuple[bool, bool, float, int]:
        return self._read_multi(index, np.asarray(frame_indices, dtype=np.int64), True, k_max, rgb_out, masks_k_out,
                                valid_out, present_k_out, obj_valid_out, ignore_out, distractor_out, permute_slot0, rng)

    def _distractor(self, index: int, positions: np.ndarray, out: np.ndarray) -> bool:
        lo, hi = int(self._sib_offsets[index]), int(self._sib_offsets[index + 1])
        if hi <= lo:
            out.fill(0)
            return False
        self.read_masks_into(int(self._sib_indices[lo]), positions, out)
        tmp = np.empty_like(out)
        for p in range(lo + 1, hi):
            self.read_masks_into(int(self._sib_indices[p]), positions, tmp)
            np.bitwise_or(out, tmp, out=out)
        return True

    def read_distractor_into(self, index: int, distractor_out: np.ndarray) -> bool:
        return self._distractor(index, np.arange(self.t_len), distractor_out)

    def read_distractor_strided_into(self, index: int, frame_indices: Sequence[int] | np.ndarray,
                                     distractor_out: np.ndarray) -> bool:
        return self._distractor(index, np.asarray(frame_indices, dtype=np.int64), distractor_out)

    def advise_clip(self, index: int, *, use_fadvise: bool = False) -> None:
        """Page-cache prefetch hint for clip `index` (`POSIX_FADV_WILLNEED` on pooled FDs; no-op unless `use_fadvise`)."""
        if not use_fadvise:
            return
        sh, k = self._loc(index)
        rows = self._rows(sh, k, np.arange(min(self.t_len, self.track_len[index])))
        h, w = (int(x) for x in sh.vid_hw[int(sh.trk_vid[k])])
        with self._io_sem:
            for i0, i1, off in _contig_runs(sh.frame_off[sh.row_frame[rows]], h * w * 3):
                self.pool.fadvise(sh.rgb_path, off, (i1 - i0) * h * w * 3)
            for i0, i1, off in _contig_runs(sh.row_mask_off[rows], h * (w // 8)):
                self.pool.fadvise(sh.mask_path, off, (i1 - i0) * h * (w // 8))

    def close_fadvise_fds(self) -> None:
        self.close()

    def close(self) -> None:
        """Return every pooled descriptor of this dataset (pinned ones close on their last release)."""
        for sh in self.shards:
            for p in sh.paths:
                self.pool.discard(p)
        if self._own_pool:
            self.pool.close_all()

    def __getitem__(self, index: int) -> dict[str, Any]:
        T, H, W, pw = self.t_len, self.height, self.width, self.packed_w
        rgb = np.empty((T, H, W, 3), np.uint8)
        m = np.empty((T, H, pw), np.uint8)
        va = np.empty((T,), np.uint8)
        pr = np.empty((T,), np.uint8)
        ig = np.empty((T, H, pw), np.uint8)
        has, w, ds = self.read_clip_into(index, rgb, m, va, pr, ig)
        return {"rgb": rgb, "masks_packed": m, "valid": va, "present": pr, "ignore_packed": ig, "has_ignore": has,
                "weight": w, "dataset_id": ds, "clip_id": self.clip_ids[index]}


# =============================================================================
# 3. Long-recording window sampler
# =============================================================================


class LongRecordingWindowSampler:
    """Deterministic, seeded, rank-sharded, resumable T-frame windows over (long) tracks.

    Windows of track i: positions `start + stride * arange(T)` for `start in range(0, L_i - stride*(T-1), hop)` (all
    in-bounds; `hop >= 1`, default T*stride = non-overlapping).  One epoch = one seeded permutation (PCG64([seed,
    epoch])) of every window, dealt round-robin to ranks and truncated to an equal per-rank count (no wrap-around
    padding -> zero duplicates).  `exclude_recording_keys` (on top of the dataset's own quarantine) drops tracks.
    Yields `(clip_index, positions int64[T])`.  `state_dict()` / `load_state_dict()` resume mid-epoch exactly."""

    SUPPORTED_T = (8, 16, 32)

    def __init__(self, dataset: VideoSharedCSRDataset, T: int, *, hop: int | None = None, stride: int = 1, seed: int = 0,
                 rank: int = 0, world_size: int = 1, shuffle: bool = True,
                 exclude_recording_keys: Iterable[str] = ()) -> None:
        if int(T) not in self.SUPPORTED_T:
            raise ValueError(f"T must be one of {self.SUPPORTED_T}, got {T}")
        if not 0 <= int(rank) < int(world_size):
            raise ValueError("rank out of range")
        self.T, self.stride = int(T), max(1, int(stride))
        self.hop = int(hop) if hop is not None else self.T * self.stride
        if self.hop < 1:
            raise ValueError("hop must be >= 1")
        self.seed, self.rank, self.world_size, self.shuffle = int(seed), int(rank), int(world_size), bool(shuffle)
        ex = frozenset(str(k) for k in exclude_recording_keys) | dataset.exclude_recording_keys
        span = self.stride * (self.T - 1)
        ci, st = [], []
        for i in range(len(dataset)):
            if dataset.recording_keys[i] in ex:
                continue
            L = int(dataset.track_len_arr[i])
            starts = np.arange(0, max(0, L - span), self.hop, dtype=np.int64)
            ci.append(np.full(len(starts), i, dtype=np.int64))
            st.append(starts)
        self.win_clip = np.concatenate(ci) if ci else np.empty(0, np.int64)
        self.win_start = np.concatenate(st) if st else np.empty(0, np.int64)
        self.n_windows = int(len(self.win_clip))
        self.per_rank = self.n_windows // self.world_size
        h = hashlib.sha256()
        h.update(np.asarray([self.T, self.stride, self.hop], np.int64).tobytes())
        h.update(self.win_clip.tobytes())
        h.update(self.win_start.tobytes())
        self.windows_digest = h.hexdigest()
        self.epoch, self.pos = 0, 0
        self._order: np.ndarray | None = None

    def _epoch_order(self) -> np.ndarray:
        if self._order is None:
            idx = np.arange(self.n_windows, dtype=np.int64)
            if self.shuffle:
                idx = np.random.Generator(np.random.PCG64([self.seed, self.epoch])).permutation(self.n_windows)
            self._order = idx[self.rank::self.world_size][:self.per_rank]
        return self._order

    def set_epoch(self, epoch: int) -> None:
        self.epoch, self.pos, self._order = int(epoch), 0, None

    def __len__(self) -> int:
        return self.per_rank

    def window(self, w: int) -> tuple[int, np.ndarray]:
        return int(self.win_clip[w]), int(self.win_start[w]) + self.stride * np.arange(self.T, dtype=np.int64)

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        order = self._epoch_order()
        while self.pos < len(order):
            w = int(order[self.pos])
            self.pos += 1
            yield self.window(w)

    def state_dict(self) -> dict[str, Any]:
        return {"seed": self.seed, "epoch": self.epoch, "pos": self.pos, "T": self.T, "hop": self.hop,
                "stride": self.stride, "rank": self.rank, "world_size": self.world_size, "shuffle": self.shuffle,
                "n_windows": self.n_windows, "windows_digest": self.windows_digest}

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        for k in ("seed", "T", "hop", "stride", "rank", "world_size", "shuffle", "n_windows", "windows_digest"):
            if sd[k] != getattr(self, k):
                raise ValueError(f"sampler state mismatch on {k}: {sd[k]!r} != {getattr(self, k)!r}")
        self.epoch, self.pos, self._order = int(sd["epoch"]), int(sd["pos"]), None


def files_sha256() -> dict[str, str]:
    fs = ("g22_video_shared_csr_memmap.py", "tests/test_g22_video_shared_csr_memmap.py")
    return {f: hashlib.sha256((_HERE / f).read_bytes()).hexdigest() for f in fs if (_HERE / f).exists()}


__all__ = ["FORBIDDEN_TOKENS", "FORMAT_NAME", "FORMAT_VERSION", "LongRecordingWindowSampler", "MAGIC",
           "TIER1_PURITY_TOKENS", "VideoSharedCSRDataset", "VideoSharedCSRShardWriter", "forbidden_reason", "pack_bits",
           "write_v13_manifest"]
