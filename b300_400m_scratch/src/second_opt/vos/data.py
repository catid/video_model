"""Zero-copy memmap VOS dataset, async GPU prefetcher, and batched GPU augmentations.

Reads versioned sVOS binary memmap shards produced by `scripts/build_vos_cache.py`
and `scripts/sync_vos_dataset.py`:
  - `rgb.bin`:         `(N, T, H, W, 3)` uint8 (zero-copy `np.memmap`)
  - `masks.bin`:       `(N, T, H, W // 8)` uint8 bitpacked (`bitorder="little"`)
  - `valid.bin`:       `(N, T)` uint8 `{0, 1}` (1 = valid supervision frame)
  - `present.bin`:     `(N, T)` uint8 `{0, 1}` (1 = target visible on frame)
  - `ignore_idx.bin`:  `(N,)` int32 (`-1` if no ignore pixels, else index into `ignore_masks.bin`)
  - `ignore_masks.bin` (optional): `(M, T, H, W // 8)` uint8 bitpacked ignore regions
  - `meta.json`:       schema metadata + clip records

Design highlights for 8x NVIDIA B300 (`<= 600 s` iso-time training):
  - Zero-copy memmap reads stay 100% resident in `walnut`'s 2.0 TiB Linux page cache.
  - Background thread pool gathers contiguous slices directly into pre-allocated pinned
    host buffers (zero `fork` heap privatization, zero Python GC churn).
  - Transfers compact `uint8` RGB + 8x-compressed bitpacked masks over PCIe on a dedicated
    CUDA copy stream, then unpacks bitmasks, casts to BF16, normalizes, and runs consistent
    batched spatial/photometric/temporal augmentations directly on GPU (<0.2 ms/batch!).
"""

from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
import queue
import re
import resource
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import torch.nn.functional as F

SHARD_FORMAT_VERSION = 1
_SIBLING_TR_SUFFIX_RE = re.compile(r":tr\d+(?::.*)?$")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# Bitpacking Helpers (CPU NumPy & Fast GPU/CPU PyTorch)
# ---------------------------------------------------------------------------


def pack_bitmasks(masks: np.ndarray) -> np.ndarray:
    """Bitpack binary `(..., H, W)` array into `(..., H, W // 8)` uint8 (`bitorder='little'`)."""
    arr = np.asarray(masks > 0, dtype=np.uint8)
    w = arr.shape[-1]
    if w % 8 != 0:
        raise ValueError(f"Mask width must be divisible by 8 for bitpacking, got {w}")
    return np.ascontiguousarray(np.packbits(arr, axis=-1, bitorder="little"))


def unpack_bitmasks_np(packed: np.ndarray, width: int | None = None) -> np.ndarray:
    """Unpack `(..., H, W // 8)` uint8 (`bitorder='little'`) into `(..., H, W)` uint8 `{0, 1}`."""
    out = np.unpackbits(np.asarray(packed, dtype=np.uint8), axis=-1, bitorder="little")
    if width is not None and out.shape[-1] != width:
        out = out[..., :width]
    return out


_BIT_SHIFTS_CACHE: dict[torch.device, torch.Tensor] = {}
_IMAGENET_NORM_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}
_PINGPONG_PERM_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}
_STRIDE_V2_PERM_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}
_SPATIAL_COORD_CACHE: dict[tuple[torch.device, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def unpack_bitmasks_torch(packed: torch.Tensor, width: int | None = None) -> torch.Tensor:
    """Fast vectorized bit-unpack on CPU or CUDA: `(..., H, W // 8)` uint8 -> `(..., H, W)` float32 `{0, 1}`."""
    dev = packed.device
    shifts = _BIT_SHIFTS_CACHE.get(dev)
    if shifts is None:
        shifts = torch.arange(8, dtype=torch.uint8, device=dev)
        _BIT_SHIFTS_CACHE[dev] = shifts
    bits = ((packed.unsqueeze(-1) >> shifts) & 1).flatten(-2)
    if width is not None and bits.shape[-1] != width:
        bits = bits[..., :width]
    return bits.to(dtype=torch.float32)


# ---------------------------------------------------------------------------
# Manifest Verification & Memmap Shard Handles
# ---------------------------------------------------------------------------


def compute_file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_manifest_sha256(manifest_path: str | Path, sha_path: str | Path | None = None) -> str:
    """Verify `manifest_path` against its `.sha256` lockfile (if present or provided)."""
    mpath = Path(manifest_path)
    actual = compute_file_sha256(mpath)
    spath = Path(sha_path) if sha_path is not None else mpath.with_suffix(".sha256")
    if spath.is_file():
        expected = spath.read_text().strip().split()[0]
        if actual != expected:
            raise RuntimeError(
                f"Manifest SHA-256 mismatch for {mpath}: expected {expected}, got {actual}. "
                "Refusing to run on a modified frozen validation manifest!"
            )
    return actual


def _raise_nofile_limit(target_soft: int = 65536) -> None:
    """Best-effort raise of soft RLIMIT_NOFILE so multi-shard / 8-GPU DDP never hits EMFILE."""
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        desired = target_soft if hard == resource.RLIM_INFINITY else min(hard, target_soft)
        if soft < desired:
            resource.setrlimit(resource.RLIMIT_NOFILE, (desired, hard))
    except Exception:
        pass


def _mmap_readonly_array(path: Path, dtype: Any, shape: tuple[int, ...]) -> tuple[np.ndarray, mmap.mmap]:
    """Zero-copy read-only mmap backed by Linux page cache with IMMEDIATE `os.close(fd)` (0 persistent FDs!)."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        try:
            # Python 3.13+: `trackfd=False` omits CPython's internal `dup(fd)` -> 0 persistent FDs per shard!
            mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ, trackfd=False)
        except TypeError:
            mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
    finally:
        os.close(fd)
    arr = np.frombuffer(mm, dtype=dtype, count=int(math.prod(shape))).reshape(shape)
    return arr, mm


class VOSShardHandle:
    """Read-only zero-copy `mmap` handle for one pre-decoded VOS shard directory (holds 0 persistent FDs)."""

    def __init__(self, shard_dir: Path, n_clips: int, t_len: int, height: int, width: int) -> None:
        self.shard_dir = Path(shard_dir)
        self.n_clips = int(n_clips)
        self.t_len = int(t_len)
        self.height = int(height)
        self.width = int(width)
        self.packed_w = self.width // 8

        self._lock = threading.Lock()
        self._opened: bool = False
        self._mmaps: list[mmap.mmap] = []
        self._rgb: np.ndarray | None = None
        self._masks: np.ndarray | None = None
        self._valid: np.ndarray | None = None
        self._present: np.ndarray | None = None
        self._ignore_idx: np.ndarray | None = None
        self._ignore_masks: np.ndarray | None = None
        self._n_ignore: int = 0
        self._distractor_idx: np.ndarray | None = None
        self._distractor_masks: np.ndarray | None = None
        self._n_distractor: int = 0
        self._masks_mmap_idx: int = 1

    def _ensure_open(self) -> None:
        if self._opened:
            return
        with self._lock:
            if self._opened:
                return
            n, t, h, w, pw = self.n_clips, self.t_len, self.height, self.width, self.packed_w
            mmaps: list[mmap.mmap] = []
            try:
                rgb, m_rgb = _mmap_readonly_array(self.shard_dir / "rgb.bin", np.uint8, (n, t, h, w, 3))
                mmaps.append(m_rgb)
                masks, m_masks = _mmap_readonly_array(self.shard_dir / "masks.bin", np.uint8, (n, t, h, pw))
                mmaps.append(m_masks)
                valid, m_valid = _mmap_readonly_array(self.shard_dir / "valid.bin", np.uint8, (n, t))
                mmaps.append(m_valid)
                present, m_present = _mmap_readonly_array(self.shard_dir / "present.bin", np.uint8, (n, t))
                mmaps.append(m_present)
                ignore_idx, m_ign_idx = _mmap_readonly_array(self.shard_dir / "ignore_idx.bin", np.int32, (n,))
                mmaps.append(m_ign_idx)
                ign_path = self.shard_dir / "ignore_masks.bin"
                if ign_path.is_file() and ign_path.stat().st_size > 0:
                    row_bytes = t * h * pw
                    n_ignore = ign_path.stat().st_size // row_bytes
                    ignore_masks, m_ign_m = _mmap_readonly_array(
                        ign_path, np.uint8, (n_ignore, t, h, pw)
                    )
                    mmaps.append(m_ign_m)
                else:
                    n_ignore = 0
                    ignore_masks = None
                dist_idx_path = self.shard_dir / "distractor_idx.bin"
                dist_masks_path = self.shard_dir / "distractor_masks.bin"
                if (
                    dist_idx_path.is_file()
                    and dist_masks_path.is_file()
                    and dist_masks_path.stat().st_size > 0
                ):
                    row_bytes = t * h * pw
                    n_dist = dist_masks_path.stat().st_size // row_bytes
                    dist_idx, m_d_idx = _mmap_readonly_array(dist_idx_path, np.int32, (n,))
                    mmaps.append(m_d_idx)
                    dist_masks, m_d_m = _mmap_readonly_array(
                        dist_masks_path, np.uint8, (n_dist, t, h, pw)
                    )
                    mmaps.append(m_d_m)
                else:
                    n_dist = 0
                    dist_idx = None
                    dist_masks = None
            except BaseException:
                for mm in mmaps:
                    try:
                        mm.close()
                    except Exception:
                        pass
                raise

            self._mmaps = mmaps
            self._rgb = rgb
            self._masks = masks
            self._valid = valid
            self._present = present
            self._ignore_idx = ignore_idx
            self._n_ignore = n_ignore
            self._ignore_masks = ignore_masks
            self._distractor_idx = dist_idx
            self._n_distractor = n_dist
            self._distractor_masks = dist_masks
            # Publish strictly LAST after every mmap field is initialized.
            self._opened = True

    def read_masks_row(self, local_idx: int) -> np.ndarray:
        """Return zero-copy read-only `(T, H, W // 8)` bitpacked mask row for sibling lookup."""
        self._ensure_open()
        assert self._masks is not None
        return self._masks[local_idx]

    def read_native_distractor_into(self, local_idx: int, distractor_out: np.ndarray) -> bool | None:
        """Read sparse `distractor_masks.bin` if present on shard; returns None if shard has no sidecar."""
        self._ensure_open()
        if self._distractor_idx is None or self._distractor_masks is None:
            return None
        di = int(self._distractor_idx[local_idx])
        if di >= 0:
            np.copyto(distractor_out, self._distractor_masks[di])
            return True
        distractor_out.fill(0)
        return False

    def advise_masks_willneed(self, local_idx: int) -> None:
        """Issue non-blocking `MADV_WILLNEED` hint ONLY for a sibling clip's bitpacked mask pages."""
        if not hasattr(mmap, "MADV_WILLNEED"):
            return
        if not self._opened:
            try:
                self._ensure_open()
            except Exception:
                return
        if local_idx < 0 or local_idx >= self.n_clips or len(self._mmaps) <= self._masks_mmap_idx:
            return
        try:
            ps = mmap.PAGESIZE
            m_row = self.t_len * self.height * self.packed_w
            off_m = local_idx * m_row
            aligned_m = (off_m // ps) * ps
            self._mmaps[self._masks_mmap_idx].madvise(
                mmap.MADV_WILLNEED, aligned_m, m_row + (off_m - aligned_m)
            )
        except Exception:
            pass

    def read_into(
        self,
        local_idx: int,
        rgb_out: np.ndarray,
        mask_out: np.ndarray,
        valid_out: np.ndarray,
        present_out: np.ndarray,
        ignore_out: np.ndarray,
    ) -> bool:
        """Copy one clip directly from memmap into caller-provided buffers. Returns `has_ignore`."""
        self._ensure_open()
        assert self._rgb is not None
        assert self._masks is not None
        assert self._valid is not None
        assert self._present is not None
        assert self._ignore_idx is not None

        np.copyto(rgb_out, self._rgb[local_idx])
        np.copyto(mask_out, self._masks[local_idx])
        np.copyto(valid_out, self._valid[local_idx])
        np.copyto(present_out, self._present[local_idx])
        ign_i = int(self._ignore_idx[local_idx])
        if ign_i >= 0 and self._ignore_masks is not None:
            np.copyto(ignore_out, self._ignore_masks[ign_i])
            return True
        ignore_out.fill(0)
        return False

    def advise_willneed(self, local_idx: int) -> None:
        """Issue non-blocking `MADV_WILLNEED` hint for one clip's RGB & mask pages (`#670` F3)."""
        if not hasattr(mmap, "MADV_WILLNEED"):
            return
        if not self._opened:
            try:
                self._ensure_open()
            except Exception:
                return
        if local_idx < 0 or local_idx >= self.n_clips or len(self._mmaps) < 2:
            return
        try:
            ps = mmap.PAGESIZE
            rgb_row = self.t_len * self.height * self.width * 3
            off_r = local_idx * rgb_row
            aligned_r = (off_r // ps) * ps
            self._mmaps[0].madvise(mmap.MADV_WILLNEED, aligned_r, rgb_row + (off_r - aligned_r))
            m_row = self.t_len * self.height * self.packed_w
            off_m = local_idx * m_row
            aligned_m = (off_m // ps) * ps
            self._mmaps[1].madvise(mmap.MADV_WILLNEED, aligned_m, m_row + (off_m - aligned_m))
        except Exception:
            pass


class VOSMemmapDataset:
    """Indexable zero-copy dataset backed by a versioned VOS manifest JSON."""

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        verify_sha256: bool = False,
        cache_root: str | Path | None = None,
        eager_open_mmaps: bool = True,
        load_siblings: bool = False,
        max_siblings: int = 4,
    ) -> None:
        _raise_nofile_limit(65536)
        self.manifest_path = Path(manifest_path).resolve()
        self.manifest_sha256 = (
            verify_manifest_sha256(self.manifest_path)
            if verify_sha256
            else compute_file_sha256(self.manifest_path)
        )
        data = json.loads(self.manifest_path.read_text())
        self.manifest_version: str = str(data.get("version", "unknown"))
        self.split: str = str(data.get("split", "unknown"))
        self.t_len: int = int(data["T"])
        self.height: int = int(data["H"])
        self.width: int = int(data["W"])
        self.packed_w: int = self.width // 8
        self.load_siblings: bool = bool(load_siblings)
        self.max_siblings: int = max(1, int(max_siblings))

        base_root = Path(cache_root).resolve() if cache_root is not None else Path(data.get("cache_root", self.manifest_path.parent)).resolve()
        self.shards: list[VOSShardHandle] = []

        # Flat lookup tables for O(1) index -> (shard_idx, local_idx, dataset_id, weight)
        shard_ids: list[int] = []
        local_ids: list[int] = []
        dataset_ids: list[int] = []
        weights: list[float] = []
        ds_to_id: dict[str, int] = {}
        self.dataset_names: list[str] = []
        self.clip_ids: list[str] = []
        self.recording_keys: list[str] = []

        sib_groups: dict[tuple[str, str, str, str, tuple[int, ...]], list[tuple[int, str]]] | None = (
            {} if self.load_siblings else None
        )

        for s_entry in data["shards"]:
            rel = Path(s_entry["path"])
            s_dir = rel if rel.is_absolute() else (base_root / rel)
            n_c = int(s_entry["num_clips"])
            if n_c <= 0:
                continue
            s_idx = len(self.shards)
            self.shards.append(VOSShardHandle(s_dir, n_c, self.t_len, self.height, self.width))
            meta_clips = s_entry.get("clips")
            if meta_clips is None:
                meta = json.loads((s_dir / "meta.json").read_text())
                meta_clips = meta["clips"]
            if len(meta_clips) != n_c:
                raise ValueError(f"Shard {s_dir} meta clip count {len(meta_clips)} != {n_c}")
            shard_bucket = s_dir.parent.name
            for loc_i, cinfo in enumerate(meta_clips):
                ds_name = str(cinfo["dataset"])
                if ds_name not in ds_to_id:
                    ds_to_id[ds_name] = len(self.dataset_names)
                    self.dataset_names.append(ds_name)
                g_idx = len(shard_ids)
                shard_ids.append(s_idx)
                local_ids.append(loc_i)
                dataset_ids.append(ds_to_id[ds_name])
                weights.append(float(cinfo.get("weight", 1.0)))
                cid = str(cinfo["clip_id"])
                self.clip_ids.append(cid)
                self.recording_keys.append(str(cinfo.get("recording_key", f"{ds_name}:{cinfo.get('video', '')}")))
                if sib_groups is not None:
                    fidx_raw = cinfo.get("frame_indices")
                    if fidx_raw:
                        fidx_t = tuple(int(x) for x in fidx_raw)
                        vid_s = str(cinfo.get("video", ""))
                        tid_s = str(cinfo.get("track_id", ""))
                        # Exact safe sibling grouping key (`#724` §2.1): avoids sub-clip relative-index
                        # collisions AND prevents naive `.split(':tr')` matching ':trackingnet'!
                        clip_base = _SIBLING_TR_SUFFIX_RE.sub("", cid)
                        sib_groups.setdefault((shard_bucket, ds_name, vid_s, clip_base, fidx_t), []).append(
                            (g_idx, tid_s)
                        )

        self.shard_ids = np.asarray(shard_ids, dtype=np.int32)
        self.local_ids = np.asarray(local_ids, dtype=np.int32)
        self.dataset_ids = np.asarray(dataset_ids, dtype=np.int32)
        self.sample_weights = np.asarray(weights, dtype=np.float32)

        # Gen 8 (`#724` §2.2 Path A): Build compact flat CSR sibling lookup table (<0.15 s CPU, 0 GB disk!)
        n_total = len(shard_ids)
        self._sib_offsets = np.zeros((n_total + 1,), dtype=np.int32)
        self._sib_indices = np.empty((0,), dtype=np.int32)
        self._num_clips_with_siblings = 0
        if sib_groups is not None and n_total > 0:
            per_clip_sibs: list[list[int]] = [[] for _ in range(n_total)]
            k_cap = self.max_siblings
            for members in sib_groups.values():
                if len(members) <= 1:
                    continue
                for g_i, t_i in members:
                    sibs_i = per_clip_sibs[g_i]
                    for g_j, t_j in members:
                        if g_j != g_i and t_j != t_i:
                            sibs_i.append(g_j)
                            if len(sibs_i) >= k_cap:
                                break
            flat_sibs: list[int] = []
            cur_off = 0
            n_with = 0
            for i in range(n_total):
                self._sib_offsets[i] = cur_off
                s_list = per_clip_sibs[i]
                if s_list:
                    n_with += 1
                    flat_sibs.extend(s_list)
                    cur_off += len(s_list)
            self._sib_offsets[n_total] = cur_off
            self._sib_indices = np.asarray(flat_sibs, dtype=np.int32)
            self._num_clips_with_siblings = n_with

        # F3 (`#670`): Eagerly open read-only shard mmaps once at init (holds 0 persistent FDs, <50 ms)
        # so 4-batch MADV_WILLNEED lookahead is live from Step 1 instead of silently no-oping!
        if eager_open_mmaps:
            for sh in self.shards:
                try:
                    sh._ensure_open()
                except Exception:
                    pass

    def __len__(self) -> int:
        return int(len(self.shard_ids))

    def sibling_coverage_stats(self) -> dict[str, Any]:
        """Return zero-rebuild exact-window sibling coverage statistics."""
        n = len(self)
        cov_frac = (float(self._num_clips_with_siblings) / float(n)) if n > 0 else 0.0
        return {
            "load_siblings": self.load_siblings,
            "clips_with_siblings": int(self._num_clips_with_siblings),
            "total_clips": int(n),
            "coverage_frac": cov_frac,
            "coverage_pct": round(100.0 * cov_frac, 4),
        }

    def dataset_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for ds_i, name in enumerate(self.dataset_names):
            counts[name] = int(np.count_nonzero(self.dataset_ids == ds_i))
        return counts

    def read_distractor_into(self, index: int, distractor_out: np.ndarray) -> bool:
        """Assemble bitpacked `(T, H, W // 8)` same-video sibling union mask into `distractor_out` (0 extra RGB reads!)."""
        s_idx = int(self.shard_ids[index])
        loc_idx = int(self.local_ids[index])
        native = self.shards[s_idx].read_native_distractor_into(loc_idx, distractor_out)
        if native is not None:
            return native
        lo = int(self._sib_offsets[index])
        hi = int(self._sib_offsets[index + 1])
        if hi <= lo:
            distractor_out.fill(0)
            return False
        first_sib = int(self._sib_indices[lo])
        np.copyto(
            distractor_out,
            self.shards[int(self.shard_ids[first_sib])].read_masks_row(int(self.local_ids[first_sib])),
        )
        for pos in range(lo + 1, hi):
            sib_i = int(self._sib_indices[pos])
            sib_row = self.shards[int(self.shard_ids[sib_i])].read_masks_row(int(self.local_ids[sib_i]))
            np.bitwise_or(distractor_out, sib_row, out=distractor_out)
        return True

    def read_clip_into(
        self,
        index: int,
        rgb_out: np.ndarray,
        mask_out: np.ndarray,
        valid_out: np.ndarray,
        present_out: np.ndarray,
        ignore_out: np.ndarray,
    ) -> tuple[bool, float, int]:
        s_idx = int(self.shard_ids[index])
        loc_idx = int(self.local_ids[index])
        has_ign = self.shards[s_idx].read_into(loc_idx, rgb_out, mask_out, valid_out, present_out, ignore_out)
        return has_ign, float(self.sample_weights[index]), int(self.dataset_ids[index])

    def advise_clip(self, index: int) -> None:
        """Non-blocking `MADV_WILLNEED` page-cache prefetch hint for clip `index` (and sibling masks if enabled)."""
        s_idx = int(self.shard_ids[index])
        loc_idx = int(self.local_ids[index])
        self.shards[s_idx].advise_willneed(loc_idx)
        if self.load_siblings:
            lo = int(self._sib_offsets[index])
            hi = int(self._sib_offsets[index + 1])
            for pos in range(lo, hi):
                sib_i = int(self._sib_indices[pos])
                self.shards[int(self.shard_ids[sib_i])].advise_masks_willneed(int(self.local_ids[sib_i]))

    def __getitem__(self, index: int) -> dict[str, Any]:
        rgb = np.empty((self.t_len, self.height, self.width, 3), dtype=np.uint8)
        masks_p = np.empty((self.t_len, self.height, self.packed_w), dtype=np.uint8)
        valid = np.empty((self.t_len,), dtype=np.uint8)
        present = np.empty((self.t_len,), dtype=np.uint8)
        ignore_p = np.empty((self.t_len, self.height, self.packed_w), dtype=np.uint8)
        has_ign, w, ds_id = self.read_clip_into(index, rgb, masks_p, valid, present, ignore_p)
        return {
            "rgb": rgb,
            "masks_packed": masks_p,
            "valid": valid,
            "present": present,
            "ignore_packed": ignore_p,
            "has_ignore": has_ign,
            "weight": w,
            "dataset_id": ds_id,
            "clip_id": self.clip_ids[index],
        }


# ---------------------------------------------------------------------------
# Fast Batched GPU (and CPU) Augmentations & Normalization
# ---------------------------------------------------------------------------


@dataclass
class VOSBatch:
    """Ready-to-forward VOS training or validation batch."""

    frames: torch.Tensor                  # (B, T, 3, H, W) normalized BF16/FP32
    prompt_mask: torch.Tensor             # (B, 1, H, W) float32/BF16 {0, 1} at t = 0
    target_masks: torch.Tensor            # (B, T, 1, H, W) float32 {0, 1}
    valid_frame_mask: torch.Tensor        # (B, T) bool
    present_mask: torch.Tensor            # (B, T) bool
    ignore_pixel_mask: torch.Tensor | None  # (B, T, 1, H, W) bool, or None on zero-ignore fast path
    sample_weights: torch.Tensor          # (B,) float32
    dataset_ids: torch.Tensor             # (B,) int64
    is_pad: torch.Tensor | None = None    # (B,) bool for sharded validation
    distractor_mask: torch.Tensor | None = None  # (B, T, 1, H, W) bool same-video sibling distractor union (`#724`)


def _apply_prompt_morph_jitter(
    prompt_mask: torch.Tensor,
    *,
    prob: float = 0.0,
    max_radius: int = 2,
    min_prompt_pixels: int = 8,
    max_dilate_area_ratio: float = 2.0,
    dilate_guard_min_area: float = 512.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Branchless GPU morphological erosion/dilation jitter (`r in 1..min(3, max_radius)`) on `t=0` prompt.

    Guarantees non-empty prompt masks (`>= min_prompt_pixels`) never erode to empty, protects tiny
    objects (`src_area < dilate_guard_min_area`) from >`max_dilate_area_ratio`x dilation blowup,
    and performs strictly zero D2H synchronizations.
    """
    if prob <= 0.0 or max_radius <= 0:
        return prompt_mask
    bsz = prompt_mask.shape[0]
    dev = prompt_mask.device
    max_r = min(3, int(max_radius))

    r_draw = torch.rand((bsz,), device=dev, generator=generator)
    do_dil = r_draw < (0.5 * prob)
    do_ero = (r_draw >= (0.5 * prob)) & (r_draw < prob)

    # Iteratively apply 3x3 dilation/erosion to build exact r=1..max_r masks in <0.02 ms
    dil_r = F.max_pool2d(prompt_mask, kernel_size=3, stride=1, padding=1)
    ero_r = -F.max_pool2d(-prompt_mask, kernel_size=3, stride=1, padding=1)
    if max_r == 1:
        dilated = dil_r
        eroded = ero_r
    else:
        r_sel = torch.randint(1, max_r + 1, (bsz, 1, 1, 1), device=dev, generator=generator)
        dilated = dil_r
        eroded = ero_r
        cur_d = dil_r
        cur_e = ero_r
        for rad in range(2, max_r + 1):
            cur_d = F.max_pool2d(cur_d, kernel_size=3, stride=1, padding=1)
            cur_e = -F.max_pool2d(-cur_e, kernel_size=3, stride=1, padding=1)
            sel = r_sel == rad
            dilated = torch.where(sel, cur_d, dilated)
            eroded = torch.where(sel, cur_e, eroded)

    src_area = prompt_mask.sum(dim=(1, 2, 3))
    dil_area = dilated.sum(dim=(1, 2, 3))
    dil_ok = do_dil & ((dil_area <= float(max_dilate_area_ratio) * src_area) | (src_area >= float(dilate_guard_min_area)))
    ero_ok = do_ero & (eroded.sum(dim=(1, 2, 3)) >= float(min_prompt_pixels))
    out = torch.where(dil_ok.view(bsz, 1, 1, 1), dilated, prompt_mask)
    out = torch.where(ero_ok.view(bsz, 1, 1, 1), eroded, out)
    return out


def _apply_prompt_part_drop(
    prompt_mask: torch.Tensor,
    *,
    prob: float = 0.0,
    min_area_px: float = 512.0,
    min_out_pixels: float = 64.0,
    cut_frac_range: tuple[float, float] = (0.72, 0.88),
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Gen 6 (`R6-2`) tiny-guarded random outer-slice part-drop on `t=0` prompt mask ONLY.

    Strictly guarded by `src_area >= min_area_px` (`512 px`), guaranteeing 0% mutation on
    tiny masks (`fred`, `aot`, `4k_drones`, small `SA-V`). On larger objects, drops an
    outer `12-28%` slice along a random unit direction while preserving `>= min_out_pixels`
    and executing with strictly zero D2H synchronizations.
    """
    if prob <= 0.0:
        return prompt_mask
    bsz, _, h, w = prompt_mask.shape
    dev = prompt_mask.device
    src_area = prompt_mask.sum(dim=(1, 2, 3))
    do_drop = (torch.rand((bsz,), device=dev, generator=generator) < float(prob)) & (
        src_area >= float(min_area_px)
    )

    coord_key = (dev, h, w)
    coords = _SPATIAL_COORD_CACHE.get(coord_key)
    if coords is None:
        coords = (
            torch.arange(h, device=dev, dtype=torch.float32).view(1, 1, h),
            torch.arange(w, device=dev, dtype=torch.float32).view(1, 1, w),
        )
        _SPATIAL_COORD_CACHE[coord_key] = coords
    ys_1d, xs_1d = coords
    ys_2d = ys_1d.view(1, h, 1)
    xs_2d = xs_1d.view(1, 1, w)

    ang = torch.empty((bsz, 1, 1), device=dev).uniform_(0.0, 2.0 * math.pi, generator=generator)
    proj = xs_2d * torch.cos(ang) + ys_2d * torch.sin(ang)  # (B, H, W)
    fg = prompt_mask[:, 0] > 0.5
    p_min = torch.where(fg, proj, torch.full_like(proj, 1e9)).amin(dim=(-2, -1))
    p_max = torch.where(fg, proj, torch.full_like(proj, -1e9)).amax(dim=(-2, -1))

    c_lo, c_hi = float(cut_frac_range[0]), float(cut_frac_range[1])
    cut_frac = torch.empty((bsz,), device=dev).uniform_(c_lo, c_hi, generator=generator)
    p_cut = p_min + cut_frac * (p_max - p_min)
    keep_part = (proj <= p_cut.view(bsz, 1, 1)).unsqueeze(1).to(prompt_mask.dtype)
    dropped = prompt_mask * keep_part

    drop_ok = do_drop & (dropped.sum(dim=(1, 2, 3)) >= float(min_out_pixels))
    return torch.where(drop_ok.view(bsz, 1, 1, 1), dropped, prompt_mask)


def gpu_vos_augment(
    rgb_u8: torch.Tensor,
    masks_f32: torch.Tensor,
    valid_bool: torch.Tensor,
    ignore_bool: torch.Tensor | None = None,
    *,
    training: bool = True,
    dtype: torch.dtype = torch.bfloat16,
    hflip_prob: float = 0.5,
    affine_prob: float = 0.75,
    scale_range: tuple[float, float] = (0.80, 1.25),
    max_rotation_deg: float = 10.0,
    color_jitter_prob: float = 0.75,
    temporal_reverse_prob: float = 0.25,
    occ_aug_prob: float = 0.0,
    occ_aug_v2: bool = False,
    occ_aug_mode: str | None = None,
    occ_min_frames: int = 1,
    occ_max_frames: int = 3,
    copy_paste_prob: float = 0.0,
    hard_distractor_prob: float = 0.0,
    tiny_zoom_prob: float = 0.0,
    tiny_zoom_scale_range: tuple[float, float] = (0.35, 0.55),
    tiny_zoom_min_area_frac: float = 0.03,
    tiny_zoom_in_prob: float = 0.0,
    tiny_zoom_in_scale_range: tuple[float, float] = (1.35, 1.80),
    tiny_zoom_in_area_range: tuple[float, float] = (0.0002, 0.025),
    aniso_ar_prob: float = 0.0,
    aniso_ar_range: tuple[float, float] = (0.88, 1.14),
    anchor_swap_prob: float = 0.0,
    anchor_swap_monotonic: bool = True,
    temporal_stride_prob: float = 0.0,
    temporal_stride_v2: bool = False,
    frame_photo_drift_prob: float = 0.0,
    frame_blur_prob: float = 0.0,
    min_prompt_pixels: int = 8,
    target_hw: int | None = None,
    generator: torch.Generator | None = None,
    distractor_bool: torch.Tensor | None = None,
    return_distractor: bool = False,
) -> tuple[Any, ...]:
    """Consistent batched RGB+mask augmentations & ImageNet normalization on GPU (or CPU).

    100% branchless with zero CUDA D2H synchronizations. Supports a zero-ignore fast path
    (`ignore_bool=None` skips all ignore allocations & warps and returns `None`), plus
    optional pre-augmentation downsampling (`target_hw`) directly on `_copy_stream` and
    exact geometric/temporal tracking for optional same-video sibling `distractor_bool`.

    Inputs:
      - `rgb_u8`:      `(B, T, H, W, 3)` uint8 in `[0, 255]`
      - `masks_f32`:   `(B, T, H, W)` float32 in `{0, 1}`
      - `valid_bool`:  `(B, T)` bool
      - `ignore_bool`: `(B, T, H, W)` bool, or `None`
      - `distractor_bool`: optional `(B, T, H, W)` bool sibling distractor union, or `None`

    Returns:
      - `frames`:      `(B, T, 3, H_out, W_out)` normalized in `dtype`
      - `masks_out`:   `(B, T, 1, H_out, W_out)` float32 `{0, 1}` (guaranteed non-empty at `t = 0` when input is non-empty)
      - `valid_out`:   `(B, T)` bool
      - `ignore_out`:  `(B, T, 1, H_out, W_out)` bool, or `None` when `ignore_bool is None`
      - `distractor_out` (only when `return_distractor=True`): `(B, T, 1, H_out, W_out)` bool, or `None`
    """
    bsz, t_len, h, w, _ = rgb_u8.shape
    device = rgb_u8.device

    # Convert to (B, T, 3, H, W) float32 in [0, 1] for clean photometric/geometric ops
    frames = rgb_u8.permute(0, 1, 4, 2, 3).contiguous().to(dtype=torch.float32).mul_(1.0 / 255.0)
    masks = masks_f32.unsqueeze(2)  # (B, T, 1, H, W)
    ignore: torch.Tensor | None = (
        ignore_bool.unsqueeze(2).to(dtype=torch.float32) if ignore_bool is not None else None
    )
    distractor: torch.Tensor | None = (
        distractor_bool.unsqueeze(2).to(dtype=torch.float32) if distractor_bool is not None else None
    )
    valid = valid_bool

    # Optional pre-augmentation tiny-preserving resize directly on `_copy_stream` (1.78x-4.0x lower Stage-1 bandwidth!)
    if target_hw is not None and int(target_hw) > 0:
        th = int(target_hw)
        if th != h or th != w:
            orig_h = h
            frames = F.interpolate(
                frames.reshape(bsz * t_len, 3, h, w),
                size=(th, th),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ).reshape(bsz, t_len, 3, th, th)
            m4 = masks.reshape(bsz * t_len, 1, h, w)
            if h % th == 0 and w % th == 0:
                k = h // th
                m_avg = F.avg_pool2d(m4, kernel_size=k, stride=k)
                m_mx = F.max_pool2d(m4, kernel_size=k, stride=k)
            else:
                m_avg = F.interpolate(m4, size=(th, th), mode="area")
                m_mx = F.adaptive_max_pool2d(m4, (th, th))
            keep_avg = m_avg >= 0.25
            lost_target = (m_mx.amax(dim=(-2, -1), keepdim=True) > 0.5) & (
                keep_avg.sum(dim=(-2, -1), keepdim=True) < 0.5
            )
            masks = torch.where(lost_target, m_mx > 0.5, keep_avg).to(dtype=torch.float32).reshape(
                bsz, t_len, 1, th, th
            )
            if ignore is not None:
                i4 = ignore.reshape(bsz * t_len, 1, h, w)
                if h % th == 0 and w % th == 0:
                    k = h // th
                    ignore = (F.max_pool2d(i4, kernel_size=k, stride=k) > 0.5).to(dtype=torch.float32).reshape(
                        bsz, t_len, 1, th, th
                    )
                else:
                    ignore = (F.adaptive_max_pool2d(i4, (th, th)) > 0.5).to(dtype=torch.float32).reshape(
                        bsz, t_len, 1, th, th
                    )
            if distractor is not None:
                d4 = distractor.reshape(bsz * t_len, 1, h, w)
                if h % th == 0 and w % th == 0:
                    k = h // th
                    distractor = (F.max_pool2d(d4, kernel_size=k, stride=k) > 0.5).to(dtype=torch.float32).reshape(
                        bsz, t_len, 1, th, th
                    )
                else:
                    distractor = (F.adaptive_max_pool2d(d4, (th, th)) > 0.5).to(dtype=torch.float32).reshape(
                        bsz, t_len, 1, th, th
                    )
            h, w = th, th
            min_prompt_pixels = max(2, int(round(float(min_prompt_pixels) * (float(th) / max(1.0, float(orig_h))) ** 2)))

    if training:
        # 1a. Optional temporal reversal (ONLY on clips where frame T-1 is valid & >= min_prompt_pixels)
        if temporal_reverse_prob > 0.0 and t_len > 1:
            last_ok = valid[:, -1] & (masks[:, -1].sum(dim=(1, 2, 3)) >= min_prompt_pixels)
            rev_draw = torch.rand((bsz,), device=device, generator=generator) < temporal_reverse_prob
            do_rev = last_ok & rev_draw
            m5 = do_rev.view(bsz, 1, 1, 1, 1)
            m2 = do_rev.view(bsz, 1)
            frames = torch.where(m5, frames.flip(dims=(1,)), frames)
            masks = torch.where(m5, masks.flip(dims=(1,)), masks)
            valid = torch.where(m2, valid.flip(dims=(1,)), valid)
            if ignore is not None:
                ignore = torch.where(m5, ignore.flip(dims=(1,)), ignore)
            if distractor is not None:
                distractor = torch.where(m5, distractor.flip(dims=(1,)), distractor)

        # 1b. Optional Random-Anchor Swap (promote a valid visible t>=1 frame to t=0, order by |t - anchor|)
        if anchor_swap_prob > 0.0 and t_len > 2:
            frame_ok = valid & (masks.sum(dim=(2, 3, 4)) >= min_prompt_pixels)  # (B, T)
            cand_scores = torch.rand((bsz, t_len), device=device, generator=generator)
            cand_scores = torch.where(frame_ok, cand_scores, torch.full_like(cand_scores, -1.0))
            cand_scores[:, 0] = -2.0  # force candidate anchor from t >= 1
            best_score, anchor_t = cand_scores.max(dim=1)  # (B,)
            do_swap = (best_score >= 0.0) & (
                torch.rand((bsz,), device=device, generator=generator) < anchor_swap_prob
            )
            t_idx = torch.arange(t_len, device=device).view(1, t_len).expand(bsz, t_len)
            anc_b = anchor_t.view(bsz, 1)
            if anchor_swap_monotonic:
                # Gen 6 (`R6-2`) monotonic-branch fix: [anc..T-1, anc-1..0] or [anc..0, anc+1..T-1]
                # restores 87.8% |Δt|=1 adjacent motion coherence for Local4DCorr (0.00 ms!)
                go_fwd_first = torch.rand((bsz, 1), device=device, generator=generator) < 0.5
                key_fwd = torch.where(t_idx >= anc_b, t_idx - anc_b, t_len + (anc_b - 1 - t_idx))
                key_bwd = torch.where(t_idx <= anc_b, anc_b - t_idx, t_len + (t_idx - anc_b - 1))
                swap_perm = torch.where(go_fwd_first, key_fwd, key_bwd).argsort(dim=1)
            else:
                dist = (t_idx - anc_b).abs().to(torch.float32) + 0.1 * (t_idx < anc_b).to(torch.float32)
                swap_perm = dist.argsort(dim=1)  # swap_perm[:, 0] == anchor_t guaranteed
            perm = torch.where(do_swap.view(bsz, 1), swap_perm, t_idx)
            p5_rgb = perm.view(bsz, t_len, 1, 1, 1).expand(bsz, t_len, 3, h, w)
            p5_m = perm.view(bsz, t_len, 1, 1, 1).expand(bsz, t_len, 1, h, w)
            frames = frames.gather(1, p5_rgb)
            masks = masks.gather(1, p5_m)
            valid = valid.gather(1, perm)
            if ignore is not None:
                ignore = ignore.gather(1, p5_m)
            if distractor is not None:
                distractor = distractor.gather(1, p5_m)

        # 1c. Optional Temporal Stride: legacy 2x ping-pong OR Gen 6 (`R6-2`) 3-way jump mixture (preserving t=0)
        if temporal_stride_prob > 0.0 and t_len >= 4:
            do_stride = torch.rand((bsz,), device=device, generator=generator) < temporal_stride_prob
            pp_key = (device, t_len)
            if temporal_stride_v2:
                s2_tbl = _STRIDE_V2_PERM_CACHE.get(pp_key)
                if s2_tbl is None:
                    evens = list(range(0, t_len, 2))
                    last_odd = t_len - 1 if (t_len - 1) % 2 == 1 else t_len - 2
                    odds_desc = list(range(last_odd, 0, -2))
                    row0 = evens + odds_desc
                    jump = min(3, t_len - 2)
                    row1 = [0] + list(range(jump, t_len)) + list(range(1, jump))
                    mid = max(2, t_len // 2 - 1)
                    gap = min(2, t_len - mid - 1)
                    row2 = list(range(0, mid)) + list(range(mid + gap, t_len)) + list(range(mid, mid + gap))
                    s2_tbl = torch.tensor([row0, row1, row2], dtype=torch.long, device=device)
                    _STRIDE_V2_PERM_CACHE[pp_key] = s2_tbl
                u_s2 = torch.rand((bsz,), device=device, generator=generator)
                row_sel = torch.where(
                    u_s2 < 0.34,
                    torch.zeros((bsz,), dtype=torch.long, device=device),
                    torch.where(
                        u_s2 < 0.67,
                        torch.ones((bsz,), dtype=torch.long, device=device),
                        torch.full((bsz,), 2, dtype=torch.long, device=device),
                    ),
                )
                pp_perm = s2_tbl[row_sel]
            else:
                pp_base = _PINGPONG_PERM_CACHE.get(pp_key)
                if pp_base is None:
                    evens = list(range(0, t_len, 2))
                    last_odd = t_len - 1 if (t_len - 1) % 2 == 1 else t_len - 2
                    odds_desc = list(range(last_odd, 0, -2))
                    pp_base = torch.tensor(evens + odds_desc, dtype=torch.long, device=device).view(1, t_len)
                    _PINGPONG_PERM_CACHE[pp_key] = pp_base
                pp_perm = pp_base.expand(bsz, t_len)
            t_idx = torch.arange(t_len, device=device).view(1, t_len).expand(bsz, t_len)
            perm = torch.where(do_stride.view(bsz, 1), pp_perm, t_idx)
            p5_rgb = perm.view(bsz, t_len, 1, 1, 1).expand(bsz, t_len, 3, h, w)
            p5_m = perm.view(bsz, t_len, 1, 1, 1).expand(bsz, t_len, 1, h, w)
            frames = frames.gather(1, p5_rgb)
            masks = masks.gather(1, p5_m)
            valid = valid.gather(1, perm)
            if ignore is not None:
                ignore = ignore.gather(1, p5_m)
            if distractor is not None:
                distractor = distractor.gather(1, p5_m)

        # 2 & 3. Fused Horizontal Flip + Random Affine + Small-Object Zoom-Out + Gen 6 (`R6-3`) Tiny Zoom-In & Aniso AR
        if affine_prob > 0.0 or tiny_zoom_prob > 0.0 or tiny_zoom_in_prob > 0.0 or aniso_ar_prob > 0.0:
            if affine_prob > 0.0:
                do_aff = torch.rand((bsz,), device=device, generator=generator) < affine_prob
                s_lo, s_hi = scale_range
                scales = torch.empty((bsz,), device=device).uniform_(s_lo, s_hi, generator=generator)
                angles_rad = (
                    torch.empty((bsz,), device=device).uniform_(
                        -max_rotation_deg, max_rotation_deg, generator=generator
                    )
                    * (math.pi / 180.0)
                )
            else:
                do_aff = torch.zeros((bsz,), dtype=torch.bool, device=device)
                scales = torch.ones((bsz,), device=device)
                angles_rad = torch.zeros((bsz,), device=device)

            do_tiny = torch.zeros((bsz,), dtype=torch.bool, device=device)
            if tiny_zoom_prob > 0.0:
                m_area_frac = masks.mean(dim=(1, 2, 3, 4))  # (B,)
                do_tiny = (
                    torch.rand((bsz,), device=device, generator=generator) < tiny_zoom_prob
                ) & (m_area_frac >= float(tiny_zoom_min_area_frac))
                tz_lo, tz_hi = tiny_zoom_scale_range
                tiny_scales = torch.empty((bsz,), device=device).uniform_(tz_lo, tz_hi, generator=generator)
                scales = torch.where(do_tiny, tiny_scales, scales)
                do_aff = do_aff | do_tiny

            do_zoom_in = torch.zeros((bsz,), dtype=torch.bool, device=device)
            if tiny_zoom_in_prob > 0.0:
                m0_area_frac = masks[:, 0].mean(dim=(1, 2, 3))  # (B,)
                zi_a_lo, zi_a_hi = float(tiny_zoom_in_area_range[0]), float(tiny_zoom_in_area_range[1])
                do_zoom_in = (
                    (torch.rand((bsz,), device=device, generator=generator) < float(tiny_zoom_in_prob))
                    & (m0_area_frac >= zi_a_lo)
                    & (m0_area_frac <= zi_a_hi)
                    & (~do_tiny)
                )
                zi_lo, zi_hi = float(tiny_zoom_in_scale_range[0]), float(tiny_zoom_in_scale_range[1])
                zi_scales = torch.empty((bsz,), device=device).uniform_(zi_lo, zi_hi, generator=generator)
                scales = torch.where(do_zoom_in, zi_scales, scales)
                do_aff = do_aff | do_zoom_in

            if aniso_ar_prob > 0.0:
                do_ar = torch.rand((bsz,), device=device, generator=generator) < float(aniso_ar_prob)
                ar_lo, ar_hi = max(0.25, float(aniso_ar_range[0])), float(aniso_ar_range[1])
                log_ar = torch.empty((bsz,), device=device).uniform_(
                    math.log(ar_lo), math.log(ar_hi), generator=generator
                )
                sqrt_ar = torch.where(do_ar, torch.exp(0.5 * log_ar), torch.ones((bsz,), device=device))
                do_aff = do_aff | do_ar
            else:
                sqrt_ar = torch.ones((bsz,), device=device)

            inv_s = 1.0 / scales
            inv_sx = inv_s / sqrt_ar
            inv_sy = inv_s * sqrt_ar
            cos_r = torch.cos(angles_rad)
            sin_r = torch.sin(angles_rad)
            cos_ax = cos_r * inv_sx
            sin_ax = sin_r * inv_sx
            sin_ay = sin_r * inv_sy
            cos_ay = cos_r * inv_sy
            # Allow larger translation headroom when zooming out so tiny targets appear across the frame
            shift_cap = torch.where(inv_s > 1.0, torch.full_like(inv_s, 0.35), torch.full_like(inv_s, 0.18))
            max_shift = torch.minimum((1.0 - inv_s).abs(), shift_cap)
            tx = torch.empty((bsz,), device=device).uniform_(-1.0, 1.0, generator=generator) * max_shift
            ty = torch.empty((bsz,), device=device).uniform_(-1.0, 1.0, generator=generator) * max_shift

            if tiny_zoom_in_prob > 0.0:
                # Target-centered zoom-in around t=0 centroid clamped inside [-1, 1] (zero border artifacts!)
                coord_key_zi = (device, h, w)
                coords_zi = _SPATIAL_COORD_CACHE.get(coord_key_zi)
                if coords_zi is None:
                    coords_zi = (
                        torch.arange(h, device=device, dtype=torch.float32).view(1, 1, h),
                        torch.arange(w, device=device, dtype=torch.float32).view(1, 1, w),
                    )
                    _SPATIAL_COORD_CACHE[coord_key_zi] = coords_zi
                ys_zi, xs_zi = coords_zi
                m0_hw_zi = masks[:, 0, 0]  # (B, H, W)
                m0_mass_zi = m0_hw_zi.sum(dim=(-2, -1)).clamp(min=1.0)
                cy_px_zi = (m0_hw_zi.sum(dim=-1) * ys_zi.view(1, h)).sum(dim=-1) / m0_mass_zi
                cx_px_zi = (m0_hw_zi.sum(dim=-2) * xs_zi.view(1, w)).sum(dim=-1) / m0_mass_zi
                cx_norm_zi = (cx_px_zi + 0.5) * (2.0 / float(w)) - 1.0
                cy_norm_zi = (cy_px_zi + 0.5) * (2.0 / float(h)) - 1.0
                lim_x_zi = (1.0 - inv_sx).clamp(min=0.0)
                lim_y_zi = (1.0 - inv_sy).clamp(min=0.0)
                jx_zi = torch.empty((bsz,), device=device).uniform_(-0.10, 0.10, generator=generator)
                jy_zi = torch.empty((bsz,), device=device).uniform_(-0.10, 0.10, generator=generator)
                tx_zi = (cx_norm_zi + jx_zi).clamp(-lim_x_zi, lim_x_zi)
                ty_zi = (cy_norm_zi + jy_zi).clamp(-lim_y_zi, lim_y_zi)
                tx = torch.where(do_zoom_in, tx_zi, tx)
                ty = torch.where(do_zoom_in, ty_zi, ty)

            eye_c = torch.ones((bsz,), device=device)
            eye_z = torch.zeros((bsz,), device=device)
            cos_ax = torch.where(do_aff, cos_ax, eye_c)
            sin_ax = torch.where(do_aff, sin_ax, eye_z)
            sin_ay = torch.where(do_aff, sin_ay, eye_z)
            cos_ay = torch.where(do_aff, cos_ay, eye_c)
            tx = torch.where(do_aff, tx, eye_z)
            ty = torch.where(do_aff, ty, eye_z)

            # Fold horizontal flip directly into affine theta (keeps target-centered tx exact under flip!)
            if hflip_prob > 0.0:
                do_flip = torch.rand((bsz,), device=device, generator=generator) < hflip_prob
                flip_sign = torch.where(do_flip, torch.full((bsz,), -1.0, device=device), eye_c)
            else:
                do_flip = torch.zeros((bsz,), dtype=torch.bool, device=device)
                flip_sign = eye_c

            tx_eff = torch.where(do_zoom_in, tx, flip_sign * tx)
            theta = torch.stack(
                [
                    torch.stack([flip_sign * cos_ax, -sin_ax, tx_eff], dim=-1),
                    torch.stack([flip_sign * sin_ay, cos_ay, ty], dim=-1),
                ],
                dim=1,
            )  # (B, 2, 3)

            grid_base = F.affine_grid(theta, size=(bsz, 1, h, w), align_corners=False)  # (B, H, W, 2)
            m0_warped = F.grid_sample(
                masks[:, 0], grid_base, mode="nearest", padding_mode="zeros", align_corners=False
            )
            keep_warp = (do_aff | do_flip) & (m0_warped.sum(dim=(1, 2, 3)) >= min_prompt_pixels)
            grid_bt = grid_base.unsqueeze(1).expand(bsz, t_len, h, w, 2).reshape(bsz * t_len, h, w, 2)
            f_warped = F.grid_sample(
                frames.reshape(bsz * t_len, 3, h, w),
                grid_bt,
                mode="bilinear",
                padding_mode="reflection",
                align_corners=False,
            ).reshape(bsz, t_len, 3, h, w)
            m_warped = F.grid_sample(
                masks.reshape(bsz * t_len, 1, h, w),
                grid_bt,
                mode="nearest",
                padding_mode="zeros",
                align_corners=False,
            ).reshape(bsz, t_len, 1, h, w)
            k5 = keep_warp.view(bsz, 1, 1, 1, 1)
            frames = torch.where(k5, f_warped, frames)
            masks = torch.where(k5, m_warped, masks)
            if ignore is not None:
                i_warped = F.grid_sample(
                    ignore.reshape(bsz * t_len, 1, h, w),
                    grid_bt,
                    mode="nearest",
                    padding_mode="zeros",
                    align_corners=False,
                ).reshape(bsz, t_len, 1, h, w)
                ignore = torch.where(k5, i_warped, ignore)
            if distractor is not None:
                d_warped = F.grid_sample(
                    distractor.reshape(bsz * t_len, 1, h, w),
                    grid_bt,
                    mode="nearest",
                    padding_mode="zeros",
                    align_corners=False,
                ).reshape(bsz, t_len, 1, h, w)
                distractor = torch.where(k5, d_warped, distractor)
        elif hflip_prob > 0.0:
            do_flip = torch.rand((bsz,), device=device, generator=generator) < hflip_prob
            m5 = do_flip.view(bsz, 1, 1, 1, 1)
            frames = torch.where(m5, frames.flip(dims=(-1,)), frames)
            masks = torch.where(m5, masks.flip(dims=(-1,)), masks)
            if ignore is not None:
                ignore = torch.where(m5, ignore.flip(dims=(-1,)), ignore)
            if distractor is not None:
                distractor = torch.where(m5, distractor.flip(dims=(-1,)), distractor)

        # 4. Optional Same-Batch Dynamic Copy-Paste Distractors (donor (b+1)%B; t=0 prompt strictly untouched!)
        if copy_paste_prob > 0.0 and bsz > 1:
            do_cp = torch.rand((bsz,), device=device, generator=generator) < copy_paste_prob
            donor_f = torch.roll(frames, shifts=-1, dims=0)
            donor_m = torch.roll(masks, shifts=-1, dims=0)

            s_cp = torch.empty((bsz,), device=device).uniform_(0.75, 1.15, generator=generator)
            inv_s_cp = 1.0 / s_cp
            tx_cp = torch.empty((bsz,), device=device).uniform_(-0.45, 0.45, generator=generator)
            ty_cp = torch.empty((bsz,), device=device).uniform_(-0.45, 0.45, generator=generator)
            z_cp = torch.zeros((bsz,), device=device)
            theta_cp = torch.stack(
                [
                    torch.stack([inv_s_cp, z_cp, tx_cp], dim=-1),
                    torch.stack([z_cp, inv_s_cp, ty_cp], dim=-1),
                ],
                dim=1,
            )
            grid_cp = F.affine_grid(theta_cp, size=(bsz, 1, h, w), align_corners=False)
            grid_cp_bt = grid_cp.unsqueeze(1).expand(bsz, t_len, h, w, 2).reshape(bsz * t_len, h, w, 2)
            d_f = F.grid_sample(
                donor_f.reshape(bsz * t_len, 3, h, w),
                grid_cp_bt,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            ).reshape(bsz, t_len, 3, h, w)
            d_m = F.grid_sample(
                donor_m.reshape(bsz * t_len, 1, h, w),
                grid_cp_bt,
                mode="nearest",
                padding_mode="zeros",
                align_corners=False,
            ).reshape(bsz, t_len, 1, h, w)

            # Never overlap t=0 target prompt (include 1px halo so 3x3 feathered alpha never touches t=0 target)
            t0_guard = F.max_pool2d(masks[:, 0], kernel_size=3, stride=1, padding=1).unsqueeze(1)
            d_m_t0 = d_m[:, :1] * (1.0 - t0_guard)
            d_m_clean = torch.cat([d_m_t0, d_m[:, 1:]], dim=1) if t_len > 1 else d_m_t0
            alpha_cp = F.avg_pool2d(
                d_m_clean.reshape(bsz * t_len, 1, h, w), kernel_size=3, stride=1, padding=1
            ).reshape(bsz, t_len, 1, h, w)

            f_cp = frames * (1.0 - alpha_cp) + d_f * alpha_cp
            # On t >= 1, moving distractor passing over target naturally subtracts occluded target pixels; t=0 exact!
            if t_len > 1:
                m_cp = torch.cat([masks[:, :1], masks[:, 1:] * (1.0 - d_m_clean[:, 1:])], dim=1)
            else:
                m_cp = masks

            cp5 = do_cp.view(bsz, 1, 1, 1, 1)
            frames = torch.where(cp5, f_cp, frames)
            masks = torch.where(cp5, m_cp, masks)
            if ignore is not None:
                ignore = torch.where(cp5, ignore * (1.0 - d_m_clean), ignore)
            if distractor is not None:
                distractor = torch.where(cp5, distractor * (1.0 - d_m_clean), distractor)

        # 4b. Gen 5 (`R5-2`) Self-Clone ("Evil Twin") Hard Distractor Copy-Paste (t=0 mask strictly invariant!)
        if hard_distractor_prob > 0.0:
            do_twin = torch.rand((bsz,), device=device, generator=generator) < hard_distractor_prob
            theta_ang = torch.empty((bsz,), device=device).uniform_(0.0, 2.0 * math.pi, generator=generator)
            rad_tw = torch.empty((bsz,), device=device).uniform_(0.20, 0.42, generator=generator)
            tx0_tw = rad_tw * torch.cos(theta_ang)
            ty0_tw = rad_tw * torch.sin(theta_ang)
            vx_tw = torch.empty((bsz,), device=device).uniform_(-0.06, 0.06, generator=generator)
            vy_tw = torch.empty((bsz,), device=device).uniform_(-0.06, 0.06, generator=generator)
            s_tw = torch.empty((bsz,), device=device).uniform_(0.85, 1.15, generator=generator)
            inv_s_tw = 1.0 / s_tw
            flip_tw = torch.where(
                torch.rand((bsz,), device=device, generator=generator) < 0.5,
                torch.full((bsz,), -1.0, device=device),
                torch.ones((bsz,), device=device),
            )
            if t_len > 1:
                t_frac = torch.linspace(0.0, 1.0, t_len, device=device, dtype=torch.float32).view(1, t_len)
            else:
                t_frac = torch.zeros((1, 1), device=device, dtype=torch.float32)
            tx_tw_bt = (tx0_tw.view(bsz, 1) + vx_tw.view(bsz, 1) * t_frac).reshape(bsz * t_len)
            ty_tw_bt = (ty0_tw.view(bsz, 1) + vy_tw.view(bsz, 1) * t_frac).reshape(bsz * t_len)
            ax_tw_bt = (flip_tw * inv_s_tw).view(bsz, 1).expand(bsz, t_len).reshape(bsz * t_len)
            ay_tw_bt = inv_s_tw.view(bsz, 1).expand(bsz, t_len).reshape(bsz * t_len)
            z_tw_bt = torch.zeros((bsz * t_len,), device=device)
            theta_tw = torch.stack(
                [
                    torch.stack([ax_tw_bt, z_tw_bt, tx_tw_bt], dim=-1),
                    torch.stack([z_tw_bt, ay_tw_bt, ty_tw_bt], dim=-1),
                ],
                dim=1,
            )  # (B*T, 2, 3)
            grid_tw = F.affine_grid(theta_tw, size=(bsz * t_len, 1, h, w), align_corners=False)
            twin_f = F.grid_sample(
                frames.reshape(bsz * t_len, 3, h, w),
                grid_tw,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            ).reshape(bsz, t_len, 3, h, w)
            twin_m = F.grid_sample(
                masks.reshape(bsz * t_len, 1, h, w),
                grid_tw,
                mode="nearest",
                padding_mode="zeros",
                align_corners=False,
            ).reshape(bsz, t_len, 1, h, w)

            # Mild per-channel sibling appearance jitter (0.90..1.10)
            gain_tw = torch.empty((bsz, 1, 3, 1, 1), device=device).uniform_(0.90, 1.10, generator=generator)
            twin_f = (twin_f * gain_tw).clamp_(0.0, 1.0)

            # 50% Mode A (co-moving static-start twin at t=0..T-1) / 50% Mode B (pop-in twin on t>=1 only)
            is_popin = torch.rand((bsz,), device=device, generator=generator) < 0.5
            t0_guard_tw = F.max_pool2d(masks[:, 0], kernel_size=3, stride=1, padding=1).unsqueeze(1)
            twin_m_t0_a = twin_m[:, :1] * (1.0 - t0_guard_tw)
            twin_m_t0 = torch.where(is_popin.view(bsz, 1, 1, 1, 1), torch.zeros_like(twin_m_t0_a), twin_m_t0_a)
            twin_m_clean = torch.cat([twin_m_t0, twin_m[:, 1:]], dim=1) if t_len > 1 else twin_m_t0
            alpha_tw = F.avg_pool2d(
                twin_m_clean.reshape(bsz * t_len, 1, h, w), kernel_size=3, stride=1, padding=1
            ).reshape(bsz, t_len, 1, h, w)

            f_tw = frames * (1.0 - alpha_tw) + twin_f * alpha_tw
            if t_len > 1:
                m_tw = torch.cat([masks[:, :1], masks[:, 1:] * (1.0 - twin_m_clean[:, 1:])], dim=1)
            else:
                m_tw = masks
            tw5 = do_twin.view(bsz, 1, 1, 1, 1)
            frames = torch.where(tw5, f_tw, frames)
            masks = torch.where(tw5, m_tw, masks)
            if ignore is not None:
                ignore = torch.where(tw5, ignore * (1.0 - twin_m_clean), ignore)
            if distractor is not None:
                distractor = torch.where(tw5, distractor * (1.0 - twin_m_clean), distractor)

        # 5. Optional Synthetic Occlusion & Reappearance (legacy box mode OR Gen 5 `R5-1` 3-way realistic occlusion)
        use_occ_v2 = bool(occ_aug_v2) or (
            occ_aug_mode is not None and str(occ_aug_mode).strip().lower() in ("v2", "v2_3way", "3way")
        )
        if occ_aug_prob > 0.0 and t_len > 1:
            do_occ_clip = torch.rand((bsz,), device=device, generator=generator) < occ_aug_prob
            k_lo = max(1, min(int(occ_min_frames), t_len - 1))
            k_hi = max(k_lo, min(int(occ_max_frames), t_len - 1))
            k_run = torch.randint(k_lo, k_hi + 1, (bsz, 1), device=device, generator=generator)
            max_start = (t_len - k_run).clamp(min=1)
            u_start = torch.rand((bsz, 1), device=device, generator=generator)
            t_start = 1 + (u_start * max_start.to(torch.float32)).floor().to(torch.long)
            t_grid = torch.arange(t_len, device=device).view(1, t_len)
            occ_frame_mask = (
                do_occ_clip.view(bsz, 1)
                & (t_grid >= t_start)
                & (t_grid < (t_start + k_run))
                & (t_grid >= 1)
            )  # (B, T) bool; t=0 is mathematically guaranteed False

            # Vectorized per-(B, T) target bbox using amax/amin (zero D2H syncs, device-cached coords!)
            m_hw = masks[:, :, 0]
            row_has = m_hw.amax(dim=-1) > 0.5  # (B, T, H)
            col_has = m_hw.amax(dim=-2) > 0.5  # (B, T, W)
            coord_key = (device, h, w)
            coords = _SPATIAL_COORD_CACHE.get(coord_key)
            if coords is None:
                coords = (
                    torch.arange(h, device=device, dtype=torch.float32).view(1, 1, h),
                    torch.arange(w, device=device, dtype=torch.float32).view(1, 1, w),
                )
                _SPATIAL_COORD_CACHE[coord_key] = coords
            ys, xs = coords
            y_min = torch.where(row_has, ys, torch.full_like(ys, float(h))).amin(dim=-1)
            y_max = torch.where(row_has, ys, torch.full_like(ys, -1.0)).amax(dim=-1)
            x_min = torch.where(col_has, xs, torch.full_like(xs, float(w))).amin(dim=-1)
            x_max = torch.where(col_has, xs, torch.full_like(xs, -1.0)).amax(dim=-1)

            bh = (y_max - y_min + 1.0).clamp(min=16.0)
            bw = (x_max - x_min + 1.0).clamp(min=16.0)
            m_top = torch.empty((bsz, t_len), device=device).uniform_(0.15, 0.40, generator=generator) * bh + 6.0
            m_bot = torch.empty((bsz, t_len), device=device).uniform_(0.15, 0.40, generator=generator) * bh + 6.0
            m_lft = torch.empty((bsz, t_len), device=device).uniform_(0.15, 0.40, generator=generator) * bw + 6.0
            m_rgt = torch.empty((bsz, t_len), device=device).uniform_(0.15, 0.40, generator=generator) * bw + 6.0
            y0 = (y_min - m_top).clamp(0.0, float(h - 1))
            y1 = (y_max + m_bot).clamp(0.0, float(h - 1))
            x0 = (x_min - m_lft).clamp(0.0, float(w - 1))
            x1 = (x_max + m_rgt).clamp(0.0, float(w - 1))

            in_y = (ys.view(1, 1, h, 1) >= y0.view(bsz, t_len, 1, 1)) & (
                ys.view(1, 1, h, 1) <= y1.view(bsz, t_len, 1, 1)
            )
            in_x = (xs.view(1, 1, 1, w) >= x0.view(bsz, t_len, 1, 1)) & (
                xs.view(1, 1, 1, w) <= x1.view(bsz, t_len, 1, 1)
            )
            has_fg = (y_max >= y_min).view(bsz, t_len, 1, 1)
            patch_mask = (in_y & in_x & has_fg).to(torch.float32).unsqueeze(2)  # (B, T, 1, H, W)
            # 2px feathered edge (5x5 avg_pool2d); >= 6px bbox margin ensures alpha_occ == 1.0 over 100% of target!
            alpha_occ = F.avg_pool2d(
                patch_mask.reshape(bsz * t_len, 1, h, w), kernel_size=5, stride=1, padding=2
            ).reshape(bsz, t_len, 1, h, w)

            if bsz > 1:
                donor_rgb = torch.roll(frames, shifts=-1, dims=0).flip(dims=(-2, -1))
            else:
                donor_rgb = frames.flip(dims=(-2, -1))

            occ5 = occ_frame_mask.view(bsz, t_len, 1, 1, 1)
            if not use_occ_v2:
                f_occ = frames * (1.0 - alpha_occ) + donor_rgb * alpha_occ
                frames = torch.where(occ5, f_occ, frames)
                masks = torch.where(occ5, torch.zeros_like(masks), masks)
                if ignore is not None:
                    ignore = torch.where(occ5, torch.zeros_like(ignore), ignore)
                if distractor is not None:
                    distractor = torch.where(occ5, torch.zeros_like(distractor), distractor)
            else:
                # Gen 5 (`R5-1`) 3-Way Branchless Realistic Occlusion:
                #   Mode 1 (40%): Real-shape sweeping donor occluder (partial -> full -> partial reappearance)
                #   Mode 2 (35%): 50% full-frame cut-away / 50% out-of-FOV translation pan
                #   Mode 3 (25%): Scene-consistent local feathered patch (50% shifted same-clip bg / 50% donor)
                mode_u = torch.rand((bsz,), device=device, generator=generator)
                is_m1 = (mode_u < 0.40).view(bsz, 1, 1, 1, 1)
                is_m2 = ((mode_u >= 0.40) & (mode_u < 0.75)).view(bsz, 1, 1, 1, 1)

                # --- Mode 1: Real-shape sweeping donor occluder ---
                if bsz > 1:
                    d_raw_f = torch.roll(frames, shifts=-1, dims=0)
                    d_raw_m = torch.roll(masks, shifts=-1, dims=0)
                else:
                    d_raw_f = frames.flip(dims=(-2, -1))
                    d_raw_m = masks.flip(dims=(-2, -1))
                # If donor frame t happens to be empty, fall back cleanly to donor's guaranteed non-empty t=0 frame
                d_has_t = (d_raw_m.sum(dim=(2, 3, 4)) > 0.5).view(bsz, t_len, 1, 1, 1)
                d_eff_f = torch.where(d_has_t, d_raw_f, d_raw_f[:, :1].expand_as(d_raw_f))
                d_eff_m = torch.where(d_has_t, d_raw_m, d_raw_m[:, :1].expand_as(d_raw_m))

                dm_hw = d_eff_m[:, :, 0]
                d_row = dm_hw.amax(dim=-1) > 0.5
                d_col = dm_hw.amax(dim=-2) > 0.5
                dy_min = torch.where(d_row, ys, torch.full_like(ys, float(h))).amin(dim=-1)
                dy_max = torch.where(d_row, ys, torch.full_like(ys, -1.0)).amax(dim=-1)
                dx_min = torch.where(d_col, xs, torch.full_like(xs, float(w))).amin(dim=-1)
                dx_max = torch.where(d_col, xs, torch.full_like(xs, -1.0)).amax(dim=-1)
                dbh = (dy_max - dy_min + 1.0).clamp(min=16.0)
                dbw = (dx_max - dx_min + 1.0).clamp(min=16.0)

                # Target & donor centers in normalized [-1, 1] grid coordinates
                has_fg_bt = y_max >= y_min
                cy_t = torch.where(has_fg_bt, 0.5 * (y_min + y_max), torch.full_like(y_min, 0.5 * float(h - 1)))
                cx_t = torch.where(has_fg_bt, 0.5 * (x_min + x_max), torch.full_like(x_min, 0.5 * float(w - 1)))
                d_ok_bt = dy_max >= dy_min
                cy_d = torch.where(d_ok_bt, 0.5 * (dy_min + dy_max), torch.full_like(dy_min, 0.5 * float(h - 1)))
                cx_d = torch.where(d_ok_bt, 0.5 * (dx_min + dx_max), torch.full_like(dx_min, 0.5 * float(w - 1)))

                inv_wm1 = 2.0 / max(1.0, float(w - 1))
                inv_hm1 = 2.0 / max(1.0, float(h - 1))
                nx_t = cx_t * inv_wm1 - 1.0
                ny_t = cy_t * inv_hm1 - 1.0
                nx_d = cx_d * inv_wm1 - 1.0
                ny_d = cy_d * inv_hm1 - 1.0

                tgt_mult = torch.empty((bsz, 1), device=device).uniform_(1.15, 1.85, generator=generator)
                s_m1 = torch.maximum((bw * tgt_mult) / dbw, (bh * tgt_mult) / dbh).clamp(0.5, 2.5)
                inv_s_m1 = 1.0 / s_m1

                t_mid = t_start.to(torch.float32) + 0.5 * (k_run.to(torch.float32) - 1.0)
                sw_denom = (0.5 * k_run.to(torch.float32)).clamp(min=1.0)
                sw_prog = ((t_grid.to(torch.float32) - t_mid) / sw_denom).clamp(-1.0, 1.0)
                ang_sw = torch.empty((bsz, 1), device=device).uniform_(0.0, 2.0 * math.pi, generator=generator)
                max_side_n = torch.maximum(bh / float(h), bw / float(w)) * 2.0
                des_x = nx_t + torch.cos(ang_sw) * sw_prog * 0.55 * max_side_n
                des_y = ny_t + torch.sin(ang_sw) * sw_prog * 0.55 * max_side_n

                tx_m1 = (nx_d - inv_s_m1 * des_x).reshape(bsz * t_len)
                ty_m1 = (ny_d - inv_s_m1 * des_y).reshape(bsz * t_len)
                sc_m1 = inv_s_m1.reshape(bsz * t_len)
                z_m1 = torch.zeros((bsz * t_len,), device=device)
                theta_m1 = torch.stack(
                    [
                        torch.stack([sc_m1, z_m1, tx_m1], dim=-1),
                        torch.stack([z_m1, sc_m1, ty_m1], dim=-1),
                    ],
                    dim=1,
                )
                grid_m1 = F.affine_grid(theta_m1, size=(bsz * t_len, 1, h, w), align_corners=False)
                df_m1 = F.grid_sample(
                    d_eff_f.reshape(bsz * t_len, 3, h, w),
                    grid_m1,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=False,
                ).reshape(bsz, t_len, 3, h, w)
                dm_m1 = F.grid_sample(
                    d_eff_m.reshape(bsz * t_len, 1, h, w),
                    grid_m1,
                    mode="nearest",
                    padding_mode="zeros",
                    align_corners=False,
                ).reshape(bsz, t_len, 1, h, w)
                alpha_m1 = F.avg_pool2d(
                    dm_m1.reshape(bsz * t_len, 1, h, w), kernel_size=3, stride=1, padding=1
                ).reshape(bsz, t_len, 1, h, w)
                f_m1 = frames * (1.0 - alpha_m1) + df_m1 * alpha_m1
                m_m1 = masks * (1.0 - dm_m1)

                # --- Mode 2: 50% Full-Frame Cut-Away / 50% Out-of-FOV Translation Pan ---
                is_pan = (torch.rand((bsz,), device=device, generator=generator) < 0.5).view(bsz, 1, 1, 1, 1)
                f_cut = d_raw_f
                m_cut = torch.zeros_like(masks)

                pan_mx = torch.empty((bsz, 1), device=device).uniform_(0.65, 0.95, generator=generator)
                pan_my = torch.empty((bsz, 1), device=device).uniform_(0.65, 0.95, generator=generator)
                # Pan target directly toward its nearest border so 0.65..0.95 shift exits FOV cleanly
                pan_tx = torch.where(nx_t >= 0.0, -pan_mx, pan_mx).reshape(bsz * t_len)
                pan_ty = torch.where(ny_t >= 0.0, -pan_my, pan_my).reshape(bsz * t_len)
                one_bt = torch.ones((bsz * t_len,), device=device)
                theta_pan = torch.stack(
                    [
                        torch.stack([one_bt, z_m1, pan_tx], dim=-1),
                        torch.stack([z_m1, one_bt, pan_ty], dim=-1),
                    ],
                    dim=1,
                )
                grid_pan = F.affine_grid(theta_pan, size=(bsz * t_len, 1, h, w), align_corners=False)
                f_pan = F.grid_sample(
                    frames.reshape(bsz * t_len, 3, h, w),
                    grid_pan,
                    mode="bilinear",
                    padding_mode="reflection",
                    align_corners=False,
                ).reshape(bsz, t_len, 3, h, w)
                m_pan = F.grid_sample(
                    masks.reshape(bsz * t_len, 1, h, w),
                    grid_pan,
                    mode="nearest",
                    padding_mode="zeros",
                    align_corners=False,
                ).reshape(bsz, t_len, 1, h, w)
                f_m2 = torch.where(is_pan, f_pan, f_cut)
                m_m2 = torch.where(is_pan, m_pan, m_cut)

                # --- Mode 3: Scene-Consistent Local Patch Occluder (50% same-clip shifted bg / 50% donor) ---
                use_same_bg = (torch.rand((bsz,), device=device, generator=generator) < 0.5).view(bsz, 1, 1, 1, 1)
                same_bg = frames.roll(shifts=(max(1, h // 3), max(1, w // 3)), dims=(-2, -1))
                patch_src = torch.where(use_same_bg, same_bg, donor_rgb)
                f_m3 = frames * (1.0 - alpha_occ) + patch_src * alpha_occ
                m_m3 = torch.zeros_like(masks)

                f_occ_v2 = torch.where(is_m1, f_m1, torch.where(is_m2, f_m2, f_m3))
                m_occ_v2 = torch.where(is_m1, m_m1, torch.where(is_m2, m_m2, m_m3))
                frames = torch.where(occ5, f_occ_v2, frames)
                masks = torch.where(occ5, m_occ_v2, masks)
                if ignore is not None:
                    ign_m1 = ignore * (1.0 - dm_m1)
                    ign_pan = F.grid_sample(
                        ignore.reshape(bsz * t_len, 1, h, w),
                        grid_pan,
                        mode="nearest",
                        padding_mode="zeros",
                        align_corners=False,
                    ).reshape(bsz, t_len, 1, h, w)
                    ign_m2 = torch.where(is_pan, ign_pan, torch.zeros_like(ignore))
                    ign_v2 = torch.where(is_m1, ign_m1, torch.where(is_m2, ign_m2, torch.zeros_like(ignore)))
                    ignore = torch.where(occ5, ign_v2, ignore)
                if distractor is not None:
                    dist_m1 = distractor * (1.0 - dm_m1)
                    dist_pan = F.grid_sample(
                        distractor.reshape(bsz * t_len, 1, h, w),
                        grid_pan,
                        mode="nearest",
                        padding_mode="zeros",
                        align_corners=False,
                    ).reshape(bsz, t_len, 1, h, w)
                    dist_m2 = torch.where(is_pan, dist_pan, torch.zeros_like(distractor))
                    dist_v2 = torch.where(is_m1, dist_m1, torch.where(is_m2, dist_m2, torch.zeros_like(distractor)))
                    distractor = torch.where(occ5, dist_v2, distractor)

        # 6. RGB-only photometric color jitter (branchless, clip-consistent brightness/contrast/sat + mild drift)
        if color_jitter_prob > 0.0:
            do_cj = torch.rand((bsz,), device=device, generator=generator) < color_jitter_prob
            bri = torch.empty((bsz, 1, 1, 1, 1), device=device).uniform_(0.80, 1.20, generator=generator)
            con = torch.empty((bsz, 1, 1, 1, 1), device=device).uniform_(0.80, 1.20, generator=generator)
            sat = torch.empty((bsz, 1, 1, 1, 1), device=device).uniform_(0.75, 1.25, generator=generator)
            drift = torch.empty((bsz, t_len, 1, 1, 1), device=device).uniform_(0.95, 1.05, generator=generator)

            cj_f = frames * bri * drift
            mean_f = cj_f.mean(dim=(-2, -1), keepdim=True)
            cj_f = (cj_f - mean_f) * con + mean_f
            gray = (
                0.2989 * cj_f[:, :, 0:1] + 0.5870 * cj_f[:, :, 1:2] + 0.1140 * cj_f[:, :, 2:3]
            )
            cj_f = (cj_f - gray) * sat + gray
            cj_f = cj_f.clamp_(0.0, 1.0)
            frames = torch.where(do_cj.view(bsz, 1, 1, 1, 1), cj_f, frames)

        # 6b. Gen 5 (`R5-4`) Per-Frame t>=1 Illumination/Contrast Drift & Mild Motion/Gaussian Blur (t=0 untouched!)
        if frame_photo_drift_prob > 0.0 and t_len > 1:
            do_pfd = torch.rand((bsz,), device=device, generator=generator) < frame_photo_drift_prob
            g_rgb = torch.empty((bsz, t_len, 3, 1, 1), device=device).uniform_(0.92, 1.08, generator=generator)
            c_fr = torch.empty((bsz, t_len, 1, 1, 1), device=device).uniform_(0.90, 1.10, generator=generator)
            is_prop_t = torch.arange(t_len, device=device).view(1, t_len, 1, 1, 1) >= 1
            f_pfd = frames * g_rgb
            m_pfd = f_pfd.mean(dim=(-2, -1), keepdim=True)
            f_pfd = ((f_pfd - m_pfd) * c_fr + m_pfd).clamp_(0.0, 1.0)
            frames = torch.where(do_pfd.view(bsz, 1, 1, 1, 1) & is_prop_t, f_pfd, frames)

        if frame_blur_prob > 0.0 and t_len > 1:
            do_bl = torch.rand((bsz,), device=device, generator=generator) < frame_blur_prob
            max_k_bl = min(3, t_len - 1)
            k_bl = torch.randint(1, max_k_bl + 1, (bsz, 1), device=device, generator=generator)
            bl_scores = torch.rand((bsz, t_len), device=device, generator=generator)
            bl_scores[:, 0] = -1.0  # t=0 prompt frame is strictly never blurred
            bl_ranks = bl_scores.argsort(dim=1, descending=True).argsort(dim=1)
            t_idx_bl = torch.arange(t_len, device=device).view(1, t_len)
            bl_frame_mask = do_bl.view(bsz, 1) & (bl_ranks < k_bl) & (t_idx_bl >= 1)
            f_blur = F.avg_pool2d(
                frames.reshape(bsz * t_len, 3, h, w), kernel_size=3, stride=1, padding=1
            ).reshape(bsz, t_len, 3, h, w)
            frames = torch.where(bl_frame_mask.view(bsz, t_len, 1, 1, 1), f_blur, frames)

    # ImageNet normalization (device-cached mean/std -> zero per-step H2D alloc) and cast to target dtype
    norm = _IMAGENET_NORM_CACHE.get(device)
    if norm is None:
        mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 1, 3, 1, 1)
        norm = (mean, std)
        _IMAGENET_NORM_CACHE[device] = norm
    mean, std = norm
    frames = ((frames - mean) / std).to(dtype=dtype)
    ignore_out = (ignore > 0.5) if ignore is not None else None
    if return_distractor:
        distractor_out = (distractor > 0.5) if distractor is not None else None
        return frames, masks, valid, ignore_out, distractor_out
    return frames, masks, valid, ignore_out


# ---------------------------------------------------------------------------
# Distributed Rank-Sharded Training Loader & Async GPU Prefetcher
# ---------------------------------------------------------------------------

# Gen 4 (`#358` / `docs/gen4_recipe_spec.md` §3 #4): hard/tail domains boosted 2.0x over temp:0.75
V4_BALANCED_HARD_DOMAINS: frozenset[str] = frozenset(
    {
        "mosev2",
        "lvos_v2",
        "dancetrack",
        "synth_prototype_100",
        "youtube_ugc_4k",
        "xsvid_v2",
        "davis2017",
        "ua_detrac",
        "imageomics_4k_drones",
        "aot",
        "fred",
    }
)


def compute_v4_balanced_hard_weights(
    dataset_counts: dict[str, int],
    *,
    alpha: float = 0.75,
    hard_boost: float = 2.0,
    hard_domains: frozenset[str] | set[str] = V4_BALANCED_HARD_DOMAINS,
    sav_floor: float = 0.28,
    max_repeats: float = 5.0,
    ref_budget_clips: float = 100_000.0,
) -> dict[str, float]:
    """Compute Gen 4 `v4_balanced_hard` per-domain sampling probabilities (`sum == 1.0`).

    Implements `docs/gen4_recipe_spec.md` §3 #4:
      1. Base temperature weights `w_d = N_d^alpha * (hard_boost if d in hard_domains else 1.0)`.
      2. Repeat cap `p_d <= max_repeats * N_d / ref_budget_clips` (active whenever feasible,
         i.e. `sum(caps) > 1.0`, enforcing `<= 5.0x` repeats over `100k` clips on `train_v4`).
      3. `sav >= sav_floor` (`0.28`) anchor floor whenever `"sav"` is present.
    Exact KKT active-set projection (upper caps locked first, then lower floor) guarantees
    every bound is satisfied simultaneously with `sum(p) == 1.0`.
    """
    pos = {str(k): int(v) for k, v in dataset_counts.items() if int(v) > 0}
    if not pos:
        return {}

    w = {
        k: (float(n) ** float(alpha)) * (float(hard_boost) if k in hard_domains else 1.0)
        for k, n in pos.items()
    }
    caps = {
        k: (float(max_repeats) * float(n) / float(ref_budget_clips))
        for k, n in pos.items()
    }
    apply_cap = (max_repeats > 0.0) and (ref_budget_clips > 0.0) and (sum(caps.values()) > 1.0 + 1e-9)

    floors: dict[str, float] = {}
    if "sav" in pos and sav_floor > 0.0:
        sav_f = min(float(sav_floor), caps["sav"]) if apply_cap else min(float(sav_floor), 1.0)
        if len(pos) > 1:
            floors["sav"] = sav_f

    locked: dict[str, float] = {}
    free = set(pos.keys())
    for _ in range(len(pos) + 4):
        rem_mass = 1.0 - sum(locked.values())
        if not free or rem_mass <= 0.0:
            break
        free_w_sum = sum(w[k] for k in free)
        if free_w_sum <= 0.0:
            break
        cand = {k: rem_mass * (w[k] / free_w_sum) for k in free}

        # Lock upper-cap violations first (increases remaining mass for free domains)
        cap_viol = [k for k, val in cand.items() if apply_cap and val > caps[k] + 1e-12]
        if cap_viol:
            for k in cap_viol:
                locked[k] = caps[k]
                free.remove(k)
            continue

        # Once upper caps are satisfied, lock lower floor violations (decreases free mass safely)
        floor_viol = [k for k, val in cand.items() if k in floors and val < floors[k] - 1e-12]
        if floor_viol:
            for k in floor_viol:
                locked[k] = floors[k]
                free.remove(k)
            continue

        for k, val in cand.items():
            locked[k] = val
        free.clear()
        break

    tot = sum(locked.values())
    if tot > 0.0 and not math.isclose(tot, 1.0, rel_tol=0.0, abs_tol=1e-12):
        locked = {k: v / tot for k, v in locked.items()}
    return locked


V6_NATOCC_HARD_DOMAINS: frozenset[str] = V4_BALANCED_HARD_DOMAINS | frozenset({"animaltrack"})
V6_NATOCC_DOMAIN_CAPS: dict[str, float] = {
    "sav": 0.28,
    "mosev2": 0.080,
    "lvvis": 0.078,
    "burst": 0.028,
    "davis2017": 0.006,
    "pvsg": 0.012,
}


def compute_v6_natocc_balanced_weights(
    dataset_counts: dict[str, int],
    *,
    alpha: float = 0.75,
    hard_boost: float = 2.0,
    hard_domains: frozenset[str] | set[str] = V6_NATOCC_HARD_DOMAINS,
    domain_caps: dict[str, float] = V6_NATOCC_DOMAIN_CAPS,
    sav_floor: float = 0.28,
    max_repeats: float = 5.0,
    small_hard_max_repeats: float = 6.5,
    small_domain_thresh: int = 100,
    ref_budget_clips: float = 100_000.0,
) -> dict[str, float]:
    """Compute Gen 6E `v6_natocc_balanced` per-domain sampling probabilities (`sum == 1.0`, `#627`).

    Preserves `v4_balanced_hard`'s exact small/custom-domain shares while upgrading `sav`, `mosev2`,
    `lvvis`, `burst`, `davis2017`, and `pvsg` to `train_manifest_v6_natocc.json`'s `181x` real
    occlusion clips:
      1. Caps the 6 upgraded pools (`sav<=28%`, `mosev2<=8.0%`, `lvvis<=7.8%`, `burst<=2.8%`,
         `davis2017<=0.6%`, `pvsg<=1.2%` -> `48.4%` combined vs `57.7%` uncapped).
      2. Lifts repeat cap to `6.5x` for `<100`-clip `hard_domains` (`fred`, `aot`, `animaltrack`,
         `imageomics_4k_drones`, `ua_detrac`, `youtube_ugc_4k`) and `5.0x` for all others.
      3. Projects via exact KKT active-set solver with `sav >= 0.28` floor (`sum(p) == 1.0`).
    """
    pos = {str(k): int(v) for k, v in dataset_counts.items() if int(v) > 0}
    if not pos:
        return {}

    w = {
        k: (float(n) ** float(alpha)) * (float(hard_boost) if k in hard_domains else 1.0)
        for k, n in pos.items()
    }
    caps_rep: dict[str, float] = {}
    caps_dom: dict[str, float] = {}
    for k, n in pos.items():
        rep_lim = (
            float(small_hard_max_repeats)
            if (n < int(small_domain_thresh) and k in hard_domains)
            else float(max_repeats)
        )
        c_rep = (rep_lim * float(n) / float(ref_budget_clips)) if (rep_lim > 0.0 and ref_budget_clips > 0.0) else 1.0
        c_dom = float(domain_caps[k]) if (k in domain_caps and float(domain_caps[k]) > 0.0) else 1.0
        caps_rep[k] = min(1.0, min(c_rep, c_dom))
        caps_dom[k] = min(1.0, c_dom)
    # Use full repeat+domain caps when feasible (exact v6/v6b behavior on ~47k-70k manifests);
    # on smaller manifests (e.g. 12k-clip v7_t16_real), STILL enforce explicit domain_caps so
    # sav/lvos_v2/mosev2/davis2017 shares stay locked to v6b_lvos_balanced!
    if sum(caps_rep.values()) > 1.0 + 1e-9:
        caps = caps_rep
        apply_cap = True
    elif sum(caps_dom.values()) > 1.0 + 1e-9:
        caps = caps_dom
        apply_cap = True
    else:
        caps = caps_dom
        apply_cap = False

    floors: dict[str, float] = {}
    if "sav" in pos and sav_floor > 0.0 and len(pos) > 1:
        floors["sav"] = min(float(sav_floor), caps["sav"]) if apply_cap else min(float(sav_floor), 1.0)

    locked: dict[str, float] = {}
    free = set(pos.keys())
    for _ in range(len(pos) + 4):
        rem_mass = 1.0 - sum(locked.values())
        if not free or rem_mass <= 0.0:
            break
        free_w_sum = sum(w[k] for k in free)
        if free_w_sum <= 0.0:
            break
        cand = {k: rem_mass * (w[k] / free_w_sum) for k in free}

        cap_viol = [k for k, val in cand.items() if apply_cap and val > caps[k] + 1e-12]
        if cap_viol:
            for k in cap_viol:
                locked[k] = caps[k]
                free.remove(k)
            continue

        floor_viol = [k for k, val in cand.items() if k in floors and val < floors[k] - 1e-12]
        if floor_viol:
            for k in floor_viol:
                locked[k] = floors[k]
                free.remove(k)
            continue

        for k, val in cand.items():
            locked[k] = val
        free.clear()
        break

    tot = sum(locked.values())
    if tot > 0.0 and not math.isclose(tot, 1.0, rel_tol=0.0, abs_tol=1e-12):
        locked = {k: v / tot for k, v in locked.items()}
    return locked


V6B_LVOS_DOMAIN_CAPS: dict[str, float] = {
    "sav": 0.275,
    "mosev2": 0.075,
    "lvvis": 0.072,
    "lvos_v2": 0.070,
    "burst": 0.026,
    "davis2017": 0.006,
    "pvsg": 0.010,
}


def compute_v6b_lvos_balanced_weights(
    dataset_counts: dict[str, int],
    *,
    alpha: float = 0.75,
    hard_boost: float = 2.0,
    hard_domains: frozenset[str] | set[str] = V6_NATOCC_HARD_DOMAINS,
    domain_caps: dict[str, float] = V6B_LVOS_DOMAIN_CAPS,
    sav_floor: float = 0.275,
    max_repeats: float = 5.0,
    small_hard_max_repeats: float = 6.5,
    small_domain_thresh: int = 100,
    ref_budget_clips: float = 100_000.0,
) -> dict[str, float]:
    """Compute Gen 6E-v6b `v6b_lvos_balanced` per-domain sampling probabilities (`sum == 1.0`, `#651`/`#653`).

    Preserves `v6_natocc_balanced`'s exact Custom / small-hard domain shares (`aot`, `fred`,
    `animaltrack`, `imageomics_4k_drones`, `ua_detrac`, `youtube_ugc_4k` at `6.5x` cap) while
    capping expanded `lvos_v2` (`3,012` clips in `train_manifest_v6b_lvos.json`) cleanly at `7.0%`
    (`2.45x` `v6_natocc`, `<= 5.0x` repeats) and mildly trimming `sav/mosev2/lvvis/burst/pvsg` so
    Other-28 Custom stays at `~46.6%` (`0.96x` `v6_natocc_balanced` parity).
    """
    return compute_v6_natocc_balanced_weights(
        dataset_counts,
        alpha=alpha,
        hard_boost=hard_boost,
        hard_domains=hard_domains,
        domain_caps=domain_caps,
        sav_floor=sav_floor,
        max_repeats=max_repeats,
        small_hard_max_repeats=small_hard_max_repeats,
        small_domain_thresh=small_domain_thresh,
        ref_budget_clips=ref_budget_clips,
    )


V8_CLEAN_HARD_DOMAINS: frozenset[str] = V6_NATOCC_HARD_DOMAINS | frozenset({"mots20", "vkitti2", "mevisv2"})
V8_CLEAN_DOMAIN_CAPS: dict[str, float] = {
    "sav": 0.270,
    "mosev2": 0.075,
    "lvvis": 0.068,
    "lvos_v2": 0.070,
    "mevisv2": 0.055,
    "burst": 0.026,
    "davis2017": 0.008,
    "mots20": 0.018,
    "vkitti2": 0.015,
}


def compute_v8_clean_balanced_weights(
    dataset_counts: dict[str, int],
    *,
    alpha: float = 0.75,
    hard_boost: float = 2.0,
    hard_domains: frozenset[str] | set[str] = V8_CLEAN_HARD_DOMAINS,
    domain_caps: dict[str, float] = V8_CLEAN_DOMAIN_CAPS,
    sav_floor: float = 0.270,
    max_repeats: float = 5.0,
    small_hard_max_repeats: float = 6.5,
    small_domain_thresh: int = 100,
    ref_budget_clips: float = 100_000.0,
) -> dict[str, float]:
    """Compute Gen 8 `v8_clean_balanced` per-domain sampling probabilities (`sum == 1.0`, `0% pvsg`)."""
    clean_counts = {str(k): int(v) for k, v in dataset_counts.items() if int(v) > 0}
    if "pvsg" in clean_counts and len(clean_counts) > 1:
        clean_counts.pop("pvsg", None)
    return compute_v6_natocc_balanced_weights(
        clean_counts,
        alpha=alpha,
        hard_boost=hard_boost,
        hard_domains=hard_domains,
        domain_caps=domain_caps,
        sav_floor=sav_floor,
        max_repeats=max_repeats,
        small_hard_max_repeats=small_hard_max_repeats,
        small_domain_thresh=small_domain_thresh,
        ref_budget_clips=ref_budget_clips,
    )


class DistributedVOSLoader:
    """Rank-sharded deterministic index generator + parallel CPU memmap batch assembler."""

    def __init__(
        self,
        dataset: VOSMemmapDataset,
        batch_size: int,
        *,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        shuffle: bool = True,
        dataset_sampling_weights: dict[str, float] | str | None = None,
        num_threads: int = 4,
        worker_cpus: Sequence[int] | set[int] | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if len(dataset) == 0:
            raise ValueError("Cannot create DistributedVOSLoader on empty dataset")

        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.num_threads = max(1, int(num_threads))
        self._epoch = 0
        self._cursor = 0
        self._order: np.ndarray = np.empty(0, dtype=np.int64)
        self._probs: np.ndarray | None = None

        n_total = float(len(dataset))
        counts = dataset.dataset_counts()

        if isinstance(dataset_sampling_weights, str):
            spec = dataset_sampling_weights.strip().lower()
            if spec in ("", "none", "natural"):
                self._probs = None
            elif spec in ("v4_balanced_hard", "v6_natocc_balanced", "v6b_lvos_balanced", "v8_clean_balanced"):
                if spec == "v8_clean_balanced":
                    domain_p = compute_v8_clean_balanced_weights(counts)
                elif spec == "v6b_lvos_balanced":
                    domain_p = compute_v6b_lvos_balanced_weights(counts)
                elif spec == "v6_natocc_balanced":
                    domain_p = compute_v6_natocc_balanced_weights(counts)
                else:
                    domain_p = compute_v4_balanced_hard_weights(counts)
                raw_p = np.zeros(len(dataset), dtype=np.float64)
                for ds_i, name in enumerate(dataset.dataset_names):
                    cnt = counts.get(name, 0)
                    w_d = domain_p.get(name, 0.0)
                    if cnt > 0 and w_d > 0.0:
                        raw_p[dataset.dataset_ids == ds_i] = w_d / float(cnt)
                s = raw_p.sum()
                if s > 0.0:
                    self._probs = raw_p / s
            elif spec.startswith("temp:"):
                alpha = float(spec.split(":", 1)[1].strip())
                if not math.isfinite(alpha) or alpha < 0.0:
                    raise ValueError(f"Invalid temperature sampling alpha in {dataset_sampling_weights!r}")
                if math.isclose(alpha, 1.0, rel_tol=0.0, abs_tol=1e-9):
                    self._probs = None
                else:
                    raw_p = np.zeros(len(dataset), dtype=np.float64)
                    for ds_i, name in enumerate(dataset.dataset_names):
                        cnt = counts.get(name, 0)
                        if cnt > 0:
                            # Domain probability p_d \propto cnt^alpha -> per-clip probability \propto cnt^(alpha - 1)
                            raw_p[dataset.dataset_ids == ds_i] = float(cnt) ** (alpha - 1.0)
                    s = raw_p.sum()
                    if s > 0.0:
                        self._probs = raw_p / s
            else:
                raise ValueError(
                    f"Unsupported dataset_sampling_weights string {dataset_sampling_weights!r}; "
                    "expected 'natural', 'none', 'temp:<alpha>', 'v4_balanced_hard', 'v6_natocc_balanced', "
                    "'v6b_lvos_balanced', or a dict[str, float]."
                )
        elif isinstance(dataset_sampling_weights, dict) and dataset_sampling_weights:
            raw_p = np.zeros(len(dataset), dtype=np.float64)
            for ds_i, name in enumerate(dataset.dataset_names):
                cnt = counts.get(name, 0)
                if cnt <= 0:
                    continue
                # Unlisted datasets strictly fall back to their natural clip share (N_d / N_total), NEVER 1.0!
                w = float(dataset_sampling_weights[name]) if name in dataset_sampling_weights else (float(cnt) / n_total)
                if w > 0.0:
                    raw_p[dataset.dataset_ids == ds_i] = w / float(cnt)
            s = raw_p.sum()
            if s > 0.0:
                self._probs = raw_p / s

        self._worker_cpus: set[int] | None = (
            {int(c) for c in worker_cpus} if worker_cpus else None
        )
        if self.num_threads > 1:
            if self._worker_cpus and hasattr(os, "sched_setaffinity"):
                _wcpus = set(self._worker_cpus)

                def _init_loader_thread() -> None:
                    try:
                        os.sched_setaffinity(0, _wcpus)
                    except Exception:
                        pass

                self._pool = ThreadPoolExecutor(max_workers=self.num_threads, initializer=_init_loader_thread)
            else:
                self._pool = ThreadPoolExecutor(max_workers=self.num_threads)
        else:
            self._pool = None
        self._next_epoch_future: Any = None
        self._next_epoch_num: int = -1
        self._reset_epoch()

    def close(self) -> None:
        self._next_epoch_future = None
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None

    def _build_epoch_order(self, epoch: int) -> np.ndarray:
        rng = np.random.default_rng(self.seed + 104729 * int(epoch))
        n = len(self.dataset)
        if self._probs is not None:
            full_order = rng.choice(n, size=n, replace=True, p=self._probs).astype(np.int64)
        elif self.shuffle:
            full_order = rng.permutation(n).astype(np.int64)
        else:
            full_order = np.arange(n, dtype=np.int64)

        # Ensure every rank gets at least batch_size indices cleanly
        rank_indices = full_order[self.rank :: self.world_size]
        if len(rank_indices) < self.batch_size:
            reps = (self.batch_size + len(rank_indices) - 1) // max(1, len(rank_indices))
            rank_indices = np.tile(rank_indices, reps)
        return rank_indices

    def _reset_epoch(self) -> None:
        if self._next_epoch_future is not None and self._next_epoch_num == self._epoch:
            self._order = self._next_epoch_future.result()
            self._next_epoch_future = None
            self._next_epoch_num = -1
        else:
            self._order = self._build_epoch_order(self._epoch)
        self._cursor = 0

    def next_indices(self) -> np.ndarray:
        if self._cursor + self.batch_size > len(self._order):
            self._epoch += 1
            self._reset_epoch()
        idx = self._order[self._cursor : self._cursor + self.batch_size]
        self._cursor += self.batch_size
        # Asynchronously precompute next epoch's index table at 80% progress (eliminates 10-15ms boundary stall!)
        if (
            self._pool is not None
            and self._next_epoch_future is None
            and len(self._order) >= 4 * self.batch_size
            and self._cursor >= int(0.8 * len(self._order))
        ):
            nxt = self._epoch + 1
            self._next_epoch_num = nxt
            self._next_epoch_future = self._pool.submit(self._build_epoch_order, nxt)
        return idx

    def peek_upcoming_indices(self, n_batches: int = 2) -> np.ndarray:
        """Peek up to `n_batches` ahead without advancing cursor (for `MADV_WILLNEED` read-ahead)."""
        end = min(len(self._order), self._cursor + max(1, int(n_batches)) * self.batch_size)
        if end <= self._cursor:
            return np.empty((0,), dtype=np.int64)
        return self._order[self._cursor : end]

    def fill_host_buffers(
        self,
        indices: np.ndarray,
        rgb_buf: np.ndarray,
        mask_buf: np.ndarray,
        valid_buf: np.ndarray,
        present_buf: np.ndarray,
        ignore_buf: np.ndarray,
        weight_buf: np.ndarray,
        ds_id_buf: np.ndarray,
        *,
        distractor_buf: np.ndarray | None = None,
        has_distractor_out: list[bool] | None = None,
    ) -> bool:
        """Assemble a batch directly into caller-owned pinned host buffers via memmap copies.

        Returns `True` iff at least one clip in `indices` contains non-empty ignore pixels.
        When `distractor_buf` is provided, populates bitpacked same-video sibling distractor
        unions via `read_distractor_into` and writes `[any_distractor]` into `has_distractor_out`.
        """
        bsz = len(indices)
        has_ign_flags = [False] * bsz
        has_dist_flags = [False] * bsz

        def _copy_one(b: int) -> None:
            c_idx = int(indices[b])
            has_ign, w, ds_id = self.dataset.read_clip_into(
                c_idx,
                rgb_buf[b],
                mask_buf[b],
                valid_buf[b],
                present_buf[b],
                ignore_buf[b],
            )
            has_ign_flags[b] = has_ign
            weight_buf[b] = w
            ds_id_buf[b] = ds_id
            if distractor_buf is not None:
                has_dist_flags[b] = self.dataset.read_distractor_into(c_idx, distractor_buf[b])

        if self._pool is not None and bsz > 1:
            list(self._pool.map(_copy_one, range(bsz)))
        else:
            for b in range(bsz):
                _copy_one(b)
        if has_distractor_out is not None:
            has_distractor_out.clear()
            has_distractor_out.append(any(has_dist_flags))
        return any(has_ign_flags)


class _HostSlot:
    """Pre-allocated (optionally pinned) host tensors for one double-buffer slot."""

    def __init__(
        self,
        bsz: int,
        t_len: int,
        h: int,
        w: int,
        pin: bool,
        *,
        load_distractors: bool = False,
    ) -> None:
        pw = w // 8
        self.rgb = torch.empty((bsz, t_len, h, w, 3), dtype=torch.uint8, pin_memory=pin)
        self.masks_p = torch.empty((bsz, t_len, h, pw), dtype=torch.uint8, pin_memory=pin)
        self.valid = torch.empty((bsz, t_len), dtype=torch.uint8, pin_memory=pin)
        self.present = torch.empty((bsz, t_len), dtype=torch.uint8, pin_memory=pin)
        self.ignore_p = torch.empty((bsz, t_len, h, pw), dtype=torch.uint8, pin_memory=pin)
        self.distractor_p: torch.Tensor | None = (
            torch.empty((bsz, t_len, h, pw), dtype=torch.uint8, pin_memory=pin) if load_distractors else None
        )
        self.weights = torch.empty((bsz,), dtype=torch.float32, pin_memory=pin)
        self.ds_ids = torch.empty((bsz,), dtype=torch.int64, pin_memory=pin)
        self.has_ignore: bool = False
        self.has_distractor: bool = False
        self.copy_done_event: torch.cuda.Event | None = None


class AsyncVOSBatchPrefetcher:
    """Multi-buffered pinned-memory + 3-deep GPU-stream VOS batch prefetcher (`n_slots=12`, `#643`).

    Overlaps H2D transfer, bitmask unpack, pre-aug ProgRes resize, and GPU augmentations
    for up to 3 upcoming batches on a dedicated CUDA stream while the default stream executes
    step `t` forward/backward/optimizer, eliminating exposed `data_ms` p95/max stalls on B300.
    Also skips `ignore_pixel_mask` H2D copy, unpack, and warp completely on zero-ignore batches.
    """

    def __init__(
        self,
        loader: DistributedVOSLoader,
        device: torch.device | str,
        *,
        dtype: torch.dtype = torch.bfloat16,
        training: bool = True,
        augment: bool = True,
        n_slots: int = 12,
        gpu_queue_depth: int = 3,
        target_hw: int | None = None,
        prompt_jitter_prob: float = 0.0,
        prompt_jitter_radius: int = 2,
        prompt_part_drop_prob: float = 0.0,
        occ_aug_prob: float | None = None,
        occ_aug_v2: bool | None = None,
        occ_max_frames: int | None = None,
        copy_paste_prob: float | None = None,
        hard_distractor_prob: float | None = None,
        tiny_zoom_prob: float | None = None,
        tiny_zoom_in_prob: float | None = None,
        aniso_ar_prob: float | None = None,
        anchor_swap_prob: float | None = None,
        anchor_swap_monotonic: bool | None = None,
        temporal_stride_prob: float | None = None,
        temporal_stride_v2: bool | None = None,
        frame_photo_drift_prob: float | None = None,
        frame_blur_prob: float | None = None,
        double_buffer: bool = True,
        aug_kwargs: dict[str, Any] | None = None,
        worker_cpus: Sequence[int] | set[int] | None = None,
        load_distractors: bool | None = None,
    ) -> None:
        self.loader = loader
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self.dtype = dtype
        self.training = bool(training)
        self.augment = bool(augment)
        self.double_buffer = bool(double_buffer and self.is_cuda)
        self._gpu_queue_depth = max(1, int(gpu_queue_depth))
        self._aug_lock = threading.Lock()
        self._target_hw: int | None = int(target_hw) if (target_hw is not None and int(target_hw) > 0) else None
        self.aug_kwargs = dict(aug_kwargs or {})
        self.prompt_jitter_prob = float(
            self.aug_kwargs.pop("prompt_jitter_prob", prompt_jitter_prob)
        )
        self.prompt_jitter_radius = int(
            self.aug_kwargs.pop("prompt_jitter_radius", prompt_jitter_radius)
        )
        self.prompt_part_drop_prob = float(
            self.aug_kwargs.pop("prompt_part_drop_prob", prompt_part_drop_prob)
        )
        for k, v in (
            ("occ_aug_prob", occ_aug_prob),
            ("copy_paste_prob", copy_paste_prob),
            ("hard_distractor_prob", hard_distractor_prob),
            ("tiny_zoom_prob", tiny_zoom_prob),
            ("tiny_zoom_in_prob", tiny_zoom_in_prob),
            ("aniso_ar_prob", aniso_ar_prob),
            ("anchor_swap_prob", anchor_swap_prob),
            ("temporal_stride_prob", temporal_stride_prob),
            ("frame_photo_drift_prob", frame_photo_drift_prob),
            ("frame_blur_prob", frame_blur_prob),
        ):
            if v is not None:
                self.aug_kwargs[k] = float(v)
        if occ_aug_v2 is not None:
            self.aug_kwargs["occ_aug_v2"] = bool(occ_aug_v2)
        if occ_max_frames is not None:
            self.aug_kwargs["occ_max_frames"] = max(1, int(occ_max_frames))
        if anchor_swap_monotonic is not None:
            self.aug_kwargs["anchor_swap_monotonic"] = bool(anchor_swap_monotonic)
        if temporal_stride_v2 is not None:
            self.aug_kwargs["temporal_stride_v2"] = bool(temporal_stride_v2)

        ds = loader.dataset
        bsz = loader.batch_size
        self.load_distractors = (
            bool(load_distractors)
            if load_distractors is not None
            else bool(getattr(ds, "load_siblings", False))
        )
        self._slots = [
            _HostSlot(
                bsz,
                ds.t_len,
                ds.height,
                ds.width,
                pin=self.is_cuda,
                load_distractors=self.load_distractors,
            )
            for _ in range(max(2, n_slots))
        ]
        self._free_q: queue.Queue[int] = queue.Queue()
        self._ready_q: queue.Queue[int | BaseException | None] = queue.Queue()
        for i in range(len(self._slots)):
            self._free_q.put(i)

        self._worker_cpus: set[int] | None = (
            {int(c) for c in worker_cpus} if worker_cpus else None
        )
        self._stop = threading.Event()
        self._copy_stream = torch.cuda.Stream(device=self.device) if self.is_cuda else None
        self._gpu_ready_q: deque[tuple[VOSBatch, torch.cuda.Event]] = deque()
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    @property
    def _prefetched(self) -> tuple[VOSBatch, torch.cuda.Event] | None:
        return self._gpu_ready_q[0] if self._gpu_ready_q else None

    @_prefetched.setter
    def _prefetched(self, val: tuple[VOSBatch, torch.cuda.Event] | None) -> None:
        self._gpu_ready_q.clear()
        if val is not None:
            self._gpu_ready_q.append(val)

    def set_target_size(self, hw: int | None) -> None:
        """Set pre-augmentation target square resolution (`256`, `384`, `512`, or `None`).

        Flushes any stale-resolution staged GPU batches on stage transitions (once per stage).
        """
        new_hw = int(hw) if (hw is not None and int(hw) > 0) else None
        changed = False
        with self._aug_lock:
            if self._target_hw != new_hw:
                self._target_hw = new_hw
                changed = True
        if changed and self._gpu_ready_q:
            # Wait for in-flight copy events before dropping stale-res tensors so allocator reuse is safe
            while self._gpu_ready_q:
                _, ev = self._gpu_ready_q.popleft()
                try:
                    ev.synchronize()
                except Exception:
                    pass

    def get_target_size(self) -> int | None:
        with self._aug_lock:
            return self._target_hw

    def flush_gpu_queue(self) -> int:
        """Synchronize and drop staged GPU batches (e.g. before Stage-4 T=16 `occ_aug_prob=0.0` switch)."""
        dropped = 0
        while self._gpu_ready_q:
            _, ev = self._gpu_ready_q.popleft()
            try:
                ev.synchronize()
            except Exception:
                pass
            dropped += 1
        return dropped

    def prime(self, count: int | None = None) -> int:
        """Synchronously stage up to `count` (default `gpu_queue_depth`) warm GPU batches before barrier.

        Zero data is discarded; warms OS page cache + `_copy_stream` GPU augmentation kernels cleanly.
        """
        if not (self.is_cuda and self._copy_stream is not None and self.double_buffer):
            return 0
        want = self._gpu_queue_depth if count is None else max(1, min(int(count), len(self._slots)))
        staged = 0
        while len(self._gpu_ready_q) < want and not self._stop.is_set():
            built = self._build_gpu_batch_async(block=True)
            if built is None:
                break
            self._gpu_ready_q.append(built)
            staged += 1
        return staged

    def _worker_loop(self) -> None:
        if self._worker_cpus and hasattr(os, "sched_setaffinity"):
            try:
                os.sched_setaffinity(0, self._worker_cpus)
            except Exception:
                pass
        try:
            while not self._stop.is_set():
                try:
                    slot_idx = self._free_q.get(timeout=0.05)
                except queue.Empty:
                    continue
                if self._stop.is_set():
                    break
                slot = self._slots[slot_idx]
                if slot.copy_done_event is not None:
                    slot.copy_done_event.synchronize()
                    slot.copy_done_event = None
                indices = self.loader.next_indices()
                # Non-blocking MADV_WILLNEED hint 4 batches ahead so Linux pipelines page-cache reads (`#643`)
                upcoming = self.loader.peek_upcoming_indices(4)
                for u_idx in upcoming:
                    self.loader.dataset.advise_clip(int(u_idx))
                dist_flag: list[bool] = []
                slot.has_ignore = self.loader.fill_host_buffers(
                    indices,
                    slot.rgb.numpy(),
                    slot.masks_p.numpy(),
                    slot.valid.numpy(),
                    slot.present.numpy(),
                    slot.ignore_p.numpy(),
                    slot.weights.numpy(),
                    slot.ds_ids.numpy(),
                    distractor_buf=(slot.distractor_p.numpy() if slot.distractor_p is not None else None),
                    has_distractor_out=dist_flag if slot.distractor_p is not None else None,
                )
                slot.has_distractor = bool(dist_flag[0]) if dist_flag else False
                self._ready_q.put(slot_idx)
        except BaseException as exc:  # pragma: no cover
            self._ready_q.put(exc)

    @staticmethod
    def _record_batch_stream(batch: VOSBatch, stream: torch.cuda.Stream) -> None:
        batch.frames.record_stream(stream)
        batch.prompt_mask.record_stream(stream)
        batch.target_masks.record_stream(stream)
        batch.valid_frame_mask.record_stream(stream)
        batch.present_mask.record_stream(stream)
        if batch.ignore_pixel_mask is not None:
            batch.ignore_pixel_mask.record_stream(stream)
        if batch.distractor_mask is not None:
            batch.distractor_mask.record_stream(stream)
        batch.sample_weights.record_stream(stream)
        batch.dataset_ids.record_stream(stream)

    def set_aug_probs(
        self,
        occ_aug_prob: float | None = None,
        copy_paste_prob: float | None = None,
        tiny_zoom_prob: float | None = None,
        anchor_swap_prob: float | None = None,
        temporal_stride_prob: float | None = None,
        prompt_jitter_prob: float | None = None,
        *,
        hard_distractor_prob: float | None = None,
        frame_photo_drift_prob: float | None = None,
        frame_blur_prob: float | None = None,
        prompt_part_drop_prob: float | None = None,
        tiny_zoom_in_prob: float | None = None,
        aniso_ar_prob: float | None = None,
        anchor_swap_monotonic: bool | None = None,
        temporal_stride_v2: bool | None = None,
        occ_aug_v2: bool | None = None,
        occ_max_frames: int | None = None,
        prompt_jitter_radius: int | None = None,
        hflip_prob: float | None = None,
        affine_prob: float | None = None,
        color_jitter_prob: float | None = None,
        temporal_reverse_prob: float | None = None,
    ) -> None:
        """Thread-safely update active GPU augmentation probabilities with zero D2H syncs.

        Arguments left as `None` remain unchanged (e.g., for Stage-1 `tiny_zoom_prob=0.0`
        gating or WSD cooldown annealing in `docs/gen4_recipe_spec.md` .. `docs/gen6_recipe_spec.md`).
        """
        with self._aug_lock:
            for key, val in (
                ("occ_aug_prob", occ_aug_prob),
                ("copy_paste_prob", copy_paste_prob),
                ("hard_distractor_prob", hard_distractor_prob),
                ("tiny_zoom_prob", tiny_zoom_prob),
                ("tiny_zoom_in_prob", tiny_zoom_in_prob),
                ("aniso_ar_prob", aniso_ar_prob),
                ("anchor_swap_prob", anchor_swap_prob),
                ("temporal_stride_prob", temporal_stride_prob),
                ("frame_photo_drift_prob", frame_photo_drift_prob),
                ("frame_blur_prob", frame_blur_prob),
                ("hflip_prob", hflip_prob),
                ("affine_prob", affine_prob),
                ("color_jitter_prob", color_jitter_prob),
                ("temporal_reverse_prob", temporal_reverse_prob),
            ):
                if val is not None:
                    self.aug_kwargs[key] = float(max(0.0, min(1.0, float(val))))
            if occ_aug_v2 is not None:
                self.aug_kwargs["occ_aug_v2"] = bool(occ_aug_v2)
            if occ_max_frames is not None:
                self.aug_kwargs["occ_max_frames"] = max(1, int(occ_max_frames))
            if anchor_swap_monotonic is not None:
                self.aug_kwargs["anchor_swap_monotonic"] = bool(anchor_swap_monotonic)
            if temporal_stride_v2 is not None:
                self.aug_kwargs["temporal_stride_v2"] = bool(temporal_stride_v2)
            if prompt_jitter_prob is not None:
                self.prompt_jitter_prob = float(max(0.0, min(1.0, float(prompt_jitter_prob))))
            if prompt_jitter_radius is not None:
                self.prompt_jitter_radius = max(0, int(prompt_jitter_radius))
            if prompt_part_drop_prob is not None:
                self.prompt_part_drop_prob = float(max(0.0, min(1.0, float(prompt_part_drop_prob))))

    def get_aug_probs(self) -> dict[str, float]:
        """Return a thread-safe snapshot of current active augmentation probabilities."""
        with self._aug_lock:
            snap: dict[str, float] = {
                "occ_aug_prob": float(self.aug_kwargs.get("occ_aug_prob", 0.0)),
                "copy_paste_prob": float(self.aug_kwargs.get("copy_paste_prob", 0.0)),
                "hard_distractor_prob": float(self.aug_kwargs.get("hard_distractor_prob", 0.0)),
                "tiny_zoom_prob": float(self.aug_kwargs.get("tiny_zoom_prob", 0.0)),
                "tiny_zoom_in_prob": float(self.aug_kwargs.get("tiny_zoom_in_prob", 0.0)),
                "aniso_ar_prob": float(self.aug_kwargs.get("aniso_ar_prob", 0.0)),
                "anchor_swap_prob": float(self.aug_kwargs.get("anchor_swap_prob", 0.0)),
                "temporal_stride_prob": float(self.aug_kwargs.get("temporal_stride_prob", 0.0)),
                "frame_photo_drift_prob": float(self.aug_kwargs.get("frame_photo_drift_prob", 0.0)),
                "frame_blur_prob": float(self.aug_kwargs.get("frame_blur_prob", 0.0)),
                "prompt_jitter_prob": float(self.prompt_jitter_prob),
                "prompt_part_drop_prob": float(self.prompt_part_drop_prob),
            }
            return snap

    def _snapshot_aug_state(self) -> tuple[dict[str, Any], float, int, float, int | None]:
        with self._aug_lock:
            return (
                dict(self.aug_kwargs),
                float(self.prompt_jitter_prob),
                int(self.prompt_jitter_radius),
                float(self.prompt_part_drop_prob),
                self._target_hw,
            )

    def _build_gpu_batch_async(self, *, block: bool = True) -> tuple[VOSBatch, torch.cuda.Event] | None:
        """Enqueue H2D + bitmask unpack + pre-aug resize + GPU augmentations onto `_copy_stream`."""
        assert self._copy_stream is not None
        if block:
            item = self._ready_q.get()
        else:
            try:
                item = self._ready_q.get_nowait()
            except queue.Empty:
                return None
        if isinstance(item, BaseException):
            raise item
        assert isinstance(item, int)
        slot = self._slots[item]
        w = self.loader.dataset.width
        has_ignore = bool(slot.has_ignore)
        has_distractor = bool(slot.has_distractor and slot.distractor_p is not None)
        aug_kw, pj_prob, pj_rad, ppd_prob, target_hw = self._snapshot_aug_state()

        with torch.cuda.stream(self._copy_stream):
            rgb_g = slot.rgb.to(self.device, non_blocking=True)
            masks_p_g = slot.masks_p.to(self.device, non_blocking=True)
            valid_g = slot.valid.to(self.device, non_blocking=True) > 0
            ignore_p_g = slot.ignore_p.to(self.device, non_blocking=True) if has_ignore else None
            distractor_p_g = (
                slot.distractor_p.to(self.device, non_blocking=True)
                if (has_distractor and slot.distractor_p is not None)
                else None
            )
            weights_g = slot.weights.to(self.device, non_blocking=True)
            ds_ids_g = slot.ds_ids.to(self.device, non_blocking=True)
            # Host slot is safe to recycle as soon as H2D completes (no need to wait for GPU aug!)
            copy_ev = self._copy_stream.record_event()
            slot.copy_done_event = copy_ev
            self._free_q.put(item)

            masks_f32 = unpack_bitmasks_torch(masks_p_g, width=w)
            ignore_bool = (
                unpack_bitmasks_torch(ignore_p_g, width=w) > 0.5 if ignore_p_g is not None else None
            )
            distractor_bool = (
                unpack_bitmasks_torch(distractor_p_g, width=w) > 0.5 if distractor_p_g is not None else None
            )
            frames, masks_out, valid_out, ignore_out, distractor_out = gpu_vos_augment(
                rgb_g,
                masks_f32,
                valid_g,
                ignore_bool,
                training=self.training and self.augment,
                dtype=self.dtype,
                target_hw=target_hw,
                distractor_bool=distractor_bool,
                return_distractor=True,
                **aug_kw,
            )
            prompt_mask = masks_out[:, 0]
            if self.training and self.augment:
                if pj_prob > 0.0:
                    prompt_mask = _apply_prompt_morph_jitter(
                        prompt_mask,
                        prob=pj_prob,
                        max_radius=pj_rad,
                    )
                if ppd_prob > 0.0:
                    prompt_mask = _apply_prompt_part_drop(
                        prompt_mask,
                        prob=ppd_prob,
                    )
            present_out = (masks_out.sum(dim=(2, 3, 4)) > 0.5) & valid_out
            ready_ev = self._copy_stream.record_event()

        batch = VOSBatch(
            frames=frames,
            prompt_mask=prompt_mask,
            target_masks=masks_out,
            valid_frame_mask=valid_out,
            present_mask=present_out,
            ignore_pixel_mask=ignore_out,
            sample_weights=weights_g,
            dataset_ids=ds_ids_g,
            is_pad=None,
            distractor_mask=distractor_out,
        )
        return batch, ready_ev

    def next_batch(self) -> VOSBatch:
        if self.is_cuda and self._copy_stream is not None:
            cur_stream = torch.cuda.current_stream(self.device)
            if self.double_buffer:
                if not self._gpu_ready_q:
                    built = self._build_gpu_batch_async(block=True)
                    assert built is not None
                    batch, ready_ev = built
                else:
                    batch, ready_ev = self._gpu_ready_q.popleft()
                cur_stream.wait_event(ready_ev)
                self._record_batch_stream(batch, cur_stream)
                if not self._stop.is_set():
                    # Top up 3-deep GPU queue non-blockingly so OS page-cache hiccups never stall compute!
                    while len(self._gpu_ready_q) < self._gpu_queue_depth:
                        nxt = self._build_gpu_batch_async(block=False)
                        if nxt is None:
                            break
                        self._gpu_ready_q.append(nxt)
                return batch
            built = self._build_gpu_batch_async(block=True)
            assert built is not None
            batch, ready_ev = built
            cur_stream.wait_event(ready_ev)
            self._record_batch_stream(batch, cur_stream)
            return batch

        item = self._ready_q.get()
        if isinstance(item, BaseException):
            raise item
        assert isinstance(item, int)
        slot = self._slots[item]
        w = self.loader.dataset.width
        has_ignore = bool(slot.has_ignore)
        has_distractor = bool(slot.has_distractor and slot.distractor_p is not None)
        aug_kw, pj_prob, pj_rad, ppd_prob, target_hw = self._snapshot_aug_state()

        rgb_g = slot.rgb.clone()
        masks_p_g = slot.masks_p.clone()
        valid_g = slot.valid.clone() > 0
        ignore_p_g = slot.ignore_p.clone() if has_ignore else None
        distractor_p_g = (
            slot.distractor_p.clone() if (has_distractor and slot.distractor_p is not None) else None
        )
        weights_g = slot.weights.clone()
        ds_ids_g = slot.ds_ids.clone()
        self._free_q.put(item)

        masks_f32 = unpack_bitmasks_torch(masks_p_g, width=w)
        ignore_bool = (
            unpack_bitmasks_torch(ignore_p_g, width=w) > 0.5 if ignore_p_g is not None else None
        )
        distractor_bool = (
            unpack_bitmasks_torch(distractor_p_g, width=w) > 0.5 if distractor_p_g is not None else None
        )
        frames, masks_out, valid_out, ignore_out, distractor_out = gpu_vos_augment(
            rgb_g,
            masks_f32,
            valid_g,
            ignore_bool,
            training=self.training and self.augment,
            dtype=self.dtype,
            target_hw=target_hw,
            distractor_bool=distractor_bool,
            return_distractor=True,
            **aug_kw,
        )
        prompt_mask = masks_out[:, 0]
        if self.training and self.augment:
            if pj_prob > 0.0:
                prompt_mask = _apply_prompt_morph_jitter(
                    prompt_mask,
                    prob=pj_prob,
                    max_radius=pj_rad,
                )
            if ppd_prob > 0.0:
                prompt_mask = _apply_prompt_part_drop(
                    prompt_mask,
                    prob=ppd_prob,
                )

        present_out = (masks_out.sum(dim=(2, 3, 4)) > 0.5) & valid_out
        return VOSBatch(
            frames=frames,
            prompt_mask=prompt_mask,
            target_masks=masks_out,
            valid_frame_mask=valid_out,
            present_mask=present_out,
            ignore_pixel_mask=ignore_out,
            sample_weights=weights_g,
            dataset_ids=ds_ids_g,
            is_pad=None,
            distractor_mask=distractor_out,
        )

    def close(self) -> None:
        self._stop.set()
        self._gpu_ready_q.clear()
        if self._copy_stream is not None:
            try:
                self._copy_stream.synchronize()
            except Exception:
                pass
        try:
            self._free_q.put_nowait(0)
        except Exception:
            pass
        self._thread.join(timeout=2.0)
        self.loader.close()

    def __enter__(self) -> "AsyncVOSBatchPrefetcher":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __iter__(self) -> Iterator[VOSBatch]:
        return self

    def __next__(self) -> VOSBatch:
        return self.next_batch()


# Clean public aliases matching cross-module VOS harness imports
VOSDataset = VOSMemmapDataset
VOSBatchPrefetcher = AsyncVOSBatchPrefetcher


def assign_indices_lpt(loads: Sequence[float | int], world_size: int) -> list[list[int]]:
    """Deterministic greedy Longest-Processing-Time-First (LPT) sharding for variable-length eval clips."""
    ws = max(1, int(world_size))
    order = sorted(range(len(loads)), key=lambda i: (-float(loads[i]), i))
    bins: list[list[int]] = [[] for _ in range(ws)]
    bin_loads = [0.0] * ws
    for idx in order:
        r = min(range(ws), key=lambda k: (bin_loads[k], k))
        bins[r].append(idx)
        bin_loads[r] += float(loads[idx])
    return bins


class FixedVOSValidationLoader:
    """Deterministic DDP-sharded validation iterator with compact GPU/RAM shard caching & zero-ignore fast path.

    Features (`#563` Pillar 1E):
      - Strided sharding (`range(rank, n, world_size)`) balances datasets, `has_ignore`, and occlusion
        rates evenly across all ranks with zero drops and zero double-counting.
      - Compact rank-sharded cache (`~0.47 GB` Pri + `~1.01 GB` Cust = `1.48 GB` uint8/bitpacked on GPU,
        loaded ONCE via 4 threads on Pass 1 and sliced directly across Raw + EMA + SWA passes!).
      - Yields `ignore_pixel_mask=None` on zero-ignore batches to preserve `VOSLoss`'s zero-ignore fast path.
    """

    def __init__(
        self,
        dataset: VOSMemmapDataset,
        batch_size: int,
        *,
        rank: int = 0,
        world_size: int = 1,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        cache_shard: bool = True,
        cache_on_gpu: bool = True,
        max_gpu_cache_bytes: int = 3 * 1024 * 1024 * 1024,
        num_load_threads: int = 4,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.device = torch.device(device)
        self.dtype = dtype
        self.cache_shard = bool(cache_shard)
        self.cache_on_gpu = bool(cache_on_gpu and self.device.type == "cuda")
        self.max_gpu_cache_bytes = int(max_gpu_cache_bytes)
        self.num_load_threads = max(1, int(num_load_threads))

        n = len(dataset)
        # Strided sharding balances datasets, `has_ignore`, and SAM2Long work uniformly across all ranks
        self._real_indices = list(range(self.rank, n, self.world_size))
        per_rank = int(math.ceil(n / float(self.world_size)))
        self._padded_total = int(math.ceil(per_rank / float(self.batch_size))) * self.batch_size

        # Lazy compact cache populated on first pass and reused across Raw + EMA + SWA passes
        self._cached_rgb: torch.Tensor | None = None
        self._cached_masks_p: torch.Tensor | None = None
        self._cached_valid: torch.Tensor | None = None
        self._cached_present: torch.Tensor | None = None
        self._cached_ignore_map: dict[int, torch.Tensor] = {}
        self._cached_weights: torch.Tensor | None = None
        self._cached_ds_ids: torch.Tensor | None = None
        self._cache_is_gpu: bool = False

    def __len__(self) -> int:
        return self._padded_total // self.batch_size

    def clear_cache(self) -> None:
        """Release cached rank shard tensors (freeing ~0.5-1.0 GB HBM when validation finishes)."""
        self._cached_rgb = None
        self._cached_masks_p = None
        self._cached_valid = None
        self._cached_present = None
        self._cached_ignore_map.clear()
        self._cached_weights = None
        self._cached_ds_ids = None
        self._cache_is_gpu = False

    def _ensure_cached(self) -> None:
        if self._cached_rgb is not None:
            return
        ds = self.dataset
        n_real = len(self._real_indices)
        n_store = max(1, n_real)
        est_bytes = n_store * ds.t_len * (ds.height * ds.width * 3 + ds.height * ds.packed_w + 2)
        store_on_gpu = self.cache_on_gpu and (est_bytes <= self.max_gpu_cache_bytes)
        pin = self.device.type == "cuda" and (not store_on_gpu)

        rgb_h = torch.empty((n_store, ds.t_len, ds.height, ds.width, 3), dtype=torch.uint8, pin_memory=pin)
        masks_h = torch.empty((n_store, ds.t_len, ds.height, ds.packed_w), dtype=torch.uint8, pin_memory=pin)
        valid_h = torch.empty((n_store, ds.t_len), dtype=torch.uint8, pin_memory=pin)
        present_h = torch.empty((n_store, ds.t_len), dtype=torch.uint8, pin_memory=pin)
        weights_h = torch.empty((n_store,), dtype=torch.float32, pin_memory=pin)
        ds_ids_h = torch.empty((n_store,), dtype=torch.int64, pin_memory=pin)

        rgb_np = rgb_h.numpy()
        masks_np = masks_h.numpy()
        valid_np = valid_h.numpy()
        present_np = present_h.numpy()
        weights_np = weights_h.numpy()
        ds_ids_np = ds_ids_h.numpy()
        ign_results: list[np.ndarray | None] = [None] * n_store

        def _load_one(pos: int) -> None:
            idx = self._real_indices[pos] if pos < n_real else 0
            ign_tmp = np.empty((ds.t_len, ds.height, ds.packed_w), dtype=np.uint8)
            has_ign, w, d_id = ds.read_clip_into(
                idx, rgb_np[pos], masks_np[pos], valid_np[pos], present_np[pos], ign_tmp
            )
            weights_np[pos] = w
            ds_ids_np[pos] = d_id
            if has_ign:
                ign_results[pos] = ign_tmp

        if self.num_load_threads > 1 and n_store > 1:
            with ThreadPoolExecutor(max_workers=min(self.num_load_threads, n_store)) as pool:
                list(pool.map(_load_one, range(n_store)))
        else:
            for pos in range(n_store):
                _load_one(pos)

        target_dev = self.device if store_on_gpu else torch.device("cpu")
        self._cached_rgb = rgb_h.to(target_dev, non_blocking=store_on_gpu)
        self._cached_masks_p = masks_h.to(target_dev, non_blocking=store_on_gpu)
        self._cached_valid = valid_h.to(target_dev, non_blocking=store_on_gpu)
        self._cached_present = present_h.to(target_dev, non_blocking=store_on_gpu)
        self._cached_weights = weights_h.to(target_dev, non_blocking=store_on_gpu)
        self._cached_ds_ids = ds_ids_h.to(target_dev, non_blocking=store_on_gpu)
        self._cached_ignore_map = {
            pos: torch.from_numpy(arr).to(target_dev, non_blocking=store_on_gpu)
            for pos, arr in enumerate(ign_results)
            if arr is not None
        }
        self._cache_is_gpu = store_on_gpu

    def __iter__(self) -> Iterator[VOSBatch]:
        ds = self.dataset
        bsz = self.batch_size
        n_real = len(self._real_indices)
        is_cuda = self.device.type == "cuda"

        if self.cache_shard:
            self._ensure_cached()
            assert self._cached_rgb is not None
            assert self._cached_masks_p is not None
            assert self._cached_valid is not None
            assert self._cached_present is not None
            assert self._cached_weights is not None
            assert self._cached_ds_ids is not None

            for offset in range(0, self._padded_total, bsz):
                if offset + bsz <= n_real:
                    sl = slice(offset, offset + bsz)
                    rgb_t = self._cached_rgb[sl]
                    masks_p_t = self._cached_masks_p[sl]
                    valid_u8 = self._cached_valid[sl]
                    present_u8 = self._cached_present[sl]
                    weights_t = self._cached_weights[sl]
                    ds_ids_t = self._cached_ds_ids[sl]
                    pos_list = list(range(offset, offset + bsz))
                    is_pad_t = torch.zeros((bsz,), dtype=torch.bool, device=self.device)
                else:
                    pos_list = [
                        (offset + b) if (offset + b) < n_real else 0 for b in range(bsz)
                    ]
                    idx_dev = torch.tensor(
                        pos_list, dtype=torch.long, device=self._cached_rgb.device
                    )
                    rgb_t = self._cached_rgb.index_select(0, idx_dev)
                    masks_p_t = self._cached_masks_p.index_select(0, idx_dev)
                    valid_u8 = self._cached_valid.index_select(0, idx_dev)
                    present_u8 = self._cached_present.index_select(0, idx_dev)
                    weights_t = self._cached_weights.index_select(0, idx_dev)
                    ds_ids_t = self._cached_ds_ids.index_select(0, idx_dev)
                    is_pad_t = torch.tensor(
                        [(offset + b) >= n_real for b in range(bsz)],
                        dtype=torch.bool,
                        device=self.device,
                    )

                if not self._cache_is_gpu:
                    rgb_t = rgb_t.to(self.device, non_blocking=is_cuda)
                    masks_p_t = masks_p_t.to(self.device, non_blocking=is_cuda)
                    valid_u8 = valid_u8.to(self.device, non_blocking=is_cuda)
                    present_u8 = present_u8.to(self.device, non_blocking=is_cuda)
                    weights_t = weights_t.to(self.device, non_blocking=is_cuda)
                    ds_ids_t = ds_ids_t.to(self.device, non_blocking=is_cuda)

                masks_f32 = unpack_bitmasks_torch(masks_p_t, width=ds.width)
                valid_t = valid_u8 > 0

                if self._cached_ignore_map and any(p in self._cached_ignore_map for p in pos_list):
                    ign_p_batch = torch.zeros(
                        (bsz, ds.t_len, ds.height, ds.packed_w),
                        dtype=torch.uint8,
                        device=self.device,
                    )
                    for b, p in enumerate(pos_list):
                        ig = self._cached_ignore_map.get(p)
                        if ig is not None:
                            ign_p_batch[b] = ig.to(self.device, non_blocking=is_cuda) if not self._cache_is_gpu else ig
                    ignore_t: torch.Tensor | None = unpack_bitmasks_torch(ign_p_batch, width=ds.width) > 0.5
                else:
                    ignore_t = None

                frames, masks_out, valid_out, ignore_out = gpu_vos_augment(
                    rgb_t,
                    masks_f32,
                    valid_t,
                    ignore_t,
                    training=False,
                    dtype=self.dtype,
                )
                present_out = present_u8 > 0
                yield VOSBatch(
                    frames=frames,
                    prompt_mask=masks_out[:, 0],
                    target_masks=masks_out,
                    valid_frame_mask=valid_out,
                    present_mask=present_out,
                    ignore_pixel_mask=ignore_out,
                    sample_weights=weights_t,
                    dataset_ids=ds_ids_t,
                    is_pad=is_pad_t,
                )
            return

        # Uncached streaming fallback (pinned host buffers + zero-ignore fast path)
        rgb_h = torch.empty((bsz, ds.t_len, ds.height, ds.width, 3), dtype=torch.uint8, pin_memory=is_cuda)
        masks_p_h = torch.empty((bsz, ds.t_len, ds.height, ds.packed_w), dtype=torch.uint8, pin_memory=is_cuda)
        valid_h = torch.empty((bsz, ds.t_len), dtype=torch.uint8, pin_memory=is_cuda)
        present_h = torch.empty((bsz, ds.t_len), dtype=torch.uint8, pin_memory=is_cuda)
        ignore_p_h = torch.empty((bsz, ds.t_len, ds.height, ds.packed_w), dtype=torch.uint8, pin_memory=is_cuda)
        weights_h = torch.empty((bsz,), dtype=torch.float32, pin_memory=is_cuda)
        ds_ids_h = torch.empty((bsz,), dtype=torch.int64, pin_memory=is_cuda)
        rgb = rgb_h.numpy()
        masks_p = masks_p_h.numpy()
        valid = valid_h.numpy()
        present = present_h.numpy()
        ignore_p = ignore_p_h.numpy()
        weights = weights_h.numpy()
        ds_ids = ds_ids_h.numpy()
        is_pad = np.zeros((bsz,), dtype=bool)

        for offset in range(0, self._padded_total, bsz):
            batch_has_ign = False
            for b in range(bsz):
                pos = offset + b
                if pos < n_real:
                    idx = self._real_indices[pos]
                    is_pad[b] = False
                else:
                    idx = self._real_indices[0] if n_real > 0 else 0
                    is_pad[b] = True
                has_ign, w, d_id = ds.read_clip_into(
                    idx, rgb[b], masks_p[b], valid[b], present[b], ignore_p[b]
                )
                batch_has_ign = batch_has_ign or has_ign
                weights[b] = w
                ds_ids[b] = d_id

            rgb_t = rgb_h.to(self.device, non_blocking=is_cuda)
            masks_f32 = unpack_bitmasks_torch(
                masks_p_h.to(self.device, non_blocking=is_cuda),
                width=ds.width,
            )
            valid_t = valid_h.to(self.device, non_blocking=is_cuda) > 0
            if batch_has_ign:
                ignore_t = (
                    unpack_bitmasks_torch(
                        ignore_p_h.to(self.device, non_blocking=is_cuda),
                        width=ds.width,
                    )
                    > 0.5
                )
            else:
                ignore_t = None
            frames, masks_out, valid_out, ignore_out = gpu_vos_augment(
                rgb_t,
                masks_f32,
                valid_t,
                ignore_t,
                training=False,
                dtype=self.dtype,
            )
            present_out = present_h.to(self.device, non_blocking=is_cuda) > 0
            yield VOSBatch(
                frames=frames,
                prompt_mask=masks_out[:, 0],
                target_masks=masks_out,
                valid_frame_mask=valid_out,
                present_mask=present_out,
                ignore_pixel_mask=ignore_out,
                sample_weights=weights_h.to(self.device, non_blocking=is_cuda),
                dataset_ids=ds_ids_h.to(self.device, non_blocking=is_cuda),
                is_pad=torch.from_numpy(is_pad.copy()).to(self.device),
            )
