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
_STRIDE_MONO_PERM_CACHE: dict[tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor]] = {}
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
        # A4 (`#808` §2): lazily opened read-only FDs ONLY when `use_fadvise=True` is requested
        # (keeps `_ensure_open()` strictly at 0 persistent FDs for `test_zero_persistent_fds_across_all_v1_shards`).
        self._rgb_fd: int | None = None
        self._masks_fd: int | None = None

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

    def read_present_row(self, local_idx: int) -> np.ndarray:
        """Return zero-copy read-only `(T,)` uint8 presence flags for multi-object sibling lookup."""
        self._ensure_open()
        assert self._present is not None
        return self._present[local_idx]

    def read_valid_row(self, local_idx: int) -> np.ndarray:
        """Return zero-copy read-only `(T,)` uint8 valid-frame flags for multi-object sibling lookup."""
        self._ensure_open()
        assert self._valid is not None
        return self._valid[local_idx]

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

    def _ensure_fadvise_fds(self) -> None:
        """Lazily open read-only FDs for `os.posix_fadvise(POSIX_FADV_WILLNEED)` (`#808` §2 A4)."""
        if self._rgb_fd is not None and self._masks_fd is not None:
            return
        with self._lock:
            if self._rgb_fd is None:
                try:
                    self._rgb_fd = os.open(str(self.shard_dir / "rgb.bin"), os.O_RDONLY)
                except Exception:
                    self._rgb_fd = -1
            if self._masks_fd is None:
                try:
                    self._masks_fd = os.open(str(self.shard_dir / "masks.bin"), os.O_RDONLY)
                except Exception:
                    self._masks_fd = -1

    def close_fadvise_fds(self) -> None:
        """Close any lazily-opened `posix_fadvise` FDs while leaving mmaps intact."""
        with self._lock:
            for attr in ("_rgb_fd", "_masks_fd"):
                fd = getattr(self, attr, None)
                if fd is not None and fd >= 0:
                    try:
                        os.close(fd)
                    except Exception:
                        pass
                setattr(self, attr, None)

    def __del__(self) -> None:
        try:
            self.close_fadvise_fds()
        except Exception:
            pass

    def advise_masks_willneed(self, local_idx: int, *, use_fadvise: bool = False) -> None:
        """Issue non-blocking page-cache prefetch hint ONLY for a sibling clip's bitpacked mask pages."""
        if local_idx < 0 or local_idx >= self.n_clips:
            return
        m_row = self.t_len * self.height * self.packed_w
        off_m = local_idx * m_row
        if use_fadvise and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_WILLNEED"):
            self._ensure_fadvise_fds()
            if self._masks_fd is not None and self._masks_fd >= 0:
                try:
                    os.posix_fadvise(self._masks_fd, off_m, m_row, os.POSIX_FADV_WILLNEED)
                    return
                except Exception:
                    pass
        if not hasattr(mmap, "MADV_WILLNEED"):
            return
        if not self._opened:
            try:
                self._ensure_open()
            except Exception:
                return
        if len(self._mmaps) <= self._masks_mmap_idx:
            return
        try:
            ps = mmap.PAGESIZE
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

    def read_into_strided(
        self,
        local_idx: int,
        frame_indices: Sequence[int] | np.ndarray,
        rgb_out: np.ndarray,
        mask_out: np.ndarray,
        valid_out: np.ndarray,
        present_out: np.ndarray,
        ignore_out: np.ndarray,
    ) -> bool:
        """Copy selected monotonic `frame_indices` of one clip into caller buffers (e.g. T=16 -> T=8)."""
        self._ensure_open()
        assert self._rgb is not None
        assert self._masks is not None
        assert self._valid is not None
        assert self._present is not None
        assert self._ignore_idx is not None

        idx_arr = np.asarray(frame_indices, dtype=np.int64)
        np.take(self._rgb[local_idx], idx_arr, axis=0, out=rgb_out)
        np.take(self._masks[local_idx], idx_arr, axis=0, out=mask_out)
        np.take(self._valid[local_idx], idx_arr, axis=0, out=valid_out)
        np.take(self._present[local_idx], idx_arr, axis=0, out=present_out)
        # Mask repeated tail frames invalid so duplicate tail slots never bias loss!
        if len(idx_arr) > 1:
            is_repeat = np.zeros(len(idx_arr), dtype=bool)
            is_repeat[1:] = idx_arr[1:] == idx_arr[:-1]
            valid_out[is_repeat] = 0
        ign_i = int(self._ignore_idx[local_idx])
        if ign_i >= 0 and self._ignore_masks is not None:
            np.take(self._ignore_masks[ign_i], idx_arr, axis=0, out=ignore_out)
            return True
        ignore_out.fill(0)
        return False

    def read_native_distractor_strided_into(
        self, local_idx: int, frame_indices: Sequence[int] | np.ndarray, distractor_out: np.ndarray
    ) -> bool | None:
        self._ensure_open()
        if self._distractor_idx is None or self._distractor_masks is None:
            return None
        di = int(self._distractor_idx[local_idx])
        if di >= 0:
            idx_arr = np.asarray(frame_indices, dtype=np.int64)
            np.take(self._distractor_masks[di], idx_arr, axis=0, out=distractor_out)
            return True
        distractor_out.fill(0)
        return False

    def advise_willneed(self, local_idx: int, *, use_fadvise: bool = False) -> None:
        """Issue non-blocking page-cache prefetch hint (`POSIX_FADV_WILLNEED` or `MADV_WILLNEED`, `#670` F3 / `#808` A4)."""
        if local_idx < 0 or local_idx >= self.n_clips:
            return
        rgb_row = self.t_len * self.height * self.width * 3
        off_r = local_idx * rgb_row
        m_row = self.t_len * self.height * self.packed_w
        off_m = local_idx * m_row
        if use_fadvise and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_WILLNEED"):
            self._ensure_fadvise_fds()
            did_r = False
            if self._rgb_fd is not None and self._rgb_fd >= 0:
                try:
                    os.posix_fadvise(self._rgb_fd, off_r, rgb_row, os.POSIX_FADV_WILLNEED)
                    did_r = True
                except Exception:
                    pass
            if self._masks_fd is not None and self._masks_fd >= 0:
                try:
                    os.posix_fadvise(self._masks_fd, off_m, m_row, os.POSIX_FADV_WILLNEED)
                except Exception:
                    pass
            if did_r:
                return
        if not hasattr(mmap, "MADV_WILLNEED"):
            return
        if not self._opened:
            try:
                self._ensure_open()
            except Exception:
                return
        if len(self._mmaps) < 2:
            return
        try:
            ps = mmap.PAGESIZE
            aligned_r = (off_r // ps) * ps
            self._mmaps[0].madvise(mmap.MADV_WILLNEED, aligned_r, rgb_row + (off_r - aligned_r))
            aligned_m = (off_m // ps) * ps
            self._mmaps[1].madvise(mmap.MADV_WILLNEED, aligned_m, m_row + (off_m - aligned_m))
        except Exception:
            pass


def sample_monotonic_frame_indices(
    t_src: int,
    t_out: int,
    rng: np.random.Generator | None = None,
    *,
    long_span_prob: float = 0.15,
    max_stride: int = 4,
) -> np.ndarray:
    """Gen 9 Fix 3 (`#808` §3): Strictly non-decreasing forward frame indices starting at `t=0`.

    Guarantees `idx[0] == 0`, `idx[t] >= idx[t-1]`, and `0 <= idx[t] < t_src` (NEVER moves backward in time!).
    Supports both `t_src > t_out` (e.g. `v7_t16_real` `T=16` sliced monotonically into `T=8` with `{1, 2}` gaps)
    and `t_src <= t_out` (variable forward jumps clamped cleanly at `t_src - 1`).
    """
    ts = max(1, int(t_src))
    to = max(1, int(t_out))
    if to == 1 or ts == 1:
        return np.zeros((to,), dtype=np.int64)
    gen = rng if rng is not None else np.random.default_rng()
    use_long = float(gen.random()) < max(0.0, min(1.0, float(long_span_prob)))

    if ts > to:
        # Strictly increasing forward slice covering a broad span of `[0 .. ts - 1]`
        if use_long:
            # Wide span ending near `ts - 1` via sorted distinct interior frames
            pool = np.arange(1, ts, dtype=np.int64)
            chosen = np.sort(gen.choice(pool, size=to - 1, replace=False))
            return np.concatenate([np.zeros((1,), dtype=np.int64), chosen])
        # Multi-stride monotonic {1, 2} gaps (covers uniform 2x when ts==16, to==8 plus organic irregular strides)
        max_step = max(1, min(int(max_stride), (ts - 1) // max(1, to - 1) + 1))
        steps = gen.integers(1, max_step + 1, size=to - 1, dtype=np.int64)
        # Scale down gently if total span exceeds ts - 1 so all indices stay strictly increasing
        while int(steps.sum()) > ts - 1:
            over = np.flatnonzero(steps > 1)
            if len(over) == 0:
                break
            steps[gen.choice(over)] -= 1
        return np.concatenate([np.zeros((1,), dtype=np.int64), np.cumsum(steps, dtype=np.int64)])

    # ts <= to: variable forward jumps starting at 0, clamped cleanly to ts - 1
    hi_step = max(2, min(int(max_stride), ts - 1)) if use_long else max(1, min(2, ts - 1))
    steps = gen.integers(1, hi_step + 1, size=to - 1, dtype=np.int64)
    idx = np.concatenate([np.zeros((1,), dtype=np.int64), np.cumsum(steps, dtype=np.int64)])
    return np.minimum(idx, ts - 1)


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

        # [ASTRA-P0-1 / #1028] Option-A manifest-level `exclude_recording_keys` quarantine filter:
        # keep every `VOSShardHandle` at full on-disk `s_entry["num_clips"]` for exact `rgb.bin` row
        # alignment while omitting excluded recordings from sample tables and sibling CSR groups.
        raw_exclude_keys = data.get("exclude_recording_keys")
        exclude_keys: frozenset[str] = (
            frozenset(str(k) for k in raw_exclude_keys) if raw_exclude_keys is not None else frozenset()
        )
        self.exclude_recording_keys: frozenset[str] = exclude_keys
        self.num_clips_raw: int = 0
        self.num_clips_excluded: int = 0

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
            meta_clips = s_entry.get("clips")
            if meta_clips is None:
                meta = json.loads((s_dir / "meta.json").read_text())
                meta_clips = meta["clips"]
            if len(meta_clips) != n_c:
                raise ValueError(f"Shard {s_dir} meta clip count {len(meta_clips)} != {n_c}")
            self.num_clips_raw += n_c
            shard_bucket = s_dir.parent.name
            s_idx: int | None = None
            for loc_i, cinfo in enumerate(meta_clips):
                ds_name = str(cinfo["dataset"])
                rk = str(cinfo.get("recording_key", f"{ds_name}:{cinfo.get('video', '')}"))
                if exclude_keys and rk in exclude_keys:
                    self.num_clips_excluded += 1
                    continue
                if s_idx is None:
                    s_idx = len(self.shards)
                    self.shards.append(VOSShardHandle(s_dir, n_c, self.t_len, self.height, self.width))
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
                self.recording_keys.append(rk)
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

        if raw_exclude_keys is not None and "num_clips" in data:
            expected_num_clips = int(data["num_clips"])
            if len(shard_ids) != expected_num_clips:
                raise ValueError(
                    f"Manifest {self.manifest_path} filtered clip count {len(shard_ids)} != "
                    f"manifest['num_clips'] {expected_num_clips} "
                    f"(raw={self.num_clips_raw}, excluded={self.num_clips_excluded}, "
                    f"exclude_keys={len(exclude_keys)})"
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

    def read_distractor_strided_into(
        self, index: int, frame_indices: Sequence[int] | np.ndarray, distractor_out: np.ndarray
    ) -> bool:
        """Assemble bitpacked `(T_out, H, W // 8)` same-video sibling union mask at `frame_indices`."""
        s_idx = int(self.shard_ids[index])
        loc_idx = int(self.local_ids[index])
        idx_arr = np.asarray(frame_indices, dtype=np.int64)
        native = self.shards[s_idx].read_native_distractor_strided_into(loc_idx, idx_arr, distractor_out)
        if native is not None:
            return native
        lo = int(self._sib_offsets[index])
        hi = int(self._sib_offsets[index + 1])
        if hi <= lo:
            distractor_out.fill(0)
            return False
        first_sib = int(self._sib_indices[lo])
        np.take(
            self.shards[int(self.shard_ids[first_sib])].read_masks_row(int(self.local_ids[first_sib])),
            idx_arr,
            axis=0,
            out=distractor_out,
        )
        for pos in range(lo + 1, hi):
            sib_i = int(self._sib_indices[pos])
            sib_row = np.take(
                self.shards[int(self.shard_ids[sib_i])].read_masks_row(int(self.local_ids[sib_i])),
                idx_arr,
                axis=0,
            )
            np.bitwise_or(distractor_out, sib_row, out=distractor_out)
        return True

    def sibling_group_sizes(self) -> np.ndarray:
        """Return `(N,)` int32 exact-window object multiplicity `1 + num_siblings` per clip."""
        n = len(self)
        if n == 0:
            return np.empty((0,), dtype=np.int32)
        return (1 + (self._sib_offsets[1 : n + 1] - self._sib_offsets[:n])).astype(np.int32)

    def read_multi_object_into(
        self,
        index: int,
        k_max: int,
        rgb_out: np.ndarray,
        masks_k_out: np.ndarray,
        valid_out: np.ndarray,
        present_k_out: np.ndarray,
        obj_valid_out: np.ndarray,
        ignore_out: np.ndarray,
        *,
        distractor_out: np.ndarray | None = None,
        permute_slot0: bool = True,
        rng: np.random.Generator | None = None,
    ) -> tuple[bool, bool, float, int]:
        """Gen 10A zero-rebuild `K`-object loader (`0.0 GB` disk, exact 5-tuple CSR sibling lookup!).

        Reads RGB once from `index`, places primary + up to `k_max - 1` same-window sibling tracks
        into `masks_k_out[0..k_max-1]` & `present_k_out[0..k_max-1]`, marks `obj_valid_out[0..k_max-1]`,
        zero-fills absent slots, and bitwise-ORs any remaining siblings (`> k_max`) into `distractor_out`.
        """
        k_cap = max(1, int(k_max))
        s_idx = int(self.shard_ids[index])
        loc_idx = int(self.local_ids[index])
        lo = int(self._sib_offsets[index])
        hi = int(self._sib_offsets[index + 1])

        members = [index]
        for pos in range(lo, hi):
            members.append(int(self._sib_indices[pos]))
        if permute_slot0 and len(members) > 1:
            g = rng if rng is not None else np.random.default_rng()
            order = g.permutation(len(members))
            members = [members[int(j)] for j in order]

        slot0_idx = members[0]
        s0_shard = int(self.shard_ids[slot0_idx])
        s0_loc = int(self.local_ids[slot0_idx])
        has_ign = self.shards[s0_shard].read_into(
            s0_loc, rgb_out, masks_k_out[0], valid_out, present_k_out[0], ignore_out
        )
        obj_valid_out.fill(0)
        obj_valid_out[0] = 1

        n_fill = min(k_cap, len(members))
        for k in range(1, n_fill):
            m_idx = members[k]
            m_sh = self.shards[int(self.shard_ids[m_idx])]
            m_loc = int(self.local_ids[m_idx])
            np.copyto(masks_k_out[k], m_sh.read_masks_row(m_loc))
            np.copyto(present_k_out[k], m_sh.read_present_row(m_loc))
            # [ASTRA-P1-10] Intersect valid_frames[T] across all active sibling tracks so
            # unannotated sibling frames are never supervised as absent.
            valid_out[:] = (valid_out != 0) & (m_sh.read_valid_row(m_loc) != 0)
            obj_valid_out[k] = 1
        if n_fill < k_cap:
            masks_k_out[n_fill:k_cap].fill(0)
            present_k_out[n_fill:k_cap].fill(0)

        has_dist = False
        if distractor_out is not None:
            if len(members) > k_cap:
                first_extra = members[k_cap]
                np.copyto(
                    distractor_out,
                    self.shards[int(self.shard_ids[first_extra])].read_masks_row(int(self.local_ids[first_extra])),
                )
                for m_idx in members[k_cap + 1 :]:
                    sib_row = self.shards[int(self.shard_ids[m_idx])].read_masks_row(int(self.local_ids[m_idx]))
                    np.bitwise_or(distractor_out, sib_row, out=distractor_out)
                has_dist = True
            else:
                distractor_out.fill(0)

        return has_ign, has_dist, float(self.sample_weights[index]), int(self.dataset_ids[index])

    def read_multi_object_strided_into(
        self,
        index: int,
        frame_indices: Sequence[int] | np.ndarray,
        k_max: int,
        rgb_out: np.ndarray,
        masks_k_out: np.ndarray,
        valid_out: np.ndarray,
        present_k_out: np.ndarray,
        obj_valid_out: np.ndarray,
        ignore_out: np.ndarray,
        *,
        distractor_out: np.ndarray | None = None,
        permute_slot0: bool = True,
        rng: np.random.Generator | None = None,
    ) -> tuple[bool, bool, float, int]:
        """Strided monotonic `T_src -> T_out` multi-object read (`0.0 GB` disk, exact 5-tuple CSR)."""
        k_cap = max(1, int(k_max))
        idx_arr = np.asarray(frame_indices, dtype=np.int64)
        lo = int(self._sib_offsets[index])
        hi = int(self._sib_offsets[index + 1])

        members = [index]
        for pos in range(lo, hi):
            members.append(int(self._sib_indices[pos]))
        if permute_slot0 and len(members) > 1:
            g = rng if rng is not None else np.random.default_rng()
            order = g.permutation(len(members))
            members = [members[int(j)] for j in order]

        slot0_idx = members[0]
        s0_shard = int(self.shard_ids[slot0_idx])
        s0_loc = int(self.local_ids[slot0_idx])
        has_ign = self.shards[s0_shard].read_into_strided(
            s0_loc, idx_arr, rgb_out, masks_k_out[0], valid_out, present_k_out[0], ignore_out
        )
        obj_valid_out.fill(0)
        obj_valid_out[0] = 1

        n_fill = min(k_cap, len(members))
        for k in range(1, n_fill):
            m_idx = members[k]
            m_sh = self.shards[int(self.shard_ids[m_idx])]
            m_loc = int(self.local_ids[m_idx])
            np.take(m_sh.read_masks_row(m_loc), idx_arr, axis=0, out=masks_k_out[k])
            np.take(m_sh.read_present_row(m_loc), idx_arr, axis=0, out=present_k_out[k])
            # [ASTRA-P1-10] Intersect valid_frames[T] across all active sibling tracks so
            # unannotated sibling frames are never supervised as absent.
            valid_out[:] = (valid_out != 0) & (np.take(m_sh.read_valid_row(m_loc), idx_arr, axis=0) != 0)
            obj_valid_out[k] = 1
        if n_fill < k_cap:
            masks_k_out[n_fill:k_cap].fill(0)
            present_k_out[n_fill:k_cap].fill(0)

        has_dist = False
        if distractor_out is not None:
            if len(members) > k_cap:
                first_extra = members[k_cap]
                np.take(
                    self.shards[int(self.shard_ids[first_extra])].read_masks_row(int(self.local_ids[first_extra])),
                    idx_arr,
                    axis=0,
                    out=distractor_out,
                )
                for m_idx in members[k_cap + 1 :]:
                    sib_row = np.take(
                        self.shards[int(self.shard_ids[m_idx])].read_masks_row(int(self.local_ids[m_idx])),
                        idx_arr,
                        axis=0,
                    )
                    np.bitwise_or(distractor_out, sib_row, out=distractor_out)
                has_dist = True
            else:
                distractor_out.fill(0)

        return has_ign, has_dist, float(self.sample_weights[index]), int(self.dataset_ids[index])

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

    def read_clip_strided(
        self,
        index: int,
        frame_indices: Sequence[int] | np.ndarray,
        rgb_out: np.ndarray,
        mask_out: np.ndarray,
        valid_out: np.ndarray,
        present_out: np.ndarray,
        ignore_out: np.ndarray,
    ) -> tuple[bool, float, int]:
        s_idx = int(self.shard_ids[index])
        loc_idx = int(self.local_ids[index])
        has_ign = self.shards[s_idx].read_into_strided(
            loc_idx, frame_indices, rgb_out, mask_out, valid_out, present_out, ignore_out
        )
        return has_ign, float(self.sample_weights[index]), int(self.dataset_ids[index])

    def close_fadvise_fds(self) -> None:
        """Close any lazily-opened `posix_fadvise` FDs across all shards."""
        for sh in self.shards:
            sh.close_fadvise_fds()

    def advise_clip(self, index: int, *, use_fadvise: bool = False) -> None:
        """Non-blocking `POSIX_FADV_WILLNEED` / `MADV_WILLNEED` page-cache prefetch hint for clip `index`."""
        s_idx = int(self.shard_ids[index])
        loc_idx = int(self.local_ids[index])
        self.shards[s_idx].advise_willneed(loc_idx, use_fadvise=use_fadvise)
        if self.load_siblings:
            lo = int(self._sib_offsets[index])
            hi = int(self._sib_offsets[index + 1])
            for pos in range(lo, hi):
                sib_i = int(self._sib_indices[pos])
                self.shards[int(self.shard_ids[sib_i])].advise_masks_willneed(
                    int(self.local_ids[sib_i]), use_fadvise=use_fadvise
                )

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
    # Gen 10A (`#894`): Optional K-object fields (None when multi_obj_k == 1 for 100% K=1 compat!)
    prompt_masks_k: torch.Tensor | None = None   # (B, K, H, W) float32 {0, 1} at t = 0
    target_masks_k: torch.Tensor | None = None   # (B, T, K, H, W) float32 {0, 1}
    valid_objects: torch.Tensor | None = None    # (B, K) bool
    present_masks_k: torch.Tensor | None = None  # (B, T, K) bool

    @property
    def obj_valid_k(self) -> torch.Tensor | None:
        return self.valid_objects


def _apply_prompt_morph_jitter(
    prompt_mask: torch.Tensor,
    *,
    prob: float = 0.0,
    max_radius: int = 2,
    min_prompt_pixels: int = 8,
    max_dilate_area_ratio: float = 2.0,
    dilate_guard_min_area: float = 512.0,
    generator: torch.Generator | None = None,
    prob_tensor: torch.Tensor | None = None,
    eff_max_radius_tensor: torch.Tensor | None = None,
    min_prompt_pixels_tensor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Branchless GPU morphological erosion/dilation jitter (`r in 1..min(3, max_radius)`) on `t=0` prompt.

    Guarantees non-empty prompt masks (`>= min_prompt_pixels`) never erode to empty, protects tiny
    objects (`src_area < dilate_guard_min_area`) from >`max_dilate_area_ratio`x dilation blowup,
    and performs strictly zero D2H synchronizations.
    """
    if prob_tensor is None and (prob <= 0.0 or max_radius <= 0):
        return prompt_mask
    if max_radius <= 0:
        return prompt_mask
    bsz = prompt_mask.shape[0]
    dev = prompt_mask.device
    max_r = min(3, int(max_radius))

    r_draw = torch.rand((bsz,), device=dev, generator=generator)
    p_eff: float | torch.Tensor = prob_tensor if prob_tensor is not None else float(prob)
    do_dil = r_draw < (0.5 * p_eff)
    do_ero = (r_draw >= (0.5 * p_eff)) & (r_draw < p_eff)

    # Iteratively apply 3x3 dilation/erosion to build exact r=1..max_r masks in <0.02 ms
    dil_r = F.max_pool2d(prompt_mask, kernel_size=3, stride=1, padding=1)
    ero_r = -F.max_pool2d(-prompt_mask, kernel_size=3, stride=1, padding=1)
    if max_r == 1:
        dilated = dil_r
        eroded = ero_r
    else:
        if eff_max_radius_tensor is not None:
            r_sel = 1 + (
                torch.rand((bsz, 1, 1, 1), device=dev, generator=generator) * eff_max_radius_tensor.clamp(min=1.0, max=float(max_r))
            ).floor().to(torch.long)
            r_sel = r_sel.clamp(min=1, max=max_r)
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
    min_px_eff: float | torch.Tensor = (
        min_prompt_pixels_tensor if min_prompt_pixels_tensor is not None else float(min_prompt_pixels)
    )
    ero_ok = do_ero & (eroded.sum(dim=(1, 2, 3)) >= min_px_eff)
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
    prob_tensor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gen 6 (`R6-2`) tiny-guarded random outer-slice part-drop on `t=0` prompt mask ONLY.

    Strictly guarded by `src_area >= min_area_px` (`512 px`), guaranteeing 0% mutation on
    tiny masks (`fred`, `aot`, `4k_drones`, small `SA-V`). On larger objects, drops an
    outer `12-28%` slice along a random unit direction while preserving `>= min_out_pixels`
    and executing with strictly zero D2H synchronizations.
    """
    if prob_tensor is None and prob <= 0.0:
        return prompt_mask
    bsz, _, h, w = prompt_mask.shape
    dev = prompt_mask.device
    src_area = prompt_mask.sum(dim=(1, 2, 3))
    p_eff: float | torch.Tensor = prob_tensor if prob_tensor is not None else float(prob)
    do_drop = (torch.rand((bsz,), device=dev, generator=generator) < p_eff) & (
        src_area >= float(min_area_px)
    )

    if torch.compiler.is_compiling():
        ys_1d = torch.arange(h, device=dev, dtype=torch.float32).view(1, 1, h)
        xs_1d = torch.arange(w, device=dev, dtype=torch.float32).view(1, 1, w)
    else:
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


# Static slot indices for zero-recompile tensor-backed GPU augmentation probabilities
# Slots 17 (eff_pj_radius) & 18 (eff_min_px) remain fixed metadata; Gen 9 B1 uses slots 19..21!
_AUG_PROB_IDX: dict[str, int] = {
    "hflip_prob": 0,
    "affine_prob": 1,
    "color_jitter_prob": 2,
    "temporal_reverse_prob": 3,
    "occ_aug_prob": 4,
    "copy_paste_prob": 5,
    "hard_distractor_prob": 6,
    "tiny_zoom_prob": 7,
    "tiny_zoom_in_prob": 8,
    "scale_jitter_prob": 9,
    "aniso_ar_prob": 10,
    "anchor_swap_prob": 11,
    "temporal_stride_prob": 12,
    "frame_photo_drift_prob": 13,
    "frame_blur_prob": 14,
    "prompt_jitter_prob": 15,
    "prompt_part_drop_prob": 16,
    "b1_longstride_prob": 19,
    "b1_occ_prob": 20,
    "b1_dist_paste_prob": 21,
    "b1_mo_paste_prob": 22,
    "b1_mo_paste_k_max": 23,
    "occluder_sweep_prob": 24,
    "camera_affine_prob": 25,
    "aug_downscale_aa": 26,
}
_AUG_PROB_TENSOR_LEN = 32


def _get_imagenet_norm(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(mean, std)` `(1, 1, 3, 1, 1)` FP32 tensors without dict-mutation guards under `torch.compile`."""
    if torch.compiler.is_compiling():
        return (
            torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 1, 3, 1, 1),
            torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 1, 3, 1, 1),
        )
    norm = _IMAGENET_NORM_CACHE.get(device)
    if norm is None:
        norm = (
            torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 1, 3, 1, 1),
            torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 1, 3, 1, 1),
        )
        _IMAGENET_NORM_CACHE[device] = norm
    return norm


def _get_spatial_coords(device: torch.device, h: int, w: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(ys_1d: (1, 1, H), xs_1d: (1, 1, W))` without SymInt specialization under `torch.compile`."""
    if torch.compiler.is_compiling():
        return (
            torch.arange(h, device=device, dtype=torch.float32).view(1, 1, h),
            torch.arange(w, device=device, dtype=torch.float32).view(1, 1, w),
        )
    coord_key = (device, h, w)
    coords = _SPATIAL_COORD_CACHE.get(coord_key)
    if coords is None:
        coords = (
            torch.arange(h, device=device, dtype=torch.float32).view(1, 1, h),
            torch.arange(w, device=device, dtype=torch.float32).view(1, 1, w),
        )
        _SPATIAL_COORD_CACHE[coord_key] = coords
    return coords


def _affine_grid_2d(theta: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """SymInt-native 2D affine grid exact equivalent of `F.affine_grid(theta, (B, 1, h, w), align_corners=False)`.

    Avoids `F.affine_grid`'s C++ `IntArrayRef` specialization so ONE `torch.compile`
    graph serves `256^2 -> 384^2 -> 512^2` with 0 recompiles (`<1e-6` FP32 parity).
    """
    device, dtype = theta.device, theta.dtype
    xs = (torch.arange(w, device=device, dtype=dtype) + 0.5) * (2.0 / w) - 1.0
    ys = (torch.arange(h, device=device, dtype=dtype) + 0.5) * (2.0 / h) - 1.0
    gx = (
        theta[:, 0, 0].view(-1, 1, 1) * xs.view(1, 1, w)
        + theta[:, 0, 1].view(-1, 1, 1) * ys.view(1, h, 1)
        + theta[:, 0, 2].view(-1, 1, 1)
    )
    gy = (
        theta[:, 1, 0].view(-1, 1, 1) * xs.view(1, 1, w)
        + theta[:, 1, 1].view(-1, 1, 1) * ys.view(1, h, 1)
        + theta[:, 1, 2].view(-1, 1, 1)
    )
    return torch.stack([gx, gy], dim=-1)


def _pre_resize_vos_tensors(
    frames: torch.Tensor,
    masks: torch.Tensor,
    ignore: torch.Tensor | None,
    distractor: torch.Tensor | None,
    target_hw: int | None,
    min_prompt_pixels: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, int]:
    """Tiny-preserving pre-augmentation spatial resize (supports both downsample & 512->640 upsample)."""
    bsz, t_len, _, h, w = frames.shape
    if target_hw is None or int(target_hw) <= 0:
        return frames, masks, ignore, distractor, int(min_prompt_pixels)
    th = int(target_hw)
    if th == h and th == w:
        return frames, masks, ignore, distractor, int(min_prompt_pixels)
    orig_h = h
    is_upsample = th > h or th > w
    frames = F.interpolate(
        frames.reshape(bsz * t_len, 3, h, w),
        size=(th, th),
        mode="bilinear",
        align_corners=False,
        antialias=not is_upsample,
    ).reshape(bsz, t_len, 3, th, th)
    m4 = masks.reshape(bsz * t_len, 1, h, w)
    if is_upsample:
        masks = (F.interpolate(m4, size=(th, th), mode="nearest") > 0.5).to(dtype=torch.float32).reshape(
            bsz, t_len, 1, th, th
        )
    else:
        if h % th == 0 and w % th == 0:
            kh, kw = h // th, w // th
            m_avg = F.avg_pool2d(m4, kernel_size=(kh, kw), stride=(kh, kw))
            m_mx = F.max_pool2d(m4, kernel_size=(kh, kw), stride=(kh, kw))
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
        if is_upsample:
            ignore = (F.interpolate(i4, size=(th, th), mode="nearest") > 0.5).to(dtype=torch.float32).reshape(
                bsz, t_len, 1, th, th
            )
        elif h % th == 0 and w % th == 0:
            kh, kw = h // th, w // th
            ignore = (F.max_pool2d(i4, kernel_size=(kh, kw), stride=(kh, kw)) > 0.5).to(dtype=torch.float32).reshape(
                bsz, t_len, 1, th, th
            )
        else:
            ignore = (F.adaptive_max_pool2d(i4, (th, th)) > 0.5).to(dtype=torch.float32).reshape(
                bsz, t_len, 1, th, th
            )
    if distractor is not None:
        d4 = distractor.reshape(bsz * t_len, 1, h, w)
        if is_upsample:
            distractor = (F.interpolate(d4, size=(th, th), mode="nearest") > 0.5).to(dtype=torch.float32).reshape(
                bsz, t_len, 1, th, th
            )
        elif h % th == 0 and w % th == 0:
            kh, kw = h // th, w // th
            distractor = (F.max_pool2d(d4, kernel_size=(kh, kw), stride=(kh, kw)) > 0.5).to(dtype=torch.float32).reshape(
                bsz, t_len, 1, th, th
            )
        else:
            distractor = (F.adaptive_max_pool2d(d4, (th, th)) > 0.5).to(dtype=torch.float32).reshape(
                bsz, t_len, 1, th, th
            )
    new_min_px = max(2, int(round(float(min_prompt_pixels) * (float(th) / max(1.0, float(orig_h))) ** 2)))
    return frames, masks, ignore, distractor, new_min_px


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
    scale_jitter_prob: float = 0.0,
    scale_jitter_range: tuple[float, float] = (0.70, 1.65),
    zoom_out_mean_pad: bool = False,
    aniso_ar_prob: float = 0.0,
    aniso_ar_range: tuple[float, float] = (0.88, 1.14),
    anchor_swap_prob: float = 0.0,
    anchor_swap_monotonic: bool = True,
    temporal_stride_prob: float = 0.0,
    temporal_stride_v2: bool = False,
    temporal_stride_mode: str | None = None,
    b1_longstride_prob: float = 0.0,
    b1_occ_prob: float = 0.65,
    b1_dist_paste_prob: float = 0.55,
    b1_paste_to_distractor: bool = False,
    b1_skip_mask: torch.Tensor | None = None,
    frame_photo_drift_prob: float = 0.0,
    frame_blur_prob: float = 0.0,
    min_prompt_pixels: int = 8,
    target_hw: int | None = None,
    generator: torch.Generator | None = None,
    distractor_bool: torch.Tensor | None = None,
    return_distractor: bool = False,
    probs_tensor: torch.Tensor | None = None,
    min_prompt_pixels_tensor: torch.Tensor | None = None,
    pre_converted: bool = False,
) -> tuple[Any, ...]:
    """Consistent batched RGB+mask augmentations & ImageNet normalization on GPU (or CPU).

    100% branchless with zero CUDA D2H synchronizations. Supports a zero-ignore fast path
    (`ignore_bool=None` skips all ignore allocations & warps and returns `None`), plus
    optional pre-augmentation resize (`target_hw`, 256/384/512/640) directly on `_copy_stream`,
    Gen 8B causal all-size `scale_jitter` (`(0.70, 1.65)`) + ghost-reflection-free
    `zoom_out_mean_pad`, Gen 9 `monotonic` forward-only temporal stride + `B1` long-stride
    simulation (`#814` §4), zero-recompile `probs_tensor` compilation support, and
    exact geometric/temporal tracking for optional same-video sibling `distractor_bool`.
    """
    device = rgb_u8.device
    if pre_converted:
        frames = rgb_u8 if rgb_u8.dtype == torch.float32 else rgb_u8.to(dtype=torch.float32)
        masks = masks_f32
        ignore = ignore_bool
        distractor = distractor_bool
        bsz, t_len, _, h, w = frames.shape
    else:
        bsz, t_len, h, w, _ = rgb_u8.shape
        frames = rgb_u8.permute(0, 1, 4, 2, 3).contiguous().to(dtype=torch.float32).mul_(1.0 / 255.0)
        masks = masks_f32.unsqueeze(2)  # (B, T, 1, H, W)
        ignore = (
            ignore_bool.unsqueeze(2).to(dtype=torch.float32) if ignore_bool is not None else None
        )
        distractor = (
            distractor_bool.unsqueeze(2).to(dtype=torch.float32) if distractor_bool is not None else None
        )
    if distractor is None and b1_paste_to_distractor and return_distractor:
        distractor = torch.zeros_like(masks)
    valid = valid_bool

    # Optional pre-augmentation tiny-preserving resize directly on `_copy_stream`
    if not pre_converted and target_hw is not None and int(target_hw) > 0:
        frames, masks, ignore, distractor, min_prompt_pixels = _pre_resize_vos_tensors(
            frames, masks, ignore, distractor, target_hw, min_prompt_pixels
        )
        h, w = frames.shape[-2], frames.shape[-1]

    min_px_eff: float | torch.Tensor = (
        min_prompt_pixels_tensor if min_prompt_pixels_tensor is not None else float(min_prompt_pixels)
    )
    p_hflip: float | torch.Tensor = probs_tensor[0] if probs_tensor is not None else float(hflip_prob)
    p_aff: float | torch.Tensor = probs_tensor[1] if probs_tensor is not None else float(affine_prob)
    p_cj: float | torch.Tensor = probs_tensor[2] if probs_tensor is not None else float(color_jitter_prob)
    p_rev: float | torch.Tensor = probs_tensor[3] if probs_tensor is not None else float(temporal_reverse_prob)
    p_occ: float | torch.Tensor = probs_tensor[4] if probs_tensor is not None else float(occ_aug_prob)
    p_cp: float | torch.Tensor = probs_tensor[5] if probs_tensor is not None else float(copy_paste_prob)
    p_hd: float | torch.Tensor = probs_tensor[6] if probs_tensor is not None else float(hard_distractor_prob)
    p_tz: float | torch.Tensor = probs_tensor[7] if probs_tensor is not None else float(tiny_zoom_prob)
    p_zi: float | torch.Tensor = probs_tensor[8] if probs_tensor is not None else float(tiny_zoom_in_prob)
    p_sj: float | torch.Tensor = probs_tensor[9] if probs_tensor is not None else float(scale_jitter_prob)
    p_ar: float | torch.Tensor = probs_tensor[10] if probs_tensor is not None else float(aniso_ar_prob)
    p_as: float | torch.Tensor = probs_tensor[11] if probs_tensor is not None else float(anchor_swap_prob)
    p_ts: float | torch.Tensor = probs_tensor[12] if probs_tensor is not None else float(temporal_stride_prob)
    p_pfd: float | torch.Tensor = probs_tensor[13] if probs_tensor is not None else float(frame_photo_drift_prob)
    p_bl: float | torch.Tensor = probs_tensor[14] if probs_tensor is not None else float(frame_blur_prob)
    _has_b1_slots = probs_tensor is not None and probs_tensor.numel() >= 22
    p_b1: float | torch.Tensor = probs_tensor[19] if _has_b1_slots else float(b1_longstride_prob)
    p_b1_occ: float | torch.Tensor = probs_tensor[20] if _has_b1_slots else float(b1_occ_prob)
    p_b1_dp: float | torch.Tensor = probs_tensor[21] if _has_b1_slots else float(b1_dist_paste_prob)
    b1_active = bool(training and b1_longstride_prob > 0.0 and t_len > 1)
    do_b1: torch.Tensor | None = None
    if b1_active:
        do_b1 = torch.rand((bsz,), device=device, generator=generator) < p_b1
        if b1_skip_mask is not None:
            do_b1 = do_b1 & (~b1_skip_mask.to(device=device, dtype=torch.bool))

    if training:
        # 1a. Optional temporal reversal (ONLY on clips where frame T-1 is valid & >= min_prompt_pixels)
        if temporal_reverse_prob > 0.0 and t_len > 1:
            last_ok = valid[:, -1] & (masks[:, -1].sum(dim=(1, 2, 3)) >= min_px_eff)
            rev_draw = torch.rand((bsz,), device=device, generator=generator) < p_rev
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
            frame_ok = valid & (masks.sum(dim=(2, 3, 4)) >= min_px_eff)  # (B, T)
            cand_scores = torch.rand((bsz, t_len), device=device, generator=generator)
            cand_scores = torch.where(frame_ok, cand_scores, torch.full_like(cand_scores, -1.0))
            cand_scores[:, 0] = -2.0  # force candidate anchor from t >= 1
            best_score, anchor_t = cand_scores.max(dim=1)  # (B,)
            do_swap = (best_score >= 0.0) & (
                torch.rand((bsz,), device=device, generator=generator) < p_as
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

        # 1c. Optional Temporal Stride: Gen 9 Fix 3 `monotonic` (strictly forward, repeated tails masked invalid)
        #     OR legacy `legacy_v2` / 2x ping-pong (preserving t=0 and backward-compat tests)
        ts_mode = (
            str(temporal_stride_mode).strip().lower()
            if temporal_stride_mode is not None
            else ("legacy_v2" if temporal_stride_v2 else "legacy_pingpong")
        )
        if temporal_stride_prob > 0.0 and t_len >= 4 and ts_mode != "off":
            do_stride = torch.rand((bsz,), device=device, generator=generator) < p_ts
            pp_key = (device, t_len)
            valid_keep_b: torch.Tensor | None = None
            if ts_mode == "monotonic":
                def _build_mono_tbl() -> tuple[torch.Tensor, torch.Tensor]:
                    evens = list(range(0, t_len, 2))
                    if evens[-1] != t_len - 1:
                        evens.append(t_len - 1)
                    r0 = evens + [t_len - 1] * max(0, t_len - len(evens))
                    v0 = [True] * len(evens) + [False] * max(0, t_len - len(evens))
                    jump = min(3, t_len - 2)
                    s1 = [0] + list(range(jump, t_len))
                    r1 = s1 + [t_len - 1] * max(0, t_len - len(s1))
                    v1 = [True] * len(s1) + [False] * max(0, t_len - len(s1))
                    mid = max(2, t_len // 2 - 1)
                    gap = min(2, t_len - mid - 1)
                    s2 = list(range(0, mid)) + list(range(mid + gap, t_len))
                    r2 = s2 + [t_len - 1] * max(0, t_len - len(s2))
                    v2 = [True] * len(s2) + [False] * max(0, t_len - len(s2))
                    return (
                        torch.tensor([r0[:t_len], r1[:t_len], r2[:t_len]], dtype=torch.long, device=device),
                        torch.tensor([v0[:t_len], v1[:t_len], v2[:t_len]], dtype=torch.bool, device=device),
                    )
                if torch.compiler.is_compiling():
                    m_tbl, mv_tbl = _build_mono_tbl()
                else:
                    cached_m = _STRIDE_MONO_PERM_CACHE.get(pp_key)
                    if cached_m is None:
                        cached_m = _build_mono_tbl()
                        _STRIDE_MONO_PERM_CACHE[pp_key] = cached_m
                    m_tbl, mv_tbl = cached_m
                u_m = torch.rand((bsz,), device=device, generator=generator)
                row_sel = torch.where(
                    u_m < 0.34,
                    torch.zeros((bsz,), dtype=torch.long, device=device),
                    torch.where(
                        u_m < 0.67,
                        torch.ones((bsz,), dtype=torch.long, device=device),
                        torch.full((bsz,), 2, dtype=torch.long, device=device),
                    ),
                )
                pp_perm = m_tbl[row_sel]
                valid_keep_b = mv_tbl[row_sel]
            elif ts_mode == "legacy_v2":
                def _build_s2_tbl() -> torch.Tensor:
                    evens = list(range(0, t_len, 2))
                    last_odd = t_len - 1 if (t_len - 1) % 2 == 1 else t_len - 2
                    odds_desc = list(range(last_odd, 0, -2))
                    row0 = evens + odds_desc
                    jump = min(3, t_len - 2)
                    row1 = [0] + list(range(jump, t_len)) + list(range(1, jump))
                    mid = max(2, t_len // 2 - 1)
                    gap = min(2, t_len - mid - 1)
                    row2 = list(range(0, mid)) + list(range(mid + gap, t_len)) + list(range(mid, mid + gap))
                    return torch.tensor([row0, row1, row2], dtype=torch.long, device=device)
                if torch.compiler.is_compiling():
                    s2_tbl = _build_s2_tbl()
                else:
                    s2_tbl = _STRIDE_V2_PERM_CACHE.get(pp_key)
                    if s2_tbl is None:
                        s2_tbl = _build_s2_tbl()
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
                def _build_pp_base() -> torch.Tensor:
                    evens = list(range(0, t_len, 2))
                    last_odd = t_len - 1 if (t_len - 1) % 2 == 1 else t_len - 2
                    odds_desc = list(range(last_odd, 0, -2))
                    return torch.tensor(evens + odds_desc, dtype=torch.long, device=device).view(1, t_len)
                if torch.compiler.is_compiling():
                    pp_base = _build_pp_base()
                else:
                    pp_base = _PINGPONG_PERM_CACHE.get(pp_key)
                    if pp_base is None:
                        pp_base = _build_pp_base()
                        _PINGPONG_PERM_CACHE[pp_key] = pp_base
                pp_perm = pp_base.expand(bsz, t_len)
            t_idx = torch.arange(t_len, device=device).view(1, t_len).expand(bsz, t_len)
            perm = torch.where(do_stride.view(bsz, 1), pp_perm, t_idx)
            p5_rgb = perm.view(bsz, t_len, 1, 1, 1).expand(bsz, t_len, 3, h, w)
            p5_m = perm.view(bsz, t_len, 1, 1, 1).expand(bsz, t_len, 1, h, w)
            frames = frames.gather(1, p5_rgb)
            masks = masks.gather(1, p5_m)
            valid_gath = valid.gather(1, perm)
            if valid_keep_b is not None:
                valid = torch.where(do_stride.view(bsz, 1), valid_gath & valid_keep_b, valid)
            else:
                valid = valid_gath
            if ignore is not None:
                ignore = ignore.gather(1, p5_m)
            if distractor is not None:
                distractor = distractor.gather(1, p5_m)

        # 2 & 3. Fused Horizontal Flip + 4-Way Priority Cascade + Aniso AR + Gen 9 B1 Per-Frame Jump Composition
        if (
            affine_prob > 0.0
            or tiny_zoom_prob > 0.0
            or tiny_zoom_in_prob > 0.0
            or scale_jitter_prob > 0.0
            or aniso_ar_prob > 0.0
            or b1_active
        ):
            m0_hw = masks[:, 0, 0]  # (B, H, W)
            m0_area_px = m0_hw.sum(dim=(-2, -1))
            m0_area_frac = m0_area_px / float(max(1, h * w)) if not torch.compiler.is_compiling() else (
                m0_area_px / (masks.new_tensor(1.0) * (h * w)).clamp(min=1.0)
            )
            is_small_t0 = (m0_area_px < 256.0) | (m0_area_frac < 0.005)

            if affine_prob > 0.0:
                do_aff = torch.rand((bsz,), device=device, generator=generator) < p_aff
                s_lo, s_hi = float(scale_range[0]), float(scale_range[1])
                if scale_jitter_prob > 0.0:
                    # Gen 8B (`#763` §2.2): tiny-t0 zoom-out guard protects <256px / <0.5% targets from shrinking!
                    eff_aff_lo = torch.where(
                        is_small_t0,
                        torch.full((bsz,), max(1.0, s_lo), device=device),
                        torch.full((bsz,), s_lo, device=device),
                    )
                    eff_aff_hi = torch.where(
                        is_small_t0,
                        torch.full((bsz,), max(1.0, s_hi), device=device),
                        torch.full((bsz,), s_hi, device=device),
                    )
                    u_aff = torch.rand((bsz,), device=device, generator=generator)
                    scales = eff_aff_lo + u_aff * (eff_aff_hi - eff_aff_lo).clamp(min=0.0)
                else:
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

            # Priority 1: Large-object synthetic zoom-out (`tiny_zoom_prob`, (0.35, 0.55))
            do_tiny = torch.zeros((bsz,), dtype=torch.bool, device=device)
            if tiny_zoom_prob > 0.0:
                m_area_frac = masks.mean(dim=(1, 2, 3, 4))  # (B,)
                do_tiny = (
                    torch.rand((bsz,), device=device, generator=generator) < p_tz
                ) & (m_area_frac >= float(tiny_zoom_min_area_frac))
                tz_lo, tz_hi = tiny_zoom_scale_range
                tiny_scales = torch.empty((bsz,), device=device).uniform_(tz_lo, tz_hi, generator=generator)
                scales = torch.where(do_tiny, tiny_scales, scales)
                do_aff = do_aff | do_tiny

            # Priority 2: Tiny-object zoom-in (`tiny_zoom_in_prob`, (1.35, 1.80) on area <= 2.5%)
            do_zoom_in = torch.zeros((bsz,), dtype=torch.bool, device=device)
            if tiny_zoom_in_prob > 0.0:
                zi_a_lo, zi_a_hi = float(tiny_zoom_in_area_range[0]), float(tiny_zoom_in_area_range[1])
                do_zoom_in = (
                    (torch.rand((bsz,), device=device, generator=generator) < p_zi)
                    & (m0_area_frac >= zi_a_lo)
                    & (m0_area_frac <= zi_a_hi)
                    & (~do_tiny)
                )
                zi_lo, zi_hi = float(tiny_zoom_in_scale_range[0]), float(tiny_zoom_in_scale_range[1])
                zi_scales = torch.empty((bsz,), device=device).uniform_(zi_lo, zi_hi, generator=generator)
                scales = torch.where(do_zoom_in, zi_scales, scales)
                do_aff = do_aff | do_zoom_in

            # Priority 3 (Gen 8B R14 `#763`): Causal all-size ROI Scale-Jitter (`scale_jitter_prob=0.25`, (0.70, 1.65))
            do_sj = torch.zeros((bsz,), dtype=torch.bool, device=device)
            do_sj_zoom_in = torch.zeros((bsz,), dtype=torch.bool, device=device)
            if scale_jitter_prob > 0.0:
                do_sj = (
                    (torch.rand((bsz,), device=device, generator=generator) < p_sj)
                    & (~do_tiny)
                    & (~do_zoom_in)
                )
                sj_lo, sj_hi = float(scale_jitter_range[0]), float(scale_jitter_range[1])
                eff_sj_lo = torch.where(
                    is_small_t0,
                    torch.full((bsz,), max(1.0, sj_lo), device=device),
                    torch.full((bsz,), sj_lo, device=device),
                )
                eff_sj_hi = torch.where(
                    is_small_t0,
                    torch.full((bsz,), max(1.0, sj_hi), device=device),
                    torch.full((bsz,), sj_hi, device=device),
                )
                u_sj = torch.rand((bsz,), device=device, generator=generator)
                sj_scales = eff_sj_lo + u_sj * (eff_sj_hi - eff_sj_lo).clamp(min=0.0)
                scales = torch.where(do_sj, sj_scales, scales)
                do_sj_zoom_in = do_sj & (sj_scales > 1.0)
                # Keep rotation 0 deg on causal ROI-Zoom close-ups (matching R14 a0fd570)
                angles_rad = torch.where(do_sj_zoom_in, torch.zeros_like(angles_rad), angles_rad)
                do_aff = do_aff | do_sj

            if aniso_ar_prob > 0.0:
                do_ar = torch.rand((bsz,), device=device, generator=generator) < p_ar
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

            do_target_center = do_zoom_in | do_sj_zoom_in
            if scale_jitter_prob > 0.0:
                # Causal t=0 bbox-preserving target-centered translation for BOTH do_zoom_in & do_sj_zoom_in!
                ys_zi, xs_zi = _get_spatial_coords(device, h, w)
                m0_mass = m0_area_px.clamp(min=1.0)
                cy_px = (m0_hw.sum(dim=-1) * ys_zi.view(1, h)).sum(dim=-1) / m0_mass
                cx_px = (m0_hw.sum(dim=-2) * xs_zi.view(1, w)).sum(dim=-1) / m0_mass
                cx_n = (cx_px + 0.5) * (2.0 / w) - 1.0
                cy_n = (cy_px + 0.5) * (2.0 / h) - 1.0
                row_has = m0_hw.amax(dim=-1) > 0.5
                col_has = m0_hw.amax(dim=-2) > 0.5
                ys_row = ys_zi.view(1, h)
                xs_col = xs_zi.view(1, w)
                z_row = torch.zeros_like(ys_row)
                z_col = torch.zeros_like(xs_col)
                y_min_n = (torch.where(row_has, ys_row, z_row + (h - 1)).amin(dim=-1) + 0.5) * (2.0 / h) - 1.0
                y_max_n = (torch.where(row_has, ys_row, z_row).amax(dim=-1) + 0.5) * (2.0 / h) - 1.0
                x_min_n = (torch.where(col_has, xs_col, z_col + (w - 1)).amin(dim=-1) + 0.5) * (2.0 / w) - 1.0
                x_max_n = (torch.where(col_has, xs_col, z_col).amax(dim=-1) + 0.5) * (2.0 / w) - 1.0

                lim_x = (1.0 - inv_sx).clamp(min=0.0)
                lim_y = (1.0 - inv_sy).clamp(min=0.0)
                bb_lo_x = torch.maximum(-lim_x, x_max_n - inv_sx)
                bb_hi_x = torch.minimum(lim_x, x_min_n + inv_sx)
                bb_lo_y = torch.maximum(-lim_y, y_max_n - inv_sy)
                bb_hi_y = torch.minimum(lim_y, y_min_n + inv_sy)
                fit_x = bb_lo_x <= bb_hi_x
                fit_y = bb_lo_y <= bb_hi_y

                j_mag = torch.where(do_zoom_in, torch.full((bsz,), 0.10, device=device), torch.full((bsz,), 0.15, device=device))
                jx = torch.empty((bsz,), device=device).uniform_(-1.0, 1.0, generator=generator) * j_mag
                jy = torch.empty((bsz,), device=device).uniform_(-1.0, 1.0, generator=generator) * j_mag
                tx_c = torch.where(fit_x, (cx_n + jx).clamp(bb_lo_x, bb_hi_x), (cx_n + jx).clamp(-lim_x, lim_x))
                ty_c = torch.where(fit_y, (cy_n + jy).clamp(bb_lo_y, bb_hi_y), (cy_n + jy).clamp(-lim_y, lim_y))
                tx = torch.where(do_target_center, tx_c, tx)
                ty = torch.where(do_target_center, ty_c, ty)
            elif tiny_zoom_in_prob > 0.0:
                # Legacy bit-exact target-centered zoom-in when scale_jitter_prob == 0.0
                ys_zi, xs_zi = _get_spatial_coords(device, h, w)
                m0_mass_zi = m0_area_px.clamp(min=1.0)
                cy_px_zi = (m0_hw.sum(dim=-1) * ys_zi.view(1, h)).sum(dim=-1) / m0_mass_zi
                cx_px_zi = (m0_hw.sum(dim=-2) * xs_zi.view(1, w)).sum(dim=-1) / m0_mass_zi
                cx_norm_zi = (cx_px_zi + 0.5) * (2.0 / w) - 1.0
                cy_norm_zi = (cy_px_zi + 0.5) * (2.0 / h) - 1.0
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
                do_flip = torch.rand((bsz,), device=device, generator=generator) < p_hflip
                flip_sign = torch.where(do_flip, torch.full((bsz,), -1.0, device=device), eye_c)
            else:
                do_flip = torch.zeros((bsz,), dtype=torch.bool, device=device)
                flip_sign = eye_c

            tx_eff = torch.where(do_target_center, tx, flip_sign * tx)
            theta = torch.stack(
                [
                    torch.stack([flip_sign * cos_ax, -sin_ax, tx_eff], dim=-1),
                    torch.stack([flip_sign * sin_ay, cos_ay, ty], dim=-1),
                ],
                dim=1,
            )  # (B, 2, 3)

            if b1_active and do_b1 is not None:
                # Gen 9 B1 Sub-Mechanism A (`#814` §4.2): Single-pass composed per-frame jump + scale + rot on t>=1!
                # t=0 uses strictly `theta` (exact prompt invariance); t>=1 composes `theta @ theta_jump_t`.
                is_drift = (torch.rand((bsz,), device=device, generator=generator) < 0.5).view(bsz, 1)
                s_b1 = torch.exp(
                    torch.empty((bsz, t_len), device=device).uniform_(
                        math.log(0.55), math.log(1.85), generator=generator
                    )
                )
                s_b1 = torch.where(is_small_t0.view(bsz, 1), s_b1.clamp(min=0.85), s_b1)
                inv_s_b1 = 1.0 / s_b1
                rot_b1 = torch.empty((bsz, t_len), device=device).uniform_(
                    -12.0 * math.pi / 180.0, 12.0 * math.pi / 180.0, generator=generator
                )
                cos_b1 = torch.cos(rot_b1) * inv_s_b1
                sin_b1 = torch.sin(rot_b1) * inv_s_b1
                dx_b1 = torch.empty((bsz, t_len), device=device).uniform_(-0.28, 0.28, generator=generator)
                dy_b1 = torch.empty((bsz, t_len), device=device).uniform_(-0.28, 0.28, generator=generator)
                tx_drift = dx_b1.cumsum(dim=1).clamp(-0.72, 0.72)
                ty_drift = dy_b1.cumsum(dim=1).clamp(-0.72, 0.72)
                tx_tele = torch.empty((bsz, t_len), device=device).uniform_(-0.72, 0.72, generator=generator)
                ty_tele = torch.empty((bsz, t_len), device=device).uniform_(-0.72, 0.72, generator=generator)
                tx_j = torch.where(is_drift, tx_drift, tx_tele)
                ty_j = torch.where(is_drift, ty_drift, ty_tele)

                is_b1_prop = do_b1.view(bsz, 1) & (torch.arange(t_len, device=device).view(1, t_len) >= 1)
                one_bt = torch.ones((bsz, t_len), device=device)
                zero_bt = torch.zeros((bsz, t_len), device=device)
                j00 = torch.where(is_b1_prop, cos_b1, one_bt)
                j01 = torch.where(is_b1_prop, -sin_b1, zero_bt)
                j02 = torch.where(is_b1_prop, tx_j, zero_bt)
                j10 = torch.where(is_b1_prop, sin_b1, zero_bt)
                j11 = torch.where(is_b1_prop, cos_b1, one_bt)
                j12 = torch.where(is_b1_prop, ty_j, zero_bt)

                # Compose theta_bt = B_base @ J_t + b_base (exact matrix composition -> 1 single grid_sample!)
                b00 = theta[:, 0, 0].view(bsz, 1)
                b01 = theta[:, 0, 1].view(bsz, 1)
                b02 = theta[:, 0, 2].view(bsz, 1)
                b10 = theta[:, 1, 0].view(bsz, 1)
                b11 = theta[:, 1, 1].view(bsz, 1)
                b12 = theta[:, 1, 2].view(bsz, 1)
                c00 = b00 * j00 + b01 * j10
                c01 = b00 * j01 + b01 * j11
                c02 = b00 * j02 + b01 * j12 + b02
                c10 = b10 * j00 + b11 * j10
                c11 = b10 * j01 + b11 * j11
                c12 = b10 * j02 + b11 * j12 + b12
                theta_bt = torch.stack(
                    [
                        torch.stack([c00, c01, c02], dim=-1),
                        torch.stack([c10, c11, c12], dim=-1),
                    ],
                    dim=2,
                ).reshape(bsz * t_len, 2, 3)
                grid_bt = _affine_grid_2d(theta_bt, h, w)  # (B*T, H, W, 2)
                grid_t0 = grid_bt.view(bsz, t_len, h, w, 2)[:, 0]
                m0_warped = F.grid_sample(
                    masks[:, 0], grid_t0, mode="nearest", padding_mode="zeros", align_corners=False
                )
                keep_warp = (do_aff | do_flip | do_b1) & (m0_warped.sum(dim=(1, 2, 3)) >= min_px_eff)
                pad_mode_rgb = "border"
                f_warped = F.grid_sample(
                    frames.reshape(bsz * t_len, 3, h, w),
                    grid_bt,
                    mode="bilinear",
                    padding_mode=pad_mode_rgb,
                    align_corners=False,
                ).reshape(bsz, t_len, 3, h, w)
                # Per-frame OOB mean-pad on full grid_bt (`#814` §4.2): eliminates reflected ghosts on B1 jumps!
                oob_bt = ((grid_bt[..., 0].abs() > 1.0) | (grid_bt[..., 1].abs() > 1.0)).view(bsz, t_len, 1, h, w)
                if not zoom_out_mean_pad:
                    oob_bt = oob_bt & is_b1_prop.view(bsz, t_len, 1, 1, 1)
                mean_z, _ = _get_imagenet_norm(device)
                f_warped = torch.where(oob_bt, mean_z, f_warped)
            else:
                grid_base = _affine_grid_2d(theta, h, w)  # (B, H, W, 2)
                m0_warped = F.grid_sample(
                    masks[:, 0], grid_base, mode="nearest", padding_mode="zeros", align_corners=False
                )
                keep_warp = (do_aff | do_flip) & (m0_warped.sum(dim=(1, 2, 3)) >= min_px_eff)
                grid_bt = grid_base.unsqueeze(1).expand(bsz, t_len, h, w, 2).reshape(bsz * t_len, h, w, 2)
                # Gen 8B (`#763` Gap 3): border+OOB ImageNet-mean RGB fill eliminates reflected ghost targets/siblings!
                pad_mode_rgb = "border" if zoom_out_mean_pad else "reflection"
                f_warped = F.grid_sample(
                    frames.reshape(bsz * t_len, 3, h, w),
                    grid_bt,
                    mode="bilinear",
                    padding_mode=pad_mode_rgb,
                    align_corners=False,
                ).reshape(bsz, t_len, 3, h, w)
                if zoom_out_mean_pad:
                    oob = ((grid_base[..., 0].abs() > 1.0) | (grid_base[..., 1].abs() > 1.0)).view(bsz, 1, 1, h, w)
                    mean_z, _ = _get_imagenet_norm(device)
                    f_warped = torch.where(oob, mean_z, f_warped)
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
            do_flip = torch.rand((bsz,), device=device, generator=generator) < p_hflip
            m5 = do_flip.view(bsz, 1, 1, 1, 1)
            frames = torch.where(m5, frames.flip(dims=(-1,)), frames)
            masks = torch.where(m5, masks.flip(dims=(-1,)), masks)
            if ignore is not None:
                ignore = torch.where(m5, ignore.flip(dims=(-1,)), ignore)
            if distractor is not None:
                distractor = torch.where(m5, distractor.flip(dims=(-1,)), distractor)

        # 4. Optional Same-Batch Dynamic Copy-Paste Distractors (donor (b+1)%B; t=0 prompt strictly untouched!)
        if copy_paste_prob > 0.0 and bsz > 1:
            do_cp = torch.rand((bsz,), device=device, generator=generator) < p_cp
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
            grid_cp = _affine_grid_2d(theta_cp, h, w)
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
                if b1_paste_to_distractor:
                    distractor = torch.where(cp5, torch.maximum(distractor, d_m_clean), distractor)
                else:
                    distractor = torch.where(cp5, distractor * (1.0 - d_m_clean), distractor)

        # 4b. Gen 5 (`R5-2`) Self-Clone ("Evil Twin") Hard Distractor Copy-Paste (t=0 mask strictly invariant!)
        if hard_distractor_prob > 0.0:
            do_twin = torch.rand((bsz,), device=device, generator=generator) < p_hd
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
            grid_tw = _affine_grid_2d(theta_tw, h, w)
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
                if b1_paste_to_distractor:
                    distractor = torch.where(tw5, torch.maximum(distractor, twin_m_clean), distractor)
                else:
                    distractor = torch.where(tw5, distractor * (1.0 - twin_m_clean), distractor)

        # 4c. Gen 9 B1 Sub-Mechanism C (`#814` §4.4): Distinct-Clip (b+1)%B Per-Frame Distractor Paste + 50% t=0 Pop-In
        if b1_active and do_b1 is not None and bsz > 1:
            do_b1_dp = do_b1 & (torch.rand((bsz,), device=device, generator=generator) < p_b1_dp)
            donor_f_b1 = torch.roll(frames, shifts=-1, dims=0)
            donor_m_b1 = torch.roll(masks, shifts=-1, dims=0)
            s_dp = torch.empty((bsz, t_len), device=device).uniform_(0.65, 1.30, generator=generator)
            inv_s_dp = (1.0 / s_dp).reshape(bsz * t_len)
            tx_dp = torch.empty((bsz, t_len), device=device).uniform_(-0.55, 0.55, generator=generator).reshape(bsz * t_len)
            ty_dp = torch.empty((bsz, t_len), device=device).uniform_(-0.55, 0.55, generator=generator).reshape(bsz * t_len)
            z_dp = torch.zeros((bsz * t_len,), device=device)
            theta_dp = torch.stack(
                [
                    torch.stack([inv_s_dp, z_dp, tx_dp], dim=-1),
                    torch.stack([z_dp, inv_s_dp, ty_dp], dim=-1),
                ],
                dim=1,
            )
            grid_dp = _affine_grid_2d(theta_dp, h, w)
            df_dp = F.grid_sample(
                donor_f_b1.reshape(bsz * t_len, 3, h, w),
                grid_dp,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            ).reshape(bsz, t_len, 3, h, w)
            dm_dp = F.grid_sample(
                donor_m_b1.reshape(bsz * t_len, 1, h, w),
                grid_dp,
                mode="nearest",
                padding_mode="zeros",
                align_corners=False,
            ).reshape(bsz, t_len, 1, h, w)
            # 50% pop-in (t>=1 only) / 50% present at t=0 with 3x3 target-guard halo so t=0 prompt is strictly invariant!
            dp_popin = (torch.rand((bsz,), device=device, generator=generator) < 0.5).view(bsz, 1, 1, 1, 1)
            t0_guard_dp = F.max_pool2d(masks[:, 0], kernel_size=3, stride=1, padding=1).unsqueeze(1)
            dm_dp_t0 = torch.where(dp_popin, torch.zeros_like(dm_dp[:, :1]), dm_dp[:, :1] * (1.0 - t0_guard_dp))
            dm_dp_clean = torch.cat([dm_dp_t0, dm_dp[:, 1:]], dim=1)
            alpha_dp = F.avg_pool2d(
                dm_dp_clean.reshape(bsz * t_len, 1, h, w), kernel_size=3, stride=1, padding=1
            ).reshape(bsz, t_len, 1, h, w)
            f_dp = frames * (1.0 - alpha_dp) + df_dp * alpha_dp
            m_dp = torch.cat([masks[:, :1], masks[:, 1:] * (1.0 - dm_dp_clean[:, 1:])], dim=1)
            dp5 = do_b1_dp.view(bsz, 1, 1, 1, 1)
            frames = torch.where(dp5, f_dp, frames)
            masks = torch.where(dp5, m_dp, masks)
            if ignore is not None:
                ignore = torch.where(dp5, ignore * (1.0 - dm_dp_clean), ignore)
            if distractor is not None:
                if b1_paste_to_distractor:
                    distractor = torch.where(dp5, torch.maximum(distractor, dm_dp_clean), distractor)
                else:
                    distractor = torch.where(dp5, distractor * (1.0 - dm_dp_clean), distractor)

        # 5. Optional Synthetic Occlusion & Reappearance (legacy box mode OR Gen 5 `R5-1` 3-way OR Gen 9 B1 interior reappear)
        use_occ_v2 = bool(occ_aug_v2) or (
            occ_aug_mode is not None and str(occ_aug_mode).strip().lower() in ("v2", "v2_3way", "3way")
        ) or (b1_active and occ_aug_prob <= 0.0)
        if (occ_aug_prob > 0.0 or b1_active) and t_len > 1:
            do_occ_clip = (
                torch.rand((bsz,), device=device, generator=generator) < p_occ
                if occ_aug_prob > 0.0
                else torch.zeros((bsz,), dtype=torch.bool, device=device)
            )
            k_lo = max(1, min(int(occ_min_frames), t_len - 1))
            k_hi = max(k_lo, min(int(occ_max_frames), t_len - 1))
            k_run = torch.randint(k_lo, k_hi + 1, (bsz, 1), device=device, generator=generator)
            max_start = (t_len - k_run).clamp(min=1)
            u_start = torch.rand((bsz, 1), device=device, generator=generator)
            t_start = 1 + (u_start * max_start.to(torch.float32)).floor().to(torch.long)
            if b1_active and do_b1 is not None:
                # Gen 9 B1 Sub-Mechanism B (`#814` §4.3): non-double-occluding interior gap forcing reappearance at t=T-1!
                already_has_absent = (masks[:, 1:].sum(dim=(2, 3, 4)) < 0.5).amax(dim=1)
                do_b1_occ = do_b1 & (~already_has_absent) & (torch.rand((bsz,), device=device, generator=generator) < p_b1_occ)
                do_occ_clip = torch.where(do_b1, do_b1_occ, do_occ_clip)
                k_b1_hi = max(1, min(3, t_len - 2))
                k_b1 = torch.randint(1, k_b1_hi + 1, (bsz, 1), device=device, generator=generator)
                max_st_b1 = (t_len - 1 - k_b1).clamp(min=1)
                t_start_b1 = 1 + (u_start * max_st_b1.to(torch.float32)).floor().to(torch.long)
                b1_col = do_b1.view(bsz, 1)
                k_run = torch.where(b1_col, k_b1, k_run)
                t_start = torch.where(b1_col, t_start_b1, t_start)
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
            ys, xs = _get_spatial_coords(device, h, w)
            z_ys = torch.zeros_like(ys)
            z_xs = torch.zeros_like(xs)
            y_min = torch.where(row_has, ys, z_ys + h).amin(dim=-1)
            y_max = torch.where(row_has, ys, z_ys - 1.0).amax(dim=-1)
            x_min = torch.where(col_has, xs, z_xs + w).amin(dim=-1)
            x_max = torch.where(col_has, xs, z_xs - 1.0).amax(dim=-1)

            bh = (y_max - y_min + 1.0).clamp(min=16.0)
            bw = (x_max - x_min + 1.0).clamp(min=16.0)
            m_top = torch.empty((bsz, t_len), device=device).uniform_(0.15, 0.40, generator=generator) * bh + 6.0
            m_bot = torch.empty((bsz, t_len), device=device).uniform_(0.15, 0.40, generator=generator) * bh + 6.0
            m_lft = torch.empty((bsz, t_len), device=device).uniform_(0.15, 0.40, generator=generator) * bw + 6.0
            m_rgt = torch.empty((bsz, t_len), device=device).uniform_(0.15, 0.40, generator=generator) * bw + 6.0
            hm1_t = z_ys.new_zeros(()) + (h - 1)
            wm1_t = z_xs.new_zeros(()) + (w - 1)
            y0 = torch.minimum((y_min - m_top).clamp(min=0.0), hm1_t)
            y1 = torch.minimum((y_max + m_bot).clamp(min=0.0), hm1_t)
            x0 = torch.minimum((x_min - m_lft).clamp(min=0.0), wm1_t)
            x1 = torch.minimum((x_max + m_rgt).clamp(min=0.0), wm1_t)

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
                # Gen 5 (`R5-1`) 3-Way Branchless Realistic Occlusion (and Gen 9 B1 40% M1 / 60% M2 / 0% M3):
                #   Mode 1 (40%): Real-shape sweeping donor occluder (partial -> full -> partial reappearance)
                #   Mode 2 (35%, or 60% on do_b1): 50% full-frame cut-away / 50% out-of-FOV translation pan
                #   Mode 3 (25%, or 0% on do_b1): Scene-consistent local feathered patch
                mode_u = torch.rand((bsz,), device=device, generator=generator)
                is_m1 = (mode_u < 0.40).view(bsz, 1, 1, 1, 1)
                if b1_active and do_b1 is not None:
                    is_m2 = torch.where(do_b1, mode_u >= 0.40, (mode_u >= 0.40) & (mode_u < 0.75)).view(bsz, 1, 1, 1, 1)
                else:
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
                dy_min = torch.where(d_row, ys, z_ys + h).amin(dim=-1)
                dy_max = torch.where(d_row, ys, z_ys - 1.0).amax(dim=-1)
                dx_min = torch.where(d_col, xs, z_xs + w).amin(dim=-1)
                dx_max = torch.where(d_col, xs, z_xs - 1.0).amax(dim=-1)
                dbh = (dy_max - dy_min + 1.0).clamp(min=16.0)
                dbw = (dx_max - dx_min + 1.0).clamp(min=16.0)

                # Target & donor centers in normalized [-1, 1] grid coordinates
                has_fg_bt = y_max >= y_min
                cy_t = torch.where(has_fg_bt, 0.5 * (y_min + y_max), torch.zeros_like(y_min) + (0.5 * (h - 1)))
                cx_t = torch.where(has_fg_bt, 0.5 * (x_min + x_max), torch.zeros_like(x_min) + (0.5 * (w - 1)))
                d_ok_bt = dy_max >= dy_min
                cy_d = torch.where(d_ok_bt, 0.5 * (dy_min + dy_max), torch.zeros_like(dy_min) + (0.5 * (h - 1)))
                cx_d = torch.where(d_ok_bt, 0.5 * (dx_min + dx_max), torch.zeros_like(dx_min) + (0.5 * (w - 1)))

                if torch.compiler.is_compiling():
                    inv_wm1 = 2.0 / (w - 1)
                    inv_hm1 = 2.0 / (h - 1)
                else:
                    inv_wm1 = 2.0 / (w - 1) if w > 1 else 2.0
                    inv_hm1 = 2.0 / (h - 1) if h > 1 else 2.0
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
                max_side_n = torch.maximum(bh / h, bw / w) * 2.0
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
                grid_m1 = _affine_grid_2d(theta_m1, h, w)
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
                grid_pan = _affine_grid_2d(theta_pan, h, w)
                f_pan = F.grid_sample(
                    frames.reshape(bsz * t_len, 3, h, w),
                    grid_pan,
                    mode="bilinear",
                    padding_mode="border" if (zoom_out_mean_pad or b1_active) else "reflection",
                    align_corners=False,
                ).reshape(bsz, t_len, 3, h, w)
                if zoom_out_mean_pad or b1_active:
                    oob_pan = ((grid_pan[..., 0].abs() > 1.0) | (grid_pan[..., 1].abs() > 1.0)).view(bsz, t_len, 1, h, w)
                    if not zoom_out_mean_pad and do_b1 is not None:
                        oob_pan = oob_pan & do_b1.view(bsz, 1, 1, 1, 1)
                    mean_p, _ = _get_imagenet_norm(device)
                    f_pan = torch.where(oob_pan, mean_p, f_pan)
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
                if torch.compiler.is_compiling():
                    sy_r = h // 3
                    sx_r = w // 3
                    same_bg = torch.cat([frames[..., -sy_r:, :], frames[..., :-sy_r, :]], dim=-2)
                    same_bg = torch.cat([same_bg[..., :, -sx_r:], same_bg[..., :, :-sx_r]], dim=-1)
                else:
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
            do_cj = torch.rand((bsz,), device=device, generator=generator) < p_cj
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
            do_pfd = torch.rand((bsz,), device=device, generator=generator) < p_pfd
            g_rgb = torch.empty((bsz, t_len, 3, 1, 1), device=device).uniform_(0.92, 1.08, generator=generator)
            c_fr = torch.empty((bsz, t_len, 1, 1, 1), device=device).uniform_(0.90, 1.10, generator=generator)
            is_prop_t = torch.arange(t_len, device=device).view(1, t_len, 1, 1, 1) >= 1
            f_pfd = frames * g_rgb
            m_pfd = f_pfd.mean(dim=(-2, -1), keepdim=True)
            f_pfd = ((f_pfd - m_pfd) * c_fr + m_pfd).clamp_(0.0, 1.0)
            frames = torch.where(do_pfd.view(bsz, 1, 1, 1, 1) & is_prop_t, f_pfd, frames)

        if frame_blur_prob > 0.0 and t_len > 1:
            do_bl = torch.rand((bsz,), device=device, generator=generator) < p_bl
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
    mean, std = _get_imagenet_norm(device)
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


V9_LONGSAV_HARD_DOMAINS: frozenset[str] = V8_CLEAN_HARD_DOMAINS | frozenset({"sav_long", "lvis_pseudo"})
V9_LONGSAV_DOMAIN_CAPS: dict[str, float] = {
    "sav": 0.135,
    "sav_long": 0.135,
    "lvos_v2": 0.070,
    "mosev2": 0.070,
    "lvvis": 0.060,
    "mevisv2": 0.050,
    "lvis_pseudo": 0.028,
    "coco_pseudo": 0.008,
    "burst": 0.026,
    "davis2017": 0.008,
    "mots20": 0.018,
    "vkitti2": 0.015,
}


def compute_v9_mevis_lvis_longsav_balanced_weights(
    dataset_counts: dict[str, int],
    *,
    alpha: float = 0.75,
    hard_boost: float = 2.0,
    hard_domains: frozenset[str] | set[str] = V9_LONGSAV_HARD_DOMAINS,
    domain_caps: dict[str, float] = V9_LONGSAV_DOMAIN_CAPS,
    sav_floor: float = 0.135,
    sav_long_floor: float = 0.135,
    max_repeats: float = 5.0,
    small_hard_max_repeats: float = 6.5,
    small_domain_thresh: int = 100,
    ref_budget_clips: float = 100_000.0,
) -> dict[str, float]:
    """Compute Gen 9 `v9_mevis_lvis_longsav_balanced` per-domain sampling probabilities (`sum == 1.0`, `#814` §3.3).

    Splits the SA-V 27% family anchor 50/50 between `sav` (13.5%) and `sav_long` (13.5%) when
    `sav_long` is present, caps pseudo-video (`lvis_pseudo <= 2.8%`, `coco_pseudo <= 0.8%`),
    excludes `pvsg`, and preserves Other-28 Custom domains (`>= 45%`) under exact KKT projection.
    """
    clean_counts = {str(k): int(v) for k, v in dataset_counts.items() if int(v) > 0}
    if "pvsg" in clean_counts and len(clean_counts) > 1:
        clean_counts.pop("pvsg", None)
    if not clean_counts:
        return {}
    if "sav_long" not in clean_counts:
        # Graceful degradation on manifests without `sav_long`: keep full 27% SA-V floor/cap
        caps_fallback = dict(domain_caps)
        caps_fallback["sav"] = float(sav_floor + sav_long_floor)
        return compute_v6_natocc_balanced_weights(
            clean_counts,
            alpha=alpha,
            hard_boost=hard_boost,
            hard_domains=hard_domains,
            domain_caps=caps_fallback,
            sav_floor=float(sav_floor + sav_long_floor),
            max_repeats=max_repeats,
            small_hard_max_repeats=small_hard_max_repeats,
            small_domain_thresh=small_domain_thresh,
            ref_budget_clips=ref_budget_clips,
        )

    pos = clean_counts
    w = {
        k: (float(n) ** float(alpha)) * (float(hard_boost) if k in hard_domains else 1.0)
        for k, n in pos.items()
    }
    caps: dict[str, float] = {}
    for k, n in pos.items():
        rep_lim = (
            float(small_hard_max_repeats)
            if (k in hard_domains and n < int(small_domain_thresh))
            else float(max_repeats)
        )
        c_rep = rep_lim * float(n) / float(ref_budget_clips) if (rep_lim > 0.0 and ref_budget_clips > 0.0) else 1.0
        c_dom = float(domain_caps[k]) if k in domain_caps else 1.0
        caps[k] = min(c_rep, c_dom)
    apply_cap = sum(caps.values()) > 1.0 + 1e-9

    floors: dict[str, float] = {}
    if len(pos) > 1:
        if "sav" in pos and sav_floor > 0.0:
            floors["sav"] = min(float(sav_floor), caps["sav"]) if apply_cap else min(float(sav_floor), 1.0)
        if "sav_long" in pos and sav_long_floor > 0.0:
            floors["sav_long"] = (
                min(float(sav_long_floor), caps["sav_long"]) if apply_cap else min(float(sav_long_floor), 1.0)
            )

    locked: dict[str, float] = {}
    free = set(pos.keys())
    for _ in range(len(pos) + 6):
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


# Gen 9B (`#870` Lane 1): Gentler `v9_sav_long_balanced_v2` mix preserving full DAVIS/Custom share
# while retaining `sav_long`'s `+2.70 pp` SA-V leap (`sav=17.0%, sav_long=8.0%, lvos_v2=7.0%, mosev2=7.0%,
# lvvis=6.0%, mevisv2=3.5%, lvis_pseudo=2.0%, coco_pseudo=0.5%`; anchor sum 51.0% vs v9 v1 55.6%!).
V9_LONGSAV_V2_DOMAIN_CAPS: dict[str, float] = {
    "sav": 0.170,
    "sav_long": 0.080,
    "lvos_v2": 0.070,
    "mosev2": 0.070,
    "lvvis": 0.060,
    "mevisv2": 0.035,
    "lvis_pseudo": 0.020,
    "coco_pseudo": 0.005,
    "burst": 0.026,
    "davis2017": 0.008,
    "mots20": 0.018,
    "vkitti2": 0.015,
}


def compute_v9_sav_long_balanced_v2_weights(
    dataset_counts: dict[str, int],
    *,
    alpha: float = 0.75,
    hard_boost: float = 2.0,
    hard_domains: frozenset[str] | set[str] = V9_LONGSAV_HARD_DOMAINS,
    domain_caps: dict[str, float] = V9_LONGSAV_V2_DOMAIN_CAPS,
    sav_floor: float = 0.170,
    sav_long_floor: float = 0.080,
    max_repeats: float = 5.0,
    small_hard_max_repeats: float = 6.5,
    small_domain_thresh: int = 100,
    ref_budget_clips: float = 100_000.0,
) -> dict[str, float]:
    """Compute Gen 9B `v9_sav_long_balanced_v2` per-domain sampling probabilities (`sum == 1.0`, `#870` Lane 1)."""
    return compute_v9_mevis_lvis_longsav_balanced_weights(
        dataset_counts,
        alpha=alpha,
        hard_boost=hard_boost,
        hard_domains=hard_domains,
        domain_caps=domain_caps,
        sav_floor=sav_floor,
        sav_long_floor=sav_long_floor,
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
        multi_obj_k: int = 1,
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
        self.multi_obj_k = max(1, int(multi_obj_k))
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
            elif spec in (
                "v4_balanced_hard",
                "v6_natocc_balanced",
                "v6b_lvos_balanced",
                "v8_clean_balanced",
                "v9_mevis_lvis_longsav_balanced",
                "v9_sav_long_balanced_v2",
            ):
                if spec == "v9_sav_long_balanced_v2":
                    domain_p = compute_v9_sav_long_balanced_v2_weights(counts)
                elif spec == "v9_mevis_lvis_longsav_balanced":
                    domain_p = compute_v9_mevis_lvis_longsav_balanced_weights(counts)
                elif spec == "v8_clean_balanced":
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

        # Gen 10A (`#889` §1.2): Window-fair 1/min(group_size, K) reweighting inside each domain
        # so multi-object windows aren't oversampled by Kx while preserving exact domain shares!
        if self.multi_obj_k > 1 and getattr(dataset, "load_siblings", False) and hasattr(dataset, "sibling_group_sizes"):
            grp = np.maximum(1, dataset.sibling_group_sizes()).astype(np.float64)
            inv_mult = 1.0 / np.minimum(grp, float(self.multi_obj_k))
            if self._probs is not None:
                base_p = self._probs.copy()
                fair_p = np.zeros_like(base_p)
                for ds_i in range(len(dataset.dataset_names)):
                    dm = dataset.dataset_ids == ds_i
                    if not np.any(dm):
                        continue
                    dom_share = float(base_p[dm].sum())
                    if dom_share <= 0.0:
                        continue
                    w_sub = base_p[dm] * inv_mult[dm]
                    w_sum = float(w_sub.sum())
                    if w_sum > 0.0:
                        fair_p[dm] = dom_share * (w_sub / w_sum)
                fs = float(fair_p.sum())
                if fs > 0.0:
                    self._probs = fair_p / fs
            else:
                fs = float(inv_mult.sum())
                if fs > 0.0:
                    self._probs = inv_mult / fs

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
            self._pool.shutdown(wait=True)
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
        obj_valid_buf: np.ndarray | None = None,
        multi_obj_k: int = 1,
        target_t_len: int | None = None,
        long_span_stride_prob: float = 0.0,
    ) -> bool:
        """Assemble a batch directly into caller-owned pinned host buffers via memmap copies.

        Returns `True` iff at least one clip in `indices` contains non-empty ignore pixels.
        When `multi_obj_k > 1` and `obj_valid_buf` is provided, packs primary + up to `K-1`
        exact-window siblings into `mask_buf (B, K, T, H, W//8)` & `present_buf (B, K, T)` and
        writes any overflow siblings (`> K`) into `distractor_buf` (`#889`).
        """
        bsz = len(indices)
        has_ign_flags = [False] * bsz
        has_dist_flags = [False] * bsz
        eff_k = max(1, int(multi_obj_k))
        use_mo = (eff_k > 1) and (obj_valid_buf is not None)
        out_t = int(target_t_len) if (target_t_len is not None and int(target_t_len) > 0) else int(rgb_buf.shape[1])
        use_strided = (out_t != int(self.dataset.t_len)) or (float(long_span_stride_prob) > 0.0)
        if use_strided or use_mo:
            if not hasattr(self, "_stride_rng"):
                self._stride_rng = np.random.default_rng(self.seed + 31337 * (self.rank + 1))
            per_clip_seeds = self._stride_rng.integers(0, 1 << 31, size=bsz, dtype=np.int64)
        else:
            per_clip_seeds = None

        def _copy_one(b: int) -> None:
            c_idx = int(indices[b])
            c_rng = np.random.default_rng(int(per_clip_seeds[b])) if per_clip_seeds is not None else None
            f_idx = None
            if use_strided and c_rng is not None:
                if out_t != int(self.dataset.t_len):
                    f_idx = sample_monotonic_frame_indices(
                        self.dataset.t_len,
                        out_t,
                        c_rng,
                        long_span_prob=max(0.15, float(long_span_stride_prob)),
                    )
                elif float(c_rng.random()) < float(long_span_stride_prob):
                    f_idx = sample_monotonic_frame_indices(
                        self.dataset.t_len,
                        out_t,
                        c_rng,
                        long_span_prob=1.0,
                    )
            if use_mo and obj_valid_buf is not None:
                dist_b = distractor_buf[b] if distractor_buf is not None else None
                if f_idx is not None:
                    has_ign, has_dist, w, ds_id = self.dataset.read_multi_object_strided_into(
                        c_idx,
                        f_idx,
                        eff_k,
                        rgb_buf[b],
                        mask_buf[b],
                        valid_buf[b],
                        present_buf[b],
                        obj_valid_buf[b],
                        ignore_buf[b],
                        distractor_out=dist_b,
                        permute_slot0=True,
                        rng=c_rng,
                    )
                else:
                    has_ign, has_dist, w, ds_id = self.dataset.read_multi_object_into(
                        c_idx,
                        eff_k,
                        rgb_buf[b],
                        mask_buf[b],
                        valid_buf[b],
                        present_buf[b],
                        obj_valid_buf[b],
                        ignore_buf[b],
                        distractor_out=dist_b,
                        permute_slot0=True,
                        rng=c_rng,
                    )
                has_ign_flags[b] = has_ign
                has_dist_flags[b] = has_dist
                weight_buf[b] = w
                ds_id_buf[b] = ds_id
                return

            if f_idx is not None:
                has_ign, w, ds_id = self.dataset.read_clip_strided(
                    c_idx,
                    f_idx,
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
                    has_dist_flags[b] = self.dataset.read_distractor_strided_into(
                        c_idx, f_idx, distractor_buf[b]
                    )
                return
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
        multi_obj_k: int = 1,
    ) -> None:
        pw = w // 8
        k_mo = max(1, int(multi_obj_k))
        self.multi_obj_k = k_mo
        self.rgb = torch.empty((bsz, t_len, h, w, 3), dtype=torch.uint8, pin_memory=pin)
        if k_mo > 1:
            self.masks_p = torch.empty((bsz, k_mo, t_len, h, pw), dtype=torch.uint8, pin_memory=pin)
            self.present = torch.empty((bsz, k_mo, t_len), dtype=torch.uint8, pin_memory=pin)
            self.obj_valid: torch.Tensor | None = torch.empty((bsz, k_mo), dtype=torch.uint8, pin_memory=pin)
        else:
            self.masks_p = torch.empty((bsz, t_len, h, pw), dtype=torch.uint8, pin_memory=pin)
            self.present = torch.empty((bsz, t_len), dtype=torch.uint8, pin_memory=pin)
            self.obj_valid = None
        self.valid = torch.empty((bsz, t_len), dtype=torch.uint8, pin_memory=pin)
        self.ignore_p = torch.empty((bsz, t_len, h, pw), dtype=torch.uint8, pin_memory=pin)
        self.distractor_p: torch.Tensor | None = (
            torch.empty((bsz, t_len, h, pw), dtype=torch.uint8, pin_memory=pin) if load_distractors else None
        )
        self.weights = torch.empty((bsz,), dtype=torch.float32, pin_memory=pin)
        self.ds_ids = torch.empty((bsz,), dtype=torch.int64, pin_memory=pin)
        self.has_ignore: bool = False
        self.has_distractor: bool = False
        self.copy_done_event: torch.cuda.Event | None = None


class _GPUStageSlot:
    """Static reusable GPU staging slot for A2 two-phase H2D -> post-bwd aug (`#808` §2 A2)."""

    def __init__(
        self,
        bsz: int,
        t_len: int,
        h: int,
        w: int,
        device: torch.device,
        *,
        load_distractors: bool = False,
        multi_obj_k: int = 1,
    ) -> None:
        pw = w // 8
        k_mo = max(1, int(multi_obj_k))
        self.multi_obj_k = k_mo
        self.rgb_u8 = torch.empty((bsz, t_len, h, w, 3), dtype=torch.uint8, device=device)
        if k_mo > 1:
            self.masks_p = torch.empty((bsz, k_mo, t_len, h, pw), dtype=torch.uint8, device=device)
            self.obj_valid_u8: torch.Tensor | None = torch.empty((bsz, k_mo), dtype=torch.uint8, device=device)
        else:
            self.masks_p = torch.empty((bsz, t_len, h, pw), dtype=torch.uint8, device=device)
            self.obj_valid_u8 = None
        self.valid_u8 = torch.empty((bsz, t_len), dtype=torch.uint8, device=device)
        self.ignore_p = torch.empty((bsz, t_len, h, pw), dtype=torch.uint8, device=device)
        self.distractor_p: torch.Tensor | None = (
            torch.empty((bsz, t_len, h, pw), dtype=torch.uint8, device=device) if load_distractors else None
        )
        self.weights = torch.empty((bsz,), dtype=torch.float32, device=device)
        self.ds_ids = torch.empty((bsz,), dtype=torch.int64, device=device)
        self.max_bsz: int = int(bsz)
        self.cur_bsz: int = int(bsz)
        self.has_ignore: bool = False
        self.has_distractor: bool = False


class AsyncVOSBatchPrefetcher:
    """Multi-buffered pinned-memory + GPU-stream VOS batch prefetcher (`n_slots=12`, `#643` / `#808` A2+A4).

    Overlaps H2D transfer, bitmask unpack, pre-aug ProgRes resize, and GPU augmentations
    for up to `gpu_queue_depth` upcoming batches on a dedicated CUDA stream while the default
    stream executes step `t` forward/backward/optimizer. Supports A2 two-phase `ev_bwd_done`
    aug gating (`gate_aug_on_bwd=True`), A4 `POSIX_FADV_WILLNEED` 8-batch read-ahead, and
    Gen 9 B1 SymInt-compiled long-stride augmentations (0 recompiles across 256/384/512/640).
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
        fadvise_lookahead: int = 8,
        use_posix_fadvise: bool = True,
        gate_aug_on_bwd: bool = False,
        gate_aug_on_trunk_ready: bool = False,
        target_hw: int | None = None,
        target_t_len: int | None = None,
        long_span_stride_prob: float = 0.0,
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
        scale_jitter_prob: float | None = None,
        scale_jitter_range: tuple[float, float] | None = None,
        zoom_out_mean_pad: bool | None = None,
        aniso_ar_prob: float | None = None,
        anchor_swap_prob: float | None = None,
        anchor_swap_monotonic: bool | None = None,
        temporal_stride_prob: float | None = None,
        temporal_stride_v2: bool | None = None,
        temporal_stride_mode: str | None = None,
        b1_longstride_prob: float | None = None,
        b1_occ_prob: float | None = None,
        b1_dist_paste_prob: float | None = None,
        b1_mo_paste_prob: float | None = None,
        b1_paste_to_distractor: bool | None = None,
        b1_skip_datasets: Sequence[str] | None = ("sav_long", "lvos_v2"),
        occluder_sweep_prob: float | None = None,
        camera_affine_prob: float | None = None,
        aug_downscale_aa: bool | None = None,
        frame_photo_drift_prob: float | None = None,
        frame_blur_prob: float | None = None,
        double_buffer: bool = True,
        aug_kwargs: dict[str, Any] | None = None,
        worker_cpus: Sequence[int] | set[int] | None = None,
        load_distractors: bool | None = None,
        compile_gpu_aug: bool | None = None,
        gpu_aug_backend: str | None = None,
        multi_obj_k: int | None = None,
        target_batch_size: int | None = None,
        max_batch_size: int | None = None,
    ) -> None:
        self.loader = loader
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self.dtype = dtype
        self.training = bool(training)
        self.augment = bool(augment)
        self.double_buffer = bool(double_buffer and self.is_cuda)
        self._gpu_queue_depth = max(1, int(gpu_queue_depth))
        self._fadvise_lookahead = max(1, int(fadvise_lookahead))
        self._use_posix_fadvise = bool(use_posix_fadvise)
        self._gate_aug_on_bwd = bool(gate_aug_on_bwd and self.is_cuda and self.double_buffer)
        self._gate_aug_on_trunk_ready = bool(
            gate_aug_on_trunk_ready and (not self._gate_aug_on_bwd) and self.is_cuda and self.double_buffer
        )
        self._use_gated_aug = bool(self._gate_aug_on_bwd or self._gate_aug_on_trunk_ready)
        self._bwd_done_event: torch.cuda.Event | None = None
        self._trunk_ready_event: torch.cuda.Event | None = None
        self._target_t_len: int | None = (
            int(target_t_len) if (target_t_len is not None and int(target_t_len) > 0) else None
        )
        self._long_span_stride_prob = float(max(0.0, min(1.0, float(long_span_stride_prob))))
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
            ("scale_jitter_prob", scale_jitter_prob),
            ("aniso_ar_prob", aniso_ar_prob),
            ("anchor_swap_prob", anchor_swap_prob),
            ("temporal_stride_prob", temporal_stride_prob),
            ("b1_longstride_prob", b1_longstride_prob),
            ("b1_occ_prob", b1_occ_prob),
            ("b1_dist_paste_prob", b1_dist_paste_prob),
            ("frame_photo_drift_prob", frame_photo_drift_prob),
            ("frame_blur_prob", frame_blur_prob),
        ):
            if v is not None:
                self.aug_kwargs[k] = float(v)
        if scale_jitter_range is not None:
            self.aug_kwargs["scale_jitter_range"] = (float(scale_jitter_range[0]), float(scale_jitter_range[1]))
        if zoom_out_mean_pad is not None:
            self.aug_kwargs["zoom_out_mean_pad"] = bool(zoom_out_mean_pad)
        if occ_aug_v2 is not None:
            self.aug_kwargs["occ_aug_v2"] = bool(occ_aug_v2)
        if occ_max_frames is not None:
            self.aug_kwargs["occ_max_frames"] = max(1, int(occ_max_frames))
        if anchor_swap_monotonic is not None:
            self.aug_kwargs["anchor_swap_monotonic"] = bool(anchor_swap_monotonic)
        if temporal_stride_v2 is not None:
            self.aug_kwargs["temporal_stride_v2"] = bool(temporal_stride_v2)
        if temporal_stride_mode is not None:
            self.aug_kwargs["temporal_stride_mode"] = str(temporal_stride_mode)
        if b1_paste_to_distractor is not None:
            self.aug_kwargs["b1_paste_to_distractor"] = bool(b1_paste_to_distractor)
        if b1_mo_paste_prob is not None:
            self.aug_kwargs["b1_mo_paste_prob"] = float(max(0.0, min(1.0, float(b1_mo_paste_prob))))
        if occluder_sweep_prob is not None:
            self.aug_kwargs["occluder_sweep_prob"] = float(max(0.0, min(1.0, float(occluder_sweep_prob))))
        if camera_affine_prob is not None:
            self.aug_kwargs["camera_affine_prob"] = float(max(0.0, min(1.0, float(camera_affine_prob))))
        if aug_downscale_aa is not None:
            self.aug_kwargs["aug_downscale_aa"] = bool(aug_downscale_aa)

        ds = loader.dataset
        bsz = int(loader.batch_size)
        self._base_batch_size: int = bsz
        req_bsz = int(target_batch_size) if (target_batch_size is not None and int(target_batch_size) > 0) else bsz
        if req_bsz < bsz or (req_bsz % bsz) != 0:
            raise ValueError(
                f"target_batch_size={req_bsz} must be a positive multiple of base loader.batch_size={bsz}"
            )
        req_max_bsz = int(max_batch_size) if (max_batch_size is not None and int(max_batch_size) > 0) else req_bsz
        if req_max_bsz < req_bsz or (req_max_bsz % bsz) != 0:
            raise ValueError(
                f"max_batch_size={req_max_bsz} must be >= target_batch_size={req_bsz} and a multiple of "
                f"base loader.batch_size={bsz}"
            )
        self._target_batch_size: int = req_bsz
        self._max_batch_size: int = max(req_max_bsz, req_bsz)
        max_stack_k = max(1, self._max_batch_size // self._base_batch_size)
        if max_stack_k > 1:
            self._fadvise_lookahead = max(self._fadvise_lookahead, 2 * max_stack_k)
        self.multi_obj_k = (
            max(1, int(multi_obj_k))
            if multi_obj_k is not None
            else max(1, int(getattr(loader, "multi_obj_k", 1)))
        )
        slot_t_len = self._target_t_len if self._target_t_len is not None else int(ds.t_len)
        self._slot_t_len = slot_t_len
        self.load_distractors = (
            bool(load_distractors)
            if load_distractors is not None
            else bool(getattr(ds, "load_siblings", False) or bool(self.aug_kwargs.get("b1_paste_to_distractor", False)))
        )
        # Precompute 0-sync dataset_id -> b1_skip bool lookup table on target device (`#814` §4.1)
        skip_names = {str(x).strip().lower() for x in (b1_skip_datasets or ()) if str(x).strip()}
        ds_names = list(getattr(ds, "dataset_names", ()))
        if skip_names and ds_names:
            lut = [str(nm).strip().lower() in skip_names for nm in ds_names]
            self._b1_skip_ds_lut: torch.Tensor | None = torch.tensor(lut, dtype=torch.bool, device=self.device)
        else:
            self._b1_skip_ds_lut = None

        # Gen 10A (`#893` / `#901`): Resolve GPU aug backend ('triton' | 'compiled' | 'eager')
        if gpu_aug_backend is not None:
            req_bk = str(gpu_aug_backend).strip().lower()
            if req_bk not in ("triton", "compiled", "eager"):
                raise ValueError(f"Unsupported gpu_aug_backend={gpu_aug_backend!r}; expected 'triton', 'compiled', or 'eager'")
            eff_bk = req_bk if self.is_cuda else "eager"
        elif self.multi_obj_k > 1 and self.is_cuda:
            eff_bk = "triton"
        elif compile_gpu_aug is False:
            eff_bk = "eager"
        elif compile_gpu_aug is True and self.is_cuda:
            eff_bk = "compiled"
        elif self.is_cuda and self.training and self.augment and ds.height >= 256:
            eff_bk = "triton"
        else:
            eff_bk = "eager"
        if self.multi_obj_k > 1 and self.is_cuda and eff_bk != "triton":
            eff_bk = "triton"

        self._gpu_aug_backend: str = eff_bk
        self.gpu_aug_backend: str = eff_bk
        self._compile_gpu_aug: bool = bool(eff_bk == "compiled" and self.is_cuda)
        self.compile_gpu_aug: bool = self._compile_gpu_aug
        self._triton_aug_scratch: Any = None
        self._dataset_has_ignore: bool = bool(
            any(
                (int(getattr(sh, "_n_ignore", 0)) > 0) if getattr(sh, "_opened", False) else True
                for sh in getattr(ds, "shards", ())
            )
        )
        self._ever_enabled_augs: set[str] = self._collect_enabled_augs(
            self.aug_kwargs, self.prompt_jitter_prob, self.prompt_part_drop_prob
        )
        # Always cap compiled morph jitter at radius=3 so 256^2(r=1) -> 384^2(r=2) -> 512^2(r=3) -> 640^2 triggers 0 recompiles!
        self._pj_radius_cap: int = 3
        self._compiled_aug_fn: Any = None
        self._compiled_aug_sig: tuple[Any, ...] | None = None
        need_probs_buf = bool(self.is_cuda and eff_bk in ("triton", "compiled"))
        # [ASTRA-P2-18] Per-slot pinned probability ring synchronized via per-slot CUDA copy events
        # so rapid host refills across `gpu_queue_depth` never overwrite an in-flight H2D copy.
        n_prob_slots = max(4, int(self._gpu_queue_depth) + 2) if need_probs_buf else 0
        self._probs_host_ring: list[torch.Tensor] = [
            torch.zeros((_AUG_PROB_TENSOR_LEN,), dtype=torch.float32, pin_memory=True)
            for _ in range(n_prob_slots)
        ]
        self._probs_host_np_ring: list[np.ndarray] = [t.numpy() for t in self._probs_host_ring]
        self._probs_copy_events: list[torch.cuda.Event | None] = [None] * n_prob_slots
        self._probs_ring_idx: int = 0
        # Back-compat slot-0 aliases; active staging rotates slots via `_stage_probs_to_gpu`.
        self._probs_host_pin: torch.Tensor | None = self._probs_host_ring[0] if self._probs_host_ring else None
        self._probs_host_np: np.ndarray | None = self._probs_host_np_ring[0] if self._probs_host_np_ring else None
        self._probs_gpu: torch.Tensor | None = (
            torch.zeros((_AUG_PROB_TENSOR_LEN,), dtype=torch.float32, device=self.device) if need_probs_buf else None
        )
        eff_n_slots = max(2, int(n_slots)) if max_stack_k == 1 else max(2, int(n_slots), max_stack_k + 4)
        self._slots = [
            _HostSlot(
                bsz,
                slot_t_len,
                ds.height,
                ds.width,
                pin=self.is_cuda,
                load_distractors=self.load_distractors,
                multi_obj_k=self.multi_obj_k,
            )
            for _ in range(eff_n_slots)
        ]
        self._free_q: queue.Queue[int] = queue.Queue()
        self._ready_q: queue.Queue[int | BaseException | None] = queue.Queue()
        self._ready_overflow: deque[int] = deque()
        for i in range(len(self._slots)):
            self._free_q.put(i)

        self._worker_cpus: set[int] | None = (
            {int(c) for c in worker_cpus} if worker_cpus else None
        )
        self._stop = threading.Event()
        self._copy_stream = torch.cuda.Stream(device=self.device) if self.is_cuda else None
        self._gpu_ready_q: deque[tuple[VOSBatch, torch.cuda.Event]] = deque()
        # A2 static GPU staging ring & staged-H2D queue (allocated lazily on first A2 use)
        self._gpu_stage_ring: list[_GPUStageSlot] = []
        self._gpu_stage_free: deque[int] = deque()
        self._h2d_staged: deque[int] = deque()
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    def _ensure_gpu_stage_ring(self) -> None:
        if not self.is_cuda:
            return
        need_bsz = max(self._max_batch_size, self.get_batch_size())
        if self._gpu_stage_ring:
            if self._gpu_stage_ring[0].max_bsz >= need_bsz:
                return
            self.flush_gpu_queue()
            if self._copy_stream is not None:
                try:
                    self._copy_stream.synchronize()
                except Exception:
                    pass
            self._gpu_stage_ring.clear()
            self._gpu_stage_free.clear()
            self._h2d_staged.clear()
        ds = self.loader.dataset
        n_stage = max(2, self._gpu_queue_depth + 1)
        for idx in range(n_stage):
            self._gpu_stage_ring.append(
                _GPUStageSlot(
                    need_bsz,
                    self._slot_t_len,
                    ds.height,
                    ds.width,
                    self.device,
                    load_distractors=self.load_distractors,
                    multi_obj_k=self.multi_obj_k,
                )
            )
            self._gpu_stage_free.append(idx)

    @property
    def batch_size(self) -> int:
        with self._aug_lock:
            return self._target_batch_size

    def get_batch_size(self) -> int:
        with self._aug_lock:
            return self._target_batch_size

    def set_batch_size(self, batch_size: int | None) -> None:
        """Update logical on-GPU micro-batch size (`k * loader.batch_size`) without rebuilding DataLoader.

        Flushes staged GPU batches on transitions and resets `_triton_aug_scratch` so VRAM shrinks
        cleanly when stepping down (e.g. `16 -> 8 -> 4`) and Triton scratch shapes always stay valid.
        """
        new_bsz = (
            int(batch_size)
            if (batch_size is not None and int(batch_size) > 0)
            else self._base_batch_size
        )
        if new_bsz < self._base_batch_size or (new_bsz % self._base_batch_size) != 0:
            raise ValueError(
                f"target batch_size={new_bsz} must be a positive multiple of base loader.batch_size={self._base_batch_size}"
            )
        changed = False
        need_stage_grow = False
        with self._aug_lock:
            if self._target_batch_size != new_bsz:
                self._target_batch_size = new_bsz
                if new_bsz > self._max_batch_size:
                    self._max_batch_size = new_bsz
                    need_stage_grow = True
                changed = True
        if changed:
            self.flush_gpu_queue()
            if self._copy_stream is not None:
                try:
                    self._copy_stream.synchronize()
                except Exception:
                    pass
            self._triton_aug_scratch = None
            if need_stage_grow and self._gpu_stage_ring:
                self._gpu_stage_ring.clear()
                self._gpu_stage_free.clear()
                self._h2d_staged.clear()
            cur_k = max(1, new_bsz // self._base_batch_size)
            if cur_k > 1:
                self._fadvise_lookahead = max(self._fadvise_lookahead, 2 * cur_k)

    def set_bwd_done_event(self, ev: torch.cuda.Event | None) -> None:
        """Register the current step's post-backward CUDA event for A2 aug gating (`#808` §2 A2)."""
        self._bwd_done_event = ev

    def set_trunk_ready_event(self, ev: torch.cuda.Event | None) -> None:
        """Register the current step's `ev_trunk_ready` CUDA event for Gen 9B A2-v2 aug gating (`#866`)."""
        self._trunk_ready_event = ev

    @property
    def _prefetched(self) -> tuple[VOSBatch, torch.cuda.Event] | None:
        return self._gpu_ready_q[0] if self._gpu_ready_q else None

    @_prefetched.setter
    def _prefetched(self, val: tuple[VOSBatch, torch.cuda.Event] | None) -> None:
        self._gpu_ready_q.clear()
        if val is not None:
            self._gpu_ready_q.append(val)

    def set_target_size(self, hw: int | None) -> None:
        """Set pre-augmentation target square resolution (`256`, `384`, `512`, `640`, or `None`).

        Flushes any stale-resolution staged GPU batches on stage transitions (once per stage).
        """
        new_hw = int(hw) if (hw is not None and int(hw) > 0) else None
        changed = False
        with self._aug_lock:
            if self._target_hw != new_hw:
                self._target_hw = new_hw
                changed = True
        if changed:
            if self._gpu_ready_q:
                while self._gpu_ready_q:
                    _, ev = self._gpu_ready_q.popleft()
                    try:
                        ev.synchronize()
                    except Exception:
                        pass
            if self._h2d_staged:
                if self._copy_stream is not None:
                    try:
                        self._copy_stream.synchronize()
                    except Exception:
                        pass
                while self._h2d_staged:
                    self._gpu_stage_free.append(self._h2d_staged.popleft())

    def get_target_size(self) -> int | None:
        with self._aug_lock:
            return self._target_hw

    def flush_gpu_queue(self) -> int:
        """Synchronize and drop staged GPU batches (e.g. before Stage-4 T=16 or 640^2 switch)."""
        dropped = 0
        while self._gpu_ready_q:
            _, ev = self._gpu_ready_q.popleft()
            try:
                ev.synchronize()
            except Exception:
                pass
            dropped += 1
        if self._h2d_staged:
            if self._copy_stream is not None:
                try:
                    self._copy_stream.synchronize()
                except Exception:
                    pass
            while self._h2d_staged:
                self._gpu_stage_free.append(self._h2d_staged.popleft())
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
                # A4 (`#808` §2): Non-blocking POSIX_FADV_WILLNEED / MADV_WILLNEED 8 batches ahead!
                upcoming = self.loader.peek_upcoming_indices(self._fadvise_lookahead)
                for u_idx in upcoming:
                    self.loader.dataset.advise_clip(int(u_idx), use_fadvise=self._use_posix_fadvise)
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
                    obj_valid_buf=(slot.obj_valid.numpy() if slot.obj_valid is not None else None),
                    multi_obj_k=self.multi_obj_k,
                    target_t_len=self._target_t_len,
                    long_span_stride_prob=self._long_span_stride_prob,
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
        if batch.prompt_masks_k is not None:
            batch.prompt_masks_k.record_stream(stream)
        if batch.target_masks_k is not None:
            batch.target_masks_k.record_stream(stream)
        if batch.valid_objects is not None:
            batch.valid_objects.record_stream(stream)
        if batch.present_masks_k is not None:
            batch.present_masks_k.record_stream(stream)
        batch.sample_weights.record_stream(stream)
        batch.dataset_ids.record_stream(stream)

    @staticmethod
    def _collect_enabled_augs(
        aug_kw: dict[str, Any], pj_prob: float, ppd_prob: float
    ) -> set[str]:
        enabled: set[str] = set()
        defaults = {
            "hflip_prob": 0.5,
            "affine_prob": 0.75,
            "color_jitter_prob": 0.75,
            "temporal_reverse_prob": 0.25,
        }
        for key in _AUG_PROB_IDX:
            if key == "prompt_jitter_prob":
                v = float(pj_prob)
            elif key == "prompt_part_drop_prob":
                v = float(ppd_prob)
            else:
                v = float(aug_kw.get(key, defaults.get(key, 0.0)))
            if v > 0.0:
                enabled.add(key)
        return enabled

    def _get_or_build_compiled_aug(
        self,
        aug_kw: dict[str, Any],
        ever_on: frozenset[str],
        pj_cap: int,
        use_ignore: bool,
        use_distractor: bool,
        use_b1_skip: bool = False,
    ) -> Any:
        sj_r = aug_kw.get("scale_jitter_range", (0.70, 1.65))
        sj_t = (float(sj_r[0]), float(sj_r[1]))
        ts_mode_val = aug_kw.get("temporal_stride_mode", None)
        b1_p2d = bool(aug_kw.get("b1_paste_to_distractor", False))
        sig = (
            ever_on,
            bool(aug_kw.get("occ_aug_v2", False)),
            int(aug_kw.get("occ_max_frames", 3)),
            bool(aug_kw.get("anchor_swap_monotonic", True)),
            bool(aug_kw.get("temporal_stride_v2", False)),
            ts_mode_val,
            bool(aug_kw.get("zoom_out_mean_pad", False)),
            b1_p2d,
            bool(use_b1_skip),
            sj_t,
            int(pj_cap),
            bool(use_ignore),
            bool(use_distractor),
            self.dtype,
        )
        if self._compiled_aug_fn is not None and self._compiled_aug_sig == sig:
            return self._compiled_aug_fn

        static_kw: dict[str, Any] = {
            "hflip_prob": 1.0 if "hflip_prob" in ever_on else 0.0,
            "affine_prob": 1.0 if "affine_prob" in ever_on else 0.0,
            "color_jitter_prob": 1.0 if "color_jitter_prob" in ever_on else 0.0,
            "temporal_reverse_prob": 1.0 if "temporal_reverse_prob" in ever_on else 0.0,
            "occ_aug_prob": 1.0 if "occ_aug_prob" in ever_on else 0.0,
            "occ_aug_v2": bool(aug_kw.get("occ_aug_v2", False)),
            "occ_max_frames": int(aug_kw.get("occ_max_frames", 3)),
            "copy_paste_prob": 1.0 if "copy_paste_prob" in ever_on else 0.0,
            "hard_distractor_prob": 1.0 if "hard_distractor_prob" in ever_on else 0.0,
            "tiny_zoom_prob": 1.0 if "tiny_zoom_prob" in ever_on else 0.0,
            "tiny_zoom_in_prob": 1.0 if "tiny_zoom_in_prob" in ever_on else 0.0,
            "scale_jitter_prob": 1.0 if "scale_jitter_prob" in ever_on else 0.0,
            "scale_jitter_range": sj_t,
            "zoom_out_mean_pad": bool(aug_kw.get("zoom_out_mean_pad", False)),
            "aniso_ar_prob": 1.0 if "aniso_ar_prob" in ever_on else 0.0,
            "anchor_swap_prob": 1.0 if "anchor_swap_prob" in ever_on else 0.0,
            "anchor_swap_monotonic": bool(aug_kw.get("anchor_swap_monotonic", True)),
            "temporal_stride_prob": 1.0 if "temporal_stride_prob" in ever_on else 0.0,
            "temporal_stride_v2": bool(aug_kw.get("temporal_stride_v2", False)),
            "temporal_stride_mode": ts_mode_val,
            "b1_longstride_prob": 1.0 if "b1_longstride_prob" in ever_on else 0.0,
            "b1_occ_prob": 1.0 if "b1_longstride_prob" in ever_on else 0.0,
            "b1_dist_paste_prob": 1.0 if "b1_longstride_prob" in ever_on else 0.0,
            "b1_paste_to_distractor": b1_p2d,
            "frame_photo_drift_prob": 1.0 if "frame_photo_drift_prob" in ever_on else 0.0,
            "frame_blur_prob": 1.0 if "frame_blur_prob" in ever_on else 0.0,
        }
        has_pj = "prompt_jitter_prob" in ever_on
        has_ppd = "prompt_part_drop_prob" in ever_on
        out_dtype = self.dtype

        def _compiled_aug_core(
            frames_in: torch.Tensor,
            masks_f32: torch.Tensor,
            valid_g: torch.Tensor,
            ign_f32: torch.Tensor | None,
            dist_f32: torch.Tensor | None,
            probs_meta_g: torch.Tensor,
            b1_skip_g: torch.Tensor | None,
        ) -> tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
        ]:
            fr, mk, vo, io, do = gpu_vos_augment(
                frames_in,
                masks_f32,
                valid_g,
                ign_f32,
                training=True,
                dtype=out_dtype,
                distractor_bool=dist_f32,
                return_distractor=True,
                probs_tensor=probs_meta_g,
                min_prompt_pixels_tensor=probs_meta_g[18],
                b1_skip_mask=b1_skip_g,
                pre_converted=True,
                **static_kw,
            )
            pm = mk[:, 0]
            if has_pj:
                pm = _apply_prompt_morph_jitter(
                    pm,
                    prob=1.0,
                    max_radius=int(pj_cap),
                    prob_tensor=probs_meta_g[15],
                    eff_max_radius_tensor=probs_meta_g[17],
                    min_prompt_pixels_tensor=probs_meta_g[18],
                )
            if has_ppd:
                pm = _apply_prompt_part_drop(
                    pm,
                    prob=1.0,
                    prob_tensor=probs_meta_g[16],
                )
            pres = (mk.sum(dim=(2, 3, 4)) > 0.5) & vo
            return fr, pm, mk, vo, pres, io, do

        self._compiled_aug_fn = torch.compile(_compiled_aug_core, mode="default", dynamic=False)
        self._compiled_aug_sig = sig
        return self._compiled_aug_fn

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
        scale_jitter_prob: float | None = None,
        scale_jitter_range: tuple[float, float] | None = None,
        zoom_out_mean_pad: bool | None = None,
        aniso_ar_prob: float | None = None,
        anchor_swap_monotonic: bool | None = None,
        temporal_stride_v2: bool | None = None,
        temporal_stride_mode: str | None = None,
        b1_longstride_prob: float | None = None,
        b1_occ_prob: float | None = None,
        b1_dist_paste_prob: float | None = None,
        b1_mo_paste_prob: float | None = None,
        b1_paste_to_distractor: bool | None = None,
        occluder_sweep_prob: float | None = None,
        camera_affine_prob: float | None = None,
        aug_downscale_aa: bool | None = None,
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
        gating or WSD cooldown annealing in `docs/gen4_recipe_spec.md` .. `docs/gen9_sav_longstride_and_b1_aug_spec.md`).
        """
        with self._aug_lock:
            for key, val in (
                ("occ_aug_prob", occ_aug_prob),
                ("copy_paste_prob", copy_paste_prob),
                ("hard_distractor_prob", hard_distractor_prob),
                ("tiny_zoom_prob", tiny_zoom_prob),
                ("tiny_zoom_in_prob", tiny_zoom_in_prob),
                ("scale_jitter_prob", scale_jitter_prob),
                ("aniso_ar_prob", aniso_ar_prob),
                ("anchor_swap_prob", anchor_swap_prob),
                ("temporal_stride_prob", temporal_stride_prob),
                ("b1_longstride_prob", b1_longstride_prob),
                ("b1_occ_prob", b1_occ_prob),
                ("b1_dist_paste_prob", b1_dist_paste_prob),
                ("b1_mo_paste_prob", b1_mo_paste_prob),
                ("occluder_sweep_prob", occluder_sweep_prob),
                ("camera_affine_prob", camera_affine_prob),
                ("frame_photo_drift_prob", frame_photo_drift_prob),
                ("frame_blur_prob", frame_blur_prob),
                ("hflip_prob", hflip_prob),
                ("affine_prob", affine_prob),
                ("color_jitter_prob", color_jitter_prob),
                ("temporal_reverse_prob", temporal_reverse_prob),
            ):
                if val is not None:
                    fv = float(max(0.0, min(1.0, float(val))))
                    self.aug_kwargs[key] = fv
                    if fv > 0.0:
                        self._ever_enabled_augs.add(key)
            if scale_jitter_range is not None:
                self.aug_kwargs["scale_jitter_range"] = (
                    float(scale_jitter_range[0]),
                    float(scale_jitter_range[1]),
                )
            if zoom_out_mean_pad is not None:
                self.aug_kwargs["zoom_out_mean_pad"] = bool(zoom_out_mean_pad)
            if occ_aug_v2 is not None:
                self.aug_kwargs["occ_aug_v2"] = bool(occ_aug_v2)
            if occ_max_frames is not None:
                self.aug_kwargs["occ_max_frames"] = max(1, int(occ_max_frames))
            if anchor_swap_monotonic is not None:
                self.aug_kwargs["anchor_swap_monotonic"] = bool(anchor_swap_monotonic)
            if temporal_stride_v2 is not None:
                self.aug_kwargs["temporal_stride_v2"] = bool(temporal_stride_v2)
            if temporal_stride_mode is not None:
                self.aug_kwargs["temporal_stride_mode"] = str(temporal_stride_mode)
            if b1_paste_to_distractor is not None:
                self.aug_kwargs["b1_paste_to_distractor"] = bool(b1_paste_to_distractor)
            if aug_downscale_aa is not None:
                self.aug_kwargs["aug_downscale_aa"] = bool(aug_downscale_aa)
                if aug_downscale_aa:
                    self._ever_enabled_augs.add("aug_downscale_aa")
            if prompt_jitter_prob is not None:
                self.prompt_jitter_prob = float(max(0.0, min(1.0, float(prompt_jitter_prob))))
                if self.prompt_jitter_prob > 0.0:
                    self._ever_enabled_augs.add("prompt_jitter_prob")
            if prompt_jitter_radius is not None:
                self.prompt_jitter_radius = max(0, int(prompt_jitter_radius))
                self._pj_radius_cap = max(self._pj_radius_cap, min(3, self.prompt_jitter_radius))
            if prompt_part_drop_prob is not None:
                self.prompt_part_drop_prob = float(max(0.0, min(1.0, float(prompt_part_drop_prob))))
                if self.prompt_part_drop_prob > 0.0:
                    self._ever_enabled_augs.add("prompt_part_drop_prob")

    def get_aug_probs(self) -> dict[str, float]:
        """Return a thread-safe snapshot of current active augmentation probabilities."""
        with self._aug_lock:
            snap: dict[str, float] = {
                "occ_aug_prob": float(self.aug_kwargs.get("occ_aug_prob", 0.0)),
                "copy_paste_prob": float(self.aug_kwargs.get("copy_paste_prob", 0.0)),
                "hard_distractor_prob": float(self.aug_kwargs.get("hard_distractor_prob", 0.0)),
                "tiny_zoom_prob": float(self.aug_kwargs.get("tiny_zoom_prob", 0.0)),
                "tiny_zoom_in_prob": float(self.aug_kwargs.get("tiny_zoom_in_prob", 0.0)),
                "scale_jitter_prob": float(self.aug_kwargs.get("scale_jitter_prob", 0.0)),
                "aniso_ar_prob": float(self.aug_kwargs.get("aniso_ar_prob", 0.0)),
                "anchor_swap_prob": float(self.aug_kwargs.get("anchor_swap_prob", 0.0)),
                "temporal_stride_prob": float(self.aug_kwargs.get("temporal_stride_prob", 0.0)),
                "b1_longstride_prob": float(self.aug_kwargs.get("b1_longstride_prob", 0.0)),
                "b1_occ_prob": float(self.aug_kwargs.get("b1_occ_prob", 0.0)),
                "b1_dist_paste_prob": float(self.aug_kwargs.get("b1_dist_paste_prob", 0.0)),
                "b1_mo_paste_prob": float(self.aug_kwargs.get("b1_mo_paste_prob", 0.0)),
                "occluder_sweep_prob": float(self.aug_kwargs.get("occluder_sweep_prob", 0.0)),
                "camera_affine_prob": float(self.aug_kwargs.get("camera_affine_prob", 0.0)),
                "aug_downscale_aa": 1.0 if bool(self.aug_kwargs.get("aug_downscale_aa", False)) else 0.0,
                "frame_photo_drift_prob": float(self.aug_kwargs.get("frame_photo_drift_prob", 0.0)),
                "frame_blur_prob": float(self.aug_kwargs.get("frame_blur_prob", 0.0)),
                "prompt_jitter_prob": float(self.prompt_jitter_prob),
                "prompt_part_drop_prob": float(self.prompt_part_drop_prob),
            }
            return snap

    def _snapshot_aug_state(self) -> tuple[dict[str, Any], float, int, float, int | None, frozenset[str], int]:
        with self._aug_lock:
            return (
                dict(self.aug_kwargs),
                float(self.prompt_jitter_prob),
                int(self.prompt_jitter_radius),
                float(self.prompt_part_drop_prob),
                self._target_hw,
                frozenset(self._ever_enabled_augs),
                int(self._pj_radius_cap),
            )

    def _stage_probs_to_gpu(self, values: tuple[float, ...]) -> torch.Tensor:
        """Stage augmentation probabilities into the next free pinned ring slot and async-copy to `_probs_gpu`.

        Synchronizes only the reused ring slot's prior copy-complete event (already complete in steady
        state because `len(_probs_host_ring) >= gpu_queue_depth + 2`), preventing host/DMA races while
        keeping `_probs_gpu` storage address stable for `torch.compile` (`ASTRA-P2-18`).
        """
        assert self._probs_gpu is not None and self._probs_host_ring and self._copy_stream is not None
        n_slots = len(self._probs_host_ring)
        slot_idx = self._probs_ring_idx % n_slots
        self._probs_ring_idx = (slot_idx + 1) % n_slots
        prev_ev = self._probs_copy_events[slot_idx]
        if prev_ev is not None and not prev_ev.query():
            prev_ev.synchronize()
        buf_np = self._probs_host_np_ring[slot_idx]
        n_val = len(values)
        buf_np[:n_val] = values
        if n_val < len(buf_np):
            buf_np[n_val:] = 0.0
        self._probs_gpu.copy_(self._probs_host_ring[slot_idx], non_blocking=True)
        self._probs_copy_events[slot_idx] = self._copy_stream.record_event()
        return self._probs_gpu

    def _run_gpu_aug_from_tensors(
        self,
        rgb_g: torch.Tensor,
        masks_p_g: torch.Tensor,
        valid_g: torch.Tensor,
        ignore_p_g: torch.Tensor | None,
        distractor_p_g: torch.Tensor | None,
        weights_g: torch.Tensor,
        ds_ids_g: torch.Tensor,
        *,
        has_ignore: bool,
        has_distractor: bool,
        obj_valid_g: torch.Tensor | None = None,
    ) -> tuple[VOSBatch, torch.cuda.Event]:
        """Execute Triton / compiled / eager GPU aug on `_copy_stream` (caller holds stream ctx)."""
        assert self._copy_stream is not None
        ds = self.loader.dataset
        w = ds.width
        h_src = ds.height
        aug_kw, pj_prob, pj_rad, ppd_prob, target_hw, ever_on, pj_cap = self._snapshot_aug_state()
        b1_p2d = bool(aug_kw.get("b1_paste_to_distractor", False))
        b1_skip_g: torch.Tensor | None = (
            self._b1_skip_ds_lut[ds_ids_g] if self._b1_skip_ds_lut is not None else None
        )

        prompt_masks_k_out: torch.Tensor | None = None
        target_masks_k_out: torch.Tensor | None = None
        valid_objects_out: torch.Tensor | None = None
        present_masks_k_out: torch.Tensor | None = None

        use_triton_path = (
            self._gpu_aug_backend == "triton"
            and rgb_g.is_cuda
            and bool(self._probs_host_ring)
            and self._probs_gpu is not None
            and (self.training and self.augment or self.multi_obj_k > 1)
        )
        if use_triton_path:
            from second_opt.vos.vos_aug_triton import _VOSAugScratch, vos_aug_triton_forward

            if self._triton_aug_scratch is None:
                self._triton_aug_scratch = _VOSAugScratch(device=self.device)
            base_min_px = int(aug_kw.get("min_prompt_pixels", 8))
            eff_hw = int(target_hw) if (target_hw is not None and int(target_hw) > 0) else h_src
            eff_min_px = (
                max(1, int(round(base_min_px * (float(eff_hw) / float(h_src)) ** 2)))
                if eff_hw < h_src
                else base_min_px
            )
            probs_gpu = self._stage_probs_to_gpu(
                (
                    float(aug_kw.get("hflip_prob", 0.5)),
                    float(aug_kw.get("affine_prob", 0.75)),
                    float(aug_kw.get("color_jitter_prob", 0.75)),
                    float(aug_kw.get("temporal_reverse_prob", 0.25)),
                    float(aug_kw.get("occ_aug_prob", 0.0)),
                    float(aug_kw.get("copy_paste_prob", 0.0)),
                    float(aug_kw.get("hard_distractor_prob", 0.0)),
                    float(aug_kw.get("tiny_zoom_prob", 0.0)),
                    float(aug_kw.get("tiny_zoom_in_prob", 0.0)),
                    float(aug_kw.get("scale_jitter_prob", 0.0)),
                    float(aug_kw.get("aniso_ar_prob", 0.0)),
                    float(aug_kw.get("anchor_swap_prob", 0.0)),
                    float(aug_kw.get("temporal_stride_prob", 0.0)),
                    float(aug_kw.get("frame_photo_drift_prob", 0.0)),
                    float(aug_kw.get("frame_blur_prob", 0.0)),
                    float(pj_prob),
                    float(ppd_prob),
                    float(max(1, pj_rad)),
                    float(eff_min_px),
                    float(aug_kw.get("b1_longstride_prob", 0.0)),
                    float(aug_kw.get("b1_occ_prob", 0.65)),
                    float(aug_kw.get("b1_dist_paste_prob", 0.55)),
                    float(aug_kw.get("b1_mo_paste_prob", 0.0)),
                    float(self.multi_obj_k),
                    float(aug_kw.get("occluder_sweep_prob", 0.0)),
                    float(aug_kw.get("camera_affine_prob", 0.0)),
                    1.0 if bool(aug_kw.get("aug_downscale_aa", False)) else 0.0,
                )
            )
            sj_r = aug_kw.get("scale_jitter_range", (0.70, 1.65))
            frames, pm_t, mk_t, valid_out, pres_t, ign_t, dist_t, ov_t = vos_aug_triton_forward(
                rgb_g,
                masks_p_g,
                valid_g,
                ignore_p_g,
                distractor_p_g,
                probs_gpu,
                training=bool(self.training and self.augment),
                target_hw=target_hw,
                out_dtype=self.dtype,
                obj_valid_bool=obj_valid_g,
                b1_skip_mask=b1_skip_g,
                has_ignore=has_ignore,
                has_distractor=has_distractor,
                occ_aug_v2=bool(aug_kw.get("occ_aug_v2", False)),
                occ_max_frames=int(aug_kw.get("occ_max_frames", 3)),
                scale_jitter_range=(float(sj_r[0]), float(sj_r[1])),
                zoom_out_mean_pad=bool(aug_kw.get("zoom_out_mean_pad", False)),
                anchor_swap_monotonic=bool(aug_kw.get("anchor_swap_monotonic", True)),
                temporal_stride_mode=aug_kw.get("temporal_stride_mode", None),
                temporal_stride_v2=bool(aug_kw.get("temporal_stride_v2", False)),
                b1_paste_to_distractor=b1_p2d,
                pj_radius_cap=int(pj_cap),
                ever_has_blur=("frame_blur_prob" in ever_on),
                ever_has_prompt_jitter=("prompt_jitter_prob" in ever_on),
                ever_has_prompt_part_drop=("prompt_part_drop_prob" in ever_on),
                ever_has_occ_sweep=("occluder_sweep_prob" in ever_on),
                ever_has_downscale_aa=("aug_downscale_aa" in ever_on),
                scratch_bufs=self._triton_aug_scratch,
            )
            ignore_out = ign_t if has_ignore else None
            distractor_out = dist_t if (has_distractor or b1_p2d) else None
            if self.multi_obj_k > 1:
                prompt_masks_k_out = pm_t
                target_masks_k_out = mk_t
                valid_objects_out = ov_t
                present_masks_k_out = pres_t
                prompt_mask = pm_t[:, :1]
                masks_out = mk_t[:, :, :1]
                present_out = pres_t[:, :, 0]
            else:
                prompt_mask = pm_t
                masks_out = mk_t
                present_out = pres_t
        else:
            if self.multi_obj_k > 1:
                raise RuntimeError(
                    f"multi_obj_k={self.multi_obj_k} > 1 on CUDA requires gpu_aug_backend='triton' "
                    f"(got backend={self._gpu_aug_backend!r}, is_cuda={rgb_g.is_cuda})."
                )
            masks_f32 = unpack_bitmasks_torch(masks_p_g, width=w)
            ignore_bool = (
                unpack_bitmasks_torch(ignore_p_g, width=w) > 0.5 if ignore_p_g is not None else None
            )
            distractor_bool = (
                unpack_bitmasks_torch(distractor_p_g, width=w) > 0.5 if distractor_p_g is not None else None
            )
            use_compiled_path = (
                self._compile_gpu_aug
                and self.training
                and self.augment
                and bool(self._probs_host_ring)
                and self._probs_gpu is not None
            )
            if use_compiled_path:
                frames_f32 = rgb_g.permute(0, 1, 4, 2, 3).contiguous().to(dtype=torch.float32).mul_(1.0 / 255.0)
                masks_in = masks_f32.unsqueeze(2)
                use_ign_slot = bool(self._dataset_has_ignore or has_ignore)
                if use_ign_slot:
                    ign_in: torch.Tensor | None = (
                        ignore_bool.unsqueeze(2).to(dtype=torch.float32)
                        if ignore_bool is not None
                        else torch.zeros_like(masks_in)
                    )
                else:
                    ign_in = None
                use_dist_slot = bool(self.load_distractors or b1_p2d)
                if use_dist_slot:
                    dist_in: torch.Tensor | None = (
                        distractor_bool.unsqueeze(2).to(dtype=torch.float32)
                        if distractor_bool is not None
                        else torch.zeros_like(masks_in)
                    )
                else:
                    dist_in = None
                frames_f32, masks_in, ign_in, dist_in, eff_min_px = _pre_resize_vos_tensors(
                    frames_f32, masks_in, ign_in, dist_in, target_hw, int(aug_kw.get("min_prompt_pixels", 8))
                )
                # Uniform BF16 staging tensor across 256/384/512/640 cuts HBM traffic 2x with 0 extra compiles!
                frames_in = frames_f32.to(dtype=self.dtype) if self.dtype == torch.bfloat16 else frames_f32
                probs_gpu = self._stage_probs_to_gpu(
                    (
                        float(aug_kw.get("hflip_prob", 0.5)),
                        float(aug_kw.get("affine_prob", 0.75)),
                        float(aug_kw.get("color_jitter_prob", 0.75)),
                        float(aug_kw.get("temporal_reverse_prob", 0.25)),
                        float(aug_kw.get("occ_aug_prob", 0.0)),
                        float(aug_kw.get("copy_paste_prob", 0.0)),
                        float(aug_kw.get("hard_distractor_prob", 0.0)),
                        float(aug_kw.get("tiny_zoom_prob", 0.0)),
                        float(aug_kw.get("tiny_zoom_in_prob", 0.0)),
                        float(aug_kw.get("scale_jitter_prob", 0.0)),
                        float(aug_kw.get("aniso_ar_prob", 0.0)),
                        float(aug_kw.get("anchor_swap_prob", 0.0)),
                        float(aug_kw.get("temporal_stride_prob", 0.0)),
                        float(aug_kw.get("frame_photo_drift_prob", 0.0)),
                        float(aug_kw.get("frame_blur_prob", 0.0)),
                        float(pj_prob),
                        float(ppd_prob),
                        float(max(1, pj_rad)),
                        float(eff_min_px),
                        float(aug_kw.get("b1_longstride_prob", 0.0)),
                        float(aug_kw.get("b1_occ_prob", 0.65)),
                        float(aug_kw.get("b1_dist_paste_prob", 0.55)),
                        float(aug_kw.get("b1_mo_paste_prob", 0.0)),
                        float(self.multi_obj_k),
                        float(aug_kw.get("occluder_sweep_prob", 0.0)),
                        float(aug_kw.get("camera_affine_prob", 0.0)),
                        1.0 if bool(aug_kw.get("aug_downscale_aa", False)) else 0.0,
                    )
                )
                compiled_fn = self._get_or_build_compiled_aug(
                    aug_kw,
                    ever_on,
                    pj_cap,
                    use_ign_slot,
                    use_dist_slot,
                    use_b1_skip=(b1_skip_g is not None),
                )
                for _t_dyn in (frames_in, masks_in, ign_in, dist_in):
                    if _t_dyn is not None:
                        if self._max_batch_size > self._base_batch_size:
                            torch._dynamo.mark_dynamic(_t_dyn, 0)
                        torch._dynamo.mark_dynamic(_t_dyn, 3)
                        torch._dynamo.mark_dynamic(_t_dyn, 4)
                if self._max_batch_size > self._base_batch_size:
                    torch._dynamo.mark_dynamic(valid_g, 0)
                    if b1_skip_g is not None:
                        torch._dynamo.mark_dynamic(b1_skip_g, 0)
                frames, prompt_mask, masks_out, valid_out, present_out, ign_out, dist_out = compiled_fn(
                    frames_in, masks_in, valid_g, ign_in, dist_in, probs_gpu, b1_skip_g
                )
                ignore_out = ign_out if has_ignore else None
                distractor_out = dist_out if (has_distractor or b1_p2d) else None
            else:
                eager_kw = {
                    k: v
                    for k, v in aug_kw.items()
                    if k not in ("b1_mo_paste_prob", "occluder_sweep_prob", "camera_affine_prob", "aug_downscale_aa")
                }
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
                    b1_skip_mask=b1_skip_g,
                    **eager_kw,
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
            prompt_masks_k=prompt_masks_k_out,
            target_masks_k=target_masks_k_out,
            valid_objects=valid_objects_out,
            present_masks_k=present_masks_k_out,
        )
        return batch, ready_ev

    def _pop_ready_item(self, *, block: bool) -> int | None:
        """Pop one host slot index from `_ready_overflow` / `_ready_q` (raising any worker exception)."""
        if self._ready_overflow:
            return self._ready_overflow.popleft()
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
        return item

    def _try_pull_nonblocking_stack(self, stack_k: int) -> list[int] | None:
        """Strictly non-blocking pull of `stack_k` host slots (`[GB-P3-4]`).

        If fewer than `stack_k` slots are ready right now, pushes all popped indices back onto
        `_ready_overflow` in FIFO order and returns `None` so main-thread top-ups never stall.
        """
        pulled: list[int] = []
        for _ in range(stack_k):
            item = self._pop_ready_item(block=False)
            if item is None:
                for prev_item in reversed(pulled):
                    self._ready_overflow.appendleft(prev_item)
                return None
            pulled.append(item)
        return pulled

    def _stage_h2d_slot(self, *, block: bool = False) -> bool:
        """A2 Phase 1: Pure PCIe H2D copy into static GPU stage ring (0 SM compute during fwd/bwd)."""
        assert self._copy_stream is not None
        cur_bsz = self.get_batch_size()
        base_bsz = self._base_batch_size
        stack_k = max(1, cur_bsz // base_bsz)
        self._ensure_gpu_stage_ring()
        if not self._gpu_stage_free:
            return False
        pre_pulled: list[int] | None = None
        if stack_k > 1 and not block:
            pre_pulled = self._try_pull_nonblocking_stack(stack_k)
            if pre_pulled is None:
                return False
            item = pre_pulled[0]
        else:
            item_opt = self._pop_ready_item(block=block)
            if item_opt is None:
                return False
            item = item_opt
        st_idx = self._gpu_stage_free.popleft()
        st = self._gpu_stage_ring[st_idx]
        if stack_k == 1:
            slot = self._slots[item]
            st.cur_bsz = base_bsz
            st.has_ignore = bool(slot.has_ignore)
            st.has_distractor = bool(
                slot.has_distractor and slot.distractor_p is not None and st.distractor_p is not None
            )
            with torch.cuda.stream(self._copy_stream):
                st.rgb_u8[:base_bsz].copy_(slot.rgb, non_blocking=True)
                st.masks_p[:base_bsz].copy_(slot.masks_p, non_blocking=True)
                st.valid_u8[:base_bsz].copy_(slot.valid, non_blocking=True)
                if st.obj_valid_u8 is not None and slot.obj_valid is not None:
                    st.obj_valid_u8[:base_bsz].copy_(slot.obj_valid, non_blocking=True)
                if st.has_ignore:
                    st.ignore_p[:base_bsz].copy_(slot.ignore_p, non_blocking=True)
                if st.has_distractor and st.distractor_p is not None and slot.distractor_p is not None:
                    st.distractor_p[:base_bsz].copy_(slot.distractor_p, non_blocking=True)
                st.weights[:base_bsz].copy_(slot.weights, non_blocking=True)
                st.ds_ids[:base_bsz].copy_(slot.ds_ids, non_blocking=True)
                copy_ev = self._copy_stream.record_event()
                slot.copy_done_event = copy_ev
                self._free_q.put(item)
            self._h2d_staged.append(st_idx)
            return True

        # Dynamic ProgRes mbs stacking (`stack_k > 1`): copy k base host slots into one GPU stage slot,
        # releasing each host slot back to `_free_q` immediately (zero deadlock) and zero-filling any
        # non-ignore / non-distractor sub-slots when mixed across the k chunks.
        st.cur_bsz = cur_bsz
        sub_has_ignore: list[bool] = []
        sub_has_dist: list[bool] = []
        any_ignore = False
        any_dist = False
        try:
            for j in range(stack_k):
                if pre_pulled is not None:
                    item_j = pre_pulled[j]
                elif j > 0:
                    item_j_opt = self._pop_ready_item(block=True)
                    assert item_j_opt is not None
                    item_j = item_j_opt
                else:
                    item_j = item
                slot = self._slots[item_j]
                lo = j * base_bsz
                hi = lo + base_bsz
                s_ign = bool(slot.has_ignore)
                s_dist = bool(slot.has_distractor and slot.distractor_p is not None and st.distractor_p is not None)
                sub_has_ignore.append(s_ign)
                sub_has_dist.append(s_dist)
                any_ignore = any_ignore or s_ign
                any_dist = any_dist or s_dist
                with torch.cuda.stream(self._copy_stream):
                    st.rgb_u8[lo:hi].copy_(slot.rgb, non_blocking=True)
                    st.masks_p[lo:hi].copy_(slot.masks_p, non_blocking=True)
                    st.valid_u8[lo:hi].copy_(slot.valid, non_blocking=True)
                    if st.obj_valid_u8 is not None and slot.obj_valid is not None:
                        st.obj_valid_u8[lo:hi].copy_(slot.obj_valid, non_blocking=True)
                    if s_ign:
                        st.ignore_p[lo:hi].copy_(slot.ignore_p, non_blocking=True)
                    if s_dist and st.distractor_p is not None and slot.distractor_p is not None:
                        st.distractor_p[lo:hi].copy_(slot.distractor_p, non_blocking=True)
                    st.weights[lo:hi].copy_(slot.weights, non_blocking=True)
                    st.ds_ids[lo:hi].copy_(slot.ds_ids, non_blocking=True)
                    copy_ev = self._copy_stream.record_event()
                    slot.copy_done_event = copy_ev
                    self._free_q.put(item_j)
            if any_ignore or any_dist:
                with torch.cuda.stream(self._copy_stream):
                    if any_ignore:
                        for j, s_ign in enumerate(sub_has_ignore):
                            if not s_ign:
                                st.ignore_p[j * base_bsz : (j + 1) * base_bsz].zero_()
                    if any_dist and st.distractor_p is not None:
                        for j, s_dist in enumerate(sub_has_dist):
                            if not s_dist:
                                st.distractor_p[j * base_bsz : (j + 1) * base_bsz].zero_()
        except BaseException:
            self._gpu_stage_free.append(st_idx)
            raise
        st.has_ignore = any_ignore
        st.has_distractor = any_dist
        self._h2d_staged.append(st_idx)
        return True

    def _run_aug_on_staged(
        self,
        *,
        wait_bwd: bool = False,
        wait_event: torch.cuda.Event | None = None,
    ) -> tuple[VOSBatch, torch.cuda.Event] | None:
        """A2 / A2-v2 Phase 2: Run GPU aug on 1 H2D-staged slot on `_copy_stream` (FIFO-ordered safe reuse)."""
        assert self._copy_stream is not None
        if not self._h2d_staged:
            return None
        st_idx = self._h2d_staged.popleft()
        st = self._gpu_stage_ring[st_idx]
        n_b = int(st.cur_bsz)
        with torch.cuda.stream(self._copy_stream):
            if wait_event is not None:
                self._copy_stream.wait_event(wait_event)
            elif wait_bwd and self._bwd_done_event is not None:
                self._copy_stream.wait_event(self._bwd_done_event)
            valid_g = st.valid_u8[:n_b] > 0
            obj_valid_g = (st.obj_valid_u8[:n_b] > 0) if st.obj_valid_u8 is not None else None
            ignore_p_g = st.ignore_p[:n_b] if st.has_ignore else None
            distractor_p_g = (
                st.distractor_p[:n_b] if (st.has_distractor and st.distractor_p is not None) else None
            )
            # Clone tiny (B,) vectors so returned VOSBatch never aliases reusable stage slot buffers
            weights_g = st.weights[:n_b].clone()
            ds_ids_g = st.ds_ids[:n_b].clone()
            built = self._run_gpu_aug_from_tensors(
                st.rgb_u8[:n_b],
                st.masks_p[:n_b],
                valid_g,
                ignore_p_g,
                distractor_p_g,
                weights_g,
                ds_ids_g,
                has_ignore=st.has_ignore,
                has_distractor=st.has_distractor,
                obj_valid_g=obj_valid_g,
            )
        # FIFO ordering on `_copy_stream` guarantees aug reads finish before next H2D overwrites `st`
        self._gpu_stage_free.append(st_idx)
        return built

    def trigger_post_bwd_aug(self) -> int:
        """A2 (`#808` §2): Launch GPU aug on staged H2D slots strictly after `ev_bwd_done`."""
        if not (self._gate_aug_on_bwd and self.is_cuda and self._copy_stream is not None) or self._stop.is_set():
            return 0
        # Ensure at least one H2D slot is staged if CPU worker just delivered one
        while len(self._h2d_staged) + len(self._gpu_ready_q) < self._gpu_queue_depth:
            if not self._stage_h2d_slot(block=False):
                break
        launched = 0
        wait_first = True
        while self._h2d_staged and len(self._gpu_ready_q) < self._gpu_queue_depth:
            built = self._run_aug_on_staged(wait_bwd=wait_first)
            if built is None:
                break
            self._gpu_ready_q.append(built)
            wait_first = False
            launched += 1
        return launched

    def trigger_post_trunk_ready_aug(self, *, max_batches: int | None = None) -> int:
        """Gen 9B A2-v2 (`#866`): Launch GPU aug strictly inside the `26 ms` NCCL-free trunk fwd window."""
        if not (self._gate_aug_on_trunk_ready and self.is_cuda and self._copy_stream is not None) or self._stop.is_set():
            return 0
        while len(self._h2d_staged) + len(self._gpu_ready_q) < self._gpu_queue_depth:
            if not self._stage_h2d_slot(block=False):
                break
        cap = int(max_batches) if max_batches is not None else (2 if len(self._gpu_ready_q) == 0 else 1)
        launched = 0
        wait_ev = self._trunk_ready_event
        while launched < cap and self._h2d_staged and len(self._gpu_ready_q) < self._gpu_queue_depth:
            built = self._run_aug_on_staged(wait_bwd=False, wait_event=wait_ev)
            if built is None:
                break
            self._gpu_ready_q.append(built)
            wait_ev = None
            launched += 1
        return launched

    def _build_gpu_batch_async(self, *, block: bool = True) -> tuple[VOSBatch, torch.cuda.Event] | None:
        """Enqueue H2D + bitmask unpack + pre-aug resize + GPU augmentations onto `_copy_stream`."""
        assert self._copy_stream is not None
        cur_bsz = self.get_batch_size()
        base_bsz = self._base_batch_size
        stack_k = max(1, cur_bsz // base_bsz)
        pre_pulled: list[int] | None = None
        if stack_k > 1 and not block:
            pre_pulled = self._try_pull_nonblocking_stack(stack_k)
            if pre_pulled is None:
                return None
            item = pre_pulled[0]
        else:
            item_opt = self._pop_ready_item(block=block)
            if item_opt is None:
                return None
            item = item_opt

        if stack_k == 1:
            slot = self._slots[item]
            has_ignore = bool(slot.has_ignore)
            has_distractor = bool(slot.has_distractor and slot.distractor_p is not None)

            with torch.cuda.stream(self._copy_stream):
                rgb_g = slot.rgb.to(self.device, non_blocking=True)
                masks_p_g = slot.masks_p.to(self.device, non_blocking=True)
                valid_g = slot.valid.to(self.device, non_blocking=True) > 0
                obj_valid_g = (
                    slot.obj_valid.to(self.device, non_blocking=True) > 0
                    if slot.obj_valid is not None
                    else None
                )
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
                return self._run_gpu_aug_from_tensors(
                    rgb_g,
                    masks_p_g,
                    valid_g,
                    ignore_p_g,
                    distractor_p_g,
                    weights_g,
                    ds_ids_g,
                    has_ignore=has_ignore,
                    has_distractor=has_distractor,
                    obj_valid_g=obj_valid_g,
                )

        # Dynamic ProgRes mbs stacking (`stack_k > 1`): assemble k base host slots into one contiguous
        # GPU batch on `_copy_stream` while recycling each host slot immediately (zero deadlock, 0 syncs).
        ds = self.loader.dataset
        pw = ds.width // 8
        with torch.cuda.stream(self._copy_stream):
            rgb_g = torch.empty((cur_bsz, self._slot_t_len, ds.height, ds.width, 3), dtype=torch.uint8, device=self.device)
            if self.multi_obj_k > 1:
                masks_p_g = torch.empty(
                    (cur_bsz, self.multi_obj_k, self._slot_t_len, ds.height, pw), dtype=torch.uint8, device=self.device
                )
                obj_valid_u8_g: torch.Tensor | None = torch.empty(
                    (cur_bsz, self.multi_obj_k), dtype=torch.uint8, device=self.device
                )
            else:
                masks_p_g = torch.empty((cur_bsz, self._slot_t_len, ds.height, pw), dtype=torch.uint8, device=self.device)
                obj_valid_u8_g = None
            valid_u8_g = torch.empty((cur_bsz, self._slot_t_len), dtype=torch.uint8, device=self.device)
            weights_g = torch.empty((cur_bsz,), dtype=torch.float32, device=self.device)
            ds_ids_g = torch.empty((cur_bsz,), dtype=torch.int64, device=self.device)
            ignore_p_g: torch.Tensor | None = None
            distractor_p_g: torch.Tensor | None = None

            for j in range(stack_k):
                if pre_pulled is not None:
                    item_j = pre_pulled[j]
                elif j > 0:
                    item_j_opt = self._pop_ready_item(block=True)
                    assert item_j_opt is not None
                    item_j = item_j_opt
                else:
                    item_j = item
                slot = self._slots[item_j]
                lo = j * base_bsz
                hi = lo + base_bsz
                rgb_g[lo:hi].copy_(slot.rgb, non_blocking=True)
                masks_p_g[lo:hi].copy_(slot.masks_p, non_blocking=True)
                valid_u8_g[lo:hi].copy_(slot.valid, non_blocking=True)
                if obj_valid_u8_g is not None and slot.obj_valid is not None:
                    obj_valid_u8_g[lo:hi].copy_(slot.obj_valid, non_blocking=True)
                if slot.has_ignore:
                    if ignore_p_g is None:
                        ignore_p_g = torch.zeros(
                            (cur_bsz, self._slot_t_len, ds.height, pw), dtype=torch.uint8, device=self.device
                        )
                    ignore_p_g[lo:hi].copy_(slot.ignore_p, non_blocking=True)
                if slot.has_distractor and slot.distractor_p is not None:
                    if distractor_p_g is None:
                        distractor_p_g = torch.zeros(
                            (cur_bsz, self._slot_t_len, ds.height, pw), dtype=torch.uint8, device=self.device
                        )
                    distractor_p_g[lo:hi].copy_(slot.distractor_p, non_blocking=True)
                weights_g[lo:hi].copy_(slot.weights, non_blocking=True)
                ds_ids_g[lo:hi].copy_(slot.ds_ids, non_blocking=True)
                copy_ev = self._copy_stream.record_event()
                slot.copy_done_event = copy_ev
                self._free_q.put(item_j)

            valid_g = valid_u8_g > 0
            obj_valid_g = (obj_valid_u8_g > 0) if obj_valid_u8_g is not None else None
            return self._run_gpu_aug_from_tensors(
                rgb_g,
                masks_p_g,
                valid_g,
                ignore_p_g,
                distractor_p_g,
                weights_g,
                ds_ids_g,
                has_ignore=(ignore_p_g is not None),
                has_distractor=(distractor_p_g is not None),
                obj_valid_g=obj_valid_g,
            )

    def next_batch(self) -> VOSBatch:
        if self.is_cuda and self._copy_stream is not None:
            cur_stream = torch.cuda.current_stream(self.device)
            if self.double_buffer:
                if not self._gpu_ready_q:
                    # Zero-deadlock fallback: if A2 staged H2D slots exist, run aug immediately; else build synchronously
                    if self._h2d_staged:
                        built = self._run_aug_on_staged(wait_bwd=False)
                    else:
                        built = self._build_gpu_batch_async(block=True)
                    assert built is not None
                    batch, ready_ev = built
                else:
                    batch, ready_ev = self._gpu_ready_q.popleft()
                cur_stream.wait_event(ready_ev)
                self._record_batch_stream(batch, cur_stream)
                if not self._stop.is_set():
                    if self._use_gated_aug:
                        # A2 / A2-v2 Phase 1: Stage H2D ONLY (0 GPU SM compute during next_batch / bwd!)
                        while (len(self._gpu_ready_q) + len(self._h2d_staged)) < self._gpu_queue_depth:
                            if not self._stage_h2d_slot(block=False):
                                break
                    else:
                        # Top up GPU queue non-blockingly so OS page-cache hiccups never stall compute!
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

        cur_bsz = self.get_batch_size()
        base_bsz = self._base_batch_size
        stack_k = max(1, cur_bsz // base_bsz)
        w = self.loader.dataset.width
        aug_kw, pj_prob, pj_rad, ppd_prob, target_hw, _, _ = self._snapshot_aug_state()

        if stack_k == 1:
            item = self._pop_ready_item(block=True)
            assert item is not None
            slot = self._slots[item]
            has_ignore = bool(slot.has_ignore)
            has_distractor = bool(slot.has_distractor and slot.distractor_p is not None)
            rgb_g = slot.rgb.clone()
            masks_p_g = slot.masks_p.clone()
            valid_g = slot.valid.clone() > 0
            obj_valid_g = (slot.obj_valid.clone() > 0) if slot.obj_valid is not None else None
            ignore_p_g = slot.ignore_p.clone() if has_ignore else None
            distractor_p_g = (
                slot.distractor_p.clone() if (has_distractor and slot.distractor_p is not None) else None
            )
            weights_g = slot.weights.clone()
            ds_ids_g = slot.ds_ids.clone()
            self._free_q.put(item)
        else:
            ds = self.loader.dataset
            pw = ds.width // 8
            rgb_g = torch.empty((cur_bsz, self._slot_t_len, ds.height, ds.width, 3), dtype=torch.uint8)
            if self.multi_obj_k > 1:
                masks_p_g = torch.empty(
                    (cur_bsz, self.multi_obj_k, self._slot_t_len, ds.height, pw), dtype=torch.uint8
                )
                obj_valid_u8_c: torch.Tensor | None = torch.empty((cur_bsz, self.multi_obj_k), dtype=torch.uint8)
            else:
                masks_p_g = torch.empty((cur_bsz, self._slot_t_len, ds.height, pw), dtype=torch.uint8)
                obj_valid_u8_c = None
            valid_u8_c = torch.empty((cur_bsz, self._slot_t_len), dtype=torch.uint8)
            weights_g = torch.empty((cur_bsz,), dtype=torch.float32)
            ds_ids_g = torch.empty((cur_bsz,), dtype=torch.int64)
            ignore_p_g = None
            distractor_p_g = None
            for j in range(stack_k):
                item_j = self._pop_ready_item(block=True)
                assert item_j is not None
                slot = self._slots[item_j]
                lo = j * base_bsz
                hi = lo + base_bsz
                rgb_g[lo:hi].copy_(slot.rgb)
                masks_p_g[lo:hi].copy_(slot.masks_p)
                valid_u8_c[lo:hi].copy_(slot.valid)
                if obj_valid_u8_c is not None and slot.obj_valid is not None:
                    obj_valid_u8_c[lo:hi].copy_(slot.obj_valid)
                if slot.has_ignore:
                    if ignore_p_g is None:
                        ignore_p_g = torch.zeros((cur_bsz, self._slot_t_len, ds.height, pw), dtype=torch.uint8)
                    ignore_p_g[lo:hi].copy_(slot.ignore_p)
                if slot.has_distractor and slot.distractor_p is not None:
                    if distractor_p_g is None:
                        distractor_p_g = torch.zeros((cur_bsz, self._slot_t_len, ds.height, pw), dtype=torch.uint8)
                    distractor_p_g[lo:hi].copy_(slot.distractor_p)
                weights_g[lo:hi].copy_(slot.weights)
                ds_ids_g[lo:hi].copy_(slot.ds_ids)
                self._free_q.put(item_j)
            valid_g = valid_u8_c > 0
            obj_valid_g = (obj_valid_u8_c > 0) if obj_valid_u8_c is not None else None
            has_ignore = ignore_p_g is not None
            has_distractor = distractor_p_g is not None

        if self.multi_obj_k > 1:
            if self.training and self.augment:
                raise NotImplementedError(
                    f"multi_obj_k={self.multi_obj_k} > 1 augmented prefetching requires CUDA + "
                    "gpu_aug_backend='triton'; CPU augmented multi-object fallback is unsupported."
                )
            bsz_c, t_c, h_c, w_c, _ = rgb_g.shape
            k_c = int(self.multi_obj_k)
            ov_c = (
                obj_valid_g
                if obj_valid_g is not None
                else torch.ones((bsz_c, k_c), dtype=torch.bool)
            )
            frames = rgb_g.permute(0, 1, 4, 2, 3).contiguous().to(dtype=torch.float32).mul_(1.0 / 255.0)
            masks_k = unpack_bitmasks_torch(masks_p_g, width=w).permute(0, 2, 1, 3, 4).contiguous()
            ign_out = (
                (unpack_bitmasks_torch(ignore_p_g, width=w).unsqueeze(2) > 0.5)
                if ignore_p_g is not None
                else None
            )
            dist_out = (
                (unpack_bitmasks_torch(distractor_p_g, width=w).unsqueeze(2) > 0.5)
                if distractor_p_g is not None
                else None
            )
            if target_hw is not None and int(target_hw) > 0 and (h_c != int(target_hw) or w_c != int(target_hw)):
                thw = int(target_hw)
                frames = F.interpolate(
                    frames.reshape(bsz_c * t_c, 3, h_c, w_c),
                    size=(thw, thw),
                    mode="bilinear",
                    align_corners=False,
                ).reshape(bsz_c, t_c, 3, thw, thw)
                masks_k = F.interpolate(
                    masks_k.reshape(bsz_c * t_c, k_c, h_c, w_c),
                    size=(thw, thw),
                    mode="nearest",
                ).reshape(bsz_c, t_c, k_c, thw, thw)
                if ign_out is not None:
                    ign_out = (
                        F.interpolate(
                            ign_out.reshape(bsz_c * t_c, 1, h_c, w_c).float(),
                            size=(thw, thw),
                            mode="nearest",
                        ).reshape(bsz_c, t_c, 1, thw, thw)
                        > 0.5
                    )
                if dist_out is not None:
                    dist_out = (
                        F.interpolate(
                            dist_out.reshape(bsz_c * t_c, 1, h_c, w_c).float(),
                            size=(thw, thw),
                            mode="nearest",
                        ).reshape(bsz_c, t_c, 1, thw, thw)
                        > 0.5
                    )
            frames = frames.to(dtype=self.dtype)
            masks_k = (masks_k > 0.5).to(dtype=torch.float32) * ov_c[:, None, :, None, None].to(dtype=torch.float32)
            prompt_masks_k = masks_k[:, 0].contiguous()
            present_masks_k = (masks_k.sum(dim=(-2, -1)) > 0.5) & valid_g.unsqueeze(-1) & ov_c.unsqueeze(1)
            return VOSBatch(
                frames=frames,
                prompt_mask=prompt_masks_k[:, :1],
                target_masks=masks_k[:, :, :1],
                valid_frame_mask=valid_g,
                present_mask=present_masks_k[:, :, 0],
                ignore_pixel_mask=ign_out,
                sample_weights=weights_g,
                dataset_ids=ds_ids_g,
                is_pad=None,
                distractor_mask=dist_out,
                prompt_masks_k=prompt_masks_k,
                target_masks_k=masks_k,
                valid_objects=ov_c,
                present_masks_k=present_masks_k,
            )

        masks_f32 = unpack_bitmasks_torch(masks_p_g, width=w)
        ignore_bool = (
            unpack_bitmasks_torch(ignore_p_g, width=w) > 0.5 if ignore_p_g is not None else None
        )
        distractor_bool = (
            unpack_bitmasks_torch(distractor_p_g, width=w) > 0.5 if distractor_p_g is not None else None
        )
        b1_skip_c: torch.Tensor | None = (
            self._b1_skip_ds_lut[ds_ids_g] if self._b1_skip_ds_lut is not None else None
        )
        eager_kw_cpu = {
            k: v
            for k, v in aug_kw.items()
            if k not in ("b1_mo_paste_prob", "occluder_sweep_prob", "camera_affine_prob", "aug_downscale_aa")
        }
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
            b1_skip_mask=b1_skip_c,
            **eager_kw_cpu,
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
        self._ready_overflow.clear()
        self._gpu_ready_q.clear()
        self._h2d_staged.clear()
        self._gpu_stage_free.clear()
        self._gpu_stage_ring.clear()
        self._probs_copy_events = [None] * len(self._probs_copy_events)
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
        if hasattr(self.loader.dataset, "close_fadvise_fds"):
            try:
                self.loader.dataset.close_fadvise_fds()
            except Exception:
                pass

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
