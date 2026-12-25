"""Wave G67-PR2I-G65-AsyncPrefetch-TritonAug-SM103 v6.

Put the PR-2K src directory and the lab repo on PYTHONPATH. Build G65 v6 as
usual (both static DDP reducers inside g65_ddp_stream for graph replay).

    with bridge, wrap_g65_with_async_prefetch_augs(bridge, loader) as batches:
        opt = bridge.make_optimizer()
        for i in range(steps):
            if i == cooldown:
                batches.set_aug_probs(occ_aug_prob=.15, camera_affine_prob=.1)
            if i == clean_tail:
                batches.set_aug_scale(0.)
            metrics = batches.train_step(opt)
    student = bridge.export_clean_student()

After successful construction the adapter owns the loader and prefetcher.
The caller owns the bridge. Use build_g67_stage3_prefetch_aug_loader with a
manifest and batch_size, then pass next(batches) to an existing bridge via
view.forward(bridge) or view.train_step(bridge, optimizer). The adapter
inherits rollout_chunks from a fixed-length bridge. For an automatic bridge
use one adapter per resolution. Specify rollout_chunks and target_hw when
the dataset length or square output size is ambiguous. For a standalone loader or
stage3_view pass rollout_chunks=2, 3 or 4 for 32, 48 or 64 chronological frames.
Set rc1_streaming_rollout=True for a single 16- or 24-frame stream.
The adapter inherits this flag and rollout_frames from G65. With no length
pin, a 24-frame source supplies all 24 frames for single-chunk streaming.
Pass the complete view to train_step to carry state across its chunks.
All streaming rollouts use one causal base warp per draw by default. Pass
rollout_aug=True to enable clip-wide occlusions, sweeps and donor overlays.
PR-2K's _plan_occ_sweep_kernel uses 64-bit masks. At T=64, sweep endpoints
must be < 61 and reappearance candidates < 62 (only frames 0..61 are tracked).
Rollout DDP certification records 100 timed steps per rank at each size.
Set use_fp8_staircase on the bridge at construction. The benchmark and DDP
CLI forward this flag independently of teacher mode. Both load the clean
S2 student by default. Override the path with --student-ckpt. For a manifest, pass
worker_cpus as a CPU list or rank-to-list mapping. lookahead=0 disables
advice. K=1 skips sibling tracks unless load_siblings=True.
For a three-track benchmark or DDP run with packed native distractors, use
--multi-obj-k 3 --restore-native-distractors-k-gt-1. The benchmark flag
selects a paired K=3 async_aug comparison at 512px with a separate flip
and backward probe on the same fixture. Custom runs print their results
separately from the default K=2 release report.
"""
from __future__ import annotations

import argparse
import copy
import ctypes
from contextlib import ExitStack, contextmanager
from datetime import timedelta
import gc
import importlib.util
import inspect
import json
import math
import mmap
import operator
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import weakref
import zlib

import numpy as np
import torch
import torch.distributed as dist
import triton
import triton.language as tl

_MODULE = Path(__file__).resolve()
_TESTS = _MODULE.parent / "tests" / ("test_" + _MODULE.name)
_ROOT = _MODULE.parents[3]
_WORK = _ROOT / "cache/tmp_g72b"
_SRC = _ROOT / "cache/walnut_pr2k_src/src"
BENCH_JSON = _ROOT / "walnut_h4k4_runs/g67_pr2i_g65_async_prefetch_triton_aug_gb300_bench.json"
_WAVE = "G67-PR2I-G65-AsyncPrefetch-TritonAug-SM103"
_VERSION = "v6"
_G65_SHA256 = "df828fd295039ecb451ba0fc56e00007a9cd1e3e8185049b42d4e8e84c43591d"
_COMMIT = "b920b5e87d2b0d5c9c77d8aea907c2b636063322"
_SEED = 6701
_CASES = ((512, 12), (1024, 4))
_MODE = "bf16_exact"
_LOOKAHEAD = 2
_ARMS = ("sync_noaug", "sync_aug", "async_aug")
_LOSS_BACKEND = "g65._MaskKL"
_TEARDOWN = dict(live_threads=0, stream_drained=True, queued_batches=0, pool_closed=True)

if __name__ == "__main__":
    sys.path.insert(0, str(_MODULE.parents[2]))
    if importlib.util.find_spec("second_opt") is None:
        sys.path.insert(0, str(_SRC))

from gb300_speedup_lab.walnut_h4k4_lab import g65_pr2i_g62_stage3_train_accel_sm103 as g65
from second_opt.vos import data, vos_aug_triton as aug
from second_opt.vos.pre_mem_vis import unknown_void_to_flags


def _verify(allow_live_repo: bool = True):
    if (g65._VERSION, g65._COMMIT) != ("v6", _COMMIT):
        raise RuntimeError("expected G65 v6 and PR-2K")
    root = g65.g61._source()
    g65._verify(allow_live_repo=allow_live_repo)
    # Pin the private G65 call and graph bindings. G65 verifies the PR-2K tree.
    if g65._sha(Path(g65.__file__)) != _G65_SHA256:
        raise RuntimeError("unexpected G65 v6 source")
    for module, filename in ((data, "data.py"), (aug, "vos_aug_triton.py")):
        if Path(module.__file__).resolve() != root / "second_opt/vos" / filename:
            raise RuntimeError(f"unexpected PR-2K source for {filename}")
    return root


# Keep the source time axis intact. B1 still controls occlusion and
# distractor paste. Spread windows are sampled before the device warp.
_AUG = dict(occ_aug_v2=True, occ_aug_prob=.5, occ_max_frames=4,
            occluder_sweep_prob=.35, camera_affine_prob=.55, copy_paste_prob=.45,
            b1_longstride_prob=.45, b1_occ_prob=.6, b1_dist_paste_prob=.65,
            b1_paste_to_distractor=True, scale_jitter_prob=.55, scale_jitter_range=(.75, 1.35),
            zoom_out_mean_pad=True, aug_downscale_aa=True, frame_photo_drift_prob=.25,
            frame_blur_prob=.1, prompt_jitter_prob=0., prompt_part_drop_prob=0., aspect_crop_prob=0.,
            temporal_reverse_prob=0., anchor_swap_prob=0., temporal_stride_prob=0., tiny_zoom_prob=0.)
_ROLLOUT_AUG = dict(b1_longstride_prob=0., hard_distractor_prob=.35)
_WINDOW = dict(long_window_prob=.3, long_window_mode="spread", long_window_min_frames=32,
               long_window_endpoint_only=False)


_CHRONOLOGY_PROBS = ("temporal_reverse_prob", "anchor_swap_prob", "temporal_stride_prob", "tiny_zoom_prob")


def _check_probs(settings):
    for name, value in settings.items():
        if name.endswith("_prob") and value is not None:
            if not 0 <= float(value) <= 1:
                raise ValueError(f"invalid probability {name}")
            if value and name in _CHRONOLOGY_PROBS:
                raise ValueError(f"{name} can move future frames into an earlier prefix")


def _occ_min_frames(value):
    if (isinstance(value, (bool, np.bool_, torch.Tensor)) or not isinstance(value, (int, np.integer))
            or (isinstance(value, np.generic) and value.dtype.kind not in ("i", "u"))):
        raise TypeError("occ_min_frames must be an integer")
    value = int(value)
    if not 1 <= value <= 2**31 - 1:
        raise ValueError("occ_min_frames must be in [1, 2**31 - 1]")
    return value


def _effective_gpu_backend(loader, device, config, k):
    is_cuda = torch.device(device).type == "cuda"
    raw = config.get("gpu_aug_backend")
    if raw is not None:
        req = str(raw).strip().lower()
        if req not in ("triton", "compiled", "eager"):
            raise ValueError(f"Unsupported gpu_aug_backend={raw!r}; expected 'triton', 'compiled', or 'eager'")
        eff = req if is_cuda else "eager"
    elif k > 1 and is_cuda:
        eff = "triton"
    elif config.get("compile_gpu_aug") is False:
        eff = "eager"
    elif config.get("compile_gpu_aug") is True and is_cuda:
        eff = "compiled"
    elif is_cuda and config.get("training", True) and config.get("augment", True) and loader.dataset.height >= 256:
        eff = "triton"
    else:
        eff = "eager"
    if k > 1 and is_cuda and eff != "triton":
        eff = "triton"
    return eff


def _check_occ_min_backend(minimum, loader, device, config, k):
    if (minimum is not None and minimum > 1 and torch.device(device).type == "cuda"
            and _effective_gpu_backend(loader, device, config, k) == "compiled"):
        raise ValueError("compiled CUDA augmentation does not support occ_min_frames > 1")


def _normalize_occ_min_frames(settings, aug_kwargs):
    # Validate both inputs even when an explicit keyword takes precedence.
    nested = aug_kwargs.pop("occ_min_frames", None)
    minimum = None if nested is None else _occ_min_frames(nested)
    explicit = settings.pop("occ_min_frames", None)
    if explicit is not None:
        minimum = _occ_min_frames(explicit)
    if minimum is not None:
        aug_kwargs["occ_min_frames"] = minimum
    return minimum


def _streaming_clip(t, rc1_streaming_rollout):
    # Only parallel T=16 retains the legacy annotation-dependent schedule.
    return t > 16 or rc1_streaming_rollout


def _rollout_aug_active(t, rollout_aug, rc1_streaming_rollout=False):
    return rollout_aug and _streaming_clip(t, rc1_streaming_rollout)


def _check_rollout_backend(rollout_aug, t, loader, device, config, k, rc1_streaming_rollout=False):
    if _rollout_aug_active(t, rollout_aug, rc1_streaming_rollout) and torch.device(device).type == "cuda":
        if config.get("gpu_aug_backend") is None and config.get("compile_gpu_aug") is None:
            config["gpu_aug_backend"] = "triton"
        if _effective_gpu_backend(loader, device, config, k) != "triton":
            raise ValueError("CUDA rollout_aug requires gpu_aug_backend='triton'")


def _check_restore_native_distractors(restore_native_distractors_k_gt_1):
    if type(restore_native_distractors_k_gt_1) is not bool:
        raise TypeError("restore_native_distractors_k_gt_1 must be bool")


def _object_count(k):
    try:
        k = operator.index(k)
    except TypeError as exc:
        raise ValueError("multi_obj_k must be an integer") from exc
    if not 1 <= k <= 4:
        raise ValueError("expected 1 <= multi_obj_k <= 4")
    return k


def _check_geometry(b, t, h, w, target_hw=None, *, k=1):
    """Validate packed rows, launch dimensions and signed offsets before allocation."""
    b, t, h, w = map(operator.index, (b, t, h, w))
    k = _object_count(k)
    data._packed_mask_width(w)
    if min(b, t, h) <= 0:
        raise ValueError("expected positive dimensions")
    if b * t * k > 65535:
        raise ValueError("CUDA grid-Y exceeds 65535")
    # PR-2K uses int64 addresses and coordinate sums, including packed
    # source statistics. The shared t0 counter still limits output pixels.
    if max(b * t * 3, h, w) * h * w >= 2**63:
        raise ValueError("int64 RGB offset or mask statistics overflow")
    if target_hw is not None:
        return _check_geometry(b, t, target_hw, target_hw, k=k)
    aug._validate_pix_cnt_capacity(h, w)
    if b * t * max(3, k) * max(h, w)**2 >= 2**63:
        raise ValueError("int64 square scratch offset overflow")


def _rank_cpus(cpus, rank):
    if isinstance(cpus, dict):
        cpus = cpus.get(rank)
    if cpus is None:
        return None
    return {operator.index(c) for c in cpus} or None


@contextmanager
def _pinned_allocation(cpus):
    # The native I/O pool initializer and prefetch worker also pin themselves.
    # Allocate pinned host slots on the same NUMA node without moving training.
    if not cpus or not hasattr(os, "sched_setaffinity"):
        yield
        return
    original = os.sched_getaffinity(0)
    os.sched_setaffinity(0, cpus)
    try:
        yield
    finally:
        os.sched_setaffinity(0, original)


def _siblings(ds, index):
    if not ds.load_siblings:
        return []
    lo, hi = ds._sib_offsets[index:index+2]
    return ds._sib_indices[lo:hi].tolist()


def _sources(entry, positions):
    if entry.clip_idx >= 0:
        return (entry.clip_idx,)
    return dict.fromkeys(entry.frame_sources[int(t)][0] for t in positions)


def _preview_pool(pool):
    if pool is None:
        return None
    # Reuse the pinned pool's transaction snapshot to detach *all* mutable
    # quota queues. Only the copy draws, including consumer reservations.
    with pool._lock:
        preview = copy.copy(pool)
        preview._lock = threading.RLock()
        preview._perm_cache = pool._perm_cache.copy()
        preview._pending_failed_refunds = list(pool._pending_failed_refunds)
        preview._begin_tx_locked()
        preview._apply_tx_undo_locked()
    return preview


def _preview_sampler(sampler, base, preview):
    if sampler is None or not sampler._has_repeat_cap():
        return sampler
    with sampler._draw_lock:
        shadow = copy.copy(sampler)
        shadow._draw_lock = threading.RLock()
        shadow._pending_failed_lw_refunds = list(sampler._pending_failed_lw_refunds)
        shadow._begin_lw_tx_locked()
        shadow._apply_lw_tx_undo_locked()
        pool = sampler._shared_quota_pool
        shadow._shared_quota_pool = preview if pool is base else _preview_pool(pool)
    return shadow


class _ReadAhead:
    """Sliding watermark over resolved draws. Keep only the active lookahead horizon."""

    def __init__(self, depth):
        self.depth = operator.index(depth)
        if self.depth < 0:
            raise ValueError("negative lookahead")
        self.watermark = 0
        self.ranges = {}
        self.lock = threading.Lock()

    def _advise(self, ds, index, *, masks_only=False):
        sh = ds.shards[int(ds.shard_ids[index])]
        local = int(ds.local_ids[index])
        rows = (("masks.bin", sh.packed_w),) if masks_only else (
            ("rgb.bin", 3 * sh.width), ("masks.bin", sh.packed_w))
        for name, width in rows:
            length = sh.t_len * sh.height * width
            off = local * length
            path = sh.shard_dir / name
            try:
                st = path.stat()
                key = (st.st_dev, st.st_ino, off, length)
                with self.lock:
                    seen = key in self.ranges
                    self.ranges[key] = self.watermark
                if not seen:
                    data.get_default_shard_fd_pool().fadvise(path, off, length, os.POSIX_FADV_WILLNEED)
            except OSError:
                # Advice is optional. The real read retains native error handling.
                continue

    def clip(self, ds, index):
        if not self.depth:
            return
        self._advise(ds, index)
        for sibling in _siblings(ds, index):
            self._advise(ds, sibling, masks_only=True)

    def window(self, sampler, entry, positions):
        if self.depth:
            for index in _sources(entry, positions):
                self.clip(sampler.source_dataset, index)

    def begin_batch(self):
        if not self.depth:
            return
        self.watermark += 1
        self.ranges = {key: tick for key, tick in self.ranges.items()
                       if self.watermark - tick <= self.depth}

    def advance(self, loader, batch, sampler, prob, mode, k, stride_prob, t=16):
        ds = loader.dataset
        base = loader._shared_quota_pool
        pool = _preview_pool(base)
        use_lw = prob > 0 and sampler is not None and len(sampler)
        if use_lw:
            sampler = _preview_sampler(sampler, base, pool)
        with loader._state_lock:
            rng = copy.deepcopy(loader._stride_rng) if use_lw or (k > 1 and ds.load_siblings) else None
            if pool is None:
                # Native peek stops at the current epoch. Draw on a private
                # cursor so drop-last, carry and reclaimed rows match the loader.
                # Epoch orders are immutable and replaced on wrap.
                preview = copy.copy(loader)
                preview._state_lock = threading.RLock()
                preview._pool = preview._next_epoch_future = None
                preview._reclaimed_indices = loader._reclaimed_indices.copy()
                preview._reclaimed_origins = loader._reclaimed_origins.copy()
                preview._prior_epoch_issued_ends = loader._prior_epoch_issued_ends.copy()
        for _ in range(self.depth):
            if pool is None:
                rows = preview.next_indices()
                receipt = None
            else:
                # Batch boundaries matter for the native quota shuffle.
                rows, receipt = pool.draw_indices_with_receipt(
                    batch, consumer_id=loader._pool_consumer_id, tracked_prefetch=True)
            draws = [None] * len(rows)
            if rng is not None:
                draws = [np.random.default_rng(seed) for seed in
                         rng.integers(0, 1 << 31, size=len(rows), dtype=np.int64)]
            triggers = [i for i, draw in enumerate(draws) if use_lw and draw.random() < prob]
            shared = pool is not None and use_lw and sampler._shared_quota_pool is pool
            if shared:
                # Same-manifest replacements release all triggered base
                # draws before sampling and reclaim any unmatched rows.
                data._refund_draw_receipt([receipt[i] for i in triggers], keep_reclaim_meta=True)
            unmatched = []
            replaced = []
            for i, (index, draw) in enumerate(zip(rows, draws, strict=True)):
                index = int(index)
                if i in triggers:
                    domain = ds.dataset_names[int(ds.dataset_ids[index])]
                    picked = sampler.sample_window(domain, mode, draw, t_out=t, tracked_prefetch=True,
                                                   consumer_id=loader._pool_consumer_id if shared else None)
                    if picked is not None:
                        self.window(sampler, *picked[:2])
                        if pool is not None and not shared:
                            replaced.append(receipt[i])
                        continue
                    if shared:
                        unmatched.append(receipt[i])
                if k > 1 and ds.load_siblings:
                    members = [index, *_siblings(ds, index)]
                    if len(members) > 1:
                        if ds.t_len != t:
                            data.sample_monotonic_frame_indices(ds.t_len, t, draw, long_span_prob=max(.15, stride_prob))
                        elif stride_prob and draw.random() < stride_prob:
                            data.sample_monotonic_frame_indices(ds.t_len, t, draw, long_span_prob=1.)
                        index = members[draw.permutation(len(members))[0]]
                self.clip(ds, index)
            if replaced:
                # Independent windows return base rows together at batch end.
                data._refund_draw_receipt(sorted(replaced, key=lambda e: e[5]))
            for entry in sorted(unmatched, key=lambda e: e[5]):
                pool.reclaim_draw(*entry[1:4], committed=False, consumer_id=entry[6], draw_seq=entry[5])


class _Overlay:
    """Per-call read overrides, forwarding all state changes to the real PR-2K owner."""

    def __init__(self, owner, **methods):
        self.__dict__.update(_owner=owner, **methods)

    def __len__(self):
        return len(self._owner)

    def __getattr__(self, name):
        return getattr(self._owner, name)

    def __setattr__(self, name, value):
        setattr(self._owner, name, value)


# The pinned VOSBatch ABI drops the distinction between missing and explicitly
# unknown labels. Carry a bitmap (or an interned long bitmap) beside the
# dataset ID through stacking, rewinds and H2D.
_ID_MASK = (1 << 32) - 1


class _SkipLookup:
    def __init__(self, lut):
        self.lut = lut

    def __getitem__(self, ids):
        return self.lut[ids & _ID_MASK]


def _uses_table(t, rollout_aug, rc1_streaming_rollout=False):
    return t > 32 or _rollout_aug_active(t, rollout_aug, rc1_streaming_rollout)


class _StagedState(dict):
    """PR-2K carries the last slot state through H2D, then merges via dict(state)."""


class _ReplayPermutationRNG:
    """Replay the slot order once, then use the caller's generator normally."""

    def __init__(self, rng, order):
        self._rng = rng
        self._order = order

    def permutation(self, n, *args, **kwargs):
        if self._order is None:
            return self._rng.permutation(n, *args, **kwargs)
        assert n == len(self._order)
        order, self._order = self._order, None
        return order.copy()

    def __getattr__(self, name):
        return getattr(self._rng, name)


def _non_distractor_row_fingerprint(b, indices, multi_obj_k, rgb, masks, valid, present, ignore, weights, ids, obj_valid):
    def crc(buf):
        return zlib.crc32(np.ascontiguousarray(buf[b]))

    return (int(indices[b]), int(multi_obj_k), crc(masks), crc(valid), crc(present), crc(ignore),
            None if obj_valid is None else crc(obj_valid), float(weights[b]), int(ids[b]), crc(rgb))


def _draw_metadata(b, has_ignore, options):
    is_long = options.get("is_long_window_buf")
    orig_ar = options.get("orig_ar_buf")
    meta = options.get("long_window_meta_out")
    receipts = options.get("draw_receipt")
    # Indexing a tracked PR-2K receipt normally disarms its automatic refund.
    receipt = list.__getitem__(receipts, b) if receipts is not None and b < len(receipts) else None
    if receipt is not None:
        # Compare quota and window data without retaining arm-local pool/sampler objects.
        pool, domain, row, used_cap, window, *rest = receipt
        if window is not None:
            window = (window[0] is not None, *window[1:])
        receipt = (pool is not None, domain, row, used_cap, window, *rest)
    return (bool(has_ignore), None if is_long is None else int(is_long[b]),
            None if orig_ar is None else np.asarray(orig_ar[b]).tobytes().hex(),
            None if meta is None else json.dumps(meta[b], sort_keys=True), receipt)


def _non_distractor_draws(indices, multi_obj_k, rgb, masks, valid, present, ignore, weights, ids, has_ignore, options):
    # Native reads can permute siblings and sample frames after choosing the input index.
    return [_non_distractor_row_fingerprint(b, indices, multi_obj_k, rgb, masks, valid, present, ignore,
                                            weights, ids, options.get("obj_valid_buf"))
            + _draw_metadata(b, has_ignore, options) for b in range(len(indices))]


class _ResolvedReads:
    """Observe the exact indices chosen by native sampling before each memmap read."""

    def __init__(self, loader, advice, capacity, *, rollout_aug: bool = False,
                 rc1_streaming_rollout: bool = False, restore_native_distractors_k_gt_1: bool = False):
        g65._check_rc1_streaming_rollout(rc1_streaming_rollout)
        self.rc1_streaming_rollout = rc1_streaming_rollout
        _check_restore_native_distractors(restore_native_distractors_k_gt_1)
        self.restore_native_distractors_k_gt_1 = restore_native_distractors_k_gt_1
        self._dist_scratch = threading.local()
        self.trace_draws = False
        self.loader, self.advice = loader, advice
        self.rollout_aug = rollout_aug
        # One entry per in-flight row, independent of clip diversity.
        # Slot zero is the native ID path (no void bits), even across
        # queue flushes that enable or disable the long-window sampler.
        # A rollout carries recording identity in the same pinned transfer
        # as the void bits. The high half of dataset_ids remains a row index.
        self._table = np.zeros((capacity + 1, 2) if rollout_aug else capacity + 1, dtype=np.int64)
        self._bind_columns()
        self.cursor = 0
        self.lock = threading.RLock()
        self.owners = weakref.WeakValueDictionary()
        self.local = threading.local()
        self.device_patterns = None
        self.dirty = 0

    def _bind_columns(self):
        self.patterns = (self._table[:, 0] if self.rollout_aug else self._table).view(np.uint64)
        self.rec_ids = self._table[:, 1] if self.rollout_aug else None

    def grow(self, rows):
        # Native set_batch_size can grow the queue after construction.
        # Preserve all live indices and allocate new slots first.
        with self.lock:
            if rows >= self.patterns.size:
                self.cursor = self.patterns.size - 1
                pad = (0, max(self.cursor, rows - self.cursor))
                self._table = np.pad(self._table, (pad, (0, 0)) if self.rollout_aug else pad)
                self._bind_columns()

    def _reserve(self, masks, rec_ids=None):
        if rec_ids is None and not any(masks):
            return masks
        with self.lock:
            # Keep the index array alive on its native host slot, then in
            # the consuming draw. A flush can recycle *other* slots any
            # number of times while that draw is waiting for resolution.
            capacity = self.patterns.size - 1
            if len(self.owners) + len(masks) > capacity:
                self.grow(len(self.owners) + len(masks))
                capacity = self.patterns.size - 1
            indices = np.empty(len(masks), dtype=np.int64)
            for i in range(len(masks)):
                self.cursor = self.cursor % capacity + 1
                while self.cursor in self.owners:
                    self.cursor = self.cursor % capacity + 1
                    self.dirty = capacity
                indices[i] = self.cursor
                self.owners[self.cursor] = indices
            self.patterns[indices] = masks
            if self.rec_ids is not None:
                self.rec_ids[indices] = 0 if rec_ids is None else rec_ids
            self.dirty = min(capacity, self.dirty + len(masks))
            return indices

    @contextmanager
    def draw(self, *, staged=False):
        previous = getattr(self.local, "draw", None)
        self.local.draw = ([], staged)
        try:
            yield
        finally:
            self.local.draw = previous

    def _resolve(self, indices, *, with_rec=False):
        # Called on the native copy stream, before recording batch readiness.
        # Each dirty span owns a fresh pinned slot. The pinned allocator
        # defers reuse until DMA completes, even across queue rewinds.
        with self.lock:
            table = torch.from_numpy(self._table)
            if indices.is_cuda:
                table = self._stage_table(table, indices.device)
            rows = table[indices]
            if self.rollout_aug:
                return (rows[:, 0], rows[:, 1]) if with_rec else rows[:, 0]
            return (rows, None) if with_rec else rows

    def _stage_table(self, table, device):
        capacity = len(table) - 1
        if self.device_patterns is None or self.device_patterns.numel() != table.numel():
            self.device_patterns = torch.zeros_like(table, device=device)
            self.dirty = capacity
        start = (self.cursor - self.dirty) % capacity
        for lo, hi in ((start, min(start + self.dirty, capacity)),
                       (0, start + self.dirty - capacity)):
            if hi > lo:
                sl = slice(1 + lo, 1 + hi)
                staging = torch.empty_like(table[sl], pin_memory=True)
                staging.copy_(table[sl])
                self.device_patterns[sl].copy_(staging, non_blocking=True)
        self.dirty = 0
        return self.device_patterns

    def _overlay_distractors(self, ds, members, positions, k, buffers, dist_out, result):
        """Merge slot zero's packed sidecar with PR-2K's overflow siblings."""
        cache = getattr(self._dist_scratch, "buffers", None)
        if cache is None:
            cache = self._dist_scratch.buffers = {}
        key = (dist_out.shape, dist_out.dtype)
        if key not in cache:
            cache[key] = np.empty_like(dist_out), np.empty_like(dist_out)
        native_buf, scratch_buf = cache[key]

        s0_idx = members[0]
        shard = ds.shards[int(ds.shard_ids[s0_idx])]
        local = int(ds.local_ids[s0_idx])
        if positions is None:
            got = shard.read_native_distractor_into(local, native_buf)
        else:
            got = shard.read_native_distractor_strided_into(local, positions, native_buf)
        has_ign, has_dist, weight, ds_id = result
        if got is True:
            np.bitwise_or(dist_out, native_buf, out=dist_out)
        elif not has_dist:
            return result

        # Each byte holds eight independent pixels. Only whole invalid frames
        # may be cleared without masking individual bits.
        masks_k_out, valid_out, ignore_out = buffers[1], buffers[2], buffers[5]
        for j in range(min(int(k), len(members))):
            np.bitwise_not(masks_k_out[j], out=scratch_buf)
            np.bitwise_and(dist_out, scratch_buf, out=dist_out)
        if has_ign:
            np.bitwise_not(ignore_out, out=scratch_buf)
            np.bitwise_and(dist_out, scratch_buf, out=dist_out)
        if not valid_out.all():
            dist_out[valid_out == 0] = 0
        return has_ign, bool(dist_out.any()), weight, ds_id

    def fill(self, indices, rgb, masks, valid, present, ignore, weights, ids, *, host_slot=None, **options):
        loader, ds = self.loader, self.loader.dataset
        sampler = options["long_window_sampler"]
        uses_table = _uses_table(rgb.shape[1], self.rollout_aug, self.rc1_streaming_rollout)
        rec_ids = [0] * len(indices) if uses_table and self.rollout_aug else None
        multi_obj_k = int(options.get("multi_obj_k", 1) or 1)
        restore = self.restore_native_distractors_k_gt_1 and multi_obj_k > 1
        native_eligible = (rec_ids is None and not self.advice.depth and ds._unknown_void_local is None
                           and (sampler is None or sampler.source_dataset._unknown_void_local is None))
        if native_eligible and not restore:
            result = loader.fill_host_buffers(indices, rgb, masks, valid, present, ignore, weights, ids, **options)
            if self.trace_draws:
                host_slot.resolved_draws = _non_distractor_draws(
                    indices, multi_obj_k, rgb, masks, valid, present, ignore, weights, ids, result, options)
            return result
        trace_rows = self.trace_draws and not native_eligible
        if trace_rows:
            host_slot.resolved_draws = [None] * len(indices)
        void = [0] * len(indices)
        self.advice.begin_batch()
        # Independent windows refund replaced base draws only after successful
        # I/O. Wait for that transaction before cloning the shared pool. Other
        # policies can overlap the preview with the current batch's reads.
        pool = loader._shared_quota_pool
        deferred = pool is not None and sampler is not None and sampler._shared_quota_pool is not pool
        planning = threading.Lock()
        pending = bool(self.advice.depth)

        def plan_once(*, filled=False):
            nonlocal pending
            if not pending or (deferred and not filled):
                return
            with planning:
                if pending:
                    self.advice.advance(loader, len(indices), sampler, options["long_window_prob"],
                                        options["long_window_mode"], options["multi_obj_k"],
                                        options["long_span_stride_prob"], rgb.shape[1])
                    pending = False

        def row_index(row):
            return (row.ctypes.data - valid.ctypes.data) // valid.strides[0]

        def record(row, positions, unknown, key, source_t, window_buffers=None):
            b = row_index(row)
            if rec_ids is not None and key:
                # IDs only need to compare equal within this prefetcher.
                rec_ids[b] = hash(key) or 1
            if unknown:
                # Native reads populate valid, so clear void slots after the read.
                for i, pos in enumerate(positions):
                    p = int(pos)
                    if p < 0 and source_t > 0:
                        p += source_t
                    if p in unknown:
                        void[b] |= 1 << i
                        if window_buffers is not None:
                            row[i] = 0
                            window_buffers[3][i] = 0
                            window_buffers[1][i] = 0
                        elif rec_ids is not None:
                            row[i] = 0

        def read(fn, index, positions, k, buffers, kwargs):
            plan_once()
            members = [index]
            if k > 1:
                members.extend(_siblings(ds, index))
                # Match PR-2K's default True for restoration. Legacy readers
                # may omit both keywords and accept only positional arguments.
                if len(members) > 1 and kwargs.get("permute_slot0", self.restore_native_distractors_k_gt_1):
                    # Draw on the original generator to honor subclass overrides.
                    rng = kwargs.get("rng")
                    if rng is None:
                        rng = np.random.default_rng()
                    order = rng.permutation(len(members))
                    members = [members[int(j)] for j in order]
                    kwargs["rng"] = _ReplayPermutationRNG(rng, order)
            self.advice.clip(ds, members[0])
            args = () if positions is None else (positions,)
            if k > 1:
                args += (k,)
            result = fn(index, *args, *buffers, **kwargs)
            if trace_rows:
                host_slot.resolved_draws[row_index(buffers[2])] = (
                    tuple(map(int, members[:k])), None if positions is None else tuple(map(int, positions)))
            if ds._unknown_void_local is not None or rec_ids is not None:
                unknown = (frozenset().union(*(ds._unknown_void_local[j] for j in members[:k]))
                           if ds._unknown_void_local is not None else None)
                keys = getattr(ds, "recording_keys", None)
                record(buffers[2], range(rgb.shape[1]) if positions is None else positions, unknown,
                       keys[members[0]] if keys is not None else None, int(getattr(ds, "t_len", 0)))
            if self.restore_native_distractors_k_gt_1 and k > 1:
                dist_out = kwargs.get("distractor_out")
                if dist_out is not None:
                    return self._overlay_distractors(ds, members, positions, k, buffers, dist_out, result)
            return result

        dataset = _Overlay(ds,
            read_clip_into=lambda i, *a: read(ds.read_clip_into, i, None, 1, a, {}),
            read_clip_strided=lambda i, pos, *a: read(ds.read_clip_strided, i, pos, 1, a, {}),
            read_multi_object_into=lambda i, k, *a, **kw: read(ds.read_multi_object_into, i, None, k, a, kw),
            read_multi_object_strided_into=lambda i, pos, k, *a, **kw: read(
                ds.read_multi_object_strided_into, i, pos, k, a, kw))
        if sampler is not None:
            def window(entry, positions, *buffers, **kwargs):
                plan_once()
                source_t = getattr(entry, "length", 0) or getattr(entry, "t_len", 0)
                if not source_t:
                    source_t = (len(getattr(entry, "frame_sources", ())) if restore
                                else getattr(sampler.source_dataset, "t_len", 0))
                source_t = int(source_t)
                if restore and source_t:
                    # Stitched reads index frame_sources with Python semantics,
                    # but the native void lookup uses the literal position.
                    positions = np.asarray(positions, dtype=np.int64)
                    negative = positions < 0
                    if negative.any():
                        if positions.min() < -source_t:
                            raise IndexError("position outside recording")
                        positions = positions.copy()
                        positions[negative] += source_t
                self.advice.window(sampler, entry, positions)
                result = sampler.read_entry_window_into(entry, positions, *buffers, **kwargs)
                valid_out = buffers[2]
                if trace_rows:
                    host_slot.resolved_draws[row_index(valid_out)] = (
                        entry.recording_key, entry.track_id, tuple(map(int, positions)))
                record(valid_out, positions, entry.unknown_void_local, getattr(entry, "recording_key", None),
                       source_t, buffers if restore else None)
                dist_out = kwargs.get("distractor_out")
                if restore and dist_out is not None:
                    # Long-window substitutions bypass the multi-object overlay.
                    dist_out[valid_out == 0] = 0
                    has_ign, _, weight, ds_id = result
                    return has_ign, bool(dist_out.any()), weight, ds_id
                return result

            options["long_window_sampler"] = _Overlay(sampler, read_entry_window_into=window)
        # Preserve all native quota, RNG, parallel fill and rollback logic.
        result = loader.fill_host_buffers.__func__(_Overlay(loader, dataset=dataset), indices,
                                                  rgb, masks, valid, present, ignore, weights, ids, **options)
        if deferred:
            plan_once(filled=True)
        if uses_table:
            void = self._reserve(void, rec_ids)
            if host_slot is not None:
                host_slot.metadata_rows = void
        ids |= np.asarray(void, dtype=np.int64) << 32
        if native_eligible and self.trace_draws:
            host_slot.resolved_draws = _non_distractor_draws(
                indices, multi_obj_k, rgb, masks, valid, present, ignore, weights, ids, result, options)
        elif trace_rows:
            # PR-2K publishes batch flags and row metadata after the read callbacks.
            for b, draw in enumerate(host_slot.resolved_draws):
                if draw is not None:
                    host_slot.resolved_draws[b] = draw + _draw_metadata(b, result, options)
        return result


@triton.jit
def _base_visibility(Masks, Stats, Source, Base, Valid, Objects, Present, Lost,
                     H, W, PackedW, OutH, OutW, K: tl.constexpr, DOWN: tl.constexpr, BLOCK: tl.constexpr, T: tl.constexpr = 16):
    # Recheck only source-positive, output-empty masks. m_base is the warp
    # *before* M2 pans, donor cutaways, sweeps, boxes and pasted occluders.
    # This also handles a crop and an occluder landing on the same frame.
    row, split = tl.program_id(0), tl.program_id(1)
    splits = tl.num_programs(1)
    out = Lost + row * splits + split
    bt, k = row // K, row % K
    b = bt // T
    src = (b * K + k) * T + tl.load(Source + bt)
    # Valid is post-warp and may already be false precisely because the
    # positive was erased. Source stats distinguish true absence.
    candidate = ~tl.load(Present + row) & (tl.load(Stats + src * 7) > 0)
    if Objects is not None:
        candidate = candidate & tl.load(Objects + b * K + k)
    if not candidate:
        tl.store(out, 0)
        return
    mp = Masks + src.to(tl.int64) * H * PackedW
    m = Base + bt * 6
    # Match the PR-2K planner's pixel-space Jacobian of m_base.
    ws, hs = W.to(tl.float32), H.to(tl.float32)
    wo, ho = OutW.to(tl.float32), OutH.to(tl.float32)
    j0x, j0y = (ws / wo) * tl.load(m), (hs / wo) * tl.load(m + 3)
    j1x, j1y = (ws / ho) * tl.load(m + 1), (hs / ho) * tl.load(m + 4)
    j_step = tl.maximum(tl.sqrt(j0x*j0x + j0y*j0y), tl.sqrt(j1x*j1x + j1y*j1y))
    area = OutH.to(tl.int64) * OutW
    start = split.to(tl.int64) * BLOCK
    found = tl.full((), 0, tl.int32)
    while (start < area) & (found == 0):
        # Pixel counts fit int32. Only the final increment may exceed it.
        j = (start + tl.arange(0, BLOCK)).to(tl.int32)
        x = ((j % OutW).to(tl.float32) + 0.5) * (2.0 / OutW.to(tl.float32)) - 1.0
        y = ((j // OutW).to(tl.float32) + 0.5) * (2.0 / OutH.to(tl.float32)) - 1.0
        sx = tl.load(m) * x + tl.load(m + 1) * y + tl.load(m + 2)
        sy = tl.load(m + 3) * x + tl.load(m + 4) * y + tl.load(m + 5)
        hit = aug._sample_bit_mode_dev(mp, sx, sy, H, W, PackedW, DOWN, j_step > 1.15)
        found = tl.max(tl.where(j < area, hit, 0), 0)
        start += splits * BLOCK
    tl.store(out, found == 0)


@triton.jit
def _ignore_box_residual(Masks, Source, Base, Flags, Boxes, Objects, OvCnt, OvMeta, Ignore, IgnIn,
                         H, W, PackedW, OutH, OutW, K, T, DOWN: tl.constexpr,
                         HAS_IGN_IN: tl.constexpr, BLOCK: tl.constexpr):
    # The writer erases inside the inclusive box. Exactly its two inner
    # edge rows/columns lack a full 5x5 footprint, even after clipping.
    bt = tl.program_id(0)
    fl = tl.load(Flags + bt)
    if (fl & aug._C_FLAG_OCC_BOX) == 0:
        return
    ob = Boxes + bt * aug._C_OCC_BOX_STRIDE
    if tl.load(ob + 12) <= 0.5:
        return
    y0 = tl.ceil(tl.load(ob)).to(tl.int32)
    y1 = tl.floor(tl.load(ob + 1)).to(tl.int32)
    x0 = tl.ceil(tl.load(ob + 2)).to(tl.int32)
    x1 = tl.floor(tl.load(ob + 3)).to(tl.int32)
    m = Base + bt * 6
    b = bt // T
    st = tl.load(Source + bt)
    area = OutH.to(tl.int64) * OutW
    for start in range(0, tl.maximum(y1 - y0, x1 - x0) + 1, BLOCK // 8):
        i = tl.arange(0, BLOCK)
        edge = i // (BLOCK // 8)
        pos = start + i % (BLOCK // 8)
        x = tl.where(edge < 4, x0 + pos, tl.where(edge < 6, x0 + edge - 4, x1 - (edge - 6)))
        y = tl.where(edge >= 4, y0 + pos, tl.where(edge < 2, y0 + edge, y1 - (edge - 2)))
        inside = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        # Give the horizontal strips sole ownership of the corners.
        inside &= (edge < 4) | ((y >= y0 + 2) & (y <= y1 - 2))
        inside &= ((edge < 2) | (edge >= 4) | (y >= y0 + 2)) & ((edge < 6) | (x >= x0 + 2))
        ux = (x.to(tl.float32) + 0.5) * (2.0 / OutW.to(tl.float32)) - 1.0
        uy = (y.to(tl.float32) + 0.5) * (2.0 / OutH.to(tl.float32)) - 1.0
        sx = tl.load(m) * ux + tl.load(m + 1) * uy + tl.load(m + 2)
        sy = tl.load(m + 3) * ux + tl.load(m + 4) * uy + tl.load(m + 5)
        pixel = y.to(tl.int64) * OutW + x
        residual = _mo_coverage(OvCnt, OvMeta, bt, x, y, BLOCK)
        for k in range(0, K):
            if tl.load(Objects + b * K + k) != 0:
                src = (b * K + k) * T + st
                mp = Masks + src.to(tl.int64) * H * PackedW
                residual = residual | aug._sample_bit_mode_dev(
                    mp, sx, sy, H, W, PackedW, DOWN, (fl & aug._C_FLAG_MASK_2X2_OR) != 0)
        if HAS_IGN_IN:
            ip = IgnIn + (b * T + st).to(tl.int64) * H * PackedW
            residual = residual | aug._sample_bit_mode_dev(
                ip, sx, sy, H, W, PackedW, DOWN, (fl & aug._C_FLAG_MASK_2X2_OR) != 0)
        tl.store(Ignore + bt * area + pixel, 1, mask=inside & (residual != 0))


@triton.jit
def _mark_ignored(Ignore, Dist, idx, bad):
    tl.store(Ignore + idx, 1, mask=bad)
    if Dist is not None:
        tl.store(Dist + idx, 0, mask=bad)


@triton.jit
def _rgb_support(Masks, Objects, IgnIn, b, st, x, y, reflect, H, W, PackedW, K, T, BLOCK: tl.constexpr):
    plane = H.to(tl.int64) * PackedW
    if reflect:
        ws, hs = W.to(tl.float32), H.to(tl.float32)
        ix = aug._reflect_coord_dev((x + 1.0) * (0.5 * ws) - 0.5, ws)
        iy = aug._reflect_coord_dev((y + 1.0) * (0.5 * hs) - 0.5, hs)
        x = (ix + 0.5) * (2.0 / ws) - 1.0
        y = (iy + 0.5) * (2.0 / hs) - 1.0
    bad = tl.zeros((BLOCK,), tl.int32)
    if Masks is not None:
        for k in range(0, K):
            if tl.load(Objects + b * K + k) != 0:
                mp = Masks + ((b * K + k) * T + st) * plane
                bad = bad | aug._sample_bit_bilinear_any_clamped_dev(mp, x, y, H, W, PackedW)
    if IgnIn is not None:
        ip = IgnIn + (b * T + st) * plane
        bad = bad | aug._sample_bit_bilinear_any_clamped_dev(ip, x, y, H, W, PackedW)
    return bad


@triton.jit
def _base_rgb_support(Masks, Objects, IgnIn, b, st, m, fl, u, v, dx, dy, H, W, PackedW, K, T,
                      PAN: tl.constexpr, BLOCK: tl.constexpr):
    sx = tl.load(m) * u + tl.load(m + 1) * v + tl.load(m + 2)
    sy = tl.load(m + 3) * u + tl.load(m + 4) * v + tl.load(m + 5)
    aa = (fl & aug._C_FLAG_AA_DOWNSCALE) != 0
    bad = tl.zeros((BLOCK,), tl.int32)
    for tap in range(0, tl.where(aa, 4, 1)):
        ox = tl.where(aa, tl.where((tap & 1) == 0, -0.25, 0.25) * dx, 0.0)
        oy = tl.where(aa, tl.where((tap & 2) == 0, -0.25, 0.25) * dy, 0.0)
        x = sx + (tl.load(m) * ox + tl.load(m + 1) * oy)
        y = sy + (tl.load(m + 3) * ox + tl.load(m + 4) * oy)
        outside = (tl.abs(x) > 1.0) | (tl.abs(y) > 1.0)
        live = ~outside | ((fl & aug._C_FLAG_OOB_MEAN_PAD) == 0)
        if PAN:
            # At +1 the mean-fill predicate is false but nearest can round
            # the last half-pixel to W/H. Keep all padded AA taps as well.
            ix = aug._libdevice.rint((x + 1.0) * (0.5 * W.to(tl.float32)) - 0.5)
            iy = aug._libdevice.rint((y + 1.0) * (0.5 * H.to(tl.float32)) - 0.5)
            live &= outside | (ix < 0) | (ix >= W) | (iy < 0) | (iy >= H)
        if tl.max(live.to(tl.int32), 0) != 0:
            hit = _rgb_support(Masks, Objects, IgnIn, b, st, x, y, (fl & aug._C_FLAG_REFLECT_PAD) != 0,
                               H, W, PackedW, K, T, BLOCK)
            bad = bad | tl.where(live, hit, 0)
    return bad


@triton.jit
def _ignore_pan_padding(Masks, Source, Base, Effective, Flags, Objects, Ignore, IgnIn, Dist,
                        H, W, PackedW, OutH, OutW, K, T, BLOCK: tl.constexpr):
    bt, split = tl.program_id(0), tl.program_id(1)
    fl = tl.load(Flags + bt)
    # PR-2K has no pan bit. Only M2 changes the translation.
    if (fl & aug._C_FLAG_ZERO_MASKS) != 0:
        return
    m = Effective + bt * 6
    base = Base + bt * 6
    if (tl.load(m + 2) == tl.load(base + 2)) & (tl.load(m + 5) == tl.load(base + 5)):
        return
    area = OutH.to(tl.int64) * OutW
    dx, dy = 2.0 / OutW.to(tl.float32), 2.0 / OutH.to(tl.float32)
    for start in range(split * BLOCK, area, tl.num_programs(1) * BLOCK):
        j = start + tl.arange(0, BLOCK)
        u = ((j % OutW).to(tl.float32) + 0.5) * dx - 1.0
        v = ((j // OutW).to(tl.float32) + 0.5) * dy - 1.0
        bad = _base_rgb_support(Masks, Objects, IgnIn, bt // T, tl.load(Source + bt), m, fl, u, v,
                                dx, dy, H, W, PackedW, K, T, True, BLOCK)
        _mark_ignored(Ignore, Dist, bt * area + j, (j < area) & (bad != 0))


@triton.jit
def _ignore_donor_occlusion(IgnIn, Source, SrcB, Effective, Flags, Boxes, Ignore, Dist,
                             H, W, PackedW, OutH, OutW, T, BLOCK: tl.constexpr):
    bt, split = tl.program_id(0), tl.program_id(1)
    fl = tl.load(Flags + bt)
    cut = (fl & aug._C_FLAG_ZERO_MASKS) != 0
    if not (cut | ((fl & (aug._C_FLAG_OCC_BOX | aug._C_FLAG_OCC_BOX_SAME_BG)) == aug._C_FLAG_OCC_BOX)):
        return
    ob = Boxes + bt * aug._C_OCC_BOX_STRIDE
    if cut:
        db = tl.load(SrcB + bt)
        dt = tl.load(Source + db * T + bt % T)
    else:
        if tl.load(ob + 12) <= 0.5:
            return
        db, dt = tl.load(ob + 4).to(tl.int32), tl.load(ob + 5).to(tl.int32)
    area = OutH.to(tl.int64) * OutW
    dx, dy = 2.0 / OutW.to(tl.float32), 2.0 / OutH.to(tl.float32)
    for start in range(split * BLOCK, area, tl.num_programs(1) * BLOCK):
        j = start + tl.arange(0, BLOCK)
        x, y = (j % OutW).to(tl.float32), (j // OutW).to(tl.float32)
        u, v = (x + 0.5) * dx - 1.0, (y + 0.5) * dy - 1.0
        if cut:
            bad = _base_rgb_support(None, None, IgnIn, db, dt, Effective + bt * 6, fl, u, v,
                                    dx, dy, H, W, PackedW, 1, T, False, BLOCK)
        else:
            # The flipped donor contributes wherever the 5x5 footprint
            # intersects the inclusive box, including its outer two rows.
            live = ((x + 2 >= tl.load(ob + 2)) & (x - 2 <= tl.load(ob + 3))
                    & (y + 2 >= tl.load(ob)) & (y - 2 <= tl.load(ob + 1)))
            sx = tl.load(ob + 6) * (-u) + tl.load(ob + 7) * (-v) + tl.load(ob + 8)
            sy = tl.load(ob + 9) * (-u) + tl.load(ob + 10) * (-v) + tl.load(ob + 11)
            ip = IgnIn + (db * T + dt).to(tl.int64) * H * PackedW
            bad = tl.where(live, aug._sample_bit_bilinear_any_clamped_dev(ip, sx, sy, H, W, PackedW), 0)
        _mark_ignored(Ignore, Dist, bt * area + j, (j < area) & (bad != 0))


@triton.jit
def _mo_coverage(OvCnt, OvMeta, bt, x, y, BLOCK: tl.constexpr):
    covered = tl.zeros((BLOCK,), tl.int32)
    if tl.load(OvCnt + bt) > 0:
        ov = OvMeta + bt * aug._C_MAX_OVERLAYS * aug._C_OV_STRIDE
        flags = tl.load(ov + 13).to(tl.int32)
        if (flags & aug._C_OV_FLAG_IS_MO_PASTE) != 0:
            inside = ((y >= tl.load(ov + 15)) & (y <= tl.load(ov + 16))
                      & (x >= tl.load(ov + 17)) & (x <= tl.load(ov + 18)))
            covered = tl.where(inside | ((flags & aug._C_OV_FLAG_HAS_BBOX) == 0), 1, 0)
    return covered


@triton.jit
def _ignore_sweep_texture(Masks, IgnIn, Source, Effective, Flags, Boxes, Objects, OvCnt, OvMeta, Ignore, Dist,
                          H, W, PackedW, OutH, OutW, K, T, BLOCK: tl.constexpr):
    bt, split = tl.program_id(0), tl.program_id(1)
    fl = tl.load(Flags + bt)
    if (fl & aug._C_FLAG_OCC_SWEEP) == 0:
        return
    b = bt // T
    ob = Boxes + bt * aug._C_OCC_BOX_STRIDE
    tex_bt = tl.where((fl & aug._C_FLAG_OCC_SWEEP_TEX_T0) != 0, b * T, bt)
    tex_st = tl.load(Source + tex_bt)
    tm = Effective + tex_bt * 6
    area = OutH.to(tl.int64) * OutW
    dx, dy = 2.0 / OutW.to(tl.float32), 2.0 / OutH.to(tl.float32)
    tw = tl.minimum(OutW.to(tl.float32), tl.maximum(32.0, (OutW // 2).to(tl.float32)))
    th = tl.minimum(OutH.to(tl.float32), tl.maximum(32.0, (OutH // 2).to(tl.float32)))
    fx = tl.where((fl & aug._C_FLAG_OCC_SWEEP_FLIP_X) != 0, -1.0, 1.0)
    fy = tl.where((fl & aug._C_FLAG_OCC_SWEEP_FLIP_Y) != 0, -1.0, 1.0)
    for start in range(split * BLOCK, area, tl.num_programs(1) * BLOCK):
        j = start + tl.arange(0, BLOCK)
        x, y = (j % OutW).to(tl.float32), (j // OutW).to(tl.float32)
        strip, dn, dt, hw, hl = aug._overlay_sweep_dev(ob, x, y)
        if tl.max(strip.to(tl.int32), 0) != 0:
            # ob[12:14] holds the planner's _pick_sweep_tex_origin_dev result.
            lx = aug._reflect_coord_dev((x - tl.load(ob + 10)) * fx, tw)
            ly = aug._reflect_coord_dev((y - tl.load(ob + 11)) * fy, th)
            u = (tl.load(ob + 12) + lx + 0.5) * dx - 1.0
            v = (tl.load(ob + 13) + ly + 0.5) * dy - 1.0
            sx = tl.load(tm) * u + tl.load(tm + 1) * v + tl.load(tm + 2)
            sy = tl.load(tm + 3) * u + tl.load(tm + 4) * v + tl.load(tm + 5)
            bad = _rgb_support(Masks, Objects, IgnIn, b, tex_st, sx, sy, True, H, W, PackedW, K, T, BLOCK)
            edge = strip & ((hw - dn < 1.5) | (hl - dt < 1.5))
            if tl.max(edge.to(tl.int32), 0) != 0:
                residual = _base_rgb_support(Masks, Objects, IgnIn, b, tl.load(Source + bt), Effective + bt * 6,
                                             fl, (x + 0.5) * dx - 1.0, (y + 0.5) * dy - 1.0, dx, dy,
                                             H, W, PackedW, K, T, False, BLOCK)
                residual = residual | _mo_coverage(OvCnt, OvMeta, bt, x, y, BLOCK)
                bad = bad | tl.where(edge, residual, 0)
            _mark_ignored(Ignore, Dist, bt * area + j, (j < area) & strip & (bad != 0))


@triton.jit
def _ignore_paste_taps(Masks, IgnIn, Source, Base, Flags, Boxes, Objects, OvCnt, OvMeta, Ignore, Dist,
                       H, W, PackedW, OutH, OutW, K, T, DOWN: tl.constexpr, BLOCK: tl.constexpr):
    bt, split = tl.program_id(0), tl.program_id(1)
    n = tl.load(OvCnt + bt)
    if n == 0:
        return
    fl = tl.load(Flags + bt)
    box = (fl & aug._C_FLAG_OCC_BOX) != 0
    if IgnIn is None:
        if not box:
            return
    b = bt // T
    st = tl.load(Source + bt)
    m = Base + bt * 6
    plane = H.to(tl.int64) * PackedW
    area = OutH.to(tl.int64) * OutW
    wo, ho = OutW.to(tl.float32), OutH.to(tl.float32)
    ws, hs = W.to(tl.float32), H.to(tl.float32)
    dx, dy = 2.0 / wo, 2.0 / ho
    # A single paste typically covers only a small fraction of the
    # frame. Skip rows outside the native writer's padded bounds.
    first = area * 0
    limit = area
    if n == 1:
        ov = OvMeta + bt * aug._C_MAX_OVERLAYS * aug._C_OV_STRIDE
        if (tl.load(ov + 13).to(tl.int32) & aug._C_OV_FLAG_HAS_BBOX) != 0:
            first = tl.maximum(0, tl.ceil(tl.load(ov + 15)).to(tl.int64)) * OutW
            limit = tl.minimum(OutH, tl.floor(tl.load(ov + 16)).to(tl.int64) + 1) * OutW
    for start in range(first + split * BLOCK, limit, tl.num_programs(1) * BLOCK):
        j = (start + tl.arange(0, BLOCK)).to(tl.int32)
        x, y = j % OutW, j // OutW
        u = (x.to(tl.float32) + 0.5) * dx - 1.0
        v = (y.to(tl.float32) + 0.5) * dy - 1.0
        live = j < limit
        feather = tl.full((BLOCK,), False, tl.int1)
        if box:
            ob = Boxes + bt * aug._C_OCC_BOX_STRIDE
            if tl.load(ob + 12) > 0.5:
                inside = ((x >= tl.load(ob + 2)) & (x <= tl.load(ob + 3))
                          & (y >= tl.load(ob)) & (y <= tl.load(ob + 1)))
                opaque = ((x - 2 >= tl.load(ob + 2)) & (x + 2 <= tl.load(ob + 3))
                          & (y - 2 >= tl.load(ob)) & (y + 2 <= tl.load(ob + 1)))
                live &= ~opaque
                feather = inside & ~opaque
        residual = tl.zeros((BLOCK,), tl.int32)
        if IgnIn is not None:
            residual = _base_rgb_support(None, None, IgnIn, b, st, m, fl, u, v, dx, dy,
                                         H, W, PackedW, K, T, False, BLOCK)
        pasted = tl.zeros((BLOCK,), tl.int32)
        for oi in range(0, n):
            ov = OvMeta + (bt * aug._C_MAX_OVERLAYS + oi) * aug._C_OV_STRIDE
            db = tl.load(ov + 6).to(tl.int32)
            dt = tl.load(ov + 7).to(tl.int32)
            dk = tl.load(ov + 8).to(tl.int32)
            a, c, tx = tl.load(ov), tl.load(ov + 1), tl.load(ov + 2)
            d, e, ty = tl.load(ov + 3), tl.load(ov + 4), tl.load(ov + 5)
            hit = tl.zeros((BLOCK,), tl.int32)
            if IgnIn is not None:
                ip = IgnIn + (db * T + dt) * plane
                hit = aug._sample_bit_bilinear_any_clamped_dev(ip, a*u + c*v + tx, d*u + e*v + ty, H, W, PackedW)
            if tl.max((live & (feather | ((hit | residual) != 0))).to(tl.int32), 0) != 0:
                jx, jy = (ws / wo) * a, (hs / wo) * d
                kx, ky = (ws / ho) * c, (hs / ho) * e
                wide = tl.maximum(tl.sqrt(jx*jx + jy*jy), tl.sqrt(kx*kx + ky*ky)) > 1.15
                mp = Masks + ((db * K + dk) * T + dt) * plane
                guard = tl.zeros((BLOCK,), tl.int32)
                if (tl.load(ov + 13).to(tl.int32) & aug._C_OV_FLAG_T0_GUARD) != 0:
                    guard = aug._overlay_guard_dev(
                        Masks, Objects, b, st, K*T*plane, T*plane, plane,
                        tl.load(m), tl.load(m+1), tl.load(m+2), tl.load(m+3), tl.load(m+4), tl.load(m+5),
                        u, v, dx, dy, x, y, H, W, PackedW, OutH, OutW, K,
                        (fl & aug._C_FLAG_MASK_2X2_OR) != 0, DOWN, BLOCK, 2)
                count = tl.zeros((BLOCK,), tl.int32)
                for tap in range(9):
                    ox, oy = tap % 3 - 1, tap // 3 - 1
                    nu, nv = u + tl.cast(ox, tl.float32)*dx, v + tl.cast(oy, tl.float32)*dy
                    nx, ny = a*nu + c*nv + tx, d*nu + e*nv + ty
                    fg = aug._sample_bit_mode_dev(mp, nx, ny, H, W, PackedW, DOWN, wide)
                    if IgnIn is not None:
                        ig = aug._sample_bit_mode_dev(ip, nx, ny, H, W, PackedW, DOWN, wide)
                        fg = tl.where(ig == 0, fg, 0)
                    inside = (x+ox >= 0) & (x+ox < OutW) & (y+oy >= 0) & (y+oy < OutH)
                    blocked = (guard & (0x1CE7 << ((oy+1)*5 + ox+1))) != 0
                    count += tl.where(inside & ~blocked, fg, 0)
                # Only 9/9 replaces every previous contribution. A later
                # box also clears native soft-ring ignore on its inner edge.
                residual = tl.where(count < 9, residual, 0) | tl.where(count > 0, hit, 0)
                residual |= tl.where(feather & (count > 0) & (count < 7), 1, 0)
                pasted |= tl.where(count > 0, 1, 0)
        _mark_ignored(Ignore, Dist, bt * area + j, live & ((residual & pasted) != 0))


@triton.jit
def _same_frame_rgb(Rgb, Source, Right, Rec, Out, T, C, N, BLOCK: tl.constexpr):
    candidate, split = tl.program_id(0), tl.program_id(1)
    splits = tl.num_programs(1)
    out = Out + candidate * splits + split
    right_frame = tl.load(Right + candidate)
    if right_frame < 0:
        tl.store(out, 0)
        return
    bt = candidate // C
    b = bt // T
    if Rec is not None:
        rec = tl.load(Rec + b)
        if (rec != 0) & (rec == tl.load(Rec + right_frame // T)):
            tl.store(out, 1)
            return
    left_frame = b * T + tl.load(Source + bt)
    left = Rgb + left_frame.to(tl.int64) * N
    right = Rgb + right_frame.to(tl.int64) * N
    start = split.to(tl.int64) * BLOCK
    diff = tl.full((), 0, tl.int32)
    while (start < N) & (diff == 0):
        idx = start + tl.arange(0, BLOCK)
        a = tl.load(left + idx, idx < N, other=0)
        d = tl.load(right + idx, idx < N, other=0)
        diff = tl.max((a != d).to(tl.int32), 0)
        start += splits * BLOCK
    tl.store(out, diff == 0)


def _same_donor_overlays(sc, rows, donor, t, k, oh, ow, surviving_new):
    b = len(rows)
    oi = torch.arange(aug.MAX_OVERLAYS, device=rows.device)
    live = oi[None, None, :] < sc.ov_cnt.reshape(-1)[:b * t].reshape(b, t, 1)
    n = b * t * aug.MAX_OVERLAYS * aug.OV_STRIDE
    meta = sc.ov_meta.reshape(-1)[:n].reshape(b, t, aug.MAX_OVERLAYS, aug.OV_STRIDE)
    flags = meta[..., 13].to(torch.int32)
    db = meta[..., 6].to(torch.int32)
    has_bbox = (flags & aug.OV_FLAG_HAS_BBOX) != 0
    # Native tiles use inclusive pixel coordinates, clipped at W_o - 1.
    y0, y1, x0, x1 = meta[..., 15:19].unbind(-1)
    nonempty = ~has_bbox | ((y1 >= y0) & (x1 >= x0) & (y1 >= 0) & (x1 >= 0)
                            & (y0 <= oh - 1) & (x0 <= ow - 1))
    dt = meta[..., 7].to(torch.int32)
    if getattr(sc, "stats_i", None) is not None:
        # Unused metadata slots may carry arbitrary indices from a larger draw.
        dk = meta[..., 8].to(torch.int32)
        src = (db.clamp(0, b-1) * k + dk.clamp(0, k-1)) * t + dt.clamp(0, t-1)
        nonempty &= sc.stats_i.reshape(-1, 7)[src.long(), 0] > 0
    active = live & nonempty & (db == donor[:, None, None])
    if surviving_new is not None:
        # PR-2K can discard the prompt slot after the RGB writer ran.
        dst = meta[..., 12].long()
        labeled = surviving_new.gather(1, dst.flatten(1).clamp(0, k-1)).view_as(dst)
        active &= ~(((flags & aug.OV_FLAG_IS_MO_PASTE) != 0) & (dst >= 0) & (dst < k) & labeled)
    return torch.where(active, db * t + dt, -1)


def _live_donor_box(sc, b, t):
    # At B=1 only legacy boxes read self. Exempt intentional self-clones.
    fl = sc.flags.reshape(-1)[:b * t].reshape(b, t)
    box = ((fl & aug.FLAG_OCC_BOX) != 0) & ((fl & aug.FLAG_OCC_BOX_SAME_BG) == 0)
    ob = getattr(sc, "occ_box", None)
    if ob is not None:
        ob = ob.reshape(-1)[:b * t * aug.OCC_BOX_STRIDE].reshape(b, t, aug.OCC_BOX_STRIDE)
        box &= ob[..., 12] > .5
    return box, ob, fl


def _donor_occluders(sc, rows, donor, t, k, oh, ow, surviving_new):
    # Packed source-frame numbers, -1 for inactive candidates. Cutaway
    # and box are mutually exclusive, overlays can use different times.
    b = len(rows)
    box, ob, fl = _live_donor_box(sc, b, t)
    sb = sc.src_b.reshape(-1)[:b * t].reshape(b, t)
    source = sc.t_src.reshape(-1)[:b * t].reshape(b, t)
    cutaway = ((fl & aug.FLAG_ZERO_MASKS) != 0) & (sb == donor[:, None])
    dt = source.gather(0, sb.long())
    primary = torch.where(cutaway, sb * t + dt, -1)
    if ob is not None:
        db = ob[..., 4].to(torch.int32)
        primary = torch.where(box & (db == donor[:, None]), db * t + ob[..., 5].to(torch.int32), primary)
    primary = primary.unsqueeze(-1)
    if getattr(sc, "ov_meta", None) is None:
        return primary
    return torch.cat((primary, _same_donor_overlays(sc, rows, donor, t, k, oh, ow, surviving_new)), -1)


@triton.jit
def _pasted_visibility(Masks, IgnPtr, Stats, OvCnt, OvMeta, NewSlot, Present, NotVoid, Lost,
                       H, W, PackedW, OutH, OutW, K: tl.constexpr, T: tl.constexpr,
                       DOWN: tl.constexpr, HAS_IGN_IN: tl.constexpr, BLOCK: tl.constexpr):
    # Replay only the donor core before intentional occlusion. Native slots
    # and the guarded prompt need no overlay or source loads.
    row, split = tl.program_id(0), tl.program_id(1)
    splits = tl.num_programs(1)
    out = Lost + row * splits + split
    bt, k = row // K, row % K
    b = bt // T
    t = bt - b * T
    if (t == 0) | (~tl.load(NewSlot + b * K + k)):
        tl.store(out, 0)
        return
    count = tl.load(OvCnt + bt)
    if tl.load(Present + row) | (~tl.load(NotVoid + bt)) | (count <= 0):
        tl.store(out, 0)
        return

    overlays = OvMeta + bt * aug._C_MAX_OVERLAYS * aug._C_OV_STRIDE
    index = tl.full((), -1, tl.int32)
    for oi in range(0, tl.minimum(count, aug._C_MAX_OVERLAYS)):
        entry = overlays + oi * aug._C_OV_STRIDE
        flags = tl.load(entry + 13).to(tl.int32)
        target = tl.load(entry + 12).to(tl.int32)
        index = tl.where(((flags & aug._C_OV_FLAG_IS_MO_PASTE) != 0) & (target == k), oi, index)
    if index < 0:
        tl.store(out, 0)
        return
    ov = overlays + index * aug._C_OV_STRIDE
    db = tl.load(ov + 6).to(tl.int32)
    dt = tl.load(ov + 7).to(tl.int32)
    dk = tl.load(ov + 8).to(tl.int32)
    src = (db * K + dk) * T + dt
    if tl.load(Stats + src * 7) <= 0:
        tl.store(out, 0)
        return

    plane = H.to(tl.int64) * PackedW
    mp = Masks + src * plane
    if HAS_IGN_IN:
        ip = IgnPtr + (db * T + dt) * plane
    m00, m01, m02 = tl.load(ov), tl.load(ov + 1), tl.load(ov + 2)
    m10, m11, m12 = tl.load(ov + 3), tl.load(ov + 4), tl.load(ov + 5)
    ws, hs = W.to(tl.float32), H.to(tl.float32)
    wo, ho = OutW.to(tl.float32), OutH.to(tl.float32)
    j0x, j0y = (ws / wo) * m00, (hs / wo) * m10
    j1x, j1y = (ws / ho) * m01, (hs / ho) * m11
    dj_step = tl.maximum(tl.sqrt(j0x*j0x + j0y*j0y), tl.sqrt(j1x*j1x + j1y*j1y))
    donor_use_2x2 = dj_step > 1.15
    inv_wo2, inv_ho2 = 2.0 / wo, 2.0 / ho
    area = OutH.to(tl.int64) * OutW
    start = split.to(tl.int64) * BLOCK
    found = tl.full((), 0, tl.int32)
    while (start < area) & (found == 0):
        j = (start + tl.arange(0, BLOCK)).to(tl.int32)
        xo, yo = j % OutW, j // OutW
        ux = (xo.to(tl.float32) + 0.5) * inv_wo2 - 1.0
        uy = (yo.to(tl.float32) + 0.5) * inv_ho2 - 1.0
        dm_sum = tl.zeros((BLOCK,), tl.int32)
        ign_center = tl.zeros((BLOCK,), tl.int32)
        # Accumulate one tap at a time. At t >= 1 there is no prompt guard.
        for tap in range(9):
            dx, dy = tap % 3 - 1, tap // 3 - 1
            nx = ux + tl.cast(dx, tl.float32) * inv_wo2
            ny = uy + tl.cast(dy, tl.float32) * inv_ho2
            inside = (xo + dx >= 0) & (xo + dx < OutW) & (yo + dy >= 0) & (yo + dy < OutH)
            sx = m00 * nx + m01 * ny + m02
            sy = m10 * nx + m11 * ny + m12
            bit = aug._sample_bit_mode_dev(mp, sx, sy, H, W, PackedW, DOWN, donor_use_2x2)
            if HAS_IGN_IN:
                ig = aug._sample_bit_mode_dev(ip, sx, sy, H, W, PackedW, DOWN, donor_use_2x2)
                ign_center = tl.where(tap == 4, ig, ign_center)
                bit = tl.where(ig != 0, 0, bit)
            dm_sum += tl.where(inside, bit, 0)
        core = (j < area) & (dm_sum >= 7) & (ign_center == 0)
        found = tl.max(core.to(tl.int32), 0)
        start += splits * BLOCK
    tl.store(out, found == 0)


# Absence, sweep and donor plans can depend on annotations elsewhere in
# the clip. Keep the prompt-conditioned spatial warp and per-frame photo
# transforms, with no change to the parallel T=16 augmentation schedule.
_BASE_WARP = dict(occ_aug_prob=0., b1_longstride_prob=0., b1_occ_prob=0.,
                  b1_dist_paste_prob=0., copy_paste_prob=0., hard_distractor_prob=0.,
                  temporal_reverse_prob=0.)
_BASE_TRITON = dict(_BASE_WARP, occluder_sweep_prob=0., b1_mo_paste_prob=0.)


# Observe the pinned eager implementation through private bindings, never
# patching torch or PR-2K in another consumer. Only RGB selections following
# feathering matter. Mask/ignore selections reuse the same predicates.
_cpu_native = data.gpu_vos_augment


def _cpu_donor_frames(rgb, masks, valid, ignore, initial, no_photo_kw, result):
    b, t = valid.shape
    b1 = no_photo_kw.get("b1_longstride_prob", 0.) > 0.
    pastes = []
    if b > 1 and no_photo_kw.get("copy_paste_prob", 0.) > 0.:
        pastes.append("copy")
    if no_photo_kw.get("hard_distractor_prob", 0.) > 0.:
        pastes.append("twin")
    if b > 1 and b1:
        pastes.append("distinct")
    plan = {}
    selections = []
    grids = {}
    pan_fill = None

    def sample(x, grid, **kw):
        # Each paste samples RGB just before its mask and feather pool.
        # The only bilinear read after the M1 pool is the M2 pan.
        if kw["mode"] == "bilinear":
            grids["pan" if "sweep" in plan else "latest"] = grid
        return data.F.grid_sample(x, grid, **kw)

    def feather(x, kernel_size, **kw):
        alpha = data.F.avg_pool2d(x, kernel_size, **kw)
        if kernel_size == 5:
            name = "box"
        elif "box" in plan:
            name = "sweep"
        else:
            name = pastes.pop(0)
        if name != "box":
            grids[name] = grids.pop("latest")
        plan[name] = alpha.view(b, t, *alpha.shape[-2:])
        selections.clear()
        return alpha

    def select(cond, yes, no):
        nonlocal pan_fill
        # The native mean-fill mask already accounts for B1 skips and
        # per-row overrides. It is the only spatial RGB selection here.
        if "pan" in grids and cond.shape == (b, t, 1, h, w) and no.shape[2] == 3:
            pan_fill = cond[:, :, 0]
        if plan and yes.ndim == 5 and yes.shape[1:3] == (t, 3) and cond.shape[-2:] == (1, 1):
            # The first RGB selection after each Step 4 pool enables that
            # paste. After the sweep pool PR-2K selects pan, same-bg, M2,
            # M1, then the per-frame run (nested where evaluates inside out).
            selections.append(cond.reshape(b, -1))
            if "box" not in plan and len(selections) == 1:
                name = next(reversed(plan))
                plan[name] = plan[name] * cond.reshape(b, 1, 1, 1)
        return torch.where(cond, yes, no)

    observe = g65.g62._bind(_cpu_native, F=_Overlay(data.F, avg_pool2d=feather, grid_sample=sample),
                            torch=_Overlay(torch, where=select))

    def replay(x, *, pre=False, base=False, run=_cpu_native):
        kw = dict(no_photo_kw, generator=torch.Generator().set_state(initial), dtype=torch.float32)
        if base:
            kw.update(copy_paste_prob=0., hard_distractor_prob=0., b1_dist_paste_prob=0.)
        if pre:
            kw.update(occ_aug_prob=0., b1_occ_prob=0.)
            if b1 and kw.get("probs_tensor") is not None:
                kw["probs_tensor"] = kw["probs_tensor"].clone()
                kw["probs_tensor"][4] = 0.
                if kw["probs_tensor"].numel() >= 22:
                    kw["probs_tensor"][20] = 0.
                    if base:
                        kw["probs_tensor"][21] = 0.
        return run(x, masks, valid, ignore, **kw)

    h, w = result[1].shape[-2:]
    replay(rgb, run=observe)

    def sampled(src, name, padding="zeros", mode="bilinear"):
        # A positive weight at any contributing tap carries provenance,
        # even when interpolation happens to reproduce the original RGB.
        return data.F.grid_sample(src.float().reshape(b*t, 1, h, w), grids[name],
                                  mode=mode, padding_mode=padding, align_corners=False).view(b, t, h, w)

    step5 = torch.zeros_like(valid)
    fallback = torch.zeros_like(valid)
    contaminated = torch.zeros_like(valid)
    # PR-2K feathers the donor RGB independently of its ignore plane.
    # Carry ignored support through the same grids, including indirect
    # contributions via the twin and the second distinct-clip paste.
    ignored = residual = None
    if ignore is not None and ignore.any():
        # Feed provenance through the native RGB path, including resize,
        # keep_warp, flips and per-row padding. Mean fill carries no source.
        def identity_norm(*args):
            return 0., 1.

        warp = g65.g62._bind(_cpu_native, _get_imagenet_norm=identity_norm, _get_rgb_norm=identity_norm)
        support_rgb = ignore.unsqueeze(-1).expand_as(rgb) if ignore.ndim == 4 else ignore.expand_as(rgb)
        ignored = replay(support_rgb, pre=True, base=True, run=warp)[0][:, :, 0] > 0
        for name in ("copy", "twin", "distinct"):
            if name in plan:
                alpha = plan[name]
                donor = ignored if name == "twin" else ignored.roll(-1, 0)
                incoming = (alpha > 0) & (sampled(donor, name) > 0)
                contaminated |= incoming.any((-2, -1))
                # Only a fractional paste can clear a still-visible recipient.
                partial = ignored & (alpha > 0) & (alpha < 1)
                residual = partial if residual is None else (partial | (residual & (alpha < 1)))
                ignored = (ignored & (alpha < 1)) | incoming
    if "box" in plan:
        _, pre_masks, _, pre_ignore, *_ = replay(rgb, pre=True)
        foreground = pre_masks[:, :, 0] > .5
        if ignored is None and pre_ignore is not None:
            ignored = pre_ignore[:, :, 0]
        support = foreground if ignored is None else foreground | ignored
        box = plan["box"]
        if "sweep" in plan:
            pan, same_bg, m2, m1, active = selections
            boxes = active & ~(m1 | m2)
            background = boxes & same_bg
            if background.any():
                rolled = support[background].roll((max(1, h // 3), max(1, w // 3)), (-2, -1))
                contaminated[background] |= (rolled & (box[background] > 0)).any((-2, -1))
            pans = active & m2 & pan
            if pans.any() and not no_photo_kw.get("zoom_out_mean_pad", False):
                padded = sampled(support, "pan", "border" if b1 else "reflection") > sampled(support, "pan")
                exposed = padded & (sampled(support, "pan", mode="nearest") == 0)
                if pan_fill is not None:
                    exposed &= ~pan_fill
                contaminated |= pans & exposed.any((-2, -1))
            sweep = active & m1 & (plan["sweep"] > 0).any((-2, -1))
            fallback = sweep & (pre_masks.sum((2, 3, 4)).roll(-1, 0) <= .5)
            cut = active & m2 & ~pan
            donor_box = boxes & ~same_bg
            step5 = sweep | cut
        else:
            boxes = donor_box = selections[0]
        step5 |= donor_box & (box > 0).any((-2, -1))
        # PR-2K zeros the entire mask and ignore plane for boxes, even
        # where a clipped feather leaves part of the original RGB visible.
        partial = boxes[..., None, None] & (box < 1. - 1e-5)
        erased = foreground & (result[1][:, :, 0] <= .5)
        contaminated |= (partial & erased & (box > 0)).any((-2, -1))
        if pre_ignore is not None:
            result[3][:, :, 0] |= partial & pre_ignore[:, :, 0]
    if residual is not None:
        # Carry the residual through the final occluder before restoring it.
        if "box" in plan:
            residual &= ~boxes[..., None, None] | partial
            if "sweep" in plan:
                residual &= ~(cut[..., None, None] | (sweep[..., None, None] & (plan["sweep"] >= 1)))
                if pans.any():
                    pad = "border" if b1 or no_photo_kw.get("zoom_out_mean_pad") else "reflection"
                    moved = sampled(residual, "pan", pad) > 0
                    if pan_fill is not None:
                        moved &= ~pan_fill
                    residual = torch.where(pans[..., None, None], moved, residual)
        result[3][:, :, 0] |= residual
        if len(result) > 4 and result[4] is not None:
            result[4][:, :, 0].masked_fill_(residual, 0)
    if b == 1:
        return step5 | contaminated, ()

    # Step 4 reads the next row twice. The second donor already includes
    # the first paste (possibly resampled by the intervening self-clone).
    layers = []
    if "copy" in plan:
        copied = plan["copy"] > 0
        if "twin" in plan:
            twin = plan["twin"]
            copied = (copied & (twin < 1)) | ((twin > 0) & (sampled(copied, "twin") > 0))
        layers.append(copied)
    if "distinct" in plan:
        distinct = plan["distinct"]
        if layers:
            layers = [(copied & (distinct < 1)) | (distinct > 0),
                      (distinct > 0) & (sampled(copied.roll(-1, 0), "distinct") > 0)]
        else:
            layers.append(distinct > 0)

    # Carry each hop separately through Step 5, including M1's t=0 fallback.
    dependencies = []
    veto = contaminated

    def check(hop, used, at_prompt=False):
        if not used.any():
            return
        while len(dependencies) < hop:
            dependencies.append(torch.zeros_like(valid))
        dependencies[hop-1] |= used
        for row, time in used.nonzero().tolist():
            donor = (row + hop) % b
            dt = 0 if at_prompt and fallback[row, time] else time
            if donor == row or not valid[donor, dt] or torch.equal(rgb[row, time], rgb[donor, dt]):
                veto[row, time] = True

    def step5_reads(layer):
        donor = layer.roll(-1, 0)
        used = donor_box & (donor.flip((-2, -1)) & (box > 0)).any((-2, -1))
        if "sweep" in plan:
            used |= cut & donor.any((-2, -1))
            if sweep.any():
                src = torch.where(fallback[..., None, None], donor[:, :1], donor)
                used |= sweep & ((sampled(src, "sweep") > 0) & (plan["sweep"] > 0)).any((-2, -1))
        return used

    check(1, step5, at_prompt=True)
    if step5.any() and ignored is not None:
        veto |= step5_reads(ignored)
    for hop, layer in enumerate(layers, 1):
        check(hop, layer.any((-2, -1)))
        if step5.any():
            check(hop + 1, step5_reads(layer), at_prompt=True)
    return veto, dependencies


def _augment_cpu(rgb, masks, valid, ignore=None, *, rollout_aug: bool = False, void_out=None,
                 rc1_streaming_rollout: bool = False, **kwargs):
    if type(rollout_aug) is not bool:
        raise TypeError("rollout_aug must be bool")
    g65._check_rc1_streaming_rollout(rc1_streaming_rollout)
    rollout = _streaming_clip(rgb.size(1), rc1_streaming_rollout)
    if rollout:
        _check_probs(kwargs)
        for key in _CHRONOLOGY_PROBS:
            kwargs.setdefault(key, 0.)
        if not rollout_aug:
            kwargs.update(_BASE_WARP)
    if not rollout or rollout_aug:
        generator = kwargs.get("generator")
        initial = generator.get_state() if generator is not None else torch.get_rng_state()
    guarded = rollout and rollout_aug
    all_ign = None
    if guarded and ignore is not None:
        all_ign = ignore.bool().flatten(2).all(-1)
        valid = valid & ~all_ign
    extra_void = all_ign
    result = data.gpu_vos_augment(rgb, masks, valid, ignore, **kwargs)
    empty = ~result[1].bool().any((2, 3, 4))
    lost = masks.bool().any((-2, -1)) & empty
    if (not rollout or rollout_aug) and kwargs.get("training", True):
        no_photo_kw = dict(kwargs, generator=torch.Generator().set_state(initial), color_jitter_prob=0.,
                           frame_photo_drift_prob=0., frame_blur_prob=0.)
        if guarded and (kwargs.get("occ_aug_prob", 0.) > 0. or kwargs.get("b1_longstride_prob", 0.) > 0.
                        or (ignore is not None and kwargs.get("hard_distractor_prob", 0.) > 0.)
                        or (len(rgb) > 1 and kwargs.get("copy_paste_prob", 0.) > 0.)):
            veto, dependencies = _cpu_donor_frames(rgb, masks, valid, ignore, initial, no_photo_kw, result)
            if void_out is not None and len(rgb) > 1:
                void_out["dependencies"] = dependencies
            extra_void = veto if extra_void is None else (extra_void | veto)
        if lost.any():
            # Only spatial disappearance requires a separate overlay-free warp.
            base_kw = dict(no_photo_kw, generator=torch.Generator().set_state(initial),
                           occ_aug_prob=0., b1_occ_prob=0., b1_dist_paste_prob=0.,
                           copy_paste_prob=0., hard_distractor_prob=0.)
            base_masks = data.gpu_vos_augment(rgb, masks, valid, ignore, **base_kw)[1]
            lost &= ~base_masks.bool().any((2, 3, 4))
    if extra_void is not None:
        # valid_out can alias the input validity on an identity warp.
        result = (*result[:2], result[2] & ~extra_void, *result[3:])
        if all_ign is not None and result[3] is not None:
            result[3].logical_or_(all_ign[..., None, None, None])
        if len(result) > 4 and result[4] is not None:
            result[4].masked_fill_(extra_void[..., None, None, None], 0)
        lost &= ~extra_void
        if void_out is not None:
            void_out["void"] = extra_void
    return result, lost


def _cpu_batch(prefetcher):
    vanished = None
    flags = {}
    rc1 = getattr(prefetcher, "_rc1_streaming_rollout", False)

    def augment(*args, **kwargs):
        nonlocal vanished
        flags.clear()
        result, vanished = _augment_cpu(*args, rollout_aug=getattr(prefetcher, "_rollout_aug", False),
                                        rc1_streaming_rollout=rc1, void_out=flags, **kwargs)
        return result

    next_batch = g65.g62._bind(data.AsyncVOSBatchPrefetcher.next_batch, gpu_vos_augment=augment)
    batch = next_batch(prefetcher)
    batch.target_vanished = vanished
    if "void" in flags:
        extra = flags["void"]
        # Native CPU augmentation receives no IDs. Resolve after stacking,
        # once the native call returns the IDs for the committed draw.
        if flags.get("dependencies") and _uses_table(batch.frames.size(1), prefetcher._rollout_aug, rc1):
            batch.packed_void, rec = prefetcher._reads._resolve(batch.dataset_ids >> 32, with_rec=True)
            for hop, used in enumerate(flags["dependencies"], 1):
                extra |= used & ((rec != 0) & (rec == rec.roll(-hop)))[:, None]
        batch.rollout_mo_void = extra
    return batch


def _fully_ignored(packed, width):
    full, rem = divmod(width, 8)
    # all() over an empty byte range is true, including for widths below 8.
    ignored = (packed[..., :full] == 255).all(dim=(-2, -1))
    if rem:
        tail = (1 << rem) - 1
        ignored &= ((packed[..., full] & tail) == tail).all(dim=-1)
    return ignored


def _with_occ_min_frames(run, minimum):
    # PR-2K forwards only occ_max_frames to its locally imported Triton
    # function. Bind the missing keyword privately for this prefetcher.
    def forward(*args, **kwargs):
        return aug.vos_aug_triton_forward(*args, occ_min_frames=minimum, **kwargs)

    provider = _Overlay(aug, vos_aug_triton_forward=forward)

    def local_import(name, *args, **kwargs):
        if name == aug.__name__:
            return provider
        return __import__(name, *args, **kwargs)

    return g65.g62._bind(run, __builtins__=dict(run.__builtins__, __import__=local_import))


class _GuardedPrefetcher(data.AsyncVOSBatchPrefetcher):
    def __init__(self, loader, device, *, fadvise_lookahead=_LOOKAHEAD, use_posix_fadvise=True,
                 rollout_aug: bool = False, rc1_streaming_rollout: bool = False,
                 restore_native_distractors_k_gt_1: bool = False, **kwargs):
        g65._check_rc1_streaming_rollout(rc1_streaming_rollout)
        self._rc1_streaming_rollout = rc1_streaming_rollout
        _check_restore_native_distractors(restore_native_distractors_k_gt_1)
        self._restore_native_distractors_k_gt_1 = restore_native_distractors_k_gt_1
        if type(rollout_aug) is not bool:
            raise TypeError("rollout_aug must be bool")
        self._rollout_aug = rollout_aug
        aug_kwargs = dict(kwargs.get("aug_kwargs") or {})
        minimum = _normalize_occ_min_frames(kwargs, aug_kwargs)
        kwargs["aug_kwargs"] = aug_kwargs
        target_t = int(kwargs.get("target_t_len") or 0)
        effective_t = target_t if target_t > 0 else loader.dataset.t_len
        k = kwargs.get("multi_obj_k")
        k = int(getattr(loader, "multi_obj_k", 1) if k is None else k)
        _check_rollout_backend(rollout_aug, effective_t, loader, device, kwargs, k, rc1_streaming_rollout)
        _check_occ_min_backend(minimum, loader, device, kwargs, k)
        if self._guard_rollout_aug(effective_t):
            _check_probs(kwargs)
            _check_probs(aug_kwargs)
            for key in _CHRONOLOGY_PROBS:
                if kwargs.get(key) is None and aug_kwargs.get(key) is None:
                    kwargs[key] = 0.
        if minimum is not None and torch.device(device).type == "cuda":
            self._run_with_minimum = _with_occ_min_frames(
                data.AsyncVOSBatchPrefetcher._run_gpu_aug_from_tensors, minimum)
        enabled = use_posix_fadvise and hasattr(os, "POSIX_FADV_WILLNEED")
        self._advice = _ReadAhead(fadvise_lookahead)
        if not enabled:
            self._advice.depth = 0
        # Include stacked draws, the current consumer and the worker.
        rows = max(loader.batch_size, int(kwargs.get("target_batch_size") or 0),
                   int(kwargs.get("max_batch_size") or 0))
        depth = max(2, kwargs.get("n_slots", 12)) + max(1, kwargs.get("gpu_queue_depth", 3)) + 2
        self._pattern_depth = depth
        self._reads = _ResolvedReads(loader, self._advice, rows * depth, rollout_aug=rollout_aug,
                                     rc1_streaming_rollout=rc1_streaming_rollout,
                                     restore_native_distractors_k_gt_1=restore_native_distractors_k_gt_1)
        super().__init__(loader, device, fadvise_lookahead=fadvise_lookahead,
                         use_posix_fadvise=use_posix_fadvise, **kwargs)
        # Native code clamps this to >=1 even when advice is disabled.
        self._fadvise_lookahead = fadvise_lookahead
        self._has_recording_ids = self._guard_rollout_aug(effective_t)
        self._has_void_metadata = any(
            ds is not None and ds._unknown_void_local is not None for ds in (loader.dataset, self._long_window_dataset))
        if (self._has_void_metadata or self._has_recording_ids) and getattr(self, "_b1_skip_ds_lut", None) is not None:
            self._b1_skip_ds_lut = _SkipLookup(self._b1_skip_ds_lut)

    def _fill_one_slot_sync_locked(self, slot_idx):
        # Suppress the native loop over unsubstituted indices, including its
        # MADV fallback at lookahead=0. Leave the caller's loader unchanged.
        def fill(*args, **kwargs):
            return self._reads.fill(*args, host_slot=self._slots[slot_idx], **kwargs)

        loader = _Overlay(self.loader, peek_upcoming_indices=lambda depth: (), fill_host_buffers=fill)
        return data.AsyncVOSBatchPrefetcher._fill_one_slot_sync_locked(_Overlay(self, loader=loader), slot_idx)

    def _pop_ready_item(self, *, block):
        return self._retain_slot(super()._pop_ready_item(block=block))

    def _retain_slot(self, item):
        draw = getattr(self._reads.local, "draw", None)
        if item is not None and draw is not None:
            slot = self._slots[item]
            if hasattr(slot, "metadata_rows"):
                rows, staged = draw
                rows.append(slot.metadata_rows)
                if staged:
                    # Stacked H2D keeps only the final loader state. Attach
                    # all reservations outside its serialized dictionary.
                    state = _StagedState(slot.loader_state_after)
                    state.metadata_rows = rows
                    slot.loader_state_after = state
        return item

    def _stage_h2d_slot(self, **kwargs):
        with self._reads.draw(staged=True):
            return super()._stage_h2d_slot(**kwargs)

    def _build_gpu_batch_async(self, **kwargs):
        with self._reads.draw():
            return super()._build_gpu_batch_async(**kwargs)

    def next_batch(self):
        if not self.is_cuda and hasattr(self, "_reads"):
            with self._reads.draw():
                return self._finish_batch(_cpu_batch(self))
        return self._finish_batch(super().next_batch() if self.is_cuda else _cpu_batch(self))

    def _guard_rollout_aug(self, t):
        return _rollout_aug_active(t, getattr(self, "_rollout_aug", False),
                                   getattr(self, "_rc1_streaming_rollout", False))

    def _finish_batch(self, batch):
        mo_void = getattr(batch, "rollout_mo_void", None)
        t = batch.frames.size(1)
        rollout_aug = self._guard_rollout_aug(t)
        if not self._has_void_metadata and not getattr(self, "_has_recording_ids", False):
            if mo_void is not None:
                batch.unknown_void_frames = mo_void
                if not self.is_cuda and rollout_aug:
                    self._clear_void(batch, mo_void)
            return batch
        ids = batch.dataset_ids
        packed = ids >> 32
        if t > 32 or rollout_aug:
            # A signed int64 carries the high bit of frame 63 unchanged.
            packed = batch.packed_void if hasattr(batch, "packed_void") else self._reads._resolve(packed)
        bits = torch.arange(t, device=ids.device)
        void = ((packed[:, None] >> bits) & 1).bool()
        batch.unknown_void_frames = void if mo_void is None else (void | mo_void)
        batch.dataset_ids = ids & _ID_MASK
        if not self.is_cuda and rollout_aug:
            self._clear_void(batch, batch.unknown_void_frames)
        return batch

    def _effective_t_len(self):
        return int(getattr(self, "_target_t_len", None) or getattr(self, "_slot_t_len", None)
                   or self.loader.dataset.t_len)

    def set_aug_probs(self, *args, **kwargs):
        if self._guard_rollout_aug(self._effective_t_len()):
            sig = inspect.signature(data.AsyncVOSBatchPrefetcher.set_aug_probs)
            _check_probs(sig.bind_partial(self, *args, **kwargs).arguments)
        return super().set_aug_probs(*args, **kwargs)

    def set_chronology_probs(self, *args, **kwargs):
        if self._guard_rollout_aug(self._effective_t_len()):
            sig = inspect.signature(data.AsyncVOSBatchPrefetcher.set_chronology_probs)
            _check_probs(sig.bind_partial(self, *args, **kwargs).arguments)
        return super().set_chronology_probs(*args, **kwargs)

    @property
    def _triton_aug_scratch(self):
        return getattr(self, "_draw_scratch", None)

    @_triton_aug_scratch.setter
    def _triton_aug_scratch(self, value):
        # Native set_batch_size flushes first, then assigns None. Serialize
        # only the assignment. Native construction precedes RLock creation.
        if hasattr(self, "_aug_rng_lock"):
            with self._aug_rng_lock:
                self._draw_scratch = value
        else:
            self._draw_scratch = value

    def set_batch_size(self, batch_size):
        if batch_size and batch_size > self._max_batch_size:
            _check_geometry(int(batch_size), self._effective_t_len(), self.loader.dataset.height,
                            self.loader.dataset.width, self.get_target_size(), k=self.multi_obj_k)
            self._reads.grow(int(batch_size) * self._pattern_depth)
        super().set_batch_size(batch_size)

    def set_target_size(self, hw):
        # Publish the new resolution and invalidate its predecessor together,
        # before a fresh draw can select scratch with larger square strides.
        target = int(hw) if hw is not None and int(hw) > 0 else None
        with self._aug_rng_lock, self._aug_lock:
            if target == self._target_hw:
                return
            self._target_hw = target
            self._triton_aug_scratch = None
        self.flush_gpu_queue(flush_host=True, rewind_to_consumed=True)

    @staticmethod
    def _record_batch_stream(batch, stream):
        data.AsyncVOSBatchPrefetcher._record_batch_stream(batch, stream)
        batch.target_vanished.record_stream(stream)
        if hasattr(batch, "packed_void"):
            batch.packed_void.record_stream(stream)
        if hasattr(batch, "rollout_mo_void"):
            batch.rollout_mo_void.record_stream(stream)

    def _stage_probs_to_gpu(self, values):
        # One snapshot per draw normally fits the native ring. Even if DMA
        # lags the entire queue, never overwrite or wait on a busy slot.
        # PyTorch tracks the pinned allocation until its async copy finishes.
        idx = self._probs_ring_idx
        event = self._probs_copy_events[idx]
        streaming = _streaming_clip(self._effective_t_len(), getattr(self, "_rc1_streaming_rollout", False))
        if streaming and event is not None and not event.query():
            old = self._probs_host_ring[idx]
            slot = torch.empty_like(old, pin_memory=old.is_pinned())
            self._probs_host_ring[idx] = slot
            self._probs_host_np_ring[idx] = slot.numpy()
            self._probs_copy_events[idx] = None
            if idx == 0:
                self._probs_host_pin, self._probs_host_np = slot, self._probs_host_np_ring[idx]
        return super()._stage_probs_to_gpu(values)

    def _run_gpu_aug_from_tensors(self, rgb_g, masks_p_g=None, *args, **kwargs):
        # PR-2K can resize or stack additional draws after construction.
        b, t, h, w, _ = rgb_g.shape
        valid_g = args[0] if args else kwargs.get("valid_g")
        ds_ids_g = args[4] if len(args) >= 5 else kwargs.get("ds_ids_g")
        carries_metadata = (getattr(self, "_has_void_metadata", hasattr(self, "_reads"))
                            or getattr(self, "_has_recording_ids", False))
        ignore = args[1] if len(args) > 1 else kwargs.get("ignore_p_g")
        has_ignore = bool(kwargs.get("has_ignore", False) and ignore is not None)
        # Keep the planner scratch paired with this draw until the visibility
        # check has been enqueued on the same stream.
        with self._aug_rng_lock:
            _check_geometry(b, t, h, w, self.get_target_size(), k=self.multi_obj_k)
            rollout_aug = self._guard_rollout_aug(t)
            uses_table = t > 32 or rollout_aug
            all_ign = _fully_ignored(ignore, w) if rollout_aug and has_ignore else None
            packed_void = void_bt = rec = None
            if (rollout_aug and carries_metadata and ds_ids_g is not None
                    and (not uses_table or hasattr(self, "_reads"))):
                packed_void = ds_ids_g >> 32
                if uses_table:
                    packed_void, rec = self._reads._resolve(packed_void, with_rec=True)
                bits = torch.arange(t, device=ds_ids_g.device)
                void_bt = ((packed_void[:, None] >> bits) & 1).bool()
            pre_void = void_bt
            if all_ign is not None:
                pre_void = all_ign if void_bt is None else (void_bt | all_ign)
            call_args = args
            if pre_void is not None and valid_g is not None:
                valid_in = valid_g & (~pre_void).to(valid_g.dtype)
                if args:
                    call_args = (valid_in, *args[1:])
                else:
                    kwargs["valid_g"] = valid_in
            if rollout_aug and b > 1 and self.training and self.augment and not rgb_g.is_contiguous():
                rgb_g = rgb_g.contiguous()  # Share PR-2K's dense NHWC input.
            if hasattr(self, "_run_with_minimum") and (t <= 16 or rollout_aug):
                batch, event, state = self._run_with_minimum(self, rgb_g, masks_p_g, *call_args, **kwargs)
            else:
                batch, event, state = super()._run_gpu_aug_from_tensors(rgb_g, masks_p_g, *call_args, **kwargs)
            if batch is None:
                return batch, event, state
            if all_ign is not None and getattr(batch, "ignore_pixel_mask", None) is not None:
                batch.ignore_pixel_mask.logical_or_(all_ign[..., None, None, None])
            sc = self._triton_aug_scratch
            packed_ignore = ignore.contiguous() if rollout_aug and has_ignore else None
            self._mark_vanished(batch, masks_p_g, b, t, h, w, sc, packed_ignore)
            extra = pre_void
            surviving_new = candidates = None
            # Validate against the completed draw before exempting labeled
            # overlays. The first enabled paste can arrive without a flush.
            if (rollout_aug and self.multi_obj_k > 1 and b > 1 and valid_g is not None
                    and getattr(batch, "valid_objects", None) is not None):
                # Match the native draw's stage-1 threshold, including downscaling.
                draw = getattr(self, "_last_gpu_aug_snap", None)
                settings = draw["aug_kwargs"] if draw else getattr(self, "aug_kwargs", {})
                min_px = int(settings.get("min_prompt_pixels", 8))
                oh = batch.frames.size(-2)
                if oh < h:
                    min_px = max(1, round(min_px * (oh / h)**2))
                surviving_new, candidates, extra = self._mask_pasted_frames(
                    batch, valid_g, kwargs.get("obj_valid_g"), pre_void, sc, min_px)
            if rollout_aug and self.training and self.augment and sc is not None:
                if b == 1:
                    native_void = _live_donor_box(sc, b, t)[0]
                else:
                    if candidates is None:
                        rows = torch.arange(b, device=rgb_g.device)
                        candidates = _donor_occluders(sc, rows, (rows + 1) % b, t, self.multi_obj_k,
                                                       *batch.frames.shape[-2:], surviving_new)
                    n = h * w * 3
                    splits = min(32, triton.cdiv(n, 256))
                    partial = candidates.new_empty((*candidates.shape, splits), dtype=torch.bool)
                    _same_frame_rgb[(candidates.numel(), splits)](
                        rgb_g, sc.t_src, candidates, rec.contiguous() if rec is not None else None,
                        partial, t, candidates.size(-1), n, 256, num_warps=4)
                    native_void = partial.all(-1).any(-1)
                    if valid_g is not None:
                        donor_bad = ~valid_g.bool()
                        if pre_void is not None:
                            donor_bad = donor_bad | pre_void
                        native_void |= ((candidates >= 0) &
                                        donor_bad.reshape(-1)[candidates.clamp(min=0)]).any(-1)
                extra = native_void if extra is None else (extra | native_void)
            if extra is not None:
                batch.rollout_mo_void = extra
                self._clear_void(batch, extra)
                if surviving_new is not None and self.training and self.augment and sc is not None:
                    oh, ow = batch.frames.shape[-2:]
                    present = batch.present_masks_k.contiguous()
                    splits = min(32, triton.cdiv(oh * ow, 256))
                    partial = present.new_empty((*present.shape, splits))
                    _pasted_visibility[(present.numel(), splits)](
                        masks_p_g.contiguous(), packed_ignore,
                        sc.stats_i, sc.ov_cnt, sc.ov_meta, surviving_new.contiguous(),
                        present, (~batch.rollout_mo_void).contiguous(), partial,
                        h, w, masks_p_g.size(-1), oh, ow, self.multi_obj_k, t,
                        oh < h or ow < w, has_ignore, 256, num_warps=4)
                    pasted_lost = partial.all(-1).any(-1)
                    batch.target_vanished = (batch.target_vanished | pasted_lost) & ~batch.rollout_mo_void
            if uses_table and carries_metadata:
                if packed_void is None:
                    packed_void = self._reads._resolve(batch.dataset_ids >> 32)
                batch.packed_void = packed_void
            return batch, self._copy_stream.record_event(), state

    @staticmethod
    def _mask_pasted_frames(batch, valid_g, obj_valid_g, void_bt, sc, min_px=8):
        # Only a newly occupied object slot adds a donor supervision dependency.
        b, t = valid_g.shape
        if obj_valid_g is None:
            original = torch.zeros_like(batch.valid_objects, dtype=torch.bool)
            original[:, 0] = True
        else:
            original = obj_valid_g.bool()
        new_slot = batch.valid_objects.bool() & ~original
        rows = torch.arange(b, device=valid_g.device)
        donor = (rows + 1) % b
        bad = ~valid_g.bool()
        if void_bt is not None:
            bad = bad | void_bt
        donor_bad = bad[donor]
        if sc is not None:
            # The planner uses packed b*T+t offsets even in a larger scratch allocation.
            source = sc.t_src.reshape(-1)[:b * t].reshape(b, t)
            donor_bad = donor_bad.gather(1, source[donor].long())
            if getattr(sc, "valid_tmp", None) is not None:
                # Already in output time. 0 is invalid and 3 is fully ignored.
                vt = sc.valid_tmp.reshape(-1)[:b * t].reshape(b, t)
                donor_bad = donor_bad | (vt[donor] != 1)

        # A bad donor prompt invalidates only its pasted object, never the
        # recipient's original prompt or other native tracks.
        bad_t0 = donor_bad[:, :1] if void_bt is None else (donor_bad[:, :1] | void_bt[:, :1])
        kill_slot = new_slot & bad_t0
        if getattr(batch, "prompt_masks_k", None) is not None and getattr(batch, "ignore_pixel_mask", None) is not None:
            # Post-writer ignore repairs can invalidate an otherwise accepted
            # prompt. G65 also requires at least one unignored positive.
            usable = (batch.prompt_masks_k > .5) & ~batch.ignore_pixel_mask[:, 0]
            kill_slot |= new_slot & (usable.sum((-2, -1), dtype=torch.int32) < max(1, min_px))
        batch.valid_objects = batch.valid_objects.bool() & ~kill_slot
        if getattr(batch, "prompt_masks_k", None) is not None:
            batch.prompt_masks_k.masked_fill_(kill_slot[..., None, None], 0)
        if getattr(batch, "target_masks_k", None) is not None:
            batch.target_masks_k.masked_fill_(kill_slot[:, None, :, None, None], 0)
        if getattr(batch, "present_masks_k", None) is not None:
            batch.present_masks_k = batch.present_masks_k & ~kill_slot[:, None, :]
        surviving_new = batch.valid_objects & ~original
        active = surviving_new.any(dim=1)
        # A second rendering of the pasted donor has no corresponding label.
        candidates = None
        if getattr(sc, "flags", None) is not None and getattr(sc, "src_b", None) is not None:
            candidates = _donor_occluders(sc, rows, donor, t, original.size(1), *batch.frames.shape[-2:], surviving_new)
            donor_bad = donor_bad | (candidates >= 0).any(-1)
        extra = active[:, None] & donor_bad
        if void_bt is not None:
            extra |= void_bt
        return surviving_new, candidates, extra

    @staticmethod
    def _clear_void(batch, void):
        known = ~void
        batch.valid_frame_mask = batch.valid_frame_mask & known
        batch.present_mask = batch.present_mask & known
        if getattr(batch, "present_masks_k", None) is not None:
            batch.present_masks_k = batch.present_masks_k & known[..., None]
        if getattr(batch, "target_vanished", None) is not None:
            batch.target_vanished = batch.target_vanished & known
        if getattr(batch, "distractor_mask", None) is not None:
            batch.distractor_mask = batch.distractor_mask.masked_fill(void[..., None, None, None], 0)

    def _mark_vanished(self, batch, masks_p_g, b, t, h, w, sc=None, ignore=None):
        if sc is None:
            sc = self._triton_aug_scratch
        if sc is not None and self.training and self.augment:
            oh, ow = batch.frames.shape[-2:]
            # _base_visibility indexes dense [B,T,K] and [B,K] flags, even
            # when the producer exposes a transposed object-major view.
            present = (batch.present_masks_k if self.multi_obj_k > 1 else batch.present_mask).contiguous()
            objects = batch.valid_objects
            if objects is not None:
                objects = objects.contiguous()
            # Split the rare empty-mask scan across CTAs even for a
            # singleton draw. Each split owns a disjoint output byte.
            splits = min(32, triton.cdiv(oh * ow, 256))
            partial = present.new_empty((*present.shape, splits))
            packed = masks_p_g.contiguous()
            if (self._guard_rollout_aug(t)
                    and getattr(batch, "ignore_pixel_mask", None) is not None):
                _ignore_box_residual[(b * t,)](
                    packed, sc.t_src, sc.m_base, sc.flags, sc.occ_box, sc.obj_valid_pre, sc.ov_cnt, sc.ov_meta,
                    batch.ignore_pixel_mask, ignore, h, w, packed.size(-1), oh, ow, self.multi_obj_k, t,
                    oh < h or ow < w, ignore is not None, 256, num_warps=4)
                dist = getattr(batch, "distractor_mask", None)
                grid = (b * t, splits)
                _ignore_sweep_texture[grid](
                    packed, ignore, sc.t_src, sc.m_eff, sc.flags, sc.occ_box, sc.obj_valid_pre,
                    sc.ov_cnt, sc.ov_meta, batch.ignore_pixel_mask, dist,
                    h, w, packed.size(-1), oh, ow, self.multi_obj_k, t, 128, num_warps=4)
                _ignore_pan_padding[grid](
                    packed, sc.t_src, sc.m_base, sc.m_eff, sc.flags, sc.obj_valid_pre,
                    batch.ignore_pixel_mask, ignore, dist, h, w, packed.size(-1), oh, ow, self.multi_obj_k, t,
                    128, num_warps=4)
                if ignore is not None:
                    _ignore_donor_occlusion[grid](
                        ignore, sc.t_src, sc.src_b, sc.m_eff, sc.flags, sc.occ_box, batch.ignore_pixel_mask, dist,
                        h, w, packed.size(-1), oh, ow, t, 128, num_warps=4)
                _ignore_paste_taps[grid](
                    packed, ignore, sc.t_src, sc.m_eff, sc.flags, sc.occ_box, sc.obj_valid_pre, sc.ov_cnt, sc.ov_meta,
                    batch.ignore_pixel_mask, dist, h, w, packed.size(-1), oh, ow, self.multi_obj_k, t,
                    oh < h or ow < w, 32, num_warps=1)
            _base_visibility[(present.numel(), splits)](
                packed, sc.stats_i, sc.t_src, sc.m_base, batch.valid_frame_mask,
                objects, present, partial, h, w, masks_p_g.size(-1), oh, ow, self.multi_obj_k,
                oh < h or ow < w, 256, t, num_warps=4)
            lost = partial.all(-1)
            batch.target_vanished = lost.any(-1) if lost.ndim == 3 else lost
        elif self.multi_obj_k > 1:
            # PR-2K skips stats initialization outside training augmentation.
            source = masks_p_g.reshape(b, self.multi_obj_k, t, -1).any(-1).transpose(1, 2).bool()
            if batch.valid_objects is not None:
                source = source & batch.valid_objects[:, None, :].bool()
            visible = (batch.target_masks_k > .5).any((-2, -1))
            batch.target_vanished = (source & ~visible).any(-1)
        else:
            # K=1 without Triton augmentation can still resize the source.
            source = masks_p_g.reshape(b, t, -1).any(-1).bool()
            visible = batch.present_mask
            if self._guard_rollout_aug(t):
                visible = (batch.target_masks > .5).any((-3, -2, -1))
            batch.target_vanished = source & ~visible


class Stage3View(g65._TrainBatch):
    """A complete G65 replay input, including independent context and label masks."""

    @property
    def rollout_chunks(self):
        return self.frames.size(1) // g65._chunk_width(self.frames.size(1))

    def chunks(self):
        return tuple(self.chunk(i) for i in range(self.rollout_chunks))

    def validity(self):
        # Native PR-2K writer arguments. Both context and labels have
        # already been applied to the narrower supervision mask.
        return dict(valid_objects=self.valid_objects, valid_frame_mask=self.context_frame_mask,
                    supervise_frame_mask=self.supervise_frame_mask, ignore_pixel_mask=self.ignore_pixel_mask,
                    sample_weights=self.sample_weights, unknown_void_frames=self.unknown_void_frames)

    def forward(self, bridge):
        return bridge(self.frames, self.prompt, target_masks=self.target_masks, **self.options())

    def train_step(self, bridge, optimizer, **kwargs):
        return bridge.train_step(self.frames, self.prompt, target_masks=self.target_masks, optimizer=optimizer,
                                 **self.options(), **kwargs)


@torch.no_grad()
def stage3_view(batch: data.VOSBatch, *, hard_gt_only: bool = False, unknown_void_frames=None,
                target_vanished=None, rollout_chunks: g65._RolloutChunks = 1, rc1_streaming_rollout: bool = False,
                rollout_frames: int | None = None) -> Stage3View:
    """One view per draw. Materialize optional masks with stable shapes for capture."""
    x = batch.frames.detach()
    rollout_chunks = g65._normalize_rollout_chunks(rollout_chunks)
    g65._check_rollout_options(rollout_chunks, rc1_streaming_rollout, rollout_frames)
    g65._resolve_chunks(x, rollout_chunks, rc1_streaming_rollout=rc1_streaming_rollout, rollout_frames=rollout_frames)
    if x.size(2) != 3:
        raise ValueError(g65._FRAME_ERROR)
    multi = batch.target_masks_k is not None
    y = batch.target_masks_k if multi else batch.target_masks
    p = batch.prompt_masks_k if multi else batch.prompt_mask
    b, t, _, h, w = x.shape
    if (p is None or p.ndim != 4 or p.shape != (b, p.size(1), h, w)
            or y.shape != (b, t, p.size(1), h, w) or batch.valid_frame_mask.shape != (b, t)):
        raise ValueError("misaligned VOS masks or prompt")
    _check_geometry(b, t, h, w, k=p.size(1))
    # PR-2K valid_frame_mask describes annotations. Decode success is
    # independent, including on endpoint-only and sparse-label draws.

    def merged_flags(name, explicit):
        merged = torch.zeros((b, t), dtype=torch.bool, device=x.device)
        for flags in (getattr(batch, name, None), explicit):
            if flags is not None:
                if not torch.is_tensor(flags):
                    flags = unknown_void_to_flags(flags, b, t, x.device)
                if flags.shape != (b, t):
                    raise ValueError(f"expected {name} [B,T]")
                flags = flags.to(device=x.device)
                merged |= g65._walnut_flags(flags, void=True)
        return merged

    unknown = merged_flags("unknown_void_frames", unknown_void_frames)
    vanished = merged_flags("target_vanished", target_vanished)
    labels = batch.valid_frame_mask.bool() & ~unknown & ~vanished
    decoded = getattr(batch, "context_frame_mask", None)
    if batch.is_pad is not None:
        real = ~batch.is_pad.bool()[:, None].expand(b, t)
        decoded = real if decoded is None else decoded.bool() & real
    # Missing labels cannot manufacture either void pixels or foreground.
    y = y.masked_fill(~labels[..., None, None, None], 0)
    valid_px = g65.g59._valid_pixels(y, batch.ignore_pixel_mask)
    ignore = ~valid_px
    truth = valid_px & (y > .5)
    x, p, objects, context = g65._prepare_chunk(
        x, p.float(), valid_objects=batch.valid_objects, context_frame_mask=decoded,
        label_valid_mask=labels, ignore_pixel_mask=ignore, rollout_chunks=rollout_chunks,
        rc1_streaming_rollout=rc1_streaming_rollout, rollout_frames=rollout_frames)
    supervise = g65._supervision(context, labels, objects, batch.supervise_frame_mask)
    active = objects[:, None, :, None, None]
    truth = truth & active
    distractor = batch.distractor_mask
    shape = (b, t, 1, h, w)
    if distractor is None:
        distractor = torch.zeros(shape, device=x.device, dtype=torch.bool)
    elif distractor.shape != shape or distractor.device != x.device:
        raise ValueError("expected distractor_mask [B,T,1,H,W] on the frames device")
    else:
        # Distractors have a single shared channel, so exclude the union
        # across active objects and never edit the producer's tensor in place.
        valid = (context & labels & objects.any(-1, keepdim=True))[..., None, None, None]
        excluded = ((ignore | truth) & active).any(2, keepdim=True)
        distractor = g65._walnut_flags(distractor, void=False) & valid & ~excluded
    context = context.contiguous()
    return Stage3View(x.contiguous(), p.contiguous(), truth.contiguous(), objects.contiguous(),
                      context, supervise.contiguous(), ignore.contiguous(),
                      batch.sample_weights.float().reshape(b).contiguous(), distractor.contiguous(),
                      context_frame_mask=context, label_valid_mask=labels.contiguous(), hard_gt_only=hard_gt_only,
                      unknown_void_frames=unknown.contiguous(), target_vanished=vanished.contiguous())


class G67Stage3AsyncPrefetchAugAdapter:
    """Single-consumer adapter. PR-2K owns H2D, its copy stream and RNG."""

    def __init__(self, loader, device, *, bridge=None, n_slots=6, gpu_queue_depth=2,
                 target_hw=None, multi_obj_k=None, dtype=torch.bfloat16, _factory=_GuardedPrefetcher,
                 allow_live_repo: bool = True, hard_gt_only: bool = False, clean_occ_pan: bool = True,
                 lookahead=None, worker_cpus=None, rollout_chunks=None, rollout_aug: bool = False,
                 rc1_streaming_rollout: bool = False, rollout_frames: int | None = None,
                 restore_native_distractors_k_gt_1: bool = False, **settings):
        _check_restore_native_distractors(restore_native_distractors_k_gt_1)
        self.restore_native_distractors_k_gt_1 = restore_native_distractors_k_gt_1
        if type(rollout_aug) is not bool:
            raise TypeError("rollout_aug must be bool")
        self.rollout_aug = rollout_aug
        g65._check_rc1_streaming_rollout(rc1_streaming_rollout)
        expected = getattr(bridge, "rollout_chunks", None)
        streaming = getattr(bridge, "rc1_streaming_rollout", rc1_streaming_rollout)
        if rc1_streaming_rollout and not streaming:
            raise ValueError("rc1_streaming_rollout must match the G65 bridge")
        self.rc1_streaming_rollout = streaming
        fixed = getattr(bridge, "rollout_frames", None)
        if rollout_frames is None:
            rollout_frames = fixed
        elif fixed is not None and fixed != rollout_frames:
            raise ValueError("rollout_frames must match the G65 bridge")
        multi = isinstance(expected, tuple)
        # Mixed-count bridges (e.g. rollout_chunks=(1, 2)) always stream in G65
        # even when rc1_streaming_rollout=False, so T=16 draws must enforce the
        # same causal streaming augmentation policy.
        streaming_mode = bool(streaming or multi)
        self._streaming_mode = streaming_mode
        length = getattr(getattr(loader, "dataset", None), "t_len", None)
        if rollout_chunks is None:
            if multi:
                source = length if rollout_frames is None else rollout_frames
                rollout_chunks = (g65._chunks_for_length(source, expected, streaming)
                                  if type(source) is int else None)
                if rollout_chunks is None:
                    raise ValueError("specify rollout_chunks when attaching G67 to a multi-length G65 bridge")
            else:
                rollout_chunks = expected if expected is not None else 1
        if streaming and rollout_chunks == 1 and rollout_frames is None and length == 24:
            rollout_frames = 24
        t = g65._rollout_length(rollout_chunks, rollout_frames, rc1_streaming_rollout=streaming)
        if expected is not None and rollout_chunks not in (expected if multi else (expected,)):
            raise ValueError("rollout_chunks must match the G65 bridge")
        self.rollout_frames = t
        if target_hw is None and multi:
            height = getattr(loader.dataset, "height", None)
            if type(height) is not int or height <= 0 or height != getattr(loader.dataset, "width", None):
                raise ValueError("specify target_hw when attaching G67 to a multi-length G65 bridge")
            target_hw = height
        self.rollout_chunks = rollout_chunks
        if type(hard_gt_only) is not bool:
            raise TypeError("hard_gt_only must be bool")
        self.hard_gt_only = hard_gt_only
        _verify(allow_live_repo=allow_live_repo)
        _check_probs(settings)
        if type(clean_occ_pan) is not bool:
            raise TypeError("clean_occ_pan must be bool")
        aug_kwargs = dict(settings.get("aug_kwargs") or {})
        minimum = _normalize_occ_min_frames(settings, aug_kwargs)
        k = _object_count(getattr(loader, "multi_obj_k", 1) if multi_obj_k is None else multi_obj_k)
        aug_kwargs.setdefault("aug_clean_occ_pan", clean_occ_pan)
        for key in ("prompt_jitter_prob", "prompt_part_drop_prob", "aspect_crop_prob"):
            if settings.get(key) is not None:
                aug_kwargs.pop(key, None)
        settings["aug_kwargs"] = aug_kwargs
        if lookahead is not None:
            if "fadvise_lookahead" in settings:
                raise ValueError("specify only one lookahead")
            settings["fadvise_lookahead"] = lookahead
        if worker_cpus is None:
            worker_cpus = getattr(loader, "_worker_cpus", None)
        worker_cpus = _rank_cpus(worker_cpus, getattr(loader, "rank", 0))
        os.environ.setdefault("VOS_SHARD_MAX_OPEN_FDS", "4096")
        _check_probs(aug_kwargs)
        if loader.dataset.t_len < t:
            raise ValueError(f"Stage 3 requires at least {t} source frames")
        if torch.device(device).type == "cpu" and k != 1:
            raise ValueError("PR-2K multi-object augmentation requires CUDA")
        if target_hw is None and bridge is not None:
            target_hw = g65._raw(bridge.student).config.img_size
        config = dict(
            training=True, augment=True, dtype=dtype, rollout_aug=rollout_aug,
            gpu_aug_backend="triton",
            rgb_norm=g65.g62.RGB_NORM,
            fadvise_lookahead=_LOOKAHEAD, use_posix_fadvise=True, double_buffer=True,
            target_t_len=t, target_hw=target_hw, multi_obj_k=k, load_distractors=True,
            n_slots=n_slots, gpu_queue_depth=gpu_queue_depth, worker_cpus=worker_cpus)
        # Keep opt-in keywords out of legacy factories forwarding to PR-2K.
        if restore_native_distractors_k_gt_1 and k > 1:
            config["restore_native_distractors_k_gt_1"] = True
        if streaming_mode:
            config["rc1_streaming_rollout"] = True
        # PR-2K gives explicit keyword arguments precedence over aug_kwargs.
        defaults = {**_AUG, **_ROLLOUT_AUG} if _rollout_aug_active(t, rollout_aug, streaming_mode) else _AUG
        config.update({k: v for k, v in defaults.items() if k not in aug_kwargs})
        config.update({k: v for k, v in settings.items() if v is not None or k not in defaults})
        if _streaming_clip(t, streaming_mode) and not rollout_aug:
            config.update(_BASE_TRITON)
        _check_rollout_backend(rollout_aug, t, loader, device, config, k, streaming_mode)
        _check_occ_min_backend(minimum, loader, device, config, k)
        if config["rgb_norm"] != g65.g62.RGB_NORM or config["target_t_len"] != t:
            raise ValueError(f"Stage 3 requires rgb_norm={g65.g62.RGB_NORM!r} and target_t_len={t}")
        # Check both the packed source and the optional resized output before
        # PR-2K allocates host slots or starts a worker. Include stacked draws.
        b = max(loader.batch_size, int(config.get("target_batch_size") or 0),
                int(config.get("max_batch_size") or 0))
        _check_geometry(b, t, loader.dataset.height, loader.dataset.width, target_hw, k=k)
        self.bridge = bridge
        self.closed = False
        self.teardown = {}
        with _pinned_allocation(worker_cpus):
            pf = _factory(loader, device, **config)
        try:
            if pf.is_cuda:
                pf._copy_stream.wait_stream(torch.cuda.current_stream(pf.device))
        except BaseException as exc:
            # PR-2K close() owns the loader. Until the fence succeeds, only
            # stop the worker and refund its speculative draws.
            pf._stop.set()
            pf._thread.join()
            try:
                pf.flush_gpu_queue(flush_host=True, rewind_to_consumed=True)
            except Exception as error:
                exc.add_note(f"Failed to rewind prefetched draws: {error}")
            raise
        self.prefetcher = pf
        self._base_probs = {name: value for name, value in self.get_aug_probs().items()
                            if name.endswith("_prob")}
        self._aug_scale = 1.

    def _active(self):
        if self.closed:
            raise RuntimeError("closed G67 adapter")
        return self.prefetcher

    def get_aug_probs(self):
        pf = self._active()
        return {**pf.get_aug_probs(), **pf.get_long_window_config()}

    def set_aug_scale(self, scale, *, flush=True, base_lw_prob=None):
        """Scale the initial probabilities absolutely, so zero can be reversed."""
        scale = float(scale)
        if not 0. <= scale <= 1.:
            raise ValueError("invalid augmentation scale")
        base = self._base_probs.copy()
        if base_lw_prob is not None:
            base["long_window_prob"] = float(base_lw_prob)
            # Validate the override before scaling. set_aug_probs checks
            # chronology on the values actually applied to the prefetcher.
            _check_probs({"long_window_prob": base["long_window_prob"]})
        self.set_aug_probs(flush=flush or (self._aug_scale > 0. and scale == 0.),
                           **{key: value * scale for key, value in base.items()})
        self._aug_scale = scale

    def set_aug_probs(self, *, flush=True, **settings):
        """Always rewind stale host and GPU draws on entry to a clean tail."""
        pf = self._active()
        _check_probs(settings)
        if not self.rollout_aug and _streaming_clip(self.rollout_frames, self._streaming_mode):
            settings.update({k: v for k, v in _BASE_TRITON.items() if k in settings})
        previous = self.get_aug_probs()
        flush = flush or any(key.endswith("_prob") and value == 0. and previous.get(key, 0.) > 0.
                             for key, value in settings.items())
        window = {key: settings.pop(key) for key in _WINDOW if key in settings}
        pf.set_aug_probs(**settings)
        if window:
            # PR-2K performs the same atomic host + device rewind even if
            # long_window_prob was already zero when flush_queue is true.
            pf.set_long_window_config(**window, flush_queue=flush)
        elif flush:
            pf.flush_gpu_queue(flush_host=True, rewind_to_consumed=True)

    def next_batch(self):
        return stage3_view(self._active().next_batch(), hard_gt_only=self.hard_gt_only,
                           rollout_chunks=self.rollout_chunks, rc1_streaming_rollout=self.rc1_streaming_rollout,
                           rollout_frames=self.rollout_frames)

    def train_step(self, optimizer, **options):
        if self.bridge is None:
            raise ValueError("supply a G65 bridge or use next(adapter)")
        return self.next_batch().train_step(self.bridge, optimizer, **options)

    def close(self):
        if self.closed:
            return
        self.closed = True
        pf, self.prefetcher = self.prefetcher, None
        pool = pf.loader._pool
        workers = [pf._thread, *(pool._workers if pool is not None else ())]
        pf.close()
        for worker in workers:
            worker.join(timeout=10)
        if pf._copy_stream is not None:
            pf._copy_stream.synchronize()
        self.teardown = dict(live_threads=sum(w.is_alive() for w in workers),
                             stream_drained=pf._copy_stream is None or pf._copy_stream.query(),
                             queued_batches=len(pf._gpu_ready_q), pool_closed=pf.loader._pool is None)
        if self.teardown != _TEARDOWN:
            raise RuntimeError(f"G67 prefetch teardown failed {self.teardown}")

    def __enter__(self):
        self._active()
        return self

    def __exit__(self, *exc):
        self.close()

    def __iter__(self):
        return self

    __next__ = next_batch


def _take_kwargs(cls, options):
    # DistributedVOSLoader's metaclass hides the constructor signature.
    return {name: options.pop(name) for name, param in inspect.signature(cls.__init__).parameters.items()
            if param.kind == inspect.Parameter.KEYWORD_ONLY and name in options}


def build_g67_stage3_prefetch_aug_loader(loader, device="cuda", *, batch_size=None, bridge=None,
                                        multi_obj_k=None, load_siblings=None, rank=None, world_size=None, seed=_SEED,
                                        num_threads=4, worker_cpus=None, allow_live_repo: bool = True,
                                        rc1_streaming_rollout: bool = False, rollout_frames: int | None = None,
                                        _loader_cls=None, **options):
    """Accept a DistributedVOSLoader or a training manifest. Honor existing sampler policy."""
    os.environ.setdefault("VOS_SHARD_MAX_OPEN_FDS", "4096")
    g65._check_rc1_streaming_rollout(rc1_streaming_rollout)
    owned = isinstance(loader, (str, os.PathLike))
    if owned:
        if batch_size is None:
            raise ValueError("a manifest requires batch_size")
        # DistributedVOSLoader silently clamps nonpositive counts to one.
        multi_obj_k = 1 if multi_obj_k is None else _object_count(multi_obj_k)
        if rank is None:
            rank = dist.get_rank() if dist.is_initialized() else 0
        if world_size is None:
            world_size = dist.get_world_size() if dist.is_initialized() else 1
        # Window policy is inherited by the loader and then by the prefetcher.
        worker_cpus = _rank_cpus(worker_cpus, rank)
        if load_siblings is None:
            load_siblings = multi_obj_k > 1
        dataset_config = dict(load_siblings=load_siblings, eager_open_mmaps=False,
                              enforce_cleanroom=True, **_WINDOW)
        dataset_config.update(_take_kwargs(data.VOSMemmapDataset, options))
        _check_probs(dataset_config)
        ds = data.VOSMemmapDataset(loader, **dataset_config)
        loader_cls = _loader_cls or data.DistributedVOSLoader
        with _pinned_allocation(worker_cpus):
            loader = loader_cls(ds, batch_size, multi_obj_k=multi_obj_k, rank=rank, world_size=world_size,
                                seed=seed, num_threads=num_threads, worker_cpus=worker_cpus,
                                **_take_kwargs(loader_cls, options))
    elif load_siblings is not None and loader.dataset.load_siblings != load_siblings:
        raise ValueError("set load_siblings when constructing the existing dataset")
    try:
        return G67Stage3AsyncPrefetchAugAdapter(loader, device, bridge=bridge,
                                                multi_obj_k=multi_obj_k, worker_cpus=worker_cpus,
                                                rc1_streaming_rollout=rc1_streaming_rollout, rollout_frames=rollout_frames,
                                                allow_live_repo=allow_live_repo, **options)
    except BaseException:
        if owned:
            loader.close()
        raise


def wrap_g65_with_async_prefetch_augs(bridge, loader, *, device=None, **options):
    if device is None:
        device = next(bridge.trainable.parameters()).device
    return build_g67_stage3_prefetch_aug_loader(loader, device, bridge=bridge, **options)


def _fixture(root, size, clips, *, width=None, rollout_chunks=1, rollout_frames=None, objects: int = 2,
             native_distractor_sidecar: bool = False, mixed_tracks: bool = False):
    """Write PR-2K v1 memmap shards with one clip row per track per window.

    Each synthetic recording has two adjacent windows. Exercise PR-2K's
    OVIS domain policy with procedural RGB and masks, including a void border.
    """
    length = g65._rollout_length(rollout_chunks, rollout_frames, rc1_streaming_rollout=True)
    width = size if width is None else width
    objects = _object_count(objects)
    recording = 2 * objects
    shard_size = 16 // recording * recording
    if mixed_tracks:
        # Each shard ends with two partial windows after the full recordings.
        # K=2,3,4 give 4+4+2, 6+4 and 8+2 rows respectively.
        shard_size = 10
        if objects < 2 or clips % shard_size:
            raise ValueError("mixed fixture requires K >= 2 and complete 10-row shards")
    palette = ((232, 154, 43), (36, 201, 229), (203, 62, 152), (81, 225, 79))
    if width % 8 or (objects <= 2 and not mixed_tracks and not native_distractor_sidecar and clips % recording):
        raise ValueError("expected width divisible by 8 and complete recordings")
    rng = np.random.default_rng(_SEED)
    shards = []
    for base in range(0, clips, shard_size):
        n = min(shard_size, clips - base)
        folder = root / f"shard_{base:04}"
        folder.mkdir()
        rows = []
        with ExitStack() as stack:
            colors = stack.enter_context((folder / "rgb.bin").open("wb"))
            labels = stack.enter_context((folder / "masks.bin").open("wb"))
            if native_distractor_sidecar:
                np.arange(n, dtype=np.int32).tofile(folder / "distractor_idx.bin")
                sidecar = stack.enter_context((folder / "distractor_masks.bin").open("wb"))
            for i in range(base, base + n, recording):
                video = f"scene_{i if mixed_tracks else i // recording}"
                # Split a partial recording across its two windows so the
                # remaining tracks can still form long-window samples.
                remaining = min(recording, base + n - i)
                for start in (0, length):
                    tracks = remaining // 2 if start else (remaining + 1) // 2
                    if not tracks:
                        break
                    rgb = rng.integers(8, 112, (length, size, width, 3), dtype=np.uint8)
                    masks = np.zeros((tracks, length, size, width), np.uint8)
                    for t in range(length):
                        s = t + start
                        for k, color in enumerate(palette[:tracks]):
                            # Keep the original two-track draw byte-for-byte. More
                            # tracks move within disjoint horizontal lanes.
                            if objects <= 2:
                                left = width * (13 + 44*k + (s + i) % 15) // 100
                            else:
                                margin = width // objects - width // 5
                                left = k * width // objects + (s + i) % (margin + 1)
                            top = size * (20 + (s * 2 + i + 8*k) % 32) // 100
                            area = np.s_[top:top + size//4, left:left + width//5]
                            masks[k, t][area] = 1
                            rgb[t][area] = color
                    if native_distractor_sidecar:
                        # Track-specific distractors below all target lanes,
                        # visible in the shared RGB even when all K slots fill.
                        for k in range(tracks):
                            # Deliberately include active foreground and the
                            # ignored border alongside the pure residual.
                            native = masks[k].copy()
                            native[:, :size//16] = 1
                            left = k * width // objects
                            area = np.s_[:, 13*size//16:15*size//16, left:left + width//8]
                            rgb[area] = palette[k]
                            native[area] = 1
                            data.pack_bitmasks(native).tofile(sidecar)
                    # PR-2K groups exact-window siblings by the shared clip
                    # base after stripping the :trN track suffix.
                    for k in range(tracks):
                        rgb.tofile(colors)
                        data.pack_bitmasks(masks[k]).tofile(labels)
                        rows.append(dict(dataset="ovis", video=video, recording_key=f"ovis:{video}",
                                         track_id=str(k), clip_id=f"{video}_{start}:tr{k}",
                                         frame_indices=list(range(start, start+length)), weight=1.))
        flags = np.ones((n, length), np.uint8)
        if mixed_tracks:
            flags[:, 3] = 0
        flags.tofile(folder / "valid.bin")
        flags.tofile(folder / "present.bin")
        np.zeros(n, np.int32).tofile(folder / "ignore_idx.bin")
        border = np.zeros((length, size, width//8), np.uint8)
        border[:, :size//16] = 255
        border.tofile(folder / "ignore_masks.bin")
        shards.append(dict(path=folder.name, num_clips=n, clips=rows))
    manifest = root / "train_manifest.json"
    manifest.write_text(json.dumps(dict(version="v1", split="train", source="procedural",
                                        T=length, H=size, W=width, num_clips=clips, shards=shards)))
    for path in root.rglob("*.bin"):
        with path.open("rb") as f:
            os.fsync(f.fileno())
    return manifest


def _evict(manifest):
    """Evict only our fixture, and verify residency without faulting RGB pages back in."""
    files = list(manifest.parent.rglob("*.bin"))
    for path in files:
        with path.open("rb") as f:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    libc = ctypes.CDLL(None, use_errno=True)
    pages = resident = 0
    for path in files:
        if path.name != "rgb.bin":
            continue
        with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as m:
            count = math.ceil(len(m) / mmap.PAGESIZE)
            vec = (ctypes.c_ubyte * count)()
            address = ctypes.addressof(ctypes.c_char.from_buffer(m))
            if libc.mincore(ctypes.c_void_p(address), ctypes.c_size_t(len(m)), vec):
                raise OSError(ctypes.get_errno(), "mincore")
            pages += count
            resident += sum(v & 1 for v in vec)
    if not pages or resident:
        raise RuntimeError(f"cold sweep requires nonresident RGB pages, got {resident}/{pages}")
    return dict(advice="POSIX_FADV_DONTNEED", files=len(files), rgb_pages=pages, resident_rgb_pages=resident)


def _read_bytes():
    return int(dict(line.split(":") for line in Path("/proc/self/io").read_text().splitlines())["read_bytes"])


class _TimedPrefetcher(_GuardedPrefetcher):
    """Instrumentation confined to the benchmark. Gate the first read until the timer starts."""
    def __init__(self, *args, **kwargs):
        self.start_reads = threading.Event()
        self.stall_ms = 0.
        super().__init__(*args, **kwargs)

    def _worker_loop(self):
        # A failed startup fence can stop this worker before the timer starts.
        while not self.start_reads.wait(timeout=.05):
            if self._stop.is_set():
                return
        super()._worker_loop()

    def close(self):
        self.start_reads.set()
        super().close()

    def _pop_ready_item(self, *, block):
        start = time.perf_counter()
        result = super()._pop_ready_item(block=block)
        if block:
            self.stall_ms += (time.perf_counter() - start) * 1000
        if result is not None and self._reads.trace_draws:
            slot = self._slots[result]
            self.draw_indices.extend(slot.drawn_indices)
            self.resolved_draws.extend(slot.resolved_draws)
        return result

    def _run_gpu_aug_from_tensors(self, *args, **kwargs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        batch, _, state = super()._run_gpu_aug_from_tensors(*args, **kwargs)
        end.record()
        if batch is not None:
            batch.aug_events = start, end
        # Include the timing event in the consumer's stream dependency.
        return batch, end, state


class _SyncLoader(data.DistributedVOSLoader):
    def peek_upcoming_indices(self, n_batches=2):
        # PR-2K otherwise clamps lookahead to >=1 and uses MADV_WILLNEED
        # even with POSIX advice disabled.
        return ()


class _SyncPrefetcher(_TimedPrefetcher):
    """Run PR-2K's host fill on demand. Reuse its H2D, Philox and Triton paths."""
    def _worker_loop(self):
        pass

    def _pop_ready_item(self, *, block):
        if not block:
            return None
        start = time.perf_counter()
        with self._worker_op_lock:
            idx = self._free_q.get_nowait()
            if not self._fill_one_slot_sync_locked(idx):
                raise RuntimeError("unexpected schedule change in synchronous sweep")
        self.stall_ms += (time.perf_counter() - start) * 1000
        return self._retain_slot(idx)


def _step_metrics(bridge, row):
    if row["step_vetoed"] or row["vetoed_steps"] or bridge.step_vetoed:
        raise RuntimeError("training update vetoed")
    metrics = dict(g65._values(g65._training_values(row)), step_vetoed=0)
    if metrics["grad_norm"] > g65._MAX_GRAD_NORM:
        raise RuntimeError("training gradient norm exceeds certification limit")
    return metrics


def _stable_train_captures(bridge, before, stats):
    # Capture counters are cumulative across all warmed graph shapes.
    captures = stats.get("train_captures", 0)
    plans = getattr(bridge, "_training_plans", None)
    return (captures >= 1 and captures == before.get("train_captures")
            and (plans is None or 1 <= len(plans) <= getattr(bridge, "_max_graph_shapes", len(plans))))


def _teacher_chunk_size(size, batch):
    cap = g65._teacher_cap(size, batch)
    return math.gcd(cap, batch) if batch > cap else batch


def _snapshot_stats(bridge):
    # Some counters are views into mutable device tensors.
    return {key: int(value) for key, value in bridge.stats.items()}


def _check_replays(bridge, before, count):
    stats = _snapshot_stats(bridge)
    if hasattr(bridge, "staircase_stats"):
        stats.update(bridge.staircase_stats())
    if stats.get("vetoed_steps", 0) or getattr(bridge, "step_vetoed", False):
        raise RuntimeError("training update vetoed")
    views = 2 if getattr(bridge, "teacher_hflip_tta", False) else 1
    expected = getattr(bridge, "rollout_chunks", 1)
    if expected != 1 or getattr(bridge, "rc1_streaming_rollout", False):
        # Each measured loader has a single length, even on a multi-length bridge.
        total = stats["rollout_chunks"] - before.get("rollout_chunks", 0)
        plan = getattr(bridge, "_training_plan", None)
        if isinstance(expected, tuple):
            chunks = getattr(plan, "chunks", None) or total // count
            if chunks not in expected:
                raise RuntimeError("unexpected rollout length")
        else:
            chunks = expected
        if total != count * chunks:
            raise RuntimeError("missing rollout steps")
        replays = stats.get("train_replays", 0) - before.get("train_replays", 0)
        teacher_steps = 0 if bridge.hard_gt_only else count * views
        prefixes = stats.get("prefix_calls", 0) - before.get("prefix_calls", 0)
        stems = stats.get("stem_calls", 0) - before.get("stem_calls", 0)
        length = 16 * chunks
        if chunks == 1:
            frames = getattr(getattr(plan, "inputs", None), "frames", None)
            length = frames.size(1) if frames is not None else (getattr(bridge, "rollout_frames", None) or 16)
        if getattr(bridge, "_rollout_graph", False):
            # Capture records the effective route, including native fallbacks
            # under fp8_fast. Older adapters only expose the requested mode.
            plan_counts = getattr(plan, "counts", None)
            if plan_counts is not None:
                cached = bool(plan_counts.get("cached_rollout_steps", 0))
            elif "cached_rollout_steps" in stats:
                cached = stats["cached_rollout_steps"] > before.get("cached_rollout_steps", 0)
            else:
                cached = getattr(bridge, "teacher_mode", getattr(bridge, "teacher_precision", None)) == "fp8_fast"
            if (teacher_steps and getattr(bridge, "teacher_rollout_engine", None) == "g83a"
                    and getattr(bridge, "teacher_mode", None) == "fp8_fast"
                    and plan.inputs.prompt.size(1) in (2, 3)
                    and stats.get("g83a_rollout_steps", 0) - before.get("g83a_rollout_steps", 0) != count):
                raise RuntimeError("missing G83-A teacher replays")
            expected_stems = ((length + 15) // 16 if cached else 2*chunks-1) * teacher_steps
            if (replays != count or not _stable_train_captures(bridge, before, stats)
                    or prefixes != length//8 * teacher_steps or stems != expected_stems):
                raise RuntimeError("missing rollout graph replays or teacher calls")
        g65._check_staircase(stats)
        return dict(graph_replays=replays, replay_fraction=replays/count,
                    teacher_chunks=0 if bridge.hard_gt_only else chunks,
                    teacher_replays=prefixes // (g65._chunk_width(length) // 8) if replays else 0, engines=stats)
    replays = stats["train_replays"] - before["train_replays"]
    hard_only = getattr(bridge, "hard_gt_only", False)
    teacher_replays = stats.get("replays", 0) - before.get("replays", 0)
    teacher_captures = 0 if hard_only else before.get("captures", 1)
    if (not bridge.accelerated or bridge._training_plan is None or not _stable_train_captures(bridge, before, stats)
            or (not hard_only and teacher_captures < 1) or stats.get("captures", 0) != teacher_captures
            or replays != count):
        raise RuntimeError(f"missing static replay {before} -> {dict(stats)}")
    x = bridge._training_plan.inputs[0]
    chunks = 0 if hard_only else x.size(0) // _teacher_chunk_size(x.size(-1), x.size(0))
    if teacher_replays != chunks * views * count:
        raise RuntimeError(f"expected {chunks * views} frozen teacher replays per update, got {teacher_replays}/{count}")
    engines = stats
    g65._check_staircase(engines)
    return dict(graph_replays=replays, replay_fraction=replays / count, teacher_chunks=chunks,
                teacher_replays=teacher_replays, engines=engines)


def _shared_view_delta(bridge, view):
    """Inspect graph inputs, including the separate teacher plan for T=16."""
    fixed = bridge._training_plan.inputs
    if not all(torch.equal(x, y) if torch.is_tensor(x) else x == y
               for x, y in zip(view, fixed, strict=True)):
        raise RuntimeError("stale student or supervision graph inputs")
    # Rollouts derive every teacher window directly from the same graph inputs.
    if fixed.hard_only(bridge) or bridge.rollout_chunks != 1 or getattr(bridge, "rc1_streaming_rollout", False):
        return 0.
    x, p, obj, _ = fixed.prepare(bridge)
    # G65 reuses the teacher plan for every shard of each view.
    chunk = _teacher_chunk_size(x.size(-1), x.size(0))
    x, p, obj = x[-chunk:], p[-chunk:], obj[-chunk:]
    if getattr(bridge, "teacher_hflip_tta", False):
        x, p = x.flip(-1), p.flip(-1)
    pair = tuple(zip((x, p, obj), bridge._plan.inputs, strict=True))
    if any(a.shape != b.shape for a, b in pair):
        raise RuntimeError("teacher and student views differ in shape")
    delta = max((a.float() - b.float()).abs().amax().item() for a, b in pair)
    if delta != 0:
        raise RuntimeError("teacher and student views differ")
    return delta


def _live_student_acceleration(raw):
    from gb300_speedup_lab.walnut_h4k4_lab import g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29

    # G29 keeps a per-student stack. G61 shares its model lease with G57/G55.
    with g29._LOCK:
        if g29._STUDENT_INSTALL_STACK.get(id(raw)):
            return True
    lease = g65.g61.g57.g55._TRAINING
    if lease is not None and "g61" in lease and lease["model"] is raw:
        return True
    if any(hasattr(getattr(raw, name).forward, "_torchdynamo_orig_callable")
           for name in g65._DDP_REGIONS if name != "writer_aux" and hasattr(raw, name)):
        return True
    return any(getattr(m, "_g1_save_qkv_spatial_installed", False)
               or getattr(m, "_compiled_call_impl", None) is not None for m in raw.modules())


@torch.no_grad()
def _certify_ddp_export(raw, clean, view):
    """Certify a native reload without modifying DDP's parameter strides."""
    was_training = raw.training
    try:
        return _certify_eval_export(raw, clean, view)
    finally:
        raw.train(was_training)


def _certify_eval_export(raw, clean, view):
    provider = g65.g63b
    trained, exported = raw.state_dict(), clean.state_dict()
    if trained.keys() != exported.keys() or not all(
            provider._bitwise(v, exported[k]) for k, v in trained.items()):
        raise RuntimeError("export changed student weights or buffers")
    # G65 converts convolutions before reducer construction. Strict reload
    # uses the native evaluator layout, which may select different BF16
    # convolution algorithms. Check the two layouts independently.
    ablations = provider._model_ablations(clean)
    if provider._model_ablations(raw) != ablations:
        raise RuntimeError("live student and export ablations differ")
    active = any(ablations.values())
    g65._check_occ_dispatch(raw)
    factory = g65._student if active else provider._student
    reference = factory(view.frames.device, raw.config.img_size).eval()
    reference.load_state_dict(trained, strict=True)
    live_channels_last = raw.stem._channels_last_input
    live_accel = _live_student_acceleration(raw)
    # Fused or compiled execution can round differently. Certify the trained
    # weights on eager models in each layout and still check the live outputs.
    native_ref = reference if (live_channels_last or live_accel) else raw
    # Compare every full-prompt native tensor before converting the reference layout.
    args = view.frames, view.prompt
    report = g65._certify_student_export(native_ref, clean, *args, _WORK)
    with torch.autocast(view.frames.device.type, dtype=torch.bfloat16, enabled=view.frames.is_cuda):
        source = raw.eval()(*args, return_aux=False)
        native = clean(*args, return_aux=False)
        reload_channels_last = not live_channels_last or live_accel
        if reload_channels_last:
            g65.prepare_g65_student_for_ddp(reference, **ablations)
        with g65._channels_last(clean, ddp=False):
            matched = clean(*args, return_aux=False)
            channels_last = reference(*args, return_aux=False) if reload_channels_last else source

        # The single-object evaluator field list excludes multi-object logits.
        fields = {key for key, value in native.items() if torch.is_tensor(value)}
        for output in (native, matched, channels_last, source):
            if (output.keys() != native.keys()
                    or {key for key, value in output.items() if torch.is_tensor(value)} != fields):
                raise RuntimeError("full-prompt export changed output keys")
            for key in fields:
                if not output[key].isfinite().all():
                    raise RuntimeError(f"non-finite export field {key}")
        live_reference = matched if live_channels_last else native
        for key in fields:
            if not provider._bitwise(channels_last[key], matched[key]):
                raise RuntimeError(f"channels-last reload changed {key}")
            if not live_accel and not provider._bitwise(source[key], live_reference[key]):
                raise RuntimeError(f"live export changed {key}")
        drift = {k: (source[k].float() - native[k].float()).abs().amax().item()
                 for k in ("mask_logits", "occ_logits")}
    return dict(**report, bitwise_state_tensors=len(trained), channels_last_bitwise=True,
                cross_layout_bf16_max_abs=drift, **ablations)


class _ChangeFutureAnnotation(_GuardedPrefetcher):
    intervention = 31
    def _run_gpu_aug_from_tensors(self, rgb_g, masks_p_g, *args, **kwargs):
        masks = masks_p_g.clone()
        masks.select(-3, self.intervention).bitwise_not_()
        return super()._run_gpu_aug_from_tensors(rgb_g, masks, *args, **kwargs)


def _rollout_causality(bridge, manifest, loader_options):
    # Independent prefetchers give the two counterfactuals identical
    # sampler and augmentation RNG states.
    options = dict(loader_options, batch_size=1, long_window_prob=0.,
                   seed=35, shuffle=False, n_slots=3, gpu_queue_depth=1)
    options.setdefault("multi_obj_k", 2)
    raw = g65._raw(bridge.student)
    device = next(raw.parameters()).device

    def draw(factory):
        with wrap_g65_with_async_prefetch_augs(bridge, manifest, _factory=factory, **options) as adapter:
            return next(adapter)

    def probe(view, cut):
        x = view.frames.detach().float().requires_grad_()
        stream = g65._Rollout(raw, bridge.gdn2_l5_soft_occ_freeze, controller=bridge._rollout_controller)
        with ExitStack() as stack, torch.random.fork_rng(devices=[device]):
            stack.callback(stream.close)
            stream.recompute = True
            g65._checkpoint_large_blocks(stack, raw, force=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                width = g65._chunk_width(x.size(1))
                chunks = [stream(chunk, view.prompt) for chunk in x.split(width, 1)]
                mask, occ = (torch.cat([o[key] for o in chunks], 1)[:, :cut].float()
                             for key in ("mask_logits", "occ_logits"))
                # Supervise the seven frames immediately before the changed
                # endpoint (excluding the initial prompt). Use the training
                # path for continuation padding, void masks and Q4 reduction.
                index, local = divmod(cut, width)
                part = view.chunk(index)
                sup = part.supervise_frame_mask.clone()
                sup[:, :local - 7] = False
                sup[:, local:] = False
                out = chunks[index]
                loss = bridge._chunk_loss(part._replace(supervise_frame_mask=sup),
                    out["mask_logits"], out["occ_logits"], None, (),
                    chunks[0]["features"][:, :1] if index else None, q4_only=True)
            grad, = torch.autograd.grad(loss, x)
            if grad[:, cut:].count_nonzero() or not grad[:, :cut].count_nonzero():
                raise RuntimeError("invalid rollout prefix gradient")
            return (x[:, :cut].detach(), view.target_masks[:, :cut], mask.detach(), occ.detach(),
                    loss.detach(), grad[:, :cut])

    previous = torch.get_deterministic_debug_mode()
    fields = ("rgb", "targets", "mask_logits", "occ_logits", "q4_loss", "rgb_grad")
    checks = dict(rollout_controller=bridge.rollout_controller,
                  legacy_default_controller=bridge._rollout_controller is None)
    try:
        torch.use_deterministic_algorithms(True)
        baseline = draw(_GuardedPrefetcher)
        for frame in range(7, baseline.frames.size(1), 8):
            cut = frame
            if loader_options.get("rollout_aug", False):
                # Hold the clip-wide augmentation plan fixed and perturb its output.
                changed = baseline._replace(frames=baseline.frames.clone(), target_masks=baseline.target_masks.clone())
                changed.frames[:, frame:].neg_()
                changed.target_masks[:, frame:] = ~changed.target_masks[:, frame:]
            else:
                class Intervention(_ChangeFutureAnnotation):
                    intervention = frame
                changed = draw(Intervention)
            if torch.equal(baseline.target_masks[:, frame], changed.target_masks[:, frame]):
                raise RuntimeError(f"no change to consumed annotation at frame {frame}")
            delta = {key: (a.float()-b.float()).abs().amax().item()
                     for key, a, b in zip(fields, probe(baseline, cut), probe(changed, cut), strict=True)}
            if any(delta.values()):
                raise RuntimeError(f"future annotation leakage before {cut}: {delta}")
            checks[str(frame)] = dict(prefix_frames=cut, annotation_changed=True, max_abs=delta)
    finally:
        torch.set_deterministic_debug_mode(previous)
    return checks


def _bridge_options(loader_options):
    # Calibration belongs to the bridge, never to the prefetcher.
    geometry = ("rollout_chunks", "rc1_streaming_rollout", "rollout_frames")
    options = {name: loader_options.get(name, default) if name in geometry else loader_options.pop(name, default)
               for name, default in g65._ROLLOUT_DEFAULTS.items()}
    for name in g65._CALIBRATION_DEFAULTS:
        if name in loader_options:
            options[name] = loader_options.pop(name)
    return options


def _streaming(options):
    return options.get("rollout_chunks", 1) > 1 or options.get("rc1_streaming_rollout", False)


def _teacher_mode(options):
    if _streaming(options) and options.get("teacher_rollout_engine") == "g83a":
        return "fp8_fast"
    return _MODE


def _fixture_options(options):
    geometry = dict(rollout_chunks=options.get("rollout_chunks", 1))
    if options.get("rollout_frames") is not None:
        geometry["rollout_frames"] = options["rollout_frames"]
    return geometry


def _ddp_counts(options):
    chunks = options.get("rollout_chunks", 1)
    return g65._ddp_warmup_steps(chunks) + 1, g65._MIN_ITERS if _streaming(options) else 4


def _smoke(teacher, manifest, rank, *, size=512, student_ckpt=g65._S2_STUDENT, hard_gt_only=False,
           use_fp8_staircase: bool = False, **loader_options):
    rollout = _streaming(loader_options)
    mbs = 2 if size == 512 else 1
    warmup, iters = _ddp_counts(loader_options)
    k = loader_options.setdefault("multi_obj_k", 2)
    restore = loader_options.get("restore_native_distractors_k_gt_1", False)
    times = []
    device = next(teacher.parameters()).device
    steps = []
    before = g65._breaks()
    torch.cuda.reset_peak_memory_stats()
    parity = None
    with g65._make(teacher, size, _teacher_mode(loader_options), True, hard_gt_only=hard_gt_only,
                   student_ckpt=student_ckpt, use_fp8_staircase=use_fp8_staircase,
                   **_bridge_options(loader_options)) as bridge, \
            torch.cuda.stream(bridge._train_stream):
        opt = bridge.make_optimizer()
        if not bridge.student.static_graph or not bridge.writer_aux.static_graph:
            raise RuntimeError("static DDP required on both reducers")
        with wrap_g65_with_async_prefetch_augs(bridge, manifest, batch_size=mbs, **loader_options) as adapter:
            for i in range(warmup + iters):
                if i == warmup:
                    counts = _snapshot_stats(bridge)
                    adapter.set_aug_probs(occluder_sweep_prob=.7, scale_jitter_prob=.8)
                if rollout and i >= warmup:
                    dist.barrier()
                    torch.cuda.current_stream().synchronize()
                    start = time.perf_counter()
                view = next(adapter)
                if i == warmup - 1 and not hard_gt_only and bridge.accelerated:
                    # Same weights, RNG and real augmented draw. No second AdamW step.
                    with torch.random.fork_rng(devices=[device]):
                        ref, _, _ = g65._train_step(bridge, opt, view, step_optimizer=False)
                        loss = ref.loss.detach()
                        del ref
                        grads = g65._gradients(bridge)
                values = view.train_step(bridge, opt)
                if rollout and i >= warmup:
                    torch.cuda.current_stream().synchronize()
                    times.append(1000 * (time.perf_counter() - start))
                steps.append(_step_metrics(bridge, values))
                if i == warmup - 1 and not hard_gt_only and bridge.accelerated:
                    parity = dict(loss_abs_delta=(loss - values["loss"]).abs().item(),
                                  **g65._gradient_cosines(bridge, grads))
                    g65._check_replay(parity)
                    del grads
                print("rank", rank, "step", i+1, steps[-1], flush=True)
            result = _check_replays(bridge, counts, iters)
            if rollout:
                result.update(objects=k, step_ms=times, ms_per_step=statistics.median(times),
                              options=dict(rollout_chunks=adapter.rollout_chunks))
            if k != 2 or restore:
                result.update(objects=k, restore_native_distractors_k_gt_1=restore)
            if bridge._training_plan is not None:
                result["shared_view_max_abs"] = _shared_view_delta(bridge, view)
            result["sync_max_abs"] = g65._sync_max_abs(bridge)
        opt.zero_grad(set_to_none=True)
        # Probe a 24-frame extension for T16. Long rollouts test either raw
        # annotations or the augmented suffix when the plan spans the clip.
        with bridge.student.no_sync(), bridge.writer_aux.no_sync():
            causal = (g65._causal(bridge, view) if not rollout else
                      _rollout_causality(bridge, manifest, loader_options))
        result["engines"].update(bridge.staircase_stats())
        g65._check_staircase(result["engines"])
        result.update(**g65._loaded_student(bridge),
                      rank=rank, hostname=socket.gethostname(), gpu_index=1, gpu=torch.cuda.get_device_name(),
                      backend=dist.get_backend(), world_size=dist.get_world_size(), hw=size, mbs=mbs,
                      loss_backend=None if hard_gt_only else _LOSS_BACKEND, hard_gt_only=hard_gt_only,
                      frames=adapter.rollout_frames, warmup=warmup, iters=iters, metrics=steps, replay_parity=parity,
                      static_graph=bridge.student.static_graph, writer_static_graph=bridge.writer_aux.static_graph,
                      compiled_regions=list(bridge.compiled_regions), causality=causal, teardown=adapter.teardown,
                      nan_count=sum(math.isnan(v) for row in steps for v in row.values()),
                      peak_vram_gib=torch.cuda.max_memory_allocated()/2**30, **g65._check_graphs(before))
        if bridge.qm_absent_null_sink or bridge.gdn2_l5_soft_occ_freeze:
            # The lease owns temporary ablation tensors until close().
            clean = bridge.export_clean_student()
            result["export"] = _certify_ddp_export(g65._raw(bridge.student), clean, view.chunk(0))
    if "export" not in result:
        clean = bridge.export_clean_student()
        result["export"] = _certify_ddp_export(g65._raw(bridge.student), clean, view.chunk(0))
    return result


def _ddp(rank, port, hashes, *, hard_gt_only=False, native_distractor_sidecar=None, **config):
    device, _ = g65._gpu1()
    host, address = g65._HOSTS[rank]
    if socket.gethostname() != host:
        raise RuntimeError(f"rank {rank} requires {host}")
    with socket.socket() as check:
        check.bind((address, 0))
    dist.init_process_group("nccl", rank=rank, world_size=2, device_id=device,
                            init_method=f"tcp://{g65._HOSTS[0][1]}:{port}", timeout=timedelta(minutes=20))
    try:
        warmup, iters = _ddp_counts(config)
        g65._verify_ddp_config(hashes, hard_gt_only, config, warmup=warmup, iters=iters)
        vals = g65._gather(bool(config.get("rollout_aug", False)))
        if len(set(vals)) != 1:
            raise RuntimeError(f"DDP ranks disagree on rollout_aug: {vals}")
        k = _object_count(config.get("multi_obj_k", 2))
        restore = config.get("restore_native_distractors_k_gt_1", False)
        _check_restore_native_distractors(restore)
        native_distractor_sidecar = k >= 3 or (k > 1 and restore) or bool(native_distractor_sidecar)
        workloads = g65._gather((k, restore, native_distractor_sidecar))
        if len(set(workloads)) != 1:
            raise RuntimeError(f"DDP ranks disagree on object count or native distractors: {workloads}")
        teacher = g65.g62.load_pr2i_frozen_soup_teacher(g65.SOUP7, device)
        # Redirect native stderr to a scratch fd for the measured lifetime
        # including reducer construction, teardown and clean export.
        audit_fn = g65.g62._bind(g65._reducer_audit.__wrapped__, _WORK=_WORK)
        student_ckpt = config.get("student_ckpt", g65._S2_STUDENT)
        binding = dict(student_ckpt=str(Path(student_ckpt).resolve()), student_ckpt_sha256=hashes["student_ckpt"])
        length = g65._benchmark_length(config)
        cases = {}
        for size in ((512, 1024) if _streaming(config) else (512,)):
            gc.collect()
            torch.cuda.empty_cache()
            with contextmanager(audit_fn)() as audit, tempfile.TemporaryDirectory(dir=_WORK) as scratch:
                manifest = _fixture(Path(scratch), size, 80 if size == 512 else 40, **_fixture_options(config),
                                    objects=k, native_distractor_sidecar=native_distractor_sidecar)
                row = _smoke(teacher, manifest, rank, size=size, hard_gt_only=hard_gt_only, **config)
            row.update(audit)
            ranks = g65._gather(row)
            for row in ranks:
                g65._check_student(row, binding)
            cases[f"{size}:{length}"] = dict(**binding, backend=dist.get_backend(), world_size=2, ranks=ranks,
                reducer_warnings=sum(r["reducer_warnings"] for r in ranks),
                sync_max_abs=max(r["sync_max_abs"] for r in ranks),
                graph_breaks=sum(r["graph_breaks"] for r in ranks))
        engine = config.get("teacher_rollout_engine", "legacy")
        if any(h != hashes for h in g65._gather(files_sha256(student_ckpt=student_ckpt,
                                                             teacher_rollout_engine=engine))):
            raise RuntimeError("sources changed during DDP")
        return dict(**binding, cases=cases) if _streaming(config) else cases["512:16"]
    finally:
        dist.destroy_process_group()


def _source(manifest, mbs, device, arm, seed, *, multi_obj_k=2, **loader_options):
    if arm not in _ARMS:
        raise ValueError(f"unknown benchmark arm {arm!r}")
    async_io = arm == "async_aug"
    return build_g67_stage3_prefetch_aug_loader(
        manifest, device, batch_size=mbs, rank=0, world_size=1, multi_obj_k=multi_obj_k, seed=seed,
        augment=arm != "sync_noaug", double_buffer=async_io, use_posix_fadvise=async_io,
        _loader_cls=data.DistributedVOSLoader if async_io else _SyncLoader,
        _factory=_TimedPrefetcher if async_io else _SyncPrefetcher, **loader_options)


def _sweep(teacher, manifest, size, mbs, arm, seed, iters, *, student_ckpt=g65._S2_STUDENT, hard_gt_only=False,
           use_fp8_staircase: bool = False, paired=False, **loader_options):
    """Independent, identically initialized leases. No warmup draw enters the timed queues."""
    async_io = arm == "async_aug"
    augmented = arm != "sync_noaug"
    warmup = g65._SINGLE_WARMUP + 1
    loader_options.setdefault("multi_obj_k", 2)
    device = next(teacher.parameters()).device
    gc.collect()
    torch.cuda.empty_cache()
    breaks = g65._breaks()
    # The graph's transient activations are allocated during capture.
    # Resetting after warmup would hide them from max_memory_allocated.
    torch.cuda.reset_peak_memory_stats()
    with g65._make(teacher, size, _teacher_mode(loader_options), False, hard_gt_only=hard_gt_only,
                   student_ckpt=student_ckpt, use_fp8_staircase=use_fp8_staircase,
                   **_bridge_options(loader_options)) as bridge:
        binding = g65._loaded_student(bridge)
        opt = bridge.make_optimizer()
        # Warm the exact student, both teacher prefixes and both variants of
        # the augmentation planner before evicting the file-backed dataset.
        with wrap_g65_with_async_prefetch_augs(bridge, manifest, batch_size=mbs,
                                              augment=augmented, seed=seed+100, long_window_prob=0.,
                                              **loader_options) as warm:
            for i in range(warmup):
                if i == 1:
                    warm.set_aug_probs(long_window_prob=1.)
                _step_metrics(bridge, warm.train_step(opt))
        before = _snapshot_stats(bridge)
        rows = []
        with _source(manifest, mbs, device, arm, seed, **loader_options) as source:
            pf = source.prefetcher
            if paired:
                pf.draw_indices, pf.resolved_draws = [], []
                pf._reads.trace_draws = True
            # PR-2K builds the complete index in the prefetcher constructor.
            # At this point neither the gated worker nor the caller has drawn.
            if not pf._lw_sampler or pf._draw_order_seq or pf.gpu_aug_backend != "triton":
                raise RuntimeError("expected an indexed, undrawn PR-2K Triton source")
            aug_seed = pf._aug_rng.initial_seed()
            gc.collect()
            torch.cuda.synchronize()
            cold = _evict(manifest)
            pool = data.get_default_shard_fd_pool()
            initial = pool.stats()
            reads = _read_bytes()
            for i in range(iters):
                start = time.perf_counter()
                if async_io and i == 0:
                    pf.start_reads.set()
                pf.stall_ms = 0.
                batch = pf.next_batch()
                stall = pf.stall_ms
                view = stage3_view(batch, rollout_chunks=bridge.rollout_chunks,
                                   rc1_streaming_rollout=bridge.rc1_streaming_rollout,
                                   rollout_frames=bridge.rollout_frames)
                fetch_ms = (time.perf_counter() - start) * 1000
                metrics = view.train_step(bridge, opt)
                # G65 fences the current stream to the training stream.
                # Do not serialize unrelated H2D or upcoming augmentation.
                torch.cuda.current_stream().synchronize()
                elapsed = (time.perf_counter() - start) * 1000
                a, z = batch.aug_events
                preprocess_ms = a.elapsed_time(z)
                lw = int(batch.is_long_window.sum())
                rows.append(dict(step_ms=elapsed, io_stall_ms=stall, preprocess_ms=preprocess_ms,
                                 aug_ms=preprocess_ms if augmented else 0.,
                                 fetch_host_ms=fetch_ms, long_window_clips=lw,
                                 metrics=_step_metrics(bridge, metrics)))
                del batch, metrics, view
            if pf._triton_aug_scratch is None:
                raise RuntimeError("missing Triton preprocessing")
            cold["read_bytes"] = _read_bytes() - reads
            peak = torch.cuda.max_memory_allocated() / 2**30
            reserved = torch.cuda.max_memory_reserved() / 2**30
            final = pool.stats()
            cold["advisory_fd_lookups"] = sum(final[k] - initial[k] for k in ("hits", "misses"))
        depth = pf._advice.depth
        if cold["read_bytes"] <= 0 or bool(depth) != (cold["advisory_fd_lookups"] > 0):
            raise RuntimeError(f"expected cold I/O for {arm}, observed {cold}")
        replay = _check_replays(bridge, before, iters)
        if paired:
            # Ignore speculative draws beyond the measured prefix.
            indices = pf.draw_indices[:mbs * iters]
            resolved = pf.resolved_draws[:mbs * iters]
            _require(len(indices) == len(resolved) == mbs * iters and None not in resolved, "missing paired draws")
            recaptures = sum(replay["engines"].get(key, 0) - before.get(key, 0)
                             for key in ("train_captures", "captures"))
            replay.update(draw_indices=indices, resolved_draws=resolved, recaptures=recaptures)
        opt.zero_grad(set_to_none=True)
        graphs = g65._check_graphs(breaks)
    ms = statistics.fmean(r["step_ms"] for r in rows)
    return dict(arm=arm, seed=seed, aug_seed=aug_seed, augment=augmented, loss_backend=None if hard_gt_only else _LOSS_BACKEND,
                **binding, warmup=warmup, iters=iters, ms_per_step=ms, clips_per_s=mbs*1000/ms,
                median_ms=statistics.median(r["step_ms"] for r in rows),
                io_stall_ms=statistics.fmean(r["io_stall_ms"] for r in rows),
                aug_ms=statistics.fmean(r["aug_ms"] for r in rows), peak_vram_gib=peak,
                peak_reserved_gib=reserved, cold_io=cold, samples=rows,
                fadvise_lookahead=depth, long_window_indexed_before_eviction=True,
                teardown=source.teardown, **graphs, **replay)


def _summary(orders, mbs):
    summary = {}
    for arm in _ARMS:
        pair = [order[arm] for order in orders.values()]
        row = {key: statistics.fmean(x[key] for x in pair) for key in ("ms_per_step", "io_stall_ms", "aug_ms")}
        row.update(clips_per_s=mbs*1000/row["ms_per_step"], peak_vram_gib=max(x["peak_vram_gib"] for x in pair),
                   graph_replays=sum(x["graph_replays"] for x in pair))
        summary[arm] = row
    summary["speedup"] = summary["sync_aug"]["ms_per_step"] / summary["async_aug"]["ms_per_step"]
    return summary


# For 20, 40 and 240 rows this draws from the first full recording
# and the last (partial) recording of mixed shards for every K in 2..4.
_OVERLAY_SEED = 7487


def _native_overlay_draw(manifest, restore, *, multi_obj_k):
    """Read the probe pair and independently identify the permuted primary by its mask."""
    ds = data.VOSMemmapDataset(manifest, load_siblings=True, eager_open_mmaps=False)
    loader = data.DistributedVOSLoader(ds, 2, multi_obj_k=multi_obj_k, seed=_OVERLAY_SEED, num_threads=1)
    try:
        indices = loader.next_indices()
        slot = data._HostSlot(2, ds.t_len, ds.height, ds.width, pin=False, multi_obj_k=multi_obj_k, load_distractors=True)
        inputs = (slot.rgb, slot.masks_p, slot.valid, slot.present, slot.ignore_p, slot.weights, slot.ds_ids)
        reads = _ResolvedReads(loader, _ReadAhead(0), 2, restore_native_distractors_k_gt_1=restore)
        reads.trace_draws = True
        flags = []
        slot.has_ignore = reads.fill(
            indices, *(x.numpy() for x in inputs), host_slot=slot, multi_obj_k=multi_obj_k,
            obj_valid_buf=slot.obj_valid.numpy(),
            distractor_buf=slot.distractor_p.numpy(), has_distractor_out=flags, long_window_sampler=None,
            long_window_prob=0.)
        slot.has_distractor, = flags
        native = torch.empty_like(slot.distractor_p)
        for b, index in enumerate(indices):
            for member in [index, *_siblings(ds, index)]:
                shard = ds.shards[int(ds.shard_ids[member])]
                local = int(ds.local_ids[member])
                if np.array_equal(shard.read_masks_row(local), slot.masks_p[b, 0].numpy()):
                    _require(shard.read_native_distractor_into(local, native[b].numpy()), "missing native sidecar")
                    break
            else:
                raise RuntimeError("unknown primary track")
        return slot, native
    finally:
        loader.close()


def _native_overlay_gradients(view, bridge):
    """Keep only per-object gradient maxima across the probe's backward passes."""
    mask_maxima, occ_maxima = [], []

    def record_mask(grad):
        mask_maxima.append(grad.detach().abs().amax((1, 3, 4)))

    def record_occ(grad):
        occ_maxima.append(grad.detach().abs().amax(1))

    def observe_chunk(module, inputs, out):
        out["mask_logits"].register_hook(record_mask)
        if out["occ_logits"].requires_grad:
            out["occ_logits"].register_hook(record_occ)

    amp = torch.autocast("cuda", dtype=torch.bfloat16, enabled=view.frames.is_cuda, cache_enabled=False)
    try:
        if bridge._is_rollout_mode:
            # G65 checkpoints large blocks and frees each graph during the rollout.
            with amp, g65._raw(bridge.student).register_forward_hook(observe_chunk):
                loss = bridge._rollout(view, backward_scale=1.0)[0]
        else:
            with amp:
                out = view.forward(bridge)
            loss = out.loss.detach()
            mask, occ = torch.autograd.grad(out.loss, (out.mask_logits, out.occ_logits))
            record_mask(mask)
            record_occ(occ)
    finally:
        bridge.zero_grad()

    _require(len(mask_maxima) == view.rollout_chunks, "missing probe mask gradient")
    padded = ~view.valid_objects
    active = view.valid_objects & padded.any(1, keepdim=True)
    masks = torch.stack(mask_maxima).amax(0)
    active_max = masks.masked_fill(~active, 0).amax()
    combined = torch.maximum(masks, torch.stack(occ_maxima).amax(0)) if occ_maxima else masks
    padded_max = combined.masked_fill(~padded, 0).amax()
    _require(torch.isfinite(loss) & torch.isfinite(active_max) & (active_max > 0),
             "no finite active-slot gradient in the partially filled clip")
    return float(active_max), float(padded_max)


def _native_overlay_metrics(slot, native, view, bridge):
    """Score a lossless horizontal flip against raw sidecar pixels before any sanitization."""
    width = slot.rgb.size(3)

    def unpack(packed):
        return data.unpack_bitmasks_torch(packed, width).bool()

    objects = slot.obj_valid.bool()
    valid = slot.valid.bool()[..., None, None]
    targets = unpack(slot.masks_p).transpose(1, 2) & objects[:, None, :, None, None]
    foreground = targets.any(2)
    ignore = unpack(slot.ignore_p)
    eligible = unpack(native) & ~foreground & ~ignore & valid
    denominator = int(eligible.sum())
    counts = objects.sum(1).tolist()
    partial, full = sorted(counts)
    _require(denominator > 0 and 0 < partial < full == objects.size(1), "missing full or padded probe")
    _require(torch.equal(view.valid_objects.cpu(), objects) and
             torch.equal(view.target_masks.cpu().flip(-1), targets & valid.unsqueeze(2)),
             "probe changed draw, object permutation or warp")
    restored = unpack(slot.distractor_p)
    delivered = view.distractor_mask[:, :, 0].cpu().flip(-1)
    recovered = int((eligible & restored & delivered).sum())
    # Check both boundaries so Stage3View's defensive masking cannot hide bad host bytes.
    observed = restored | delivered
    if bridge._is_rollout_mode:
        # Score both draws above, but keep the full-rollout backward at m1.
        # Only the partially filled clip can expose a padded-slot gradient.
        row = counts.index(partial)
        view = view._replace(**{name: value[row:row+1] for name, value in view._asdict().items()
                                if torch.is_tensor(value)})
    active_max, padded_max = _native_overlay_gradients(view, bridge)
    return dict(eligible_residual_pixels=denominator, recovered_residual_pixels=recovered,
                recovery_rate=recovered / denominator, target_overlap_pixels=int((observed & foreground).sum()),
                ignore_overlap_pixels=int((observed & ignore).sum()), invalid_frame_pixels=int((observed & ~valid).sum()),
                active_slot_grad_max=active_max, padded_slot_grad_max=padded_max)


def _native_overlay_audit(bridge, manifest, chunks, rollout_aug, *, multi_obj_k):
    off, native = _native_overlay_draw(manifest, False, multi_obj_k=multi_obj_k)
    on, restored_native = _native_overlay_draw(manifest, True, multi_obj_k=multi_obj_k)
    _require(not off.has_distractor and on.has_distractor and off.resolved_draws == on.resolved_draws
             and torch.equal(native, restored_native) and all(torch.equal(getattr(off, key), getattr(on, key))
                 for key in ("rgb", "masks_p", "valid", "obj_valid", "ignore_p")), "unpaired native probe")
    # Exercise the real Triton writer outside the timer. A flip preserves the
    # exact eligible area and cannot paste objects into padded slots.
    with wrap_g65_with_async_prefetch_augs(
            bridge, manifest, batch_size=2, seed=_OVERLAY_SEED, multi_obj_k=multi_obj_k, long_window_prob=0.,
            rollout_chunks=chunks, rollout_aug=rollout_aug, restore_native_distractors_k_gt_1=True,
            hard_gt_only=bridge.hard_gt_only, gpu_queue_depth=1, n_slots=3,
            aug_kwargs=dict(hflip_prob=1., affine_prob=0., color_jitter_prob=0.),
            camera_affine_prob=0., scale_jitter_prob=0., frame_photo_drift_prob=0., frame_blur_prob=0.,
            **_BASE_TRITON) as adapter:
        return _native_overlay_metrics(on, native, next(adapter), bridge)


def _native_overlay_summary(orders, audit):
    for pair in orders.values():
        for key in ("seed", "aug_seed", "draw_indices", "resolved_draws"):
            _require(pair["off"][key] == pair["on"][key], f"unpaired restoration {key}")
    ms_off, ms_on = (statistics.fmean(pair[arm]["ms_per_step"] for pair in orders.values())
                     for arm in ("off", "on"))
    rows = [row for pair in orders.values() for row in pair.values()]
    stats = dict(audit, ms_off=ms_off, ms_on=ms_on, overhead_pct=100. * (ms_on - ms_off) / ms_off,
                 recaptures=sum(row["recaptures"] for row in rows),
                 peak_vram_gib=max(audit["probe_peak_vram_gib"], *(row["peak_vram_gib"] for row in rows)))
    # Compare times directly so exactly 105/100 passes despite ratio roundoff.
    _require(0. < ms_on <= ms_off * 1.05 and .95 <= stats["recovery_rate"] <= 1.
             and stats["peak_vram_gib"] <= 160. and all(stats[key] == 0 for key in (
                 "target_overlap_pixels", "ignore_overlap_pixels", "invalid_frame_pixels",
                 "padded_slot_grad_max", "recaptures")), f"native overlay acceptance failed {stats}")
    return stats


def benchmark_native_distractor_overlay(teacher, binding, iters, *, student_ckpt, hard_gt_only,
                                        use_fp8_staircase, multi_obj_k, **loader_options):
    k = _object_count(multi_obj_k)
    chunks = loader_options.get("rollout_chunks", 1)
    frames = g65._benchmark_length(loader_options)
    size, mbs = (1024, 1) if _streaming(loader_options) else _CASES[0]
    clips = 20 * mbs
    orders = {}
    with tempfile.TemporaryDirectory(dir=_WORK) as folder:
        path = _fixture(Path(folder), size, clips, **_fixture_options(loader_options), objects=k,
                        native_distractor_sidecar=True, mixed_tracks=True)
        fixture = dict(manifest_sha256=g65._sha(path), clips=clips, native_distractor_sidecar=True)
        for order, arms in (("forward", ("off", "on")), ("reverse", ("on", "off"))):
            pair = orders[order] = {}
            seed = _SEED + int(order == "reverse")
            for arm in arms:
                row = _sweep(teacher, path, size, mbs, "async_aug", seed, iters, paired=True,
                             student_ckpt=student_ckpt, hard_gt_only=hard_gt_only, use_fp8_staircase=use_fp8_staircase,
                             multi_obj_k=k, restore_native_distractors_k_gt_1=arm == "on", **loader_options)
                g65._check_student(row, binding)
                pair[arm] = row
        # Exercise distractor supervision in the separate backward probe even
        # when the timed training configuration leaves its weight at zero.
        probe_options = _bridge_options(loader_options.copy())
        weight = probe_options.get("distractor_compete_weight") or .15
        probe_options["distractor_compete_weight"] = weight
        torch.cuda.reset_peak_memory_stats()
        with g65._make(teacher, size, _teacher_mode(loader_options), False, student_ckpt=student_ckpt,
                       hard_gt_only=hard_gt_only, use_fp8_staircase=use_fp8_staircase, **probe_options) as bridge:
            audit = _native_overlay_audit(bridge, path, chunks, loader_options.get("rollout_aug", False),
                                          multi_obj_k=k)
            audit.update(probe_peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30,
                         probe_distractor_compete_weight=weight, probe_seed=_OVERLAY_SEED)
        summary = _native_overlay_summary(orders, audit)
    return dict(size=size, batch_size=mbs, multi_obj_k=k, rollout_chunks=chunks,
                workload=f"{size}:{frames} m{mbs} K={k} rc={chunks}",
                hw=size, mbs=mbs, objects=k, frames=frames, fixture=fixture, orders=orders, summary=summary)


def benchmark(iters=6, *, student_ckpt=g65._S2_STUDENT, hard_gt_only=False,
              use_fp8_staircase: bool = False, multi_obj_k: int = 2,
              restore_native_distractors_k_gt_1: bool = False, native_distractor_sidecar: bool = False, **loader_options):
    k = _object_count(multi_obj_k)
    _check_restore_native_distractors(restore_native_distractors_k_gt_1)
    device, name = g65._gpu1()
    teacher = g65.g62.load_pr2i_frozen_soup_teacher(g65.SOUP7, device)
    binding = g65._student_binding(student_ckpt)
    if restore_native_distractors_k_gt_1 and k > 1:
        result = benchmark_native_distractor_overlay(
            teacher, binding, iters, student_ckpt=student_ckpt, hard_gt_only=hard_gt_only,
            use_fp8_staircase=use_fp8_staircase, multi_obj_k=k, **loader_options)
        return dict(**binding, gpu=name, gpu_index=1, hostname=socket.gethostname(),
                    baseline="off", candidate="on", loader_options=loader_options, **result)
    if k != 2:
        loader_options.update(multi_obj_k=k, restore_native_distractors_k_gt_1=restore_native_distractors_k_gt_1)
    cases = {}
    t = g65._benchmark_length(loader_options)
    for size, mbs in (((512, 2), (1024, 1)) if _streaming(loader_options) else _CASES):
        key = f"{size}:{t}_mbs{mbs}"
        clips = 20 * mbs
        with tempfile.TemporaryDirectory(dir=_WORK) as folder:
            path = _fixture(Path(folder), size, clips, **_fixture_options(loader_options), objects=k,
                            native_distractor_sidecar=native_distractor_sidecar)
            fixture = dict(shards=len(json.loads(path.read_text())["shards"]), clips=clips,
                           manifest_sha256=g65._sha(path), bytes=sum(p.stat().st_size for p in path.parent.rglob("*.bin")))
            orders = {}
            for order, arms in (("forward", _ARMS), ("reverse", _ARMS[::-1])):
                seed = _SEED + int(order == "reverse")
                orders[order] = {}
                for arm in arms:
                    print(key, order, arm, "starting", flush=True)
                    row = _sweep(teacher, path, size, mbs, arm, seed, iters, hard_gt_only=hard_gt_only,
                                 student_ckpt=student_ckpt, use_fp8_staircase=use_fp8_staircase, **loader_options)
                    g65._check_student(row, binding)
                    orders[order][arm] = row
                    print(key, order, arm, row["ms_per_step"], row["io_stall_ms"], row["aug_ms"],
                          row["peak_vram_gib"], row["cold_io"], flush=True)
        fixture["removed"] = not Path(folder).exists()
        cases[key] = dict(hw=size, mbs=mbs, frames=t, objects=k, fixture=fixture,
                          orders=orders, summary=_summary(orders, mbs))
    return dict(**binding, gpu=name, gpu_index=1, hostname=socket.gethostname(), cases=cases,
                loss_backend=None if hard_gt_only else _LOSS_BACKEND,
                use_fp8_staircase=use_fp8_staircase, loader_options=loader_options,
                baseline="sync_aug", candidate="async_aug", reference="sync_noaug",
                timing="Mean wall time from next draw through AdamW, including first cold fill. Both orders weighted equally.",
                warmup="Each arm warms its preprocessing and training graphs, then rebuilds the long-window index before eviction.",
                io_stall="Host wait for the current pinned batch. Four I/O threads per batch in all arms.",
                aug_timing="CUDA events include RGB normalization. sync_noaug reports identity preprocessing separately.",
                memory="Peak CUDA allocated GiB across warmup, graph capture and timed steps. Reserved GiB also reported.",
                read_bytes="Linux process read_bytes during the sweep, including speculative reads.")


class _ChangeFutureRGB(_GuardedPrefetcher):
    """Audit-only counterfactual at the pre-warp boundary, on the PR-2K copy stream."""
    def _run_gpu_aug_from_tensors(self, rgb_g, *args, **kwargs):
        changed = rgb_g.clone()
        changed[:, 8:].bitwise_not_()
        return super()._run_gpu_aug_from_tensors(changed, *args, **kwargs)


def augmentation_audit(device):
    """Same shard draw and Philox seed for every ablation, plus a pre-warp RGB perturbation."""
    size, mbs = 128, 16
    disabled = {k: 0. for k in _AUG if k.endswith("_prob")}
    disabled.update(hflip_prob=0., affine_prob=0., color_jitter_prob=0.)
    trials = {
        "occ_aug_v2": dict(occ_aug_prob=1.),
        "occluder_sweep": dict(occluder_sweep_prob=1.),
        "camera_affine": dict(camera_affine_prob=1.),
        "copy_paste": dict(copy_paste_prob=1.),
        "b1_paste_to_distractor": dict(b1_longstride_prob=1., b1_dist_paste_prob=1.),
        "scale_jitter": dict(scale_jitter_prob=1., scale_jitter_range=(.8, .8)),
    }
    with tempfile.TemporaryDirectory(dir=_WORK) as folder:
        path = _fixture(Path(folder), size, 48)

        def draw(changes, *, window=0., perturb=False):
            factory = _ChangeFutureRGB if perturb else _GuardedPrefetcher
            with build_g67_stage3_prefetch_aug_loader(
                    path, device, batch_size=mbs, multi_obj_k=2, n_slots=3, gpu_queue_depth=1,
                    long_window_prob=window, _factory=factory) as adapter:
                adapter.set_aug_probs(flush=False, **changes)
                raw = adapter.prefetcher.next_batch()
                if adapter.prefetcher._triton_aug_scratch is None:
                    raise RuntimeError("Triton augmentation did not run")
                view = stage3_view(raw)
                if (not torch.isfinite(view.frames).all() or (view.target_masks & view.ignore_pixel_mask).any()
                        or not torch.equal(view.prompt.bool(), view.target_masks[:, 0])
                        or not view.valid_objects[:, 0].all() or view.supervise_frame_mask[:, 0].any()):
                    raise RuntimeError("unsafe frame zero, void label or nonfinite RGB")
                return view, raw.distractor_mask, int(raw.is_long_window.sum()) if raw.is_long_window is not None else 0

        base, dist0, _ = draw(disabled)
        rows = {}
        for name, overrides in trials.items():
            v, distractor, _ = draw({**disabled, **overrides})
            delta = (v.frames.float() - base.frames.float()).abs()
            row = dict(changed_clips=int(delta.flatten(1).amax(-1).gt(0).sum()),
                       rgb_mean_abs=float(delta.mean()),
                       label_pixels_changed=int((v.target_masks ^ base.target_masks).sum()),
                       distractor_pixels_added=int((distractor & ~dist0).sum()))
            if (not row["changed_clips"] or row["label_pixels_changed"] <= 0
                    or "paste" in name and row["distractor_pixels_added"] <= 0):
                raise RuntimeError(f"ineffective {name} {row}")
            rows[name] = row
        v, _, lw = draw({}, window=1.)
        if lw != mbs or torch.equal(v.frames, base.frames):
            raise RuntimeError("no spread windows")
        full, _, mixed = draw({}, window=_WINDOW["long_window_prob"])
        changed, _, _ = draw({}, window=_WINDOW["long_window_prob"], perturb=True)
        delta = (full.frames.float() - changed.frames.float()).abs()
        if delta[:, :8].max() != 0 or delta[:, 8:].max() == 0:
            raise RuntimeError("pre-warp suffix isolation failed")
        return dict(hw=size, clips=mbs, ablations=rows, long_window_clips=lw, mixed_window_clips=mixed,
                    void_pixels=int(full.ignore_pixel_mask.sum()), t0_prompt_pixels=int(full.prompt.sum()),
                    raw_future_rgb_t7_max_abs=float(delta[:, :8].max()), suffix_control_max_abs=float(delta[:, 8:].max()),
                    full_rgb_mean_abs=float((full.frames.float() - base.frames.float()).abs().mean()))


def files_sha256(allow_live_repo: bool = True, *, student_ckpt=g65._S2_STUDENT,
                 teacher_rollout_engine: str = "legacy"):
    _verify(allow_live_repo=allow_live_repo)
    hashes = g65.files_sha256(student_ckpt, teacher_rollout_engine=teacher_rollout_engine)
    hashes["g65"] = hashes.pop("module")
    hashes["g65_tests"] = hashes.pop("tests")
    for key in ("data", "vos_aug_triton"):
        hashes[key] = hashes["second_opt.vos." + key]
    hashes.update(module=g65._sha(_MODULE), tests=g65._sha(_TESTS))
    return hashes


def _pytest(cpu):
    if not cpu:
        g65._gpu1()
    args = [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", str(_TESTS)]
    env = dict(os.environ, G67_TEST_DEVICE="cpu" if cpu else "cuda", PYTHONDONTWRITEBYTECODE="1")
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    result = subprocess.run(args, text=True, stdout=subprocess.PIPE, env=env)
    print(result.stdout, flush=True)
    result.check_returncode()
    summary = result.stdout.strip().splitlines()[-1]
    if "passed" not in summary or (not cpu and "skipped" in summary):
        raise RuntimeError(summary)
    return dict(passed=True, summary=summary, args=args, device="cpu" if cpu else "gpu1")


def _header():
    root = g65.g61._source()
    header = dict(wave=_WAVE, version=_VERSION, commit=_COMMIT, g65_version=g65._VERSION,
                  student_ckpt=str(g65._S2_STUDENT.resolve()), student_ckpt_sha256=g65._S2_STUDENT_SHA256,
                  source=str(root), checkpoint=str(g65.SOUP7), loss_backend=_LOSS_BACKEND,
                  loss_backend_reason="G65 fuses dense validity, sample weights and band-balanced mask KL.",
                  seed=_SEED, torch=torch.__version__, triton=triton.__version__,
                  teacher_mode=_MODE, rgb_norm=g65.g62.RGB_NORM, kd_frames=[7, 15],
                  fadvise_lookahead=_LOOKAHEAD, gpu_aug_backend="triton", aug_config={**_AUG, **_WINDOW},
                  rollout_aug_config={**_AUG, **_WINDOW, **_BASE_TRITON},
                  clean_occ_pan=True, use_fp8_staircase=False, new_triton_kernels=["_base_visibility"], stale_sections=[])
    return json.loads(json.dumps(header))


def _require(value, message):
    if not value:
        raise RuntimeError(message)


def _valid_metrics(values):
    return (id(type(values)) in g65._DICT_IDS
            and all(type(k) is str for k in dict.__iter__(values))
            and set(values) == {*g65._FIELDS, "step_vetoed"}
            and all(id(type(v)) in g65._JSON_NUMBER_IDS and math.isfinite(v) for v in values.values())
            and values["step_vetoed"] == 0 and 0 < values["grad_norm"] <= g65._MAX_GRAD_NORM)


def _is_zero_number(value):
    return id(type(value)) in g65._JSON_NUMBER_IDS and value == 0.


def _validate_replays(row, size, mbs, binding, *, ddp=False, frames=16):
    g65._check_benchmark_row(row, binding)
    engines = row["engines"]
    warmup, iters = row["warmup"], row["iters"]
    eager = g65._ddp_warmup_steps(frames // 16) if ddp else g65._SINGLE_WARMUP
    if frames > 16:
        chunks = frames // 16
        _require(warmup == eager + 1 and iters > 0 and row["teacher_chunks"] == chunks
                 and row["graph_replays"] == iters and row["teacher_replays"] == chunks * iters
                 and g65._valid_rollout_counts(engines, chunks, warmup + iters)
                 and (not ddp or _is_zero_number(row.get("shared_view_max_abs")))
                 and engines.get("train_replays") == warmup + iters - eager
                 and row["replay_fraction"] == 1 and engines.get("vetoed_steps") == 0
                 and engines["rollout_chunks"] == chunks * (warmup + iters)
                 and 0 < row["peak_vram_gib"] <= 210, "invalid rollout counts or memory")
        return
    chunks = mbs // _teacher_chunk_size(size, mbs)
    # Warmup includes one training replay. The DDP parity reference in
    # _smoke also runs the teacher once without replaying the train graph.
    teacher_steps = warmup + iters + int(ddp)
    _require(warmup == eager + 1 and row["teacher_chunks"] == chunks >= 1
             and row["graph_replays"] == iters > 0 and row["teacher_replays"] == chunks * iters
             and row["replay_fraction"] == engines["train_captures"] == engines["captures"] == 1
             and _is_zero_number(engines.get("vetoed_steps"))
             and engines["train_replays"] == warmup + iters - eager
             and engines["replays"] == chunks * teacher_steps, "inconsistent graph replay counts")


def _validate_case(case, size, mbs, binding=None, *, frames=16):
    fixture = case["fixture"]
    minimum_bytes = 2 * 2**30 if frames == 16 else 20 * mbs * frames * size * size * 3
    _require((case["hw"], case["mbs"], case["frames"], case["objects"]) == (size, mbs, frames, 2)
             and fixture["clips"] == 20 * mbs and fixture["bytes"] >= minimum_bytes and fixture["removed"], "fixture")
    orders = case["orders"]
    _require(set(orders) == {"forward", "reverse"}, "missing paired orders")
    binding = g65._check_student(orders["forward"]["sync_aug"], binding, require_s2=True)
    for key, arms in (("forward", _ARMS), ("reverse", _ARMS[::-1])):
        order = orders[key]
        _require(tuple(order) == arms, f"incorrect arms in {key}")
        ref = order["sync_aug"]
        for arm, row in order.items():
            async_io = arm == "async_aug"
            augmented = arm != "sync_noaug"
            samples, cold = row["samples"], row["cold_io"]
            _require(row["arm"] == arm and row["augment"] is augmented and row["loss_backend"] == _LOSS_BACKEND
                     and row["seed"] == _SEED + int(key == "reverse") and row["aug_seed"] == ref["aug_seed"]
                     and row["iters"] == ref["iters"] == orders["forward"]["sync_aug"]["iters"] == len(samples) >= 3
                     and [s["long_window_clips"] for s in samples] ==
                         [s["long_window_clips"] for s in ref["samples"]], f"unpaired sweep {arm}")
            _validate_replays(row, size, mbs, binding, frames=frames)
            _require(not row["graph_breaks"]
                     and 0 < row["peak_vram_gib"] <= row["peak_reserved_gib"] < 256 and row["teardown"] == _TEARDOWN,
                     f"invalid replay {arm}")
            _require(row["long_window_indexed_before_eviction"] and cold["advice"] == "POSIX_FADV_DONTNEED"
                     and cold["read_bytes"] > 0 and cold["rgb_pages"] > 0 and cold["resident_rgb_pages"] == 0
                     and row["fadvise_lookahead"] == (_LOOKAHEAD if async_io else 0)
                     and (cold["advisory_fd_lookups"] > 0 if async_io else cold["advisory_fd_lookups"] == 0),
                     f"invalid cold I/O {arm}")
            _require(all(0 <= s["io_stall_ms"] <= s["fetch_host_ms"] <= s["step_ms"] and s["step_ms"] > 0
                         and 0 <= s["long_window_clips"] <= mbs and s["preprocess_ms"] > 0
                         and s["aug_ms"] == (s["preprocess_ms"] if augmented else 0.)
                         and (_valid_metrics if frames == 16 else g65._valid_rollout_metrics)(s["metrics"])
                         for s in samples), f"invalid samples {arm}")
            _require(all(row[k] == statistics.fmean(s[k] for s in samples) for k in ("io_stall_ms", "aug_ms"))
                     and row["ms_per_step"] == statistics.fmean(s["step_ms"] for s in samples)
                     and row["median_ms"] == statistics.median(s["step_ms"] for s in samples)
                     and row["clips_per_s"] == 1000*mbs/row["ms_per_step"], f"invalid timing {arm}")
    _require(case["summary"] == _summary(orders, mbs), "paired summary")


def _validate_rollout(section, frames, binding, *, min_samples=g65._MIN_ITERS, max_grad_norm=g65._MAX_GRAD_NORM):
    g65._validate_rollout(section, frames, binding, min_samples=min_samples, max_grad_norm=max_grad_norm)
    for size in (512, 1024):
        _validate_ddp(section["cases"][f"{size}:{frames}"], binding, frames=frames, size=size)


def _validate_ddp(ddp, binding=None, *, frames=16, size=512):
    binding = g65._check_student(ddp, binding, require_s2=True)
    _require(ddp["backend"] == "nccl" and ddp["world_size"] == len(ddp["ranks"]) == 2
            and ddp["graph_breaks"] == ddp["sync_max_abs"] == ddp["reducer_warnings"] == 0, "NCCL DDP")
    for rank, row in enumerate(ddp["ranks"]):
        _require(row["rank"] == rank and row["hostname"] == g65._HOSTS[rank][0] and row["gpu_index"] == 1
                and "GB300" in row["gpu"] and row["static_graph"] and row["writer_static_graph"]
                and row["backend"] == ddp["backend"] and row["world_size"] == ddp["world_size"]
                and (row["hw"], row["mbs"], row["frames"]) == (size, 2 if size == 512 else 1, frames)
                and row["iters"] == ddp["ranks"][0]["iters"] >= 2
                and row["graph_breaks"] == row["reducer_warnings"] == row["nan_count"] == row["sync_max_abs"] == 0
                and _is_zero_number(row.get("shared_view_max_abs")) and row["teardown"] == _TEARDOWN
                and row["loss_backend"] == _LOSS_BACKEND, "static DDP replay")
        _validate_replays(row, row["hw"], row["mbs"], binding, ddp=True, frames=frames)
        valid = _valid_metrics if frames == 16 else g65._valid_rollout_metrics
        _require(len(row["metrics"]) == row["warmup"] + row["iters"]
                 and all(valid(step) for step in row["metrics"]), "DDP metrics")
        if frames > 16:
            for cut in range(7, frames, 8):
                probe = row["causality"][str(cut)]
                _require(probe["prefix_frames"] == cut and probe["annotation_changed"] is True
                         and probe["max_abs"] == dict(rgb=0., targets=0., mask_logits=0., occ_logits=0., q4_loss=0., rgb_grad=0.),
                         "rollout causality")
        else:
            g65._check_replay(row["replay_parity"])
            for key in ("t7", "t15"):
                probe = row["causality"][key]
                _require(probe["future_frame_max_abs"] == probe["future_frame_grad_max_abs"] == 0
                        and probe["endpoint_grad_max_abs"] > 0, f"causality {key}")
        export = row["export"]
        _require(export["bitwise_max_abs"] == export["extra_tensors"] == export["future_frame_max_abs"] == 0
                and export["build_vos_model_strict"] and export["eval_vos_streaming_strict"]
                and export["bitwise_state_tensors"] == export["tensors"] and export["channels_last_bitwise"],
                "student export")


def _validate(report):
    _require(all(report.get(k) == v for k, v in _header().items()), "stale release or loss backend")
    binding = g65._check_student(report, require_s2=True)
    _require(report.get("files_sha256", {}).get("student_ckpt") == binding["student_ckpt_sha256"],
             "stale student_ckpt_sha256")
    for section in ("pytest_cpu", "pytest_gpu1", "augmentation", "bench"):
        g65._check_student(report[section], binding)
    for device in ("cpu", "gpu1"):
        section = "pytest_" + device
        tests = report[section]
        _require(tests["passed"] and tests["device"] == device and "passed" in tests["summary"]
                 and (device == "cpu" or "skipped" not in tests["summary"]), section)
    audit = report["augmentation"]
    _require(audit["raw_future_rgb_t7_max_abs"] == 0 < audit["suffix_control_max_abs"]
            and audit["long_window_clips"] == audit["clips"] and audit["void_pixels"] > 0
            and audit["t0_prompt_pixels"] > 0 and audit["full_rgb_mean_abs"] > 0
            and 0 < audit["mixed_window_clips"] < audit["clips"]
            and set(audit["ablations"]) == {"occ_aug_v2", "occluder_sweep", "camera_affine", "copy_paste",
                                             "b1_paste_to_distractor", "scale_jitter"}
            and all(v["rgb_mean_abs"] > 0 and v["label_pixels_changed"] > 0 and v["changed_clips"] > 0
                    and ("paste" not in k or v["distractor_pixels_added"] > 0)
                    for k, v in audit["ablations"].items()), "augmentation")
    for frames in (48, 64):
        _validate_rollout(report[f"ddp_{frames}"], frames, binding)
        rollout = report[f"bench_{frames}"]
        g65._check_student(rollout, binding)
        _require(rollout["gpu_index"] == 1 and "GB300" in rollout["gpu"] and rollout["loss_backend"] == _LOSS_BACKEND
                 and rollout["loader_options"]["rollout_chunks"] == frames // 16, "rollout benchmark")
        for size, mbs in ((512, 2), (1024, 1)):
            case = rollout["cases"][f"{size}:{frames}_mbs{mbs}"]
            _validate_case(case, size, mbs, binding, frames=frames)
            _require(case["summary"]["async_aug"]["ms_per_step"] <= g65._rollout_limit_ms(size, frames),
                     "rollout timing")
    _validate_ddp(report["ddp"], binding)
    bench = report["bench"]
    _require(bench["gpu_index"] == 1 and "GB300" in bench["gpu"] and bench["loss_backend"] == _LOSS_BACKEND
             and (bench["baseline"], bench["candidate"], bench["reference"]) == ("sync_aug", "async_aug", "sync_noaug")
             and set(bench["cases"]) == {f"{size}:16_mbs{mbs}" for size, mbs in _CASES}, "benchmark configuration")
    for size, mbs in _CASES:
        _validate_case(bench["cases"][f"{size}:16_mbs{mbs}"], size, mbs, binding)
    json.dumps(report, allow_nan=False)


def _save(section, result, hashes):
    if hashes != files_sha256():
        raise RuntimeError("sources changed during measurement")
    if _MODULE.stat().st_mtime_ns >= _TESTS.stat().st_mtime_ns:
        raise RuntimeError("the release tests must postdate the module")
    report = dict(_header(), files_sha256=hashes)
    if BENCH_JSON.exists():
        old = json.loads(BENCH_JSON.read_text())
        if all(old.get(k) == v for k, v in report.items()):
            report.update(old)
    for key, value in (result if section == "bench" else {section: result}).items():
        if key in ("augmentation", "pytest_cpu", "pytest_gpu1"):
            value = dict(value, student_ckpt=report["student_ckpt"], student_ckpt_sha256=report["student_ckpt_sha256"])
        g65._check_student(value, report)
        report[key] = value
    if {"pytest_cpu", "pytest_gpu1", "bench", "ddp", "bench_48", "ddp_48", "bench_64", "ddp_64"} <= report.keys():
        _validate(report)
    with tempfile.NamedTemporaryFile(mode="w", dir=_WORK, delete=False) as tmp:
        json.dump(report, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    Path(tmp.name).replace(BENCH_JSON)


def validate_report(allow_live_repo: bool = True):
    try:
        report = json.loads(BENCH_JSON.read_text())
        _validate(report)
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"malformed G67 report: {exc}") from exc
    if report.get("files_sha256") != files_sha256(allow_live_repo=allow_live_repo):
        raise RuntimeError("stale file hashes")
    if not _MODULE.stat().st_mtime_ns < _TESTS.stat().st_mtime_ns < BENCH_JSON.stat().st_mtime_ns:
        raise RuntimeError("stale release timestamps")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    for name in ("bench", "ddp", "pytest", "validate"):
        group.add_argument("--" + name, action="store_true")
    parser.add_argument("--rank", type=int, choices=(0, 1))
    parser.add_argument("--port", type=int, default=29671)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--hard-gt-only", action="store_true",
                        help="train on Q4 plus optional distractor_compete_weight supervision and print separate results")
    g65._rollout_arguments(parser)
    parser.add_argument("--rollout-aug", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--multi-obj-k", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--restore-native-distractors-k-gt-1", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--student-ckpt", type=Path, default=g65._S2_STUDENT)
    parser.add_argument("--use-fp8-staircase", action=argparse.BooleanOptionalAction, default=False)
    for name in ("prompt-jitter-prob", "prompt-part-drop-prob", "aspect-crop-prob"):
        parser.add_argument("--" + name, type=float)
    parser.add_argument("--clean-occ-pan", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--load-siblings", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--eager-open-mmaps", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--lookahead", "--fadvise-lookahead", type=int, default=_LOOKAHEAD)
    parser.add_argument("--worker-cpus", nargs="+", type=int, help="CPU IDs local to this rank")
    args = parser.parse_args()
    if args.rollout_aug and not (args.bench or args.ddp):
        parser.error("--rollout-aug requires --bench or --ddp")
    config = {name: getattr(args, name) for name in (
        "student_ckpt", "use_fp8_staircase", "prompt_jitter_prob", "prompt_part_drop_prob", "aspect_crop_prob",
        "clean_occ_pan", "load_siblings", "eager_open_mmaps", "lookahead", "worker_cpus", "rollout_aug")
        if getattr(args, name) is not None}
    rollout = g65._rollout_options(parser, args)
    config.update(rollout)
    custom_objects = args.multi_obj_k != 2 or args.restore_native_distractors_k_gt_1
    if custom_objects:
        if not (args.bench or args.ddp):
            parser.error("object count and native distractor options require --bench or --ddp")
        config.update(multi_obj_k=args.multi_obj_k,
                      restore_native_distractors_k_gt_1=args.restore_native_distractors_k_gt_1)
    _check_probs(config)
    if args.lookahead < 0:
        parser.error("--lookahead must be nonnegative")
    # Default-policy T48 and T64 runs have separate release sections.
    frames = g65._benchmark_length(rollout)
    custom = (frames == 32 or custom_objects or args.rollout_aug or bool(rollout.keys() - {"rollout_chunks"})
              or args.student_ckpt != g65._S2_STUDENT or args.use_fp8_staircase or not args.clean_occ_pan
              or args.eager_open_mmaps or args.lookahead != _LOOKAHEAD or args.load_siblings is not None or args.worker_cpus
              or any(key.endswith("_prob") for key in config))
    if args.hard_gt_only and not (args.bench or args.ddp):
        parser.error("--hard-gt-only requires --bench or --ddp")
    if args.ddp and args.rank is None:
        parser.error("--ddp needs --rank")
    if args.validate:
        report = validate_report()
        print("validated", {k: v["summary"] for k, v in report["bench"]["cases"].items()})
        return
    _WORK.mkdir(exist_ok=True)
    hashes = files_sha256(student_ckpt=args.student_ckpt if not args.pytest else g65._S2_STUDENT,
                          teacher_rollout_engine=config.get("teacher_rollout_engine", "legacy"))
    if args.pytest:
        _save("pytest_cpu" if args.cpu else "pytest_gpu1", _pytest(args.cpu), hashes)
        return
    with torch._dynamo.config.patch(recompile_limit=64, optimize_ddp=False):
        if args.ddp:
            results = _ddp(args.rank, args.port, hashes, hard_gt_only=args.hard_gt_only, **config)
            for case in (results["cases"].values() if _streaming(config) else (results,)):
                print("DDP", json.dumps(case["ranks"][args.rank], allow_nan=False), flush=True)
            if args.rank == 0 and not args.hard_gt_only and not custom:
                if frames > 16:
                    _validate_rollout(results, frames, g65._student_binding(args.student_ckpt))
                _save("ddp" if frames == 16 else f"ddp_{frames}", results, hashes)
        elif frames > 16 and not (args.hard_gt_only or custom):
            _save(f"bench_{frames}", benchmark(**config), hashes)
        elif args.hard_gt_only or custom:
            result = benchmark(hard_gt_only=args.hard_gt_only, **config)
            print("hard_gt_only" if args.hard_gt_only else "bench", json.dumps(result, allow_nan=False), flush=True)
        else:
            audit = augmentation_audit(g65._gpu1()[0])
            print("augmentation", audit, flush=True)
            _save("bench", dict(augmentation=audit, bench=benchmark(**config)), hashes)


if __name__ == "__main__":
    main()
