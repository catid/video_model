"""Wave G67-PR2I-G65-AsyncPrefetch-TritonAug-SM103 v4.

Put the PR-2J-v7 src directory and the lab repo on PYTHONPATH. Build G65 v4 as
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
view.forward(bridge) or view.train_step(bridge, optimizer). The unit of
causality is the sampled, augmented, chronologically ordered 16-frame clip.
"""
from __future__ import annotations

import argparse
import ctypes
from contextlib import contextmanager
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

import numpy as np
import torch
import torch.distributed as dist
import triton

_MODULE = Path(__file__).resolve()
_TESTS = _MODULE.parent / "tests" / ("test_" + _MODULE.name)
_ROOT = _MODULE.parents[3]
_WORK = _ROOT / "cache/tmp_g69_part_c"
_SRC = _ROOT / "cache/walnut_pr2j_v7_src/src"
BENCH_JSON = _ROOT / "walnut_h4k4_runs/g67_pr2i_g65_async_prefetch_triton_aug_gb300_bench.json"
_WAVE = "G67-PR2I-G65-AsyncPrefetch-TritonAug-SM103"
_VERSION = "v4"
_COMMIT = "b920b5e87d2b0d5c9c77d8aea907c2b636063322"
_SEED = 6701
_CASES = ((512, 12), (1024, 4))
_MODE = "bf16_exact"
_LOOKAHEAD = 8
_ARMS = ("sync_noaug", "sync_aug", "async_aug")
# Stage3View always supplies pixel validity and sample weights. G65._endpoint_kd
# dispatches these calls to G62, including during graph capture.
_LOSS_BACKEND = "g62.endpoint_kd_loss"
_TEARDOWN = dict(live_threads=0, stream_drained=True, queued_batches=0, pool_closed=True)

if __name__ == "__main__":
    sys.path.insert(0, str(_MODULE.parents[2]))
    if importlib.util.find_spec("second_opt") is None:
        sys.path.insert(0, str(_SRC))

from gb300_speedup_lab.walnut_h4k4_lab import g65_pr2i_g62_stage3_train_accel_sm103 as g65
from second_opt.vos import data, vos_aug_triton as aug


def _verify(allow_live_repo: bool = True):
    if (g65._VERSION, g65._COMMIT) != ("v4", _COMMIT):
        raise RuntimeError("expected G65 v4 and PR-2J-v7")
    root = g65.g61._source()
    g65._verify(allow_live_repo=allow_live_repo)
    # Pin the private G65 call and graph bindings. G65 verifies the PR-2J-v7 tree.
    if g65._sha(Path(g65.__file__)) != "6994556a99230a29e22d554e9ee08cc3e08f397a33f10d4c0d416d2ee7de5f81":
        raise RuntimeError("unexpected G65 v4 source")
    for module, filename in ((data, "data.py"), (aug, "vos_aug_triton.py")):
        if Path(module.__file__).resolve() != root / "second_opt/vos" / filename:
            raise RuntimeError(f"unexpected PR-2J-v7 source for {filename}")
    return root


# Keep the source time axis intact. B1 still controls occlusion and
# distractor paste. Spread windows are sampled before the device warp.
_AUG = dict(occ_aug_v2=True, occ_aug_prob=.5, occ_max_frames=4,
            occluder_sweep_prob=.35, camera_affine_prob=.55, copy_paste_prob=.45,
            b1_longstride_prob=.45, b1_occ_prob=.6, b1_dist_paste_prob=.65,
            b1_paste_to_distractor=True, scale_jitter_prob=.55, scale_jitter_range=(.75, 1.35),
            zoom_out_mean_pad=True, aug_downscale_aa=True, frame_photo_drift_prob=.25,
            frame_blur_prob=.1, temporal_reverse_prob=0., anchor_swap_prob=0., temporal_stride_prob=0.)
_WINDOW = dict(long_window_prob=.3, long_window_mode="spread", long_window_min_frames=32,
               long_window_endpoint_only=False)


def _check_probs(settings):
    for name, value in settings.items():
        if name.endswith("_prob") and value is not None:
            if not 0 <= float(value) <= 1:
                raise ValueError(f"invalid probability {name}")
            if value and name in ("temporal_reverse_prob", "anchor_swap_prob", "temporal_stride_prob"):
                raise ValueError(f"{name} can move future frames into an earlier prefix")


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
    # PR-2J-v7 uses int64 addresses and coordinate sums, including packed
    # source statistics. The shared t0 counter still limits output pixels.
    if max(b * t * 3, h, w) * h * w >= 2**63:
        raise ValueError("int64 RGB offset or mask statistics overflow")
    if target_hw is not None:
        return _check_geometry(b, t, target_hw, target_hw, k=k)
    aug._validate_pix_cnt_capacity(h, w)
    if b * t * max(3, k) * max(h, w)**2 >= 2**63:
        raise ValueError("int64 square scratch offset overflow")


class _GuardedPrefetcher(data.AsyncVOSBatchPrefetcher):
    def set_target_size(self, hw):
        previous = self.get_target_size()
        super().set_target_size(hw)
        if self.get_target_size() != previous:
            # A retained max_hw would give the next launch larger strides.
            self._triton_aug_scratch = None

    def _run_gpu_aug_from_tensors(self, rgb_g, *args, **kwargs):
        # PR-2J-v7 can resize or stack additional draws after construction.
        b, t, h, w, _ = rgb_g.shape
        _check_geometry(b, t, h, w, self.get_target_size(), k=self.multi_obj_k)
        return super()._run_gpu_aug_from_tensors(rgb_g, *args, **kwargs)


class Stage3View(g65._TrainBatch):
    """A complete G65 replay input, including independent context and label masks."""

    def validity(self):
        # Native PR-2J-v7 writer arguments. Both context and labels have
        # already been applied to the narrower supervision mask.
        return dict(valid_objects=self.valid_objects, valid_frame_mask=self.context_frame_mask,
                    supervise_frame_mask=self.supervise_frame_mask, ignore_pixel_mask=self.ignore_pixel_mask,
                    sample_weights=self.sample_weights)

    def forward(self, bridge):
        return bridge(self.frames, self.prompt, target_masks=self.target_masks, **self.options())

    def train_step(self, bridge, optimizer, **kwargs):
        return bridge.train_step(self.frames, self.prompt, target_masks=self.target_masks, optimizer=optimizer,
                                 **self.options(), **kwargs)


@torch.no_grad()
def stage3_view(batch: data.VOSBatch, *, hard_gt_only: bool = False) -> Stage3View:
    """One view per draw. Materialize optional masks with stable shapes for capture."""
    x = batch.frames.detach()
    if x.ndim != 5 or x.shape[1:3] != (16, 3):
        raise ValueError("expected [B,16,3,H,W] frames")
    multi = batch.target_masks_k is not None
    y = batch.target_masks_k if multi else batch.target_masks
    p = batch.prompt_masks_k if multi else batch.prompt_mask
    b, t, _, h, w = x.shape
    if (p is None or p.ndim != 4 or p.shape != (b, p.size(1), h, w)
            or y.shape != (b, t, p.size(1), h, w) or batch.valid_frame_mask.shape != (b, t)):
        raise ValueError("misaligned VOS masks or prompt")
    _check_geometry(b, t, h, w, k=p.size(1))
    # PR-2J-v7 valid_frame_mask describes annotations. Decode success is
    # independent, including on endpoint-only and sparse-label draws.
    labels = batch.valid_frame_mask.bool()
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
        label_valid_mask=labels, ignore_pixel_mask=ignore)
    supervise = g65._supervision(context, labels, objects, batch.supervise_frame_mask)
    distractor = batch.distractor_mask
    shape = (b, t, 1, h, w)
    if distractor is None:
        distractor = torch.zeros(shape, device=x.device, dtype=torch.bool)
    elif distractor.shape != shape or distractor.device != x.device:
        raise ValueError("expected distractor_mask [B,16,1,H,W] on the frames device")
    context = context.contiguous()
    return Stage3View(x.contiguous(), p.contiguous(), truth.contiguous(), objects.contiguous(),
                      context, supervise.contiguous(), ignore.contiguous(),
                      batch.sample_weights.float().reshape(b).contiguous(), distractor.bool().contiguous(),
                      context_frame_mask=context, label_valid_mask=labels.contiguous(), hard_gt_only=hard_gt_only)


class G67Stage3AsyncPrefetchAugAdapter:
    """Single-consumer adapter. PR-2J-v7 owns H2D, its copy stream and RNG."""

    def __init__(self, loader, device, *, bridge=None, n_slots=6, gpu_queue_depth=2,
                 target_hw=None, multi_obj_k=None, dtype=torch.bfloat16, _factory=_GuardedPrefetcher,
                 allow_live_repo: bool = True, hard_gt_only: bool = False, **settings):
        if type(hard_gt_only) is not bool:
            raise TypeError("hard_gt_only must be bool")
        self.hard_gt_only = hard_gt_only
        _verify(allow_live_repo=allow_live_repo)
        _check_probs(settings)
        aug_kwargs = settings.get("aug_kwargs") or {}
        _check_probs(aug_kwargs)
        if loader.dataset.t_len < 16:
            raise ValueError("Stage 3 requires at least 16 source frames")
        k = _object_count(getattr(loader, "multi_obj_k", 1) if multi_obj_k is None else multi_obj_k)
        if torch.device(device).type == "cpu" and k != 1:
            raise ValueError("PR-2J-v7 multi-object augmentation requires CUDA")
        if target_hw is None and bridge is not None:
            target_hw = g65._raw(bridge.student).config.img_size
        config = dict(
            training=True, augment=True, dtype=dtype,
            gpu_aug_backend="triton", rgb_norm=g65.g62.RGB_NORM,
            fadvise_lookahead=_LOOKAHEAD, use_posix_fadvise=True, double_buffer=True,
            target_t_len=16, target_hw=target_hw, multi_obj_k=k, load_distractors=True,
            n_slots=n_slots, gpu_queue_depth=gpu_queue_depth)
        # PR-2J-v7 gives explicit keyword arguments precedence over aug_kwargs.
        config.update({k: v for k, v in _AUG.items() if k not in aug_kwargs})
        config.update({k: v for k, v in settings.items() if v is not None or k not in _AUG})
        if config["rgb_norm"] != g65.g62.RGB_NORM or config["target_t_len"] != 16:
            raise ValueError(f"Stage 3 requires rgb_norm={g65.g62.RGB_NORM!r} and target_t_len=16")
        # Check both the packed source and the optional resized output before
        # PR-2J-v7 allocates host slots or starts a worker. Include stacked draws.
        b = max(loader.batch_size, int(config.get("target_batch_size") or 0),
                int(config.get("max_batch_size") or 0))
        _check_geometry(b, 16, loader.dataset.height, loader.dataset.width, target_hw, k=k)
        self.bridge = bridge
        self.closed = False
        self.teardown = {}
        pf = _factory(loader, device, **config)
        try:
            if pf.is_cuda:
                pf._copy_stream.wait_stream(torch.cuda.current_stream(pf.device))
        except BaseException as exc:
            # PR-2J-v7 close() owns the loader. Until the fence succeeds, only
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
        previous = self.get_aug_probs()
        flush = flush or any(key.endswith("_prob") and value == 0. and previous.get(key, 0.) > 0.
                             for key, value in settings.items())
        window = {key: settings.pop(key) for key in _WINDOW if key in settings}
        pf.set_aug_probs(**settings)
        if window:
            # PR-2J-v7 performs the same atomic host + device rewind even if
            # long_window_prob was already zero when flush_queue is true.
            pf.set_long_window_config(**window, flush_queue=flush)
        elif flush:
            pf.flush_gpu_queue(flush_host=True, rewind_to_consumed=True)

    def next_batch(self):
        return stage3_view(self._active().next_batch(), hard_gt_only=self.hard_gt_only)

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
                                        multi_obj_k=None, rank=None, world_size=None, seed=_SEED,
                                        num_threads=4, worker_cpus=None, allow_live_repo: bool = True,
                                        _loader_cls=None, **options):
    """Accept a DistributedVOSLoader or a training manifest. Honor existing sampler policy."""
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
        dataset_config = dict(load_siblings=True, enforce_cleanroom=True, **_WINDOW)
        dataset_config.update(_take_kwargs(data.VOSMemmapDataset, options))
        _check_probs(dataset_config)
        ds = data.VOSMemmapDataset(loader, **dataset_config)
        loader_cls = _loader_cls or data.DistributedVOSLoader
        loader = loader_cls(ds, batch_size, multi_obj_k=multi_obj_k, rank=rank, world_size=world_size,
                            seed=seed, num_threads=num_threads, worker_cpus=worker_cpus,
                            **_take_kwargs(loader_cls, options))
    try:
        return G67Stage3AsyncPrefetchAugAdapter(loader, device, bridge=bridge,
                                                multi_obj_k=multi_obj_k, worker_cpus=worker_cpus,
                                                allow_live_repo=allow_live_repo, **options)
    except BaseException:
        if owned:
            loader.close()
        raise


def wrap_g65_with_async_prefetch_augs(bridge, loader, *, device=None, **options):
    if device is None:
        device = next(bridge.trainable.parameters()).device
    return build_g67_stage3_prefetch_aug_loader(loader, device, bridge=bridge, **options)


def _fixture(root, size, clips, *, width=None):
    """Write PR-2J-v7 v1 memmap shards from scratch, two annotated tracks per recording.

    Each recording has two adjacent 16-frame windows. The spread sampler
    can stitch 32 distinct timestamps. The top border is explicitly void.
    """
    width = size if width is None else width
    if width % 8 or clips % 4:
        raise ValueError("expected width divisible by 8 and complete recordings")
    rng = np.random.default_rng(_SEED)
    shards = []
    for base in range(0, clips, 16):
        n = min(16, clips - base)
        folder = root / f"shard_{base:04}"
        folder.mkdir()
        rows = []
        with (folder / "rgb.bin").open("wb") as colors, (folder / "masks.bin").open("wb") as labels:
            for i in range(base, base + n, 4):
                video = f"scene_{i // 4}"
                for start in (0, 16):
                    rgb = rng.integers(8, 112, (16, size, width, 3), dtype=np.uint8)
                    masks = np.zeros((2, 16, size, width), np.uint8)
                    for t in range(16):
                        s = t + start
                        for k, color in enumerate(((232, 154, 43), (36, 201, 229))):
                            left = width * (13 + 44*k + (s + i) % 15) // 100
                            top = size * (20 + (s * 2 + i + 8*k) % 32) // 100
                            area = np.s_[top:top + size//4, left:left + width//5]
                            masks[k, t][area] = 1
                            rgb[t][area] = color
                    # PR-2J-v7 groups exact-window siblings by the shared clip
                    # base after stripping the :trN track suffix.
                    for k in range(2):
                        rgb.tofile(colors)
                        data.pack_bitmasks(masks[k]).tofile(labels)
                        rows.append(dict(dataset="procedural", video=video, recording_key=f"procedural:{video}",
                                         track_id=str(k), clip_id=f"{video}_{start}:tr{k}",
                                         frame_indices=list(range(start, start+16)), weight=1.))
        flags = np.ones((n, 16), np.uint8)
        flags.tofile(folder / "valid.bin")
        flags.tofile(folder / "present.bin")
        np.zeros(n, np.int32).tofile(folder / "ignore_idx.bin")
        border = np.zeros((16, size, width//8), np.uint8)
        border[:, :size//16] = 255
        border.tofile(folder / "ignore_masks.bin")
        shards.append(dict(path=folder.name, num_clips=n, clips=rows))
    manifest = root / "train_manifest.json"
    manifest.write_text(json.dumps(dict(version="v1", split="train", source="procedural",
                                        T=16, H=size, W=width, num_clips=clips, shards=shards)))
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
        # PR-2J-v7 otherwise clamps lookahead to >=1 and uses MADV_WILLNEED
        # even with POSIX advice disabled.
        return ()


class _SyncPrefetcher(_TimedPrefetcher):
    """Run PR-2J-v7's host fill on demand. Reuse its H2D, Philox and Triton paths."""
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
        return idx


def _check_replays(bridge, before, count):
    stats = bridge.stats
    replays = stats["train_replays"] - before["train_replays"]
    hard_only = getattr(bridge, "hard_gt_only", False)
    teacher_replays = stats.get("replays", 0) - before.get("replays", 0)
    if (not bridge.accelerated or bridge._training_plan is None or stats["train_captures"] != before["train_captures"]
            or stats["train_captures"] != 1 or stats.get("captures", 0) != int(not hard_only) or replays != count):
        raise RuntimeError(f"missing static replay {before} -> {dict(stats)}")
    x = bridge._training_plan.inputs[0]
    cap = g65._teacher_cap(x.size(-1), x.size(0))
    chunks = 0 if hard_only else x.size(0) // math.gcd(x.size(0), cap)
    if teacher_replays != chunks * count:
        raise RuntimeError(f"expected {chunks} frozen teacher replays per update, got {teacher_replays}/{count}")
    return dict(graph_replays=replays, replay_fraction=replays / count, teacher_chunks=chunks,
                teacher_replays=teacher_replays, engines=dict(stats))


def _shared_view_delta(bridge, view):
    """Inspect the actual teacher and student graph inputs after a one-chunk replay."""
    fixed = bridge._training_plan.inputs
    if not all(torch.equal(x, y) if torch.is_tensor(x) else x == y
               for x, y in zip(view, fixed, strict=True)):
        raise RuntimeError("stale student or supervision graph inputs")
    if fixed.hard_only(bridge):
        return 0.
    x, p, obj, _ = fixed.prepare(bridge)
    pair = zip((x, p, obj), bridge._plan.inputs, strict=True)
    delta = max((a.float() - b.float()).abs().amax().item() for a, b in pair)
    if delta != 0:
        raise RuntimeError("teacher and student views differ")
    return delta


@torch.no_grad()
def _certify_ddp_export(raw, clean, view):
    """Compare both execution layouts without modifying DDP's parameter strides."""
    provider = g65.g63b
    trained, exported = raw.state_dict(), clean.state_dict()
    if trained.keys() != exported.keys() or not all(
            provider._bitwise(v, exported[k]) for k, v in trained.items()):
        raise RuntimeError("export changed student weights or buffers")
    # G65 converts convolutions before reducer construction. Strict reload
    # uses the native evaluator layout, which may select different BF16
    # convolution algorithms. Check the two layouts independently.
    reference = provider._student(view.frames.device, raw.config.img_size).eval()
    reference.load_state_dict(trained, strict=True)
    certify = g65.g62._bind(provider._certify_export, _WORK=_WORK)
    report = certify(reference, clean, view.frames, view.prompt)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        args = view.frames, view.prompt
        source = raw.eval()(*args, return_aux=False)
        native = clean(*args, return_aux=False)
        reference.load_state_dict(exported, strict=True)
        g65.prepare_g65_student_for_ddp(reference)
        matched = reference(*args, return_aux=False)
        for key in report["fields"]:
            if not provider._bitwise(source[key], matched[key]):
                raise RuntimeError(f"channels-last reload changed {key}")
        drift = {k: (source[k].float() - native[k].float()).abs().amax().item()
                 for k in ("mask_logits", "occ_logits")}
    return dict(**report, bitwise_state_tensors=len(trained), channels_last_bitwise=True,
                cross_layout_bf16_max_abs=drift)


def _smoke(teacher, manifest, rank, *, hard_gt_only=False):
    size, mbs, iters = 512, 2, 4
    warmup = g65._DDP_WARMUP + 1
    device = next(teacher.parameters()).device
    steps = []
    before = g65._breaks()
    torch.cuda.reset_peak_memory_stats()
    parity = None
    with g65._make(teacher, size, _MODE, True, hard_gt_only=hard_gt_only) as bridge, \
            torch.cuda.stream(bridge._train_stream):
        opt = bridge.make_optimizer()
        if not bridge.student.static_graph or not bridge.writer_aux.static_graph:
            raise RuntimeError("static DDP required on both reducers")
        with wrap_g65_with_async_prefetch_augs(bridge, manifest, batch_size=mbs, multi_obj_k=2) as adapter:
            for i in range(warmup + iters):
                if i == warmup:
                    counts = dict(bridge.stats)
                    adapter.set_aug_probs(occluder_sweep_prob=.7, scale_jitter_prob=.8)
                view = next(adapter)
                if i == warmup - 1 and not hard_gt_only:
                    # Same weights, RNG and real augmented draw. No second AdamW step.
                    with torch.random.fork_rng(devices=[device]):
                        ref, _, _ = g65._train_step(bridge, opt, view, step_optimizer=False)
                        loss = ref.loss.detach()
                        del ref
                        grads = g65._gradients(bridge)
                values = view.train_step(bridge, opt)
                steps.append(g65._values(g65._training_values(values)))
                if i == warmup - 1 and not hard_gt_only:
                    parity = dict(loss_abs_delta=(loss - values["loss"]).abs().item(),
                                  **g65._gradient_cosines(bridge, grads))
                    g65._check_replay(parity)
                    del grads
                print("rank", rank, "step", i+1, steps[-1], flush=True)
            result = _check_replays(bridge, counts, iters)
            result["shared_view_max_abs"] = _shared_view_delta(bridge, view)
            result["sync_max_abs"] = g65._sync_max_abs(bridge)
        opt.zero_grad(set_to_none=True)
        # Evaluate the trained bridge on a 24-frame extension of the last
        # augmented draw. Probe both forward outputs and suffix gradients.
        with bridge.student.no_sync(), bridge.writer_aux.no_sync():
            causal = g65._causal(bridge, view)
        result.update(rank=rank, hostname=socket.gethostname(), gpu_index=1, gpu=torch.cuda.get_device_name(),
                      backend=dist.get_backend(), world_size=dist.get_world_size(), hw=size, mbs=mbs,
                      loss_backend=None if hard_gt_only else _LOSS_BACKEND, hard_gt_only=hard_gt_only,
                      frames=16, warmup=warmup, iters=iters, metrics=steps, replay_parity=parity,
                      static_graph=bridge.student.static_graph, writer_static_graph=bridge.writer_aux.static_graph,
                      compiled_regions=list(bridge.compiled_regions), causality=causal, teardown=adapter.teardown,
                      nan_count=sum(math.isnan(v) for row in steps for v in row.values()),
                      peak_vram_gib=torch.cuda.max_memory_allocated()/2**30, **g65._check_graphs(before))
    clean = bridge.export_clean_student()
    result["export"] = _certify_ddp_export(g65._raw(bridge.student), clean, view)
    return result


def _ddp(rank, port, hashes, *, hard_gt_only=False):
    device, _ = g65._gpu1()
    host, address = g65._HOSTS[rank]
    if socket.gethostname() != host:
        raise RuntimeError(f"rank {rank} requires {host}")
    with socket.socket() as check:
        check.bind((address, 0))
    dist.init_process_group("nccl", rank=rank, world_size=2, device_id=device,
                            init_method=f"tcp://{g65._HOSTS[0][1]}:{port}", timeout=timedelta(minutes=20))
    try:
        if any(h != hashes for h in g65._gather(hashes)):
            raise RuntimeError("DDP workers have different sources")
        teacher = g65.g62.load_pr2i_frozen_soup_teacher(g65.SOUP7, device)
        # Redirect native stderr to a scratch fd for the measured lifetime
        # including reducer construction, teardown and clean export.
        audit_fn = g65.g62._bind(g65._reducer_audit.__wrapped__, _WORK=_WORK)
        with contextmanager(audit_fn)() as audit, tempfile.TemporaryDirectory(dir=_WORK) as scratch:
            row = _smoke(teacher, _fixture(Path(scratch), 512, 80), rank, hard_gt_only=hard_gt_only)
        row.update(audit)
        ranks = g65._gather(row)
        if any(h != hashes for h in g65._gather(files_sha256())):
            raise RuntimeError("sources changed during DDP")
        return dict(backend=dist.get_backend(), world_size=2, ranks=ranks,
                    reducer_warnings=sum(r["reducer_warnings"] for r in ranks),
                    sync_max_abs=max(r["sync_max_abs"] for r in ranks),
                    graph_breaks=sum(r["graph_breaks"] for r in ranks))
    finally:
        dist.destroy_process_group()


def _source(manifest, mbs, device, arm, seed, *, multi_obj_k=2):
    if arm not in _ARMS:
        raise ValueError(f"unknown benchmark arm {arm!r}")
    async_io = arm == "async_aug"
    return build_g67_stage3_prefetch_aug_loader(
        manifest, device, batch_size=mbs, rank=0, world_size=1, multi_obj_k=multi_obj_k, seed=seed,
        augment=arm != "sync_noaug", double_buffer=async_io, use_posix_fadvise=async_io,
        _loader_cls=data.DistributedVOSLoader if async_io else _SyncLoader,
        _factory=_TimedPrefetcher if async_io else _SyncPrefetcher)


def _sweep(teacher, manifest, size, mbs, arm, seed, iters, *, hard_gt_only=False):
    """Independent, identically initialized leases. No warmup draw enters the timed queues."""
    async_io = arm == "async_aug"
    augmented = arm != "sync_noaug"
    warmup = g65._SINGLE_WARMUP + 1
    device = next(teacher.parameters()).device
    gc.collect()
    torch.cuda.empty_cache()
    breaks = g65._breaks()
    # The graph's transient activations are allocated during capture.
    # Resetting after warmup would hide them from max_memory_allocated.
    torch.cuda.reset_peak_memory_stats()
    with g65._make(teacher, size, _MODE, False, hard_gt_only=hard_gt_only) as bridge:
        opt = bridge.make_optimizer()
        # Warm the exact student, both teacher prefixes and both variants of
        # the augmentation planner before evicting the file-backed dataset.
        with wrap_g65_with_async_prefetch_augs(bridge, manifest, batch_size=mbs, multi_obj_k=2,
                                              augment=augmented, seed=seed+100, long_window_prob=0.) as warm:
            for i in range(warmup):
                if i == 1:
                    warm.set_aug_probs(long_window_prob=1.)
                g65._values(g65._training_values(warm.train_step(opt)))
        before = dict(bridge.stats)
        rows = []
        with _source(manifest, mbs, device, arm, seed) as source:
            pf = source.prefetcher
            # PR-2J-v7 builds the complete index in the prefetcher constructor.
            # At this point neither the gated worker nor the caller has drawn.
            if not pf._lw_sampler or pf._draw_order_seq or pf.gpu_aug_backend != "triton":
                raise RuntimeError("expected an indexed, undrawn PR-2J-v7 Triton source")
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
                view = stage3_view(batch)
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
                                 metrics=g65._values(g65._training_values(metrics))))
                del batch, metrics, view
            if pf._triton_aug_scratch is None:
                raise RuntimeError("missing Triton preprocessing")
            cold["read_bytes"] = _read_bytes() - reads
            peak = torch.cuda.max_memory_allocated() / 2**30
            reserved = torch.cuda.max_memory_reserved() / 2**30
            final = pool.stats()
            cold["advisory_fd_lookups"] = sum(final[k] - initial[k] for k in ("hits", "misses"))
        if cold["read_bytes"] <= 0 or async_io != (cold["advisory_fd_lookups"] > 0):
            raise RuntimeError(f"expected cold I/O for {arm}, observed {cold}")
        replay = _check_replays(bridge, before, iters)
        opt.zero_grad(set_to_none=True)
        graphs = g65._check_graphs(breaks)
    ms = statistics.fmean(r["step_ms"] for r in rows)
    return dict(arm=arm, seed=seed, aug_seed=aug_seed, augment=augmented, loss_backend=None if hard_gt_only else _LOSS_BACKEND,
                warmup=warmup, iters=iters, ms_per_step=ms, clips_per_s=mbs*1000/ms,
                median_ms=statistics.median(r["step_ms"] for r in rows),
                io_stall_ms=statistics.fmean(r["io_stall_ms"] for r in rows),
                aug_ms=statistics.fmean(r["aug_ms"] for r in rows), peak_vram_gib=peak,
                peak_reserved_gib=reserved, cold_io=cold, samples=rows,
                fadvise_lookahead=_LOOKAHEAD if async_io else 0, long_window_indexed_before_eviction=True,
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


def benchmark(iters=6, *, hard_gt_only=False):
    device, name = g65._gpu1()
    teacher = g65.g62.load_pr2i_frozen_soup_teacher(g65.SOUP7, device)
    cases = {}
    for size, mbs in _CASES:
        key = f"{size}:16_mbs{mbs}"
        clips = 20 * mbs
        with tempfile.TemporaryDirectory(dir=_WORK) as folder:
            path = _fixture(Path(folder), size, clips)
            fixture = dict(shards=len(json.loads(path.read_text())["shards"]), clips=clips,
                           manifest_sha256=g65._sha(path), bytes=sum(p.stat().st_size for p in path.parent.rglob("*.bin")))
            orders = {}
            for order, arms in (("forward", _ARMS), ("reverse", _ARMS[::-1])):
                seed = _SEED + int(order == "reverse")
                orders[order] = {}
                for arm in arms:
                    print(key, order, arm, "starting", flush=True)
                    row = _sweep(teacher, path, size, mbs, arm, seed, iters, hard_gt_only=hard_gt_only)
                    orders[order][arm] = row
                    print(key, order, arm, row["ms_per_step"], row["io_stall_ms"], row["aug_ms"],
                          row["peak_vram_gib"], row["cold_io"], flush=True)
        fixture["removed"] = not Path(folder).exists()
        cases[key] = dict(hw=size, mbs=mbs, frames=16, objects=2, fixture=fixture,
                          orders=orders, summary=_summary(orders, mbs))
    return dict(gpu=name, gpu_index=1, hostname=socket.gethostname(), cases=cases, loss_backend=None if hard_gt_only else _LOSS_BACKEND,
                baseline="sync_aug", candidate="async_aug", reference="sync_noaug",
                timing="Mean wall time from next draw through AdamW, including first cold fill. Both orders weighted equally.",
                warmup="Each arm warms its preprocessing and training graphs, then rebuilds the long-window index before eviction.",
                io_stall="Host wait for the current pinned batch. Four I/O threads per batch in all arms.",
                aug_timing="CUDA events include RGB normalization. sync_noaug reports identity preprocessing separately.",
                memory="Peak CUDA allocated GiB across warmup, graph capture and timed steps. Reserved GiB also reported.",
                read_bytes="Linux process read_bytes during the sweep, including speculative reads.")


class _ChangeFutureRGB(_GuardedPrefetcher):
    """Audit-only counterfactual at the pre-warp boundary, on the PR-2J-v7 copy stream."""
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


def files_sha256(allow_live_repo: bool = True):
    _verify(allow_live_repo=allow_live_repo)
    hashes = g65.files_sha256()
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
                  source=str(root), checkpoint=str(g65.SOUP7), loss_backend=_LOSS_BACKEND,
                  loss_backend_reason="Pixel ignore masks and sample weights select G62 endpoint KD in G65.",
                  seed=_SEED, torch=torch.__version__, triton=triton.__version__,
                  teacher_mode=_MODE, rgb_norm=g65.g62.RGB_NORM, kd_frames=[7, 15],
                  fadvise_lookahead=_LOOKAHEAD, gpu_aug_backend="triton", aug_config={**_AUG, **_WINDOW},
                  new_triton_kernels=[], stale_sections=[])
    return json.loads(json.dumps(header))


def _require(value, message):
    if not value:
        raise RuntimeError(message)


def _valid_metrics(values):
    return (isinstance(values, dict) and set(values) == set(g65._FIELDS)
            and all(type(v) in (int, float) and math.isfinite(v) for v in values.values())
            and values["grad_norm"] > 0)


def _validate_replays(row, size, mbs, *, ddp=False):
    engines = row["engines"]
    warmup, iters = row["warmup"], row["iters"]
    eager = g65._DDP_WARMUP if ddp else g65._SINGLE_WARMUP
    chunks = mbs // math.gcd(mbs, g65._teacher_cap(size, mbs))
    # Warmup includes one training replay. The DDP parity reference in
    # _smoke also runs the teacher once without replaying the train graph.
    teacher_steps = warmup + iters + int(ddp)
    _require(warmup == eager + 1 and row["teacher_chunks"] == chunks >= 1
             and row["graph_replays"] == iters > 0 and row["teacher_replays"] == chunks * iters
             and row["replay_fraction"] == engines["train_captures"] == engines["captures"] == 1
             and engines["train_replays"] == warmup + iters - eager
             and engines["replays"] == chunks * teacher_steps, "inconsistent graph replay counts")


def _validate_case(case, size, mbs):
    fixture = case["fixture"]
    _require((case["hw"], case["mbs"], case["frames"], case["objects"]) == (size, mbs, 16, 2)
             and fixture["clips"] == 20 * mbs and fixture["bytes"] >= 2 * 2**30 and fixture["removed"], "fixture")
    orders = case["orders"]
    _require(set(orders) == {"forward", "reverse"}, "missing paired orders")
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
            _validate_replays(row, size, mbs)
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
                         and _valid_metrics(s["metrics"])
                         for s in samples), f"invalid samples {arm}")
            _require(all(row[k] == statistics.fmean(s[k] for s in samples) for k in ("io_stall_ms", "aug_ms"))
                     and row["ms_per_step"] == statistics.fmean(s["step_ms"] for s in samples)
                     and row["median_ms"] == statistics.median(s["step_ms"] for s in samples)
                     and row["clips_per_s"] == 1000*mbs/row["ms_per_step"], f"invalid timing {arm}")
    _require(case["summary"] == _summary(orders, mbs), "paired summary")


def _validate_ddp(ddp):
    _require(ddp["backend"] == "nccl" and ddp["world_size"] == len(ddp["ranks"]) == 2
            and ddp["graph_breaks"] == ddp["sync_max_abs"] == ddp["reducer_warnings"] == 0, "NCCL DDP")
    for rank, row in enumerate(ddp["ranks"]):
        _require(row["rank"] == rank and row["hostname"] == g65._HOSTS[rank][0] and row["gpu_index"] == 1
                and "GB300" in row["gpu"] and row["static_graph"] and row["writer_static_graph"]
                and row["backend"] == ddp["backend"] and row["world_size"] == ddp["world_size"]
                and (row["hw"], row["mbs"], row["frames"]) == (512, 2, 16)
                and row["iters"] == ddp["ranks"][0]["iters"] >= 2
                and row["graph_breaks"] == row["reducer_warnings"] == row["nan_count"] == row["sync_max_abs"] == 0
                and row["shared_view_max_abs"] == 0 and row["teardown"] == _TEARDOWN
                and row["loss_backend"] == _LOSS_BACKEND, "static DDP replay")
        _validate_replays(row, row["hw"], row["mbs"], ddp=True)
        _require(len(row["metrics"]) == row["warmup"] + row["iters"]
                 and all(_valid_metrics(step) for step in row["metrics"]), "DDP metrics")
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
    _validate_ddp(report["ddp"])
    bench = report["bench"]
    _require(bench["gpu_index"] == 1 and "GB300" in bench["gpu"] and bench["loss_backend"] == _LOSS_BACKEND
             and (bench["baseline"], bench["candidate"], bench["reference"]) == ("sync_aug", "async_aug", "sync_noaug")
             and set(bench["cases"]) == {f"{size}:16_mbs{mbs}" for size, mbs in _CASES}, "benchmark configuration")
    for size, mbs in _CASES:
        _validate_case(bench["cases"][f"{size}:16_mbs{mbs}"], size, mbs)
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
    report.update(result if section == "bench" else {section: result})
    if {"pytest_cpu", "pytest_gpu1", "bench", "ddp"} <= report.keys():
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
    parser.add_argument("--hard-gt-only", action="store_true", help="train on Q4 alone and print separate results")
    args = parser.parse_args()
    if args.hard_gt_only and not (args.bench or args.ddp):
        parser.error("--hard-gt-only requires --bench or --ddp")
    if args.ddp and args.rank is None:
        parser.error("--ddp needs --rank")
    if args.validate:
        report = validate_report()
        print("validated", {k: v["summary"] for k, v in report["bench"]["cases"].items()})
        return
    _WORK.mkdir(exist_ok=True)
    hashes = files_sha256()
    if args.pytest:
        _save("pytest_cpu" if args.cpu else "pytest_gpu1", _pytest(args.cpu), hashes)
        return
    with torch._dynamo.config.patch(recompile_limit=64, optimize_ddp=False):
        if args.ddp:
            results = _ddp(args.rank, args.port, hashes, hard_gt_only=args.hard_gt_only)
            print("DDP", json.dumps(results["ranks"][args.rank], allow_nan=False), flush=True)
            if args.rank == 0 and not args.hard_gt_only:
                _save("ddp", results, hashes)
        elif args.hard_gt_only:
            print("hard_gt_only", json.dumps(benchmark(hard_gt_only=True), allow_nan=False), flush=True)
        else:
            audit = augmentation_audit(g65._gpu1()[0])
            print("augmentation", audit, flush=True)
            _save("bench", dict(augmentation=audit, bench=benchmark()), hashes)


if __name__ == "__main__":
    main()
