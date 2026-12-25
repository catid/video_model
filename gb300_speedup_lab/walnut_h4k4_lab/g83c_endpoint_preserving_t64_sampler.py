"""Fixed K=1, forward-only training views of physical PR-2K T64 clips.

One view belongs to one loader. The original dataset owns the shard offsets,
sibling CSR, and translation from video timestamps to physical frame slots.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import wraps
import hashlib
import inspect
import json
import operator
from pathlib import Path
from types import SimpleNamespace
import weakref

import numpy as np
import torch

from second_opt.vos import data
from gb300_speedup_lab.walnut_h4k4_lab import (
    g67_pr2i_g65_async_prefetch_triton_aug_sm103 as g67,
)

_bind = g67.g65.g62._bind
_NativePrefetcher = data.AsyncVOSBatchPrefetcher
_CHRONOLOGY = (*g67._CHRONOLOGY_PROBS, "b1_longstride_prob")
_FIXED_ZERO = (*_CHRONOLOGY, "long_window_prob", "long_span_stride_prob", "long_window_endpoint_only")


def _integer(value):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("expected an integer")
    return operator.index(value)


def endpoint_indices(t_src: int, t_dst: int) -> tuple[int, ...]:
    """Round the evenly spaced positions to nearest, breaking exact ties to even."""
    s, t = _integer(t_src), _integer(t_dst)
    if not 2 <= t <= s:
        raise ValueError("need 2 <= t_dst <= t_src")
    den = t - 1

    def position(i):
        q, r = divmod(i * (s - 1), den)
        return q + int(2 * r > den or (2 * r == den and q % 2 == 1))

    return tuple(position(i) for i in range(t))


def _check_fixed(options, *, cpu_aug=False):
    for name in _FIXED_ZERO:
        if options.get(name) is not None and options[name] != 0:
            raise ValueError(f"endpoint sampling requires {name}=0")
    if options.get("temporal_stride_mode") not in (None, "off"):
        raise ValueError("endpoint sampling requires temporal_stride_mode=off")
    if options.get("long_window_sampler") is not None:
        raise ValueError("long_window_sampler is incompatible with endpoint sampling")
    if options.get("multi_obj_k") is not None and _integer(options["multi_obj_k"]) != 1:
        raise ValueError("endpoint sampling supports K=1 only")
    if cpu_aug:
        for name in g67._BASE_TRITON:
            if options.get(name) is not None and options[name] != 0:
                raise ValueError(f"CPU endpoint augmentation requires {name}=0")


def _physical_t64(source):
    if _integer(source.t_len) != 64:
        raise ValueError("expected a physical T64 dataset")
    uv = source._unknown_void_local
    if uv is not None and len(uv) != len(source):
        raise ValueError("incomplete unknown/void metadata")
    lengths = getattr(source, "_clip_num_frames", None)
    if lengths is not None:
        if len(lengths) != len(source):
            raise ValueError("incomplete clip lengths")
        for row in np.flatnonzero(np.asarray(lengths) < 64):
            shard = source.shards[int(source.shard_ids[row])]
            valid = shard.read_valid_row(int(source.local_ids[row]))
            if valid[int(lengths[row]):].any():
                raise ValueError(f"row {row} has valid labels beyond num_frames")


@dataclass(frozen=True, eq=False)
class EndpointT64View:
    """Read-only logical T24/T32 view. Never change the physical clip stride."""

    source: data.VOSMemmapDataset
    t_dst: int
    idx: tuple[int, ...] = field(init=False)
    _unknown_void_local: tuple[frozenset[int], ...] | None = field(init=False, repr=False)
    temporal_reverse_prob = anchor_swap_prob = 0.0

    def __post_init__(self):
        _physical_t64(self.source)
        if _integer(self.t_dst) not in (24, 32):
            raise ValueError("endpoint views require T24 or T32")
        if self.source.long_window_prob != 0 or self.source.long_window_endpoint_only:
            raise ValueError("active long windows are incompatible with endpoint sampling")
        if self.width <= 0 or self.width % 8 or self.packed_w != self.width // 8 or self.height <= 0:
            raise ValueError("expected positive geometry and byte-aligned packed width")
        idx = endpoint_indices(self.source.t_len, self.t_dst)
        uv = self.source._unknown_void_local
        projected = None if uv is None else tuple(
            frozenset(j for j, q in enumerate(idx) if q in row) for row in uv)
        object.__setattr__(self, "idx", idx)
        object.__setattr__(self, "_unknown_void_local", projected)

    @property
    def t_len(self):
        return len(self.idx)

    long_window_t_out = t_len

    def __len__(self):
        return len(self.source)

    def __getattr__(self, name):
        if name in ("_frame_indices_list", "_clip_num_frames"):
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, "source"), name)

    def unknown_void_local_for(self, row):
        return frozenset() if self._unknown_void_local is None else self._unknown_void_local[row]

    def read_clip_into(self, index, rgb_out, mask_out, valid_out, present_out, ignore_out):
        return self.source.read_clip_strided(
            index, self.idx, rgb_out, mask_out, valid_out, present_out, ignore_out)

    def read_distractor_into(self, index, distractor_out):
        return self.source.read_distractor_strided_into(index, self.idx, distractor_out)

    def read_multi_object_into(self, *args, **kwargs):
        raise ValueError("endpoint sampling supports K=1 only")

    read_multi_object_strided_into = read_multi_object_into

    def read_clip_strided(self, *args, **kwargs):
        raise ValueError("a second temporal transform on an endpoint view is unsupported")

    read_distractor_strided_into = get_long_window_sampler = read_clip_strided

    def set_chronology_probs(self, *, temporal_reverse_prob=None, anchor_swap_prob=None):
        _check_fixed(dict(temporal_reverse_prob=temporal_reverse_prob, anchor_swap_prob=anchor_swap_prob))
        return self.get_chronology_probs()

    def get_chronology_probs(self):
        return dict(temporal_reverse_prob=0., anchor_swap_prob=0.)

    __getitem__ = data.VOSMemmapDataset.__getitem__


def _check_loader(loader, options):
    ds = loader.dataset
    if not isinstance(ds, EndpointT64View):
        raise ValueError("expected loader.dataset to be an EndpointT64View")
    _check_fixed({name: getattr(loader, name, None)
                  for name in (*_FIXED_ZERO, "multi_obj_k", "long_window_sampler")})
    _check_fixed(options)
    if options.get("target_t_len") is not None and _integer(options["target_t_len"]) != ds.t_len:
        raise ValueError("target_t_len must match the endpoint view")
    return ds


def fill_endpoint_host(
    loader, indices, rgb_buf, mask_buf, valid_buf, present_buf, ignore_buf, weight_buf, ds_id_buf, *,
    distractor_buf=None, has_distractor_out=None, obj_valid_buf=None, multi_obj_k=1, target_t_len=None,
    long_span_stride_prob=0., long_window_prob=None, long_window_mode=None, long_window_min_frames=None,
    long_window_sampler=None, is_long_window_buf=None, long_window_meta_out=None, draw_receipt=None,
    orig_ar_buf=None, unknown_void_out=None,
):
    """Fill exactly one native draw. Retain the original indices and quota receipt."""
    ds = _check_loader(loader, dict(multi_obj_k=multi_obj_k, target_t_len=target_t_len,
                                    long_span_stride_prob=long_span_stride_prob, long_window_prob=long_window_prob,
                                    long_window_sampler=long_window_sampler))
    b, t, h, w = len(indices), ds.t_len, ds.height, ds.width
    if b != loader.batch_size or any(not 0 <= _integer(i) < len(ds) for i in indices):
        raise ValueError("expected one batch of in-range row indices")
    packed = (b, t, h, ds.packed_w)
    buffers = [indices] if isinstance(indices, np.ndarray) else []

    def check(name, buf, shape, dtype=np.uint8):
        if (not isinstance(buf, np.ndarray) or buf.shape != shape or buf.dtype != dtype
                or not buf.flags.writeable or not buf.flags.c_contiguous):
            raise ValueError(f"{name} must be writable C-contiguous {np.dtype(dtype)} with shape {shape}")
        if any(np.shares_memory(buf, other) for other in buffers):
            raise ValueError(f"{name} aliases another buffer")
        buffers.append(buf)

    check("rgb_buf", rgb_buf, (b, t, h, w, 3))
    check("mask_buf", mask_buf, packed)
    check("valid_buf", valid_buf, (b, t))
    check("present_buf", present_buf, (b, t))
    check("ignore_buf", ignore_buf, packed)
    check("weight_buf", weight_buf, (b,), np.float32)
    check("ds_id_buf", ds_id_buf, (b,), np.int64)
    if distractor_buf is not None:
        check("distractor_buf", distractor_buf, packed)
    if orig_ar_buf is not None:
        check("orig_ar_buf", orig_ar_buf, (b,), np.float32)
    if is_long_window_buf is not None:
        check("is_long_window_buf", is_long_window_buf, (b,))
    if obj_valid_buf is not None:
        raise ValueError("obj_valid_buf is for multi-object reads only (expected K=1)")
    if unknown_void_out is not None:
        check("unknown_void_out", unknown_void_out, (b, t), np.bool_)
        unknown_void_out.fill(False)
        for i, row in enumerate(indices):
            for j in ds.unknown_void_local_for(row):
                unknown_void_out[i, j] = True
    return loader.fill_host_buffers(
        indices, rgb_buf, mask_buf, valid_buf, present_buf, ignore_buf, weight_buf, ds_id_buf,
        distractor_buf=distractor_buf, has_distractor_out=has_distractor_out, multi_obj_k=1,
        target_t_len=t, long_span_stride_prob=0., long_window_prob=0., long_window_mode=long_window_mode,
        long_window_min_frames=long_window_min_frames, is_long_window_buf=is_long_window_buf,
        long_window_meta_out=long_window_meta_out, draw_receipt=draw_receipt, orig_ar_buf=orig_ar_buf)


def _veto(batch):
    void = batch.unknown_void_frames
    batch.target_vanished = batch.target_vanished & ~void
    blocked = void | batch.target_vanished
    batch.valid_frame_mask = batch.valid_frame_mask & ~blocked
    batch.present_mask = batch.present_mask & ~blocked
    if batch.supervise_frame_mask is not None:
        batch.supervise_frame_mask = batch.supervise_frame_mask & ~blocked
    if batch.distractor_mask is not None:
        batch.distractor_mask = batch.distractor_mask.masked_fill(blocked[..., None, None, None], 0)
    return batch


def _fixed_setter(method):
    native = getattr(_NativePrefetcher, method.__name__)
    sig = inspect.signature(native)

    @wraps(native)
    def checked(self, *args, **kwargs):
        bound = sig.bind(self, *args, **kwargs)
        _check_fixed(bound.arguments, cpu_aug=self._cpu_aug)
        return method(self, *args, **kwargs)

    return checked


class EndpointPrefetcher(g67._GuardedPrefetcher):
    """Use G67's per-slot void transport and disappearance checks at fixed T."""

    def __init__(self, loader, device, **kwargs):
        ds = _check_loader(loader, kwargs)
        if kwargs.get("rollout_aug", False) is not False or kwargs.get("restore_native_distractors_k_gt_1"):
            raise ValueError("endpoint sampling requires K=1 and rollout_aug=False")
        base = loader.batch_size
        target = kwargs.get("target_batch_size")
        target = base if target is None else _integer(target)
        maximum = kwargs.get("max_batch_size")
        maximum = target if maximum is None else _integer(maximum)
        if target < base or target % base or maximum < target or maximum % base:
            raise ValueError("target_batch_size and max_batch_size must be ordered multiples of loader.batch_size")
        ids = np.asarray(ds.dataset_ids)
        if ids.shape != (len(ds),) or ids.dtype.kind not in "iu" or (ids < 0).any() or (ids >= 2**32).any():
            raise ValueError("dataset_ids must fit unsigned 32-bit metadata transport")
        training_aug = kwargs.get("training", True) and kwargs.get("augment", True)
        self._cpu_aug = training_aug and torch.device(device).type == "cpu"
        if training_aug and torch.device(device).type == "cuda":
            backend = kwargs.get("gpu_aug_backend")
            if backend is None and kwargs.get("compile_gpu_aug") is None:
                kwargs["gpu_aug_backend"] = "triton"
            elif backend != "triton":
                raise ValueError("endpoint CUDA training augmentation requires Triton")
        for options in (kwargs, kwargs.get("aug_kwargs") or {}):
            _check_fixed(options, cpu_aug=self._cpu_aug)
        if self._cpu_aug:
            kwargs.update(g67._BASE_TRITON)
        kwargs.update({name: 0. for name in _CHRONOLOGY})
        kwargs.update(target_t_len=ds.t_len, multi_obj_k=1, temporal_stride_mode="off",
                      long_span_stride_prob=0., long_window_prob=0., long_window_endpoint_only=False)
        g67._verify()
        try:
            super().__init__(loader, device, **kwargs)
        except BaseException:
            if getattr(self, "_thread", None) is not None and self._thread.ident is not None:
                self.close()
            raise

    set_aug_probs = _fixed_setter(g67._GuardedPrefetcher.set_aug_probs)
    set_chronology_probs = _fixed_setter(g67._GuardedPrefetcher.set_chronology_probs)
    set_long_window_config = _fixed_setter(_NativePrefetcher.set_long_window_config)

    def next_batch(self):
        if self.is_cuda:
            return super().next_batch()
        vanished = None

        def augment(rgb, masks, valid, ignore=None, **kwargs):
            nonlocal vanished
            eligible = valid.bool().clone()
            if ignore is not None:
                eligible &= ~ignore.bool().flatten(2).all(-1)
            result, lost = g67._augment_cpu(rgb, masks, valid, ignore, rollout_aug=False, **kwargs)
            vanished = lost & eligible
            return result

        # The native retry loop can discard a stale draw. Only the last
        # augmentation belongs to the batch it actually commits.
        with self._reads.draw():
            batch = _bind(_NativePrefetcher.next_batch, gpu_vos_augment=augment)(self)
            batch.target_vanished = vanished
            return self._finish_batch(batch)

    def _run_gpu_aug_from_tensors(self, rgb_g, masks_p_g, valid_g, ignore_p_g, distractor_p_g,
                                  weights_g, ds_ids_g, *, has_ignore, has_distractor, obj_valid_g=None,
                                  is_lw_cpu=None, inflight_rec=None, orig_ar_g=None):
        eligible = valid_g.bool().clone()
        if has_ignore and ignore_p_g is not None:
            eligible &= ~g67._fully_ignored(ignore_p_g, rgb_g.size(3))
        batch, event, state = super()._run_gpu_aug_from_tensors(
            rgb_g, masks_p_g, valid_g, ignore_p_g, distractor_p_g, weights_g, ds_ids_g,
            has_ignore=has_ignore, has_distractor=has_distractor, obj_valid_g=obj_valid_g,
            is_lw_cpu=is_lw_cpu, inflight_rec=inflight_rec, orig_ar_g=orig_ar_g)
        if batch is None:
            return batch, event, state
        batch.target_vanished = batch.target_vanished & eligible
        return batch, self._copy_stream.record_event(), state

    def _finish_batch(self, batch):
        batch = super()._finish_batch(batch)
        if getattr(batch, "unknown_void_frames", None) is None:
            batch.unknown_void_frames = torch.zeros_like(batch.valid_frame_mask, dtype=torch.bool)
        b, t, channels, h, w = batch.frames.shape
        ds = self.loader.dataset
        hw = self.get_target_size()
        if (t != ds.t_len or channels != 3 or (h, w) != (hw or ds.height, hw or ds.width)
                or batch.target_masks_k is not None or batch.prompt_mask.shape != (b, 1, h, w)
                or batch.target_masks.shape != (b, t, 1, h, w)):
            raise RuntimeError("unexpected endpoint batch geometry")
        for field_name in ("unknown_void_frames", "target_vanished", "valid_frame_mask", "present_mask"):
            value = getattr(batch, field_name)
            if value.shape != (b, t) or value.dtype != torch.bool:
                raise RuntimeError(f"misaligned endpoint {field_name}")
        if batch.supervise_frame_mask is not None and batch.supervise_frame_mask.shape != (b, t):
            raise RuntimeError("misaligned endpoint supervision")
        for value in (batch.ignore_pixel_mask, batch.distractor_mask):
            if value is not None and value.shape != (b, t, 1, h, w):
                raise RuntimeError("misaligned endpoint pixel mask")
        return _veto(batch)


def vav_return_census(source):
    """Count each clip once per projection, before and after dropping unknown labels.

    Accept a physical dataset (including its exclusions) or a manifest path.
    Percentages are relative to qualifying full-length clips in each cohort.
    """
    if isinstance(source, (str, Path)):
        source = data.VOSMemmapDataset(source, eager_open_mmaps=False)
    _physical_t64(source)
    projections = {"t64": np.arange(64)}
    for t in (24, 32):
        projections[f"ep{t}"] = np.asarray(endpoint_indices(64, t))
        projections[f"pre{t}"] = np.arange(t)
    raw, cleaned = (dict.fromkeys(projections, 0) for _ in range(2))

    def returns(bits):
        # A zero between the first and last positive is a known absence.
        visible = np.flatnonzero(bits)
        return int(len(visible) >= 2 and visible[-1] - visible[0] + 1 > len(visible))

    for row in range(len(source)):
        shard = source.shards[int(source.shard_ids[row])]
        local = int(source.local_ids[row])
        present = shard.read_present_row(local) > 0
        known = shard.read_valid_row(local) > 0
        if source._unknown_void_local is not None:
            for q in source._unknown_void_local[row]:
                known[q] = False
        ignored = shard.read_all_ignore_flags(local)
        if ignored is not None:
            known &= ~ignored
        for name, idx in projections.items():
            raw[name] += returns(present[idx])
            cleaned[name] += returns(present[idx[known[idx]]])
    for counts in (raw, cleaned):
        for name in projections:
            if name != "t64":
                counts[name + "_pct"] = round(100 * counts[name] / counts["t64"], 4) if counts["t64"] else None
    return dict(total_clips=len(source), idx24=projections["ep24"].tolist(), idx32=projections["ep32"].tolist(),
                raw_present=raw, valid_sanitized=cleaned)


def _endpoint_manifest(tv, args, t):
    """Select primary T or real long-stage T above a physical T8 base."""
    if _integer(t) not in (24, 32):
        raise ValueError("endpoint_t must be 24 or 32")
    _check_fixed(vars(args))
    for name in ("mono_multistride_t16_prob", "t16_long_window_prob", "chunk_carry_frac",
                 "synthetic_smoke", "eval_only_checkpoint"):
        if getattr(args, name, None):
            raise ValueError(f"{name} is incompatible with endpoint training")
    base = args.t_len
    stages = tv.parse_prog_res_horizon_stages(
        getattr(args, "prog_res_stages", ""), getattr(args, "prog_res_frac", 0.),
        getattr(args, "prog_res_size", 0), getattr(args, "img_size", None) or 1024,
        default_t_len=base)
    horizons = {length for _, length, _ in stages}
    train = Path(args.train_manifest).expanduser().resolve()
    aux = getattr(args, "t16_manifest", None)
    aux = Path(aux).expanduser().resolve() if aux else None
    if train == aux:
        raise ValueError("ambiguous primary and auxiliary manifest")
    if base == t and horizons == {t}:
        selected = train
    elif base == 8 and horizons - {8} == {t} and aux and args.t16_real_mix_prob == 1:
        if json.loads(train.read_bytes())["T"] != 8:
            raise ValueError("real endpoint training requires a physical T8 base")
        selected = aux
    else:
        raise ValueError("expected a fixed endpoint horizon or a real-only long stage above T8")
    for name in ("val_manifest", "extra_val_manifest", "long_window_manifest"):
        path = getattr(args, name, None)
        if path and selected == Path(path).expanduser().resolve():
            raise ValueError(f"endpoint manifest reused for {name}")
    manifest = selected.read_bytes()
    if json.loads(manifest)["T"] != 64:
        raise ValueError("endpoint manifest must be physical T64")
    return selected, hashlib.sha256(manifest).hexdigest()


def _endpoint_bindings(tv, args, t, cleanup, matched):
    selected, digest = _endpoint_manifest(tv, args, t)

    class Loader(data.DistributedVOSLoader):
        @wraps(data.DistributedVOSLoader.__init__)
        def __init__(self, dataset, *pos, **kw):
            if Path(dataset.manifest_path).resolve() == selected:
                if matched or dataset.manifest_sha256 != digest:
                    raise ValueError("duplicate or changed endpoint manifest")
                _check_fixed(kw)
                dataset = EndpointT64View(dataset, t)
                matched.append("loader")
            super().__init__(dataset, *pos, **kw)
            if isinstance(dataset, EndpointT64View):
                # If startup fails before a prefetcher takes ownership, the
                # native worker shutdown path will never see this loader.
                def close_standalone():
                    if matched == ["loader"]:
                        self.close()

                cleanup.callback(close_standalone)

    class Dispatch(type):
        def __call__(cls, loader, device, **kw):
            if not isinstance(loader.dataset, EndpointT64View):
                return _NativePrefetcher(loader, device, **kw)
            if matched != ["loader"]:
                raise RuntimeError("unexpected endpoint prefetcher")
            pf = EndpointPrefetcher(loader, device, **kw)
            matched.append("prefetcher")

            def stop():
                if not pf._stop.is_set():
                    pf.close()
                if pf._thread.is_alive():
                    raise RuntimeError("endpoint prefetch worker did not stop")

            cleanup.callback(stop)
            return pf

        def __instancecheck__(cls, instance):
            return isinstance(instance, _NativePrefetcher)

    class Prefetcher(metaclass=Dispatch):
        __init__ = _NativePrefetcher.__init__

    def concat(batches):
        marked = [hasattr(b, "target_vanished") for b in batches]
        if any(marked) and not all(marked):
            raise ValueError("mixed endpoint and ordinary rows")
        result = tv._concat_vos_batches(batches)
        if any(marked) and len(batches) > 1:
            result.unknown_void_frames = torch.cat([b.unknown_void_frames for b in batches])
            result.target_vanished = torch.cat([b.target_vanished for b in batches])
            _veto(result)
        return result

    def resize(batch, target_hw):
        result = tv.resize_vos_batch_gpu(batch, target_hw)
        if result is not batch and hasattr(batch, "target_vanished"):
            eligible = batch.valid_frame_mask & batch.target_masks.bool().flatten(2).any(-1)
            if batch.ignore_pixel_mask is not None:
                eligible &= ~batch.ignore_pixel_mask.bool().flatten(2).all(-1)
            lost = eligible & ~result.target_masks.bool().flatten(2).any(-1)
            result.unknown_void_frames = batch.unknown_void_frames
            result.target_vanished = batch.target_vanished | lost
            _veto(result)
        return result

    return dict(DistributedVOSLoader=Loader, AsyncVOSBatchPrefetcher=Prefetcher,
                _concat_vos_batches=concat, resize_vos_batch_gpu=resize)


def _retry_vote(cleanup):
    """Preallocate a CPU control group before WS3 work, outside CUDA capture."""
    dist = torch.distributed
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return None
    group = dist.new_group(backend="gloo")

    def close():
        # train_vos normally tears down all process groups itself.
        if dist.is_initialized():
            dist.destroy_process_group(group)

    cleanup.callback(close)
    status = torch.zeros(1, dtype=torch.int32, device="cpu")

    def vote(local_status):
        status.fill_(local_status)
        dist.all_reduce(status, op=dist.ReduceOp.MAX, group=group)
        return status.item()

    return vote


def _teacher_builtins(train, cleanup, counters, options):
    from gb300_speedup_lab.walnut_h4k4_lab.g79a_ws3_selfkd_teacher_accel_sm103 import install_g83c_teacher

    original = train.__builtins__["__import__"]

    def release(ref):
        lease = ref()
        if lease is not None:
            lease.close()

    def local_import(name, globals=None, locals=None, fromlist=(), level=0):
        mod = original(name, globals, locals, fromlist, level)
        if level or name != "second_opt.vos.self_kd" or "load_self_kd_teacher" not in (fromlist or ()):
            return mod
        exports = {field: getattr(mod, field) for field in fromlist}
        load = exports["load_self_kd_teacher"]

        @wraps(load)
        def accelerated(*args, **kwargs):
            if counters:
                raise RuntimeError("unexpected additional WS3 teacher")
            handle = load(*args, **kwargs)
            try:
                lease = install_g83c_teacher(handle, **options)
                if options["policy"] != "caller":
                    lease._retry_vote = _retry_vote(cleanup)
            except BaseException:
                handle.close()
                raise
            cleanup.callback(release, weakref.ref(lease))
            counters.append(lease.stats)
            return handle

        exports["load_self_kd_teacher"] = accelerated
        return SimpleNamespace(**exports)

    return dict(train.__builtins__, __import__=local_import)


@contextmanager
def bind_g83c_train_vos(tv=None, *, endpoint_t=None, teacher_policy="off", resident_hw_t=None,
                        compile_vision=None):
    """Yield a private train_vos(args) entry. Shared PR-2K bindings stay untouched."""
    if tv is None:
        from second_opt.vos import train_vos as tv
    if teacher_policy not in ("off", "single", "resident", "caller"):
        raise ValueError("invalid teacher_policy")
    if endpoint_t is not None and _integer(endpoint_t) not in (24, 32):
        raise ValueError("endpoint_t must be 24 or 32")
    if (teacher_policy == "resident") != (resident_hw_t is not None):
        raise ValueError("resident_hw_t is required for resident only")
    if compile_vision is not None and type(compile_vision) is not bool:
        raise TypeError("compile_vision must be bool or None")
    if teacher_policy == "off" and endpoint_t is None:
        yield tv.train_vos
        return

    @wraps(tv.train_vos)
    def run(args):
        with ExitStack() as cleanup:
            matched, counters = [], []
            bindings = {}
            if endpoint_t is not None:
                bindings.update(_endpoint_bindings(tv, args, endpoint_t, cleanup, matched))
            if teacher_policy != "off":
                options = dict(policy=teacher_policy, resident_hw_t=resident_hw_t,
                               compile_vision=True if compile_vision is None else compile_vision)
                bindings["__builtins__"] = _teacher_builtins(tv.train_vos, cleanup, counters, options)
            result = _bind(tv.train_vos, **bindings)(args)
            if endpoint_t is not None and matched != ["loader", "prefetcher"]:
                raise RuntimeError("requested endpoint training loader did not run")
            if teacher_policy != "off":
                if (not counters or counters[0]["eager_fallbacks"]
                        or not (counters[0]["replays"] or counters[0]["accelerated_eager"])):
                    raise RuntimeError("requested WS3 acceleration was inactive or used native fallback")
            return result

    yield run
