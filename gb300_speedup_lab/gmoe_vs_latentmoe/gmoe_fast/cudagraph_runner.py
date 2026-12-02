"""Pillars 3 & 4: Static-Shape CUDAGraph Capture (Regional & Full-Step), Regional torch.compile, & Roofline Packing.

Design (incorporating #1197 / #1199 / #1545 / #1549 / #1714 / #1716 directives):
1. **Regional CUDAGraph (``RegionalGMoECUDAGraph``):**
   Captures GMoE forward+backward (or standalone inference forward) into static ``torch.cuda.CUDAGraph``s
   with pre-allocated static I/O buffers while keeping dynamic guards (e.g., Stage-2 ``isfinite(grad_norm)``
   skip & dynamic LR scheduling) and outer autograd ``.grad`` accumulation OUTSIDE the graph!
2. **Full-Step Static-Shape Training CUDAGraph (``StaticGMoETrainGraph``):**
   Captures the complete T128 training step (``fwd + bwd + FusedExpertAdamW + FusedBiasUpdate``, with
   ``zero_grad_in_step=True`` and static device ``lr_buf``) into ONE static ``torch.cuda.CUDAGraph``,
   preserving exact Step-0 initial model/optimizer/bias state across warmup+capture and verified zero host
   syncs under ``torch.cuda.set_sync_debug_mode("error")``!
3. **Static-Shape Inference CUDAGraph (``StaticGMoEInferGraph``):**
   Captures T128 prefill/decode AND CorrGDN2-128M video single-frame (512^2/640^2/1080p) forwards cleanly
   with side-stream fork/join support and zero per-replay Python overhead.
4. **Regional ``torch.compile`` (``compile_backbone_regional``):**
   Compiles backbone attention/RMSNorm/head ``forward`` methods in-place without wrapping submodules in
   ``OptimizedModule`` (zero ``_orig_mod.`` ``state_dict()`` key pollution!).
5. **Pillar 4 Roofline & Batch/Microbatch Packing (``compute_gmoe_roofline_schedule``, ``pack_video_frames_for_tcgen05``):**
   Computes exact ``math.ceil`` tile counts, optimal ``BM``, microbatch token packing for Blackwell ``tcgen05``
   M-tile saturation, and ``GMoE-FS M=32`` L2-resident working-set budgets.
"""
from __future__ import annotations

import contextlib
import copy
import math
import sys
import threading
import types
import weakref
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn

from .fast_gmoe_module import mark_bf16_shadow_fresh
from .fused_expert_opt import FusedBiasUpdate, FusedExpertAdamW


def _cuda_device_ctx(dev: torch.device | None):
    if dev is not None and dev.type == "cuda" and torch.cuda.is_available():
        idx = 0 if dev.index is None else int(dev.index)
        if 0 <= idx < int(torch.cuda.device_count()):
            return torch.cuda.device(dev)
    return contextlib.nullcontext()


def _is_fake_tensor(t: Any) -> bool:
    if not isinstance(t, torch.Tensor):
        return False
    try:
        return bool(torch._subclasses.fake_tensor.is_fake(t))
    except Exception:
        return False


def _safe_version(t: torch.Tensor) -> int:
    return -1 if t.is_inference() else int(t._version)


def _storage_id(t: torch.Tensor) -> int:
    if _is_fake_tensor(t) or getattr(t, "is_meta", False):
        return id(t)
    try:
        st = t.untyped_storage()
        return int(getattr(st, "_cdata", 0) or st.data_ptr())
    except Exception:
        return int(t.data_ptr())


def _has_live_ag_shadow(p: nn.Parameter) -> bool:
    if p.is_inference() or not bool(getattr(p, "_gmoe_shadow_from_ag", False)):
        return False
    sh = getattr(p, "_gmoe_bf16_shadow", None)
    return (
        isinstance(sh, torch.Tensor)
        and sh.device == p.device
        and tuple(sh.shape) == tuple(p.shape)
        and getattr(p, "_gmoe_bf16_shadow_ver", -1) == int(p._version)
    )


def _ag_shadow_sig(p: nn.Parameter) -> tuple[int, tuple[int, ...], tuple[int, ...], torch.dtype] | None:
    if not _has_live_ag_shadow(p):
        return None
    sh = p._gmoe_bf16_shadow  # type: ignore[attr-defined]
    ptr = id(sh) if (_is_fake_tensor(sh) or getattr(sh, "is_meta", False)) else int(sh.data_ptr())
    return (ptr, tuple(sh.shape), tuple(sh.stride()), sh.dtype)


def _wait_cross_stream(
    cur_stream: torch.cuda.Stream,
    ev: torch.cuda.Event,
    last_stream_id: int | None,
) -> None:
    if last_stream_id is not None and cur_stream.cuda_stream != last_stream_id:
        cur_stream.wait_event(ev)


def _record_stream_fence(cur_stream: torch.cuda.Stream, ev: torch.cuda.Event) -> int:
    ev.record(cur_stream)
    return int(cur_stream.cuda_stream)


class _TapeLeaseGuard:
    __slots__ = ("__weakref__",)


class _RegionalTapeState:
    """Shared atomic lease & cross-stream fence state (safe across threads and ``copy.copy(runner)``; #1901 [P1-6b])."""

    def __init__(self, dev: torch.device):
        self.lock = threading.Lock()
        self.in_use: bool = False
        self.next_tape_id: int = 0
        self.active_tape_id: int = -1
        with torch.cuda.device(dev):
            self.infer_replay_event = torch.cuda.Event(enable_timing=False)
            self.grad_replay_event = torch.cuda.Event(enable_timing=False)
        self.last_infer_stream_id: int | None = None
        self.last_grad_stream_id: int | None = None
        self.active_y_ref: weakref.ReferenceType[torch.Tensor] | None = None
        self.last_sent_storage_ref: weakref.ReferenceType[Any] | None = None


def _release_tape_slot_weak(
    state_ref: weakref.ReferenceType[_RegionalTapeState],
    tape_id: int,
) -> None:
    st = state_ref()
    if st is None:
        return
    with st.lock:
        if st.active_tape_id == tape_id:
            st.in_use = False


def _is_checkpoint_hook_fn(fn: Any) -> bool:
    if fn is None:
        return False
    mod = str(getattr(fn, "__module__", "") or "")
    qname = str(getattr(fn, "__qualname__", "") or "")
    if mod.startswith("torch.utils.checkpoint"):
        return True
    if "_checkpoint_hook" in qname or "_CheckpointFrame" in qname:
        return True
    self_obj = getattr(fn, "__self__", None)
    if self_obj is not None:
        smod = str(getattr(type(self_obj), "__module__", "") or "")
        if smod.startswith("torch.utils.checkpoint"):
            return True
    return False


def _is_in_nonreentrant_checkpoint() -> bool:
    """Detect outer non-reentrant ``torch.utils.checkpoint`` / SAC scopes BEFORE leasing static graph tape (#1901 [P1-6b])."""
    try:
        from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

        for mode in _get_current_dispatch_mode_stack():
            t_mod = str(getattr(type(mode), "__module__", "") or "")
            t_name = str(getattr(type(mode), "__name__", "") or "")
            if t_mod.startswith("torch.utils.checkpoint") or "Checkpoint" in t_name:
                return True
    except Exception:
        pass

    ag_c = getattr(torch._C, "_autograd", None)
    if ag_c is not None and hasattr(ag_c, "_top_saved_tensors_default_hooks"):
        popped: list[tuple[Any, Any]] = []
        found = False
        try:
            while True:
                top_h = ag_c._top_saved_tensors_default_hooks(True)
                if top_h is None or top_h == (None, None):
                    break
                popped.append(top_h)
                ag_c._pop_saved_tensors_default_hooks()
                if _is_checkpoint_hook_fn(top_h[0]) or _is_checkpoint_hook_fn(top_h[1]):
                    found = True
                    break
        except RuntimeError:
            pass
        finally:
            for pk_h, upk_h in reversed(popped):
                ag_c._push_saved_tensors_default_hooks(pk_h, upk_h)
        if found:
            return True
    return False

_COUNT_LAST_ATTRS: tuple[str, ...] = (
    "last_counts",
    "last_frame_counts",
    "last_bg_frame_counts",
    "last_fg_frame_counts",
    "last_eligible_counts",
)
_COUNT_PENDING_ATTRS: tuple[str, ...] = (
    "_pending_counts",
    "_pending_frame_counts",
    "_pending_fg_frame_counts",
    "_pending_eligible_counts",
)


def _extract_modules_from_callable(fn: Any) -> list[nn.Module]:
    """Discover ``nn.Module`` instances referenced directly, via bound ``__self__``, or via closure cells."""
    found: list[nn.Module] = []
    seen: set[int] = set()

    def _add(obj: Any) -> None:
        if isinstance(obj, nn.Module) and id(obj) not in seen:
            seen.add(id(obj))
            found.append(obj)

    _add(fn)
    _add(getattr(fn, "__self__", None))
    closure = getattr(fn, "__closure__", None)
    if closure:
        for cell in closure:
            try:
                val = cell.cell_contents
            except ValueError:
                continue
            _add(val)
    return found


def _iter_unique_submodules(roots: Sequence[nn.Module]) -> list[nn.Module]:
    out: list[nn.Module] = []
    seen: set[int] = set()

    def _rec(m: Any) -> None:
        if not isinstance(m, nn.Module) or id(m) in seen:
            return
        seen.add(id(m))
        out.append(m)
        mods = getattr(m, "_modules", None)
        if isinstance(mods, dict):
            for child in mods.values():
                if child is not None:
                    _rec(child)

    for root in roots:
        _rec(root)
    return out


def _iter_unique_parameters(roots: Sequence[nn.Module]) -> list[nn.Parameter]:
    out: list[nn.Parameter] = []
    seen: set[int] = set()
    for sub in _iter_unique_submodules(roots):
        params = getattr(sub, "_parameters", None)
        if isinstance(params, dict):
            for p in params.values():
                if isinstance(p, nn.Parameter) and id(p) not in seen:
                    seen.add(id(p))
                    out.append(p)
    return out


def _iter_unique_buffers(roots: Sequence[nn.Module]) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    seen: set[int] = set()
    for sub in _iter_unique_submodules(roots):
        bufs = getattr(sub, "_buffers", None)
        if isinstance(bufs, dict):
            for b in bufs.values():
                if isinstance(b, torch.Tensor) and id(b) not in seen:
                    seen.add(id(b))
                    out.append(b)
    return out


_PLAIN_BIAS_ATTRS: tuple[str, ...] = ("route_bias", "frame_route_bias", "fg_frame_route_bias")


def _snapshot_modules_for_capture(roots: Sequence[nn.Module]) -> dict[str, Any]:
    subs = _iter_unique_submodules(roots)
    params = _iter_unique_parameters(roots)
    bufs = _iter_unique_buffers(roots)
    saved_training = [(sub, bool(sub.training)) for sub in subs]
    saved_buffer_dicts = [
        (sub, dict(sub._buffers))
        for sub in subs
        if isinstance(getattr(sub, "_buffers", None), dict)
    ]
    saved_buffers = [(b, b.detach().clone()) for b in bufs]
    saved_plain_biases: list[tuple[nn.Module, str, torch.Tensor, torch.Tensor]] = []
    for sub in subs:
        for bname in _PLAIN_BIAS_ATTRS:
            if bname in sub.__dict__:
                bt = sub.__dict__[bname]
                if isinstance(bt, torch.Tensor):
                    saved_plain_biases.append((sub, bname, bt, bt.detach().clone()))
    saved_grads = [
        (p, p.grad, None if p.grad is None else p.grad.detach().clone())
        for p in params
    ]
    saved_sub_counts: list[dict[str, Any]] = []
    for sub in subs:
        has_any = (
            any(hasattr(sub, a) for a in _COUNT_LAST_ATTRS)
            or any(a in sub.__dict__ for a in _COUNT_PENDING_ATTRS)
            or hasattr(sub, "aux_loss")
            or "_gmoe_counts_buf" in sub.__dict__
        )
        if not has_any:
            continue
        entry: dict[str, Any] = {
            "sub": sub,
            "had_cbuf": "_gmoe_counts_buf" in sub.__dict__,
            "cbuf_val": (
                sub._gmoe_counts_buf.detach().clone()  # type: ignore[attr-defined]
                if isinstance(getattr(sub, "_gmoe_counts_buf", None), torch.Tensor)
                else None
            ),
            "had_last_real": "last_real_counts" in sub.__dict__,
            "last_real_val": (
                sub.last_real_counts.detach().clone()  # type: ignore[attr-defined]
                if isinstance(getattr(sub, "last_real_counts", None), torch.Tensor)
                else getattr(sub, "last_real_counts", None)
            ),
            "had_aux": "aux_loss" in sub.__dict__,
            "aux_val": getattr(sub, "aux_loss", None),
            "last": {},
            "pending": {},
        }
        for a in _COUNT_LAST_ATTRS:
            if hasattr(sub, a):
                v = getattr(sub, a)
                entry["last"][a] = v.detach().clone() if isinstance(v, torch.Tensor) else v
        for pa in _COUNT_PENDING_ATTRS:
            if pa in sub.__dict__:
                pv = sub.__dict__[pa]
                entry["pending"][pa] = pv.detach().clone() if isinstance(pv, torch.Tensor) else pv
        saved_sub_counts.append(entry)
    return {
        "training": saved_training,
        "buffer_dicts": saved_buffer_dicts,
        "buffers": saved_buffers,
        "plain_biases": saved_plain_biases,
        "grads": saved_grads,
        "sub_counts": saved_sub_counts,
    }


def _restore_modules_after_capture(
    snap: dict[str, Any],
    *,
    keep_persistent_grads: bool = False,
    on_error: bool = False,
) -> None:
    with torch.inference_mode(False), torch.no_grad():
        for sub, tr_val in snap["training"]:
            sub.training = tr_val
        if on_error:
            for sub, orig_bd in snap.get("buffer_dicts", ()):
                cur_bd = getattr(sub, "_buffers", None)
                if isinstance(cur_bd, dict):
                    same_bd = (
                        tuple(cur_bd.keys()) == tuple(orig_bd.keys())
                        and all(cur_bd[k] is orig_bd[k] for k in orig_bd)
                    )
                    if not same_bd:
                        cur_bd.clear()
                        cur_bd.update(orig_bd)
        for b, b_val in snap["buffers"]:
            if (
                not b.is_inference()
                and b.shape == b_val.shape
                and b.dtype == b_val.dtype
                and b.device == b_val.device
                and not torch.equal(b.data, b_val)
            ):
                b.data.copy_(b_val)
        for sub, bname, orig_bt, orig_bval in snap.get("plain_biases", ()):
            if on_error or sub.__dict__.get(bname) is orig_bt:
                sub.__dict__[bname] = orig_bt
            if (
                not orig_bt.is_inference()
                and orig_bt.shape == orig_bval.shape
                and orig_bt.dtype == orig_bval.dtype
                and orig_bt.device == orig_bval.device
                and not torch.equal(orig_bt.data, orig_bval)
            ):
                orig_bt.data.copy_(orig_bval)
        for g_entry in snap["grads"]:
            if len(g_entry) == 3:
                p, orig_g, g_val = g_entry
            else:
                p, g_val = g_entry
                orig_g = None
            if g_val is None:
                if keep_persistent_grads and not on_error:
                    if p.grad is not None:
                        p.grad.zero_()
                else:
                    p.grad = None
            elif (
                on_error
                and isinstance(orig_g, torch.Tensor)
                and not orig_g.is_inference()
                and orig_g.shape == g_val.shape
                and orig_g.dtype == g_val.dtype
                and orig_g.device == g_val.device
            ):
                orig_g.copy_(g_val)
                p.grad = orig_g
            elif (
                p.grad is not None
                and not p.grad.is_inference()
                and p.grad.shape == g_val.shape
                and p.grad.dtype == g_val.dtype
                and p.grad.device == g_val.device
            ):
                p.grad.copy_(g_val)
            else:
                p.grad = g_val.clone()

        for entry in snap["sub_counts"]:
            sub = entry["sub"]
            if on_error and not entry["had_cbuf"]:
                if "_gmoe_counts_buf" in sub.__dict__:
                    delattr(sub, "_gmoe_counts_buf")
                cbuf = None
            else:
                cbuf = getattr(sub, "_gmoe_counts_buf", None)
                if isinstance(cbuf, torch.Tensor) and not cbuf.is_inference():
                    cbuf_v = entry["cbuf_val"]
                    if isinstance(cbuf_v, torch.Tensor) and cbuf.shape == cbuf_v.shape:
                        cbuf.copy_(cbuf_v)
                    else:
                        cbuf.zero_()

            for a, lv in entry["last"].items():
                if a == "last_counts":
                    if lv is None:
                        if isinstance(cbuf, torch.Tensor) and not cbuf.is_inference():
                            cbuf.zero_()
                        if keep_persistent_grads and not on_error and isinstance(cbuf, torch.Tensor):
                            sub.last_counts = cbuf  # type: ignore[attr-defined]
                        else:
                            sub.last_counts = None  # type: ignore[attr-defined]
                    else:
                        if (
                            isinstance(cbuf, torch.Tensor)
                            and not cbuf.is_inference()
                            and isinstance(lv, torch.Tensor)
                            and cbuf.shape == lv.shape
                        ):
                            cbuf.copy_(lv)
                            if keep_persistent_grads and not on_error:
                                sub.last_counts = cbuf  # type: ignore[attr-defined]
                            else:
                                sub.last_counts = cbuf.clone()  # type: ignore[attr-defined]
                        else:
                            sub.last_counts = lv.clone() if isinstance(lv, torch.Tensor) else lv  # type: ignore[attr-defined]
                else:
                    setattr(sub, a, lv.clone() if isinstance(lv, torch.Tensor) else lv)

            if entry["had_last_real"]:
                lrv = entry["last_real_val"]
                sub.last_real_counts = lrv.clone() if isinstance(lrv, torch.Tensor) else lrv  # type: ignore[attr-defined]
            elif "last_real_counts" in sub.__dict__:
                if on_error:
                    delattr(sub, "last_real_counts")
                else:
                    sub.last_real_counts = None  # type: ignore[attr-defined]
            for pa in _COUNT_PENDING_ATTRS:
                if pa in entry["pending"]:
                    pv = entry["pending"][pa]
                    setattr(sub, pa, pv.clone() if isinstance(pv, torch.Tensor) else pv)
                elif pa in sub.__dict__:
                    if on_error:
                        delattr(sub, pa)
                    else:
                        setattr(sub, pa, None)
            if entry["had_aux"]:
                sub.aux_loss = entry["aux_val"]  # type: ignore[attr-defined]
            elif "aux_loss" in sub.__dict__:
                if on_error:
                    delattr(sub, "aux_loss")
                else:
                    sub.aux_loss = None  # type: ignore[attr-defined]


# =============================================================================
# 1. Static-Shape Inference CUDAGraph Runner
# =============================================================================


class StaticGMoEInferGraph:
    """Captures a static-shape GMoE inference forward into a single ``torch.cuda.CUDAGraph`` (0 host syncs)."""

    def __init__(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        example_x: torch.Tensor,
        *,
        use_bf16_autocast: bool | None = None,
        warmup: int = 3,
    ):
        if not example_x.is_cuda:
            raise ValueError("StaticGMoEInferGraph requires a CUDA tensor")
        dev = example_x.device
        if use_bf16_autocast is None:
            ac_enabled = bool(torch.is_autocast_enabled("cuda"))
            ac_dtype = torch.get_autocast_dtype("cuda") if ac_enabled else torch.bfloat16
            self.use_bf16_autocast = bool(ac_enabled and ac_dtype == torch.bfloat16)
        elif bool(use_bf16_autocast):
            ac_enabled = True
            ac_dtype = torch.bfloat16
            self.use_bf16_autocast = True
        else:
            ac_enabled = False
            ac_dtype = torch.bfloat16
            self.use_bf16_autocast = False
        self._ac_enabled = ac_enabled
        self._ac_dtype = ac_dtype

        self._roots = _extract_modules_from_callable(fn)
        self._lock = threading.Lock()
        orig_stream = torch.cuda.current_stream(dev)
        snap = _snapshot_modules_for_capture(self._roots)
        ag_shadow_params = [
            (p, hasattr(p, "_gmoe_shadow_cg_active"), getattr(p, "_gmoe_shadow_cg_active", False))
            for p in _iter_unique_parameters(self._roots)
            if _has_live_ag_shadow(p)
        ]

        # #1901 [P1-6b]: Escape any ambient torch.inference_mode() so _static_x / _static_out are normal tensors
        # usable from both torch.no_grad() and torch.inference_mode()!
        with torch.cuda.device(dev), torch.inference_mode(False):
            self._static_x = example_x.detach().clone().contiguous()
            self._graph = torch.cuda.CUDAGraph()
            self._replay_event = torch.cuda.Event(enable_timing=False)
            self._last_replay_stream_id: int | None = None

            def _invoke() -> torch.Tensor:
                # #1813-6b (:283): Explicitly set enabled/dtype AND cache_enabled=False so an enclosing
                # torch.autocast context neither leaks when use_bf16_autocast=False nor bakes cached
                # leaf FP32->BF16 weight casts into the captured CUDA graph!
                with torch.autocast("cuda", enabled=ac_enabled, dtype=ac_dtype, cache_enabled=False):
                    return fn(self._static_x)

            for p, _had_cg, _prev_cg in ag_shadow_params:
                p._gmoe_shadow_cg_active = True  # type: ignore[attr-defined]
            try:
                # Warm up & capture on a device-local side stream (NEVER process-global cuda:0 default_capture_stream!)
                s = torch.cuda.Stream(device=dev)
                s.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(s), torch.no_grad():
                    for _ in range(max(1, int(warmup))):
                        _ = _invoke()
                torch.cuda.current_stream(dev).wait_stream(s)
                torch.cuda.synchronize(dev)

                s.wait_stream(torch.cuda.current_stream(dev))
                with torch.no_grad(), torch.cuda.graph(self._graph, stream=s):
                    self._static_out = _invoke()
                torch.cuda.current_stream(dev).wait_stream(s)
                torch.cuda.synchronize(dev)
                _restore_modules_after_capture(snap, keep_persistent_grads=False, on_error=False)
            except BaseException:
                try:
                    torch.cuda.synchronize(dev)
                except Exception:
                    pass
                _restore_modules_after_capture(snap, keep_persistent_grads=False, on_error=True)
                raise
            finally:
                for p, had_cg, prev_cg in ag_shadow_params:
                    if had_cg:
                        p._gmoe_shadow_cg_active = prev_cg  # type: ignore[attr-defined]
                    elif hasattr(p, "_gmoe_shadow_cg_active"):
                        delattr(p, "_gmoe_shadow_cg_active")
                torch.cuda.set_stream(orig_stream)

        self._captured_param_sigs = tuple(
            (id(p), p.data_ptr(), tuple(p.shape), tuple(p.stride()), p.dtype, _ag_shadow_sig(p))
            for p in _iter_unique_parameters(self._roots)
        )
        self._captured_buffer_sigs = tuple(
            (id(b), _storage_id(b), int(b.storage_offset()), b.data_ptr(), tuple(b.shape), tuple(b.stride()), b.dtype)
            for b in _iter_unique_buffers(self._roots)
        )
        self._captured_training_sigs = tuple(
            (id(sub), bool(sub.training)) for sub in _iter_unique_submodules(self._roots)
        )

    def _validate_captured_state(self) -> None:
        if not self._roots:
            return
        cur_params = _iter_unique_parameters(self._roots)
        if len(cur_params) != len(self._captured_param_sigs):
            raise RuntimeError("StaticGMoEInferGraph detected parameter count change after capture; re-create graph.")
        for p, (pid, ptr, shp, st, dt, ag_sig) in zip(cur_params, self._captured_param_sigs):
            if (
                id(p) != pid
                or p.data_ptr() != ptr
                or tuple(p.shape) != shp
                or tuple(p.stride()) != st
                or p.dtype != dt
                or _ag_shadow_sig(p) != ag_sig
            ):
                raise RuntimeError(
                    "StaticGMoEInferGraph detected parameter or gathered-shadow replacement/invalidation after capture; re-create graph."
                )
        cur_bufs = _iter_unique_buffers(self._roots)
        if len(cur_bufs) != len(self._captured_buffer_sigs):
            raise RuntimeError("StaticGMoEInferGraph detected buffer count change after capture; re-create graph.")
        for b, (bid, bst_id, boff, ptr, shp, st, dt) in zip(cur_bufs, self._captured_buffer_sigs):
            if (
                id(b) != bid
                or _storage_id(b) != bst_id
                or int(b.storage_offset()) != boff
                or b.data_ptr() != ptr
                or tuple(b.shape) != shp
                or tuple(b.stride()) != st
                or b.dtype != dt
            ):
                raise RuntimeError(
                    "StaticGMoEInferGraph detected buffer replacement/reallocation after capture; re-create graph."
                )
        cur_subs = _iter_unique_submodules(self._roots)
        if len(cur_subs) != len(self._captured_training_sigs):
            raise RuntimeError("StaticGMoEInferGraph detected submodule structure change after capture.")
        for sub, (sid, tr) in zip(cur_subs, self._captured_training_sigs):
            if id(sub) != sid or bool(sub.training) != tr:
                raise RuntimeError(
                    "StaticGMoEInferGraph detected train/eval mode change after capture; re-create graph."
                )

    @torch.no_grad()
    def run(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape != self._static_x.shape or x.dtype != self._static_x.dtype or x.device != self._static_x.device:
            raise ValueError(
                f"StaticGMoEInferGraph expects shape {tuple(self._static_x.shape)} dtype {self._static_x.dtype} "
                f"device {self._static_x.device}, got {tuple(x.shape)} {x.dtype} {x.device}"
            )
        self._validate_captured_state()
        dev = self._static_x.device
        with self._lock, torch.cuda.device(dev):
            cur_s = torch.cuda.current_stream(dev)
            _wait_cross_stream(cur_s, self._replay_event, self._last_replay_stream_id)
            self._static_x.copy_(x)
            self._graph.replay()
            out = self._static_out.clone()
            self._last_replay_stream_id = _record_stream_fence(cur_s, self._replay_event)
            return out

    def replay_inplace(self) -> torch.Tensor:
        """Zero-copy replay for steady-state benchmarking."""
        self._validate_captured_state()
        dev = self._static_x.device
        with self._lock, torch.cuda.device(dev):
            cur_s = torch.cuda.current_stream(dev)
            _wait_cross_stream(cur_s, self._replay_event, self._last_replay_stream_id)
            self._graph.replay()
            self._last_replay_stream_id = _record_stream_fence(cur_s, self._replay_event)
            return self._static_out


# =============================================================================
# 2. Regional CUDAGraph Wrapper (Supports Autograd Fwd+Bwd & Keeps Outer Control Flow Dynamic!)
# =============================================================================


def _accum_pending_count_inplace(sub: nn.Module, attr: str, delta: torch.Tensor) -> None:
    """Accumulate ``_pending_*`` in-place when possible so ``PackedCountsAllReducer`` preserves tensor identity (#1900-1)."""
    prev = sub.__dict__.get(attr)
    if (
        isinstance(prev, torch.Tensor)
        and not prev.is_inference()
        and prev.is_contiguous()
        and not prev.is_neg()
        and not prev.is_conj()
        and prev.dtype == torch.int64
        and prev.device == delta.device
        and tuple(prev.shape) == tuple(delta.shape)
    ):
        prev.add_(delta.to(dtype=torch.int64))
    elif isinstance(prev, torch.Tensor):
        setattr(sub, attr, prev.to(device=delta.device, dtype=torch.int64) + delta.to(dtype=torch.int64))
    else:
        setattr(sub, attr, delta.to(dtype=torch.int64).clone())


class _RegionalAutogradFnImpl(torch.autograd.Function):
    @staticmethod
    def forward(ctx, runner: "RegionalGMoECUDAGraph", x: torch.Tensor, *req_params: torch.Tensor):
        runner._check_input_and_param_ptrs(x)
        dev = runner._static_x.device
        ts = runner._tape_state
        with ts.lock, torch.cuda.device(dev):
            cur_s = torch.cuda.current_stream(dev)
            _wait_cross_stream(cur_s, ts.grad_replay_event, ts.last_grad_stream_id)
            runner._static_x_grad.copy_(x.detach())
            runner._fwd_grad_graph.replay()
            runner._republish_counts(
                runner._grad_count_slots,
                accumulate_pending=bool(runner.module.training and x.numel() > 0),
            )
            tape_id = ts.active_tape_id
            sent = torch.empty((0,), dtype=torch.uint8)
            ts.last_sent_storage_ref = weakref.ref(sent.untyped_storage())
            ctx.save_for_backward(sent)
            ctx.runner_ref = weakref.ref(runner)
            ctx.tape_id = tape_id
            ctx._fallback_box = runner._pending_fallback_box
            ctx.param_vers = tuple(_safe_version(p) for p in runner._all_params)
            ctx.buf_vers = tuple(_safe_version(b) for b in runner._all_buffers)
            y_out = runner._static_out_grad.detach().clone()
            if runner._has_diff_aux and runner._static_aux_grad is not None:
                aux_out = runner._static_aux_grad.detach().clone()
                ts.last_grad_stream_id = _record_stream_fence(cur_s, ts.grad_replay_event)
                return y_out, aux_out
            aux_zero = y_out.new_zeros((), dtype=torch.float32)
            ctx.mark_non_differentiable(aux_zero)
            ts.last_grad_stream_id = _record_stream_fence(cur_s, ts.grad_replay_event)
            return y_out, aux_zero

    @staticmethod
    def backward(ctx, dy: torch.Tensor | None, daux: torch.Tensor | None):
        # #1813-6a (:408): Materialize saved_tensors (enforcing C++ SavedVariable lifecycle / double-backward
        # checks) AND verify active tape ownership + parameter/buffer pointers/strides/versions before replaying!
        _ = ctx.saved_tensors
        runner: RegionalGMoECUDAGraph | None = ctx.runner_ref()
        if runner is None:
            raise RuntimeError(
                "RegionalGMoECUDAGraph static activation tape was already released or overwritten before backward; "
                "use retain_graph=True if running multiple backward passes."
            )
        ts = runner._tape_state
        with ts.lock:
            valid_lease = bool(ts.in_use and ts.active_tape_id == ctx.tape_id)
        if not valid_lease:
            raise RuntimeError(
                "RegionalGMoECUDAGraph static activation tape was already released or overwritten before backward; "
                "use retain_graph=True if running multiple backward passes."
            )
        try:
            runner._check_params_and_buffers_only()
            cur_param_vers = tuple(_safe_version(p) for p in runner._all_params)
            if cur_param_vers != ctx.param_vers:
                raise RuntimeError(
                    "RegionalGMoECUDAGraph detected in-place parameter modification between forward and backward "
                    "(version mismatch); backward replay aborted."
                )
            cur_buf_vers = tuple(_safe_version(b) for b in runner._all_buffers)
            if cur_buf_vers != ctx.buf_vers:
                raise RuntimeError(
                    "RegionalGMoECUDAGraph detected in-place buffer modification between forward and backward "
                    "(version mismatch); backward replay aborted."
                )
        except BaseException:
            runner._release_tape_slot(ctx.tape_id)
            raise
        dev = runner._static_x.device
        with ts.lock, torch.cuda.device(dev):
            cur_s = torch.cuda.current_stream(dev)
            _wait_cross_stream(cur_s, ts.grad_replay_event, ts.last_grad_stream_id)
            if dy is not None:
                runner._static_dy.copy_(dy.to(runner._static_dy.dtype))
            else:
                runner._static_dy.zero_()
            if runner._has_diff_aux and runner._static_daux is not None:
                if daux is not None:
                    runner._static_daux.copy_(daux.to(runner._static_daux.dtype))
                else:
                    runner._static_daux.zero_()
            runner._bwd_grad_graph.replay()
            dx = runner._static_dx.clone() if runner._static_dx is not None else None
            dparams = tuple(dp.clone() if dp is not None else None for dp in runner._static_dparams)
            ts.last_grad_stream_id = _record_stream_fence(cur_s, ts.grad_replay_event)
            return (None, dx, *dparams)


_RegionalAutogradFnImpl.__name__ = "_RegionalAutogradFn"


class _RegionalAutogradFn:
    """Non-``Function`` proxy avoiding Python 3.13 Dynamo ``LOAD_SUPER_ATTR`` crash (#1953) & standalone FakeTensor ``SIGABRT`` (#1891)."""

    @staticmethod
    def apply(runner: "RegionalGMoECUDAGraph", x: torch.Tensor, *req_params: torch.Tensor):
        if not torch.compiler.is_compiling() and (_is_fake_tensor(x) or any(_is_fake_tensor(p) for p in req_params)):
            out_ref = getattr(runner, "_static_out_grad", None)
            out_shape = tuple(out_ref.shape) if isinstance(out_ref, torch.Tensor) else tuple(x.shape)
            out_dtype = out_ref.dtype if isinstance(out_ref, torch.Tensor) else x.dtype
            aux_ref = getattr(runner, "_static_aux_grad", None)
            aux_dtype = aux_ref.dtype if isinstance(aux_ref, torch.Tensor) else torch.float32
            has_invalid_ord = (
                torch.cuda.is_initialized()
                and x.device.type == "cuda"
                and int(x.device.index or 0) >= int(torch.cuda.device_count())
            )
            if has_invalid_ord or not torch.is_grad_enabled():
                with torch.no_grad():
                    y_fk = x.detach().new_zeros(out_shape, dtype=out_dtype)
                    aux_fk = x.detach().new_zeros((), dtype=aux_dtype)
                    return y_fk, aux_fk
            z = (x.reshape(-1)[:0].sum() * 0.0).to(out_dtype)
            for p in req_params:
                if isinstance(p, torch.Tensor) and p.requires_grad:
                    z = z + (p.reshape(-1)[:0].sum() * 0.0).to(out_dtype)
            y_fk = x.new_zeros(out_shape, dtype=out_dtype) + z
            if getattr(runner, "_has_diff_aux", False):
                aux_fk = x.new_zeros((), dtype=aux_dtype) + z.to(aux_dtype)
            else:
                with torch.no_grad():
                    aux_fk = x.detach().new_zeros((), dtype=aux_dtype)
            return y_fk, aux_fk
        return _RegionalAutogradFnImpl.apply(runner, x, *req_params)


class RegionalGMoECUDAGraph:
    """Captures the MoE forward+backward region (and standalone no_grad forward) into static CUDAGraphs
    while leaving outer control flow (``isfinite(grad_norm)``, dynamic LR, ``zero_grad(set_to_none=True)``,
    microbatch grad accumulation) completely dynamic outside the graph!
    """

    def __init__(
        self,
        module: nn.Module,
        example_x: torch.Tensor,
        *,
        use_bf16_autocast: bool | None = None,
        warmup: int = 3,
        allow_backward: bool | None = None,
    ):
        if not example_x.is_cuda:
            raise ValueError("RegionalGMoECUDAGraph requires a CUDA tensor")
        self.module = module
        self._explicit_autocast = use_bf16_autocast is not None
        if use_bf16_autocast is None:
            self._ac_enabled = bool(torch.is_autocast_enabled("cuda"))
            self._ac_dtype = torch.get_autocast_dtype("cuda") if self._ac_enabled else torch.bfloat16
            self.use_bf16_autocast = bool(self._ac_enabled and self._ac_dtype == torch.bfloat16)
        elif bool(use_bf16_autocast):
            self._ac_enabled = True
            self._ac_dtype = torch.bfloat16
            self.use_bf16_autocast = True
        else:
            self._ac_enabled = False
            self._ac_dtype = torch.bfloat16
            self.use_bf16_autocast = False

        all_params = tuple(_iter_unique_parameters([module]))
        all_buffers = tuple(_iter_unique_buffers([module]))
        self._all_params = all_params
        self._all_buffers = all_buffers
        self._captured_param_sigs: tuple[tuple[int, int, tuple[int, ...], tuple[int, ...], torch.dtype, bool, Any], ...] = tuple(
            (id(p), p.data_ptr(), tuple(p.shape), tuple(p.stride()), p.dtype, bool(p.requires_grad), _ag_shadow_sig(p))
            for p in all_params
        )
        self._captured_buffer_sigs: tuple[tuple[int, int, int, int, tuple[int, ...], tuple[int, ...], torch.dtype], ...] = tuple(
            (id(b), _storage_id(b), int(b.storage_offset()), b.data_ptr(), tuple(b.shape), tuple(b.stride()), b.dtype)
            for b in all_buffers
        )
        self._captured_mode_sigs = self._snapshot_mode_sigs(module, include_ambient_ac=not self._explicit_autocast)
        self._req_params: tuple[nn.Parameter, ...] = tuple(p for p in all_params if p.requires_grad)
        if allow_backward is None:
            self.allow_backward = bool(
                torch.is_grad_enabled() and (example_x.requires_grad or len(self._req_params) > 0)
            )
        else:
            self.allow_backward = bool(allow_backward)

        with torch.cuda.device(example_x.device), torch.inference_mode(False):
            self._static_x = example_x.detach().clone().contiguous()
            self._infer_graph = torch.cuda.CUDAGraph()
            self._tape_state = _RegionalTapeState(example_x.device)
        self._fwd_grad_graph: torch.cuda.CUDAGraph | None = None
        self._bwd_grad_graph: torch.cuda.CUDAGraph | None = None
        self._static_x_grad: torch.Tensor | None = None
        self._static_out_grad: torch.Tensor | None = None
        self._static_aux_grad: torch.Tensor | None = None
        self._static_dy: torch.Tensor | None = None
        self._static_daux: torch.Tensor | None = None
        self._static_dx: torch.Tensor | None = None
        self._static_dparams: tuple[torch.Tensor | None, ...] = ()
        self._has_diff_aux = False
        self._keepalive_tape: Any = None
        self._pending_fallback_box: list[Any] | None = None
        self._infer_count_slots: list[tuple[nn.Module, dict[str, torch.Tensor]]] = []
        self._grad_count_slots: list[tuple[nn.Module, dict[str, torch.Tensor]]] = []
        self._capture(max(1, int(warmup)))

    @property
    def _grad_tape_in_use(self) -> bool:
        return bool(self._tape_state.in_use)

    @_grad_tape_in_use.setter
    def _grad_tape_in_use(self, val: bool) -> None:
        with self._tape_state.lock:
            self._tape_state.in_use = bool(val)

    @property
    def _active_tape_id(self) -> int:
        return int(self._tape_state.active_tape_id)

    def _release_tape_slot(self, tape_id: int) -> None:
        with self._tape_state.lock:
            if self._tape_state.active_tape_id == tape_id:
                self._tape_state.in_use = False

    @staticmethod
    def _tensor_ctx_sig(t: Any) -> Any:
        if t is None:
            return None
        if isinstance(t, torch.Tensor):
            if t.is_inference():
                # #1819 #2: Inference tensors do not track _version; return a unique token so _mode_matches_capture()
                # falls back to eager instead of crashing or replaying stale captured frame masks/cues!
                return object()
            return (t.data_ptr(), int(t._version), tuple(t.shape), tuple(t.stride()), t.dtype, t.device)
        return id(t)

    @classmethod
    def _snapshot_mode_sigs(cls, root: nn.Module, *, include_ambient_ac: bool = False) -> tuple[Any, ...]:
        ac_sig = (
            (bool(torch.is_autocast_enabled("cuda")), torch.get_autocast_dtype("cuda"))
            if include_ambient_ac and bool(torch.is_autocast_enabled("cuda"))
            else (False, None)
        )
        sub_sigs = tuple(
            (
                id(sub),
                bool(sub.training),
                getattr(sub, "_ctx_num_frames", None),
                getattr(sub, "_ctx_num_prefix", 0),
                cls._tensor_ctx_sig(getattr(sub, "_ctx_prompt_cue", None)),
                cls._tensor_ctx_sig(getattr(sub, "_ctx_valid_frame_mask", None)),
            )
            for sub in _iter_unique_submodules([root])
        )
        ag_sigs = tuple(_ag_shadow_sig(p) for p in _iter_unique_parameters([root]))
        return (ac_sig, sub_sigs, ag_sigs)

    def _mode_matches_capture(self) -> bool:
        return (
            self._snapshot_mode_sigs(self.module, include_ambient_ac=not self._explicit_autocast)
            == self._captured_mode_sigs
        )

    @staticmethod
    def _collect_count_slots(root: nn.Module) -> list[tuple[nn.Module, dict[str, torch.Tensor]]]:
        slots: list[tuple[nn.Module, dict[str, torch.Tensor]]] = []
        for sub in _iter_unique_submodules([root]):
            captured: dict[str, torch.Tensor] = {}
            for attr in _COUNT_LAST_ATTRS:
                val = getattr(sub, attr, None)
                if isinstance(val, torch.Tensor) and val.is_cuda:
                    captured[attr] = val
            if captured:
                slots.append((sub, captured))
        return slots

    @staticmethod
    def _republish_counts(
        slots: list[tuple[nn.Module, dict[str, torch.Tensor]]],
        *,
        accumulate_pending: bool,
    ) -> None:
        with torch.no_grad():
            for sub, cap_dict in slots:
                clones: dict[str, torch.Tensor] = {}
                for attr, t_static in cap_dict.items():
                    c_copy = t_static.detach().clone()
                    clones[attr] = c_copy
                    setattr(sub, attr, c_copy)
                if "last_counts" in clones and hasattr(sub, "last_real_counts"):
                    c_tok = clones["last_counts"]
                    n_real = getattr(sub, "n_real", None)
                    if n_real is not None and c_tok.shape[-1] > int(n_real):
                        sub.last_real_counts = c_tok[..., : int(n_real)].clone()  # type: ignore[attr-defined]
                    else:
                        sub.last_real_counts = c_tok  # type: ignore[attr-defined]

                # #1813-6b (:546, 1153) + #1900-1: Accumulate pending counts IN-PLACE via .add_() when possible!
                if accumulate_pending and bool(sub.training):
                    if "last_counts" in clones and "_pending_counts" in sub.__dict__:
                        _accum_pending_count_inplace(sub, "_pending_counts", clones["last_counts"])
                    if "_pending_frame_counts" in sub.__dict__:
                        fc_use = clones.get("last_bg_frame_counts", clones.get("last_frame_counts"))
                        if fc_use is not None:
                            _accum_pending_count_inplace(sub, "_pending_frame_counts", fc_use)
                    if "last_fg_frame_counts" in clones and "_pending_fg_frame_counts" in sub.__dict__:
                        _accum_pending_count_inplace(sub, "_pending_fg_frame_counts", clones["last_fg_frame_counts"])
                    if "last_eligible_counts" in clones and "_pending_eligible_counts" in sub.__dict__:
                        _accum_pending_count_inplace(sub, "_pending_eligible_counts", clones["last_eligible_counts"])

    def _run_module_on(self, inp: torch.Tensor, *, for_capture: bool = False) -> torch.Tensor:
        if self._explicit_autocast or for_capture:
            with torch.autocast(
                "cuda",
                enabled=self._ac_enabled,
                dtype=self._ac_dtype,
                cache_enabled=False,
            ):
                return self.module(inp)
        return self.module(inp)

    def _check_params_and_buffers_only(self, *, check_ag_shadow: bool = False) -> None:
        cur_params = tuple(_iter_unique_parameters([self.module]))
        if len(cur_params) != len(self._captured_param_sigs):
            raise RuntimeError(
                "RegionalGMoECUDAGraph detected parameter count change after capture; re-create wrapper."
            )
        for p, (pid, ptr, shp, st, dt, req, ag_sig) in zip(cur_params, self._captured_param_sigs):
            if (
                id(p) != pid
                or p.data_ptr() != ptr
                or tuple(p.shape) != shp
                or tuple(p.stride()) != st
                or p.dtype != dt
                or bool(p.requires_grad) != req
                or (check_ag_shadow and _ag_shadow_sig(p) != ag_sig)
            ):
                raise RuntimeError(
                    "RegionalGMoECUDAGraph detected parameter or gathered-shadow replacement/reallocation after capture; re-create wrapper."
                )
        # #1813-6b (:599): Use id()-deduped walker instead of self.module.buffers() (safe when __hash__ = None!)
        cur_bufs = tuple(_iter_unique_buffers([self.module]))
        if len(cur_bufs) != len(self._captured_buffer_sigs):
            raise RuntimeError(
                "RegionalGMoECUDAGraph detected buffer count change after capture; re-create wrapper."
            )
        for b, (bid, bst_id, boff, ptr, shp, st, dt) in zip(cur_bufs, self._captured_buffer_sigs):
            if (
                id(b) != bid
                or _storage_id(b) != bst_id
                or int(b.storage_offset()) != boff
                or b.data_ptr() != ptr
                or tuple(b.shape) != shp
                or tuple(b.stride()) != st
                or b.dtype != dt
            ):
                raise RuntimeError(
                    "RegionalGMoECUDAGraph detected buffer replacement/reallocation after capture; re-create wrapper."
                )

    def _check_input_and_param_ptrs(self, x: torch.Tensor) -> None:
        if x.shape != self._static_x.shape or x.dtype != self._static_x.dtype or x.device != self._static_x.device:
            raise ValueError(
                f"RegionalGMoECUDAGraph expects shape {tuple(self._static_x.shape)} dtype {self._static_x.dtype} "
                f"device {self._static_x.device}, got {tuple(x.shape)} {x.dtype} {x.device}"
            )
        self._check_params_and_buffers_only(check_ag_shadow=False)

    @staticmethod
    def _extract_saved_storages(roots: Sequence[torch.Tensor]) -> list[Any]:
        """Extract untyped storages of outputs & saved autograd tensors so ``pool_fwd`` stays pinned
        without keeping capture-stream ``AccumulateGrad`` nodes attached to leaf parameters!"""
        storages: list[Any] = []
        seen_st: set[int] = set()
        seen_fn: set[int] = set()

        def _add_tensor(t: Any) -> None:
            if isinstance(t, torch.Tensor):
                try:
                    st = t.untyped_storage()
                    if id(st) not in seen_st:
                        seen_st.add(id(st))
                        storages.append(st)
                except Exception:
                    pass
            elif isinstance(t, (tuple, list)):
                for item in t:
                    _add_tensor(item)

        stack: list[Any] = []
        for r in roots:
            _add_tensor(r)
            if r.grad_fn is not None:
                stack.append(r.grad_fn)
        while stack:
            fn = stack.pop()
            if fn is None or id(fn) in seen_fn:
                continue
            seen_fn.add(id(fn))
            for attr in dir(fn):
                if attr.startswith("_saved_"):
                    try:
                        _add_tensor(getattr(fn, attr))
                    except Exception:
                        pass
            for nxt, _ in getattr(fn, "next_functions", ()):
                if nxt is not None and id(nxt) not in seen_fn:
                    stack.append(nxt)
        return storages

    def _capture(self, warmup: int) -> None:
        dev = self._static_x.device
        orig_stream = torch.cuda.current_stream(dev)
        snap = _snapshot_modules_for_capture([self.module])
        ag_shadow_params = [
            (p, hasattr(p, "_gmoe_shadow_cg_active"), getattr(p, "_gmoe_shadow_cg_active", False))
            for p in self._all_params
            if _has_live_ag_shadow(p)
        ]

        with torch.cuda.device(dev), torch.inference_mode(False):
            for p, _had_cg, _prev_cg in ag_shadow_params:
                p._gmoe_shadow_cg_active = True  # type: ignore[attr-defined]
            try:
                # 1. Capture inference / no_grad graph on device-local side stream s (#1813-6b :667)
                s = torch.cuda.Stream(device=dev)
                s.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(s), torch.no_grad():
                    for _ in range(warmup):
                        _ = self._run_module_on(self._static_x, for_capture=True)
                torch.cuda.current_stream(dev).wait_stream(s)
                torch.cuda.synchronize(dev)

                s.wait_stream(torch.cuda.current_stream(dev))
                with torch.no_grad(), torch.cuda.graph(self._infer_graph, stream=s):
                    self._static_out = self._run_module_on(self._static_x, for_capture=True)
                torch.cuda.current_stream(dev).wait_stream(s)
                torch.cuda.synchronize(dev)
                self._infer_count_slots = self._collect_count_slots(self.module)

                # 2. Capture training forward + backward graphs (disjoint pools so bwd scratch never aliases fwd saved_tensors!)
                if self.allow_backward:
                    self._static_x_grad = self._static_x.detach().clone().contiguous().requires_grad_(True)
                    # #1716 #4: Fence side stream AFTER populating _static_x_grad on current_stream!
                    s.wait_stream(torch.cuda.current_stream(dev))
                    with torch.cuda.stream(s), torch.enable_grad():
                        for _ in range(warmup):
                            y_w = self._run_module_on(self._static_x_grad, for_capture=True)
                            aux_w = getattr(self.module, "aux_loss", None)
                            outs_w = (
                                (y_w, aux_w)
                                if (isinstance(aux_w, torch.Tensor) and aux_w.requires_grad)
                                else (y_w,)
                            )
                            gs_w = (
                                torch.ones_like(y_w),
                                *((torch.ones_like(aux_w),) if len(outs_w) == 2 else ()),
                            )
                            _ = torch.autograd.grad(
                                outs_w,
                                (self._static_x_grad, *self._req_params),
                                grad_outputs=gs_w,
                                allow_unused=True,
                            )
                    torch.cuda.current_stream(dev).wait_stream(s)
                    torch.cuda.synchronize(dev)

                    pool_fwd = torch.cuda.graph_pool_handle()
                    pool_bwd = torch.cuda.graph_pool_handle()
                    self._fwd_grad_graph = torch.cuda.CUDAGraph()
                    self._bwd_grad_graph = torch.cuda.CUDAGraph()

                    s.wait_stream(torch.cuda.current_stream(dev))
                    with torch.enable_grad(), torch.cuda.graph(self._fwd_grad_graph, pool=pool_fwd, stream=s):
                        self._static_out_grad = self._run_module_on(self._static_x_grad, for_capture=True)
                        aux_c = getattr(self.module, "aux_loss", None)
                        if isinstance(aux_c, torch.Tensor) and aux_c.requires_grad:
                            self._has_diff_aux = True
                            self._static_aux_grad = aux_c
                        else:
                            self._has_diff_aux = False
                            self._static_aux_grad = None
                    torch.cuda.current_stream(dev).wait_stream(s)
                    torch.cuda.synchronize(dev)
                    self._grad_count_slots = self._collect_count_slots(self.module)

                    assert self._static_out_grad is not None
                    self._static_dy = torch.zeros_like(self._static_out_grad)
                    if self._has_diff_aux and self._static_aux_grad is not None:
                        self._static_daux = torch.zeros_like(self._static_aux_grad)
                        fwd_outs: tuple[torch.Tensor, ...] = (self._static_out_grad, self._static_aux_grad)
                        grad_outs: tuple[torch.Tensor, ...] = (self._static_dy, self._static_daux)
                    else:
                        self._static_daux = None
                        fwd_outs = (self._static_out_grad,)
                        grad_outs = (self._static_dy,)

                    # Capture backward graph while fwd_outs autograd tape is live, then retain ONLY raw storages
                    # (detaching fwd_outs/sub.aux_loss so capture-stream AccumulateGrad nodes are released!)
                    s.wait_stream(torch.cuda.current_stream(dev))
                    with torch.cuda.graph(self._bwd_grad_graph, pool=pool_bwd, stream=s):
                        grads = torch.autograd.grad(
                            fwd_outs,
                            (self._static_x_grad, *self._req_params),
                            grad_outputs=grad_outs,
                            retain_graph=True,
                            allow_unused=True,
                        )
                    torch.cuda.current_stream(dev).wait_stream(s)
                    torch.cuda.synchronize(dev)
                    self._keepalive_tape = (pool_fwd, pool_bwd, self._extract_saved_storages(fwd_outs))
                    self._static_out_grad = self._static_out_grad.detach()
                    if self._static_aux_grad is not None:
                        self._static_aux_grad = self._static_aux_grad.detach()
                    for sub in _iter_unique_submodules([self.module]):
                        if isinstance(getattr(sub, "aux_loss", None), torch.Tensor):
                            sub.aux_loss = None  # type: ignore[attr-defined]
                    del fwd_outs
                    self._static_dx = grads[0]
                    self._static_dparams = grads[1:]

                _restore_modules_after_capture(snap, keep_persistent_grads=False, on_error=False)
            except BaseException:
                try:
                    torch.cuda.synchronize(dev)
                except Exception:
                    pass
                _restore_modules_after_capture(snap, keep_persistent_grads=False, on_error=True)
                raise
            finally:
                for p, had_cg, prev_cg in ag_shadow_params:
                    if had_cg:
                        p._gmoe_shadow_cg_active = prev_cg  # type: ignore[attr-defined]
                    elif hasattr(p, "_gmoe_shadow_cg_active"):
                        delattr(p, "_gmoe_shadow_cg_active")
                torch.cuda.set_stream(orig_stream)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if torch.compiler.is_compiling() or _is_fake_tensor(x):
            if x.shape != self._static_x.shape or x.dtype != self._static_x.dtype or x.device != self._static_x.device:
                raise ValueError(
                    f"RegionalGMoECUDAGraph expects shape {tuple(self._static_x.shape)} dtype {self._static_x.dtype} "
                    f"device {self._static_x.device}, got {tuple(x.shape)} {x.dtype} {x.device}"
                )
            return self._run_module_on(x)
        self._check_input_and_param_ptrs(x)
        # #1635 #7b: Even when module.eval() is active with detached x, trainable parameters STILL need grad!
        need_grad = torch.is_grad_enabled() and (x.requires_grad or len(self._req_params) > 0)
        if need_grad and (not self.allow_backward or self._fwd_grad_graph is None or self._bwd_grad_graph is None):
            raise RuntimeError(
                "RegionalGMoECUDAGraph was captured with allow_backward=False, but called with grad enabled! "
                "Pass allow_backward=True (or construct with grad enabled) at initialization."
            )
        # #1716 #4: If train/eval mode, ambient autocast, gathered shadow, or dynamic frame context changed, run eager!
        if not self._mode_matches_capture():
            return self._run_module_on(x)
        if need_grad:
            # #1901 [P1-6b]: Inside non-reentrant checkpoint(use_reentrant=False) / SAC, run eager on BOTH forward
            # and backward recompute so saved-tensor counts/metadata stay 100% identical without touching tape lease!
            if _is_in_nonreentrant_checkpoint():
                return self._run_module_on(x)

            ts = self._tape_state
            with ts.lock:
                if ts.in_use and (ts.active_y_ref is None or ts.active_y_ref() is None):
                    if hasattr(self.module, "aux_loss"):
                        self.module.aux_loss = None
                if ts.in_use:
                    leased = False
                    tape_id = -1
                else:
                    tape_id = ts.next_tape_id
                    ts.next_tape_id = tape_id + 1
                    ts.active_tape_id = tape_id
                    ts.in_use = True
                    leased = True
            if not leased:
                return self._run_module_on(x)

            state_ref = weakref.ref(ts)
            fallback_box: list[Any] = []
            popped_hooks: list[tuple[Any, Any]] = []
            ag_c = getattr(torch._C, "_autograd", None)
            if ag_c is not None and hasattr(ag_c, "_top_saved_tensors_default_hooks"):
                try:
                    while True:
                        top_h = ag_c._top_saved_tensors_default_hooks(True)
                        if top_h is None or top_h == (None, None):
                            break
                        popped_hooks.append(top_h)
                        ag_c._pop_saved_tensors_default_hooks()
                except RuntimeError:
                    pass
            try:
                self._pending_fallback_box = fallback_box
                try:
                    y_out, aux_out = _RegionalAutogradFn.apply(self, x, *self._req_params)
                finally:
                    self._pending_fallback_box = None
                gfn = y_out.grad_fn if y_out.grad_fn is not None else aux_out.grad_fn
                if gfn is None:
                    _release_tape_slot_weak(state_ref, tape_id)
                else:
                    raw_saved = getattr(gfn, "_raw_saved_tensors", None)
                    hook_registered = False
                    if raw_saved:
                        guard = _TapeLeaseGuard()
                        sent_keep = torch.empty((0,), dtype=torch.uint8)
                        box = [(guard, self)]
                        try:
                            raw_saved[0].register_hooks(
                                lambda _t, b=box: b.pop(),
                                lambda _g, s=sent_keep: s,
                            )
                            hook_registered = True
                        except RuntimeError:
                            box.clear()
                        if hook_registered:
                            # #1901 [P1-6b]: Cycle-free weakref(tape_state) finalizer (zero strong ref on ctx.__dict__)!
                            weakref.finalize(guard, _release_tape_slot_weak, state_ref, tape_id)
                        del guard
                    if not hook_registered:
                        # #1901 [P1-6b]: Keep lease alive via ctx._fallback_box until PyNode releases variables!
                        fb_guard = _TapeLeaseGuard()
                        fallback_box.append((fb_guard, self))
                        weakref.finalize(fb_guard, _release_tape_slot_weak, state_ref, tape_id)
                        del fb_guard
            except BaseException:
                _release_tape_slot_weak(state_ref, tape_id)
                raise
            finally:
                for pk_h, upk_h in reversed(popped_hooks):
                    ag_c._push_saved_tensors_default_hooks(pk_h, upk_h)

            with ts.lock:
                ts.active_y_ref = weakref.ref(y_out)
            if hasattr(self.module, "aux_loss"):
                self.module.aux_loss = aux_out
            return y_out

        dev = self._static_x.device
        ts = self._tape_state
        with ts.lock, torch.cuda.device(dev), torch.no_grad():
            cur_s = torch.cuda.current_stream(dev)
            _wait_cross_stream(cur_s, ts.infer_replay_event, ts.last_infer_stream_id)
            self._static_x.copy_(x)
            self._infer_graph.replay()
            self._republish_counts(self._infer_count_slots, accumulate_pending=False)
            out = self._static_out.clone()
            ts.last_infer_stream_id = _record_stream_fence(cur_s, ts.infer_replay_event)
            return out


# =============================================================================
# 3. Full-Step Static-Shape Training CUDAGraph Runner (0 Host Syncs & Exact Step-0 State!)
# =============================================================================


class StaticGMoETrainGraph:
    """Captures a complete GMoE training step (fwd + loss + bwd + FusedExpertAdamW + FusedBiasUpdate)
    into a single static ``torch.cuda.CUDAGraph`` with zero host syncs!

    Dynamic LR updates happen via ``set_lrs(...)`` (non-blocking 4-byte copy into static ``lr_buf``)
    between graph replays — ZERO re-capture required! Warmup side-effects on weights, Adam moments,
    step counters, and ``route_bias`` are restored in-place before Step 1 replay.
    """

    def __init__(
        self,
        model: nn.Module,
        opt: FusedExpertAdamW,
        example_x: torch.Tensor,
        example_y: torch.Tensor,
        *,
        use_bf16_autocast: bool = True,
        warmup: int = 3,
        loss_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ):
        if not example_x.is_cuda:
            raise ValueError("StaticGMoETrainGraph requires CUDA inputs")
        if not isinstance(opt, FusedExpertAdamW):
            raise TypeError("StaticGMoETrainGraph requires FusedExpertAdamW (for static device step/lr/clip buffers)")
        self.model = model
        self.opt = opt
        self.use_bf16_autocast = bool(use_bf16_autocast)
        self.loss_fn = loss_fn
        self._lock = threading.Lock()

        dev = example_x.device
        orig_stream = torch.cuda.current_stream(dev)
        orig_zero_grad_in_step = bool(self.opt.zero_grad_in_step)
        extra_loss_mods = _extract_modules_from_callable(loss_fn) if loss_fn is not None else []
        self._all_roots: list[nn.Module] = [self.model, *extra_loss_mods]
        snap = _snapshot_modules_for_capture(self._all_roots)

        # #1813-6b (:820): Track ALL parameters across model, extra_loss_mods, AND standalone opt.param_groups!
        all_tracked_params: list[nn.Parameter] = []
        seen_tp: set[int] = set()
        for p in _iter_unique_parameters(self._all_roots):
            seen_tp.add(id(p))
            all_tracked_params.append(p)
        snap_grad_ids = {id(g_e[0]) for g_e in snap["grads"]}
        for g in self.opt.param_groups:
            for p in g.get("params", ()):
                if isinstance(p, nn.Parameter):
                    if id(p) not in seen_tp:
                        seen_tp.add(id(p))
                        all_tracked_params.append(p)
                    if id(p) not in snap_grad_ids:
                        snap_grad_ids.add(id(p))
                        snap["grads"].append((p, p.grad, None if p.grad is None else p.grad.detach().clone()))
        self._all_tracked_params = tuple(all_tracked_params)

        init_params = [(p, p.detach().clone()) for p in self._all_tracked_params]
        init_shadow_vers: list[tuple[nn.Parameter, bool, Any, bool, Any, torch.Tensor | None]] = [
            (
                p,
                hasattr(p, "_gmoe_bf16_shadow_ver"),
                getattr(p, "_gmoe_bf16_shadow_ver", None),
                hasattr(p, "_gmoe_shadow_from_ag"),
                getattr(p, "_gmoe_shadow_from_ag", None),
                (
                    p._gmoe_bf16_shadow.detach().clone()  # type: ignore[attr-defined]
                    if isinstance(getattr(p, "_gmoe_bf16_shadow", None), torch.Tensor)
                    else None
                ),
            )
            for p in self._all_tracked_params
        ]

        moe_layers = list(model.moe_layers()) if hasattr(model, "moe_layers") else []
        self._moe_layers = moe_layers
        shadow_cg_params: list[nn.Parameter] = []
        restore_fn_ref: list[Callable[..., None] | None] = [None]

        # #1901 [P1-6b]: Escape inference_mode AND wrap zero_grad_in_step + opt/bias init inside try/except
        # so ANY early failure cleanly restores zero_grad_in_step, module state, and pre-existing grads!
        with torch.cuda.device(dev), torch.inference_mode(False):
            try:
                # Ensure in-kernel zero_grad so static grad pointers remain valid across replays with zero extra launch!
                self.opt.zero_grad_in_step = True
                self.bias_updater = FusedBiasUpdate(moe_layers) if moe_layers else None
                self._static_x = example_x.detach().clone().contiguous()
                self._static_y = example_y.detach().clone().contiguous()
                self._graph = torch.cuda.CUDAGraph()
                self._replay_event = torch.cuda.Event(enable_timing=False)
                self._last_replay_stream_id: int | None = None

                # Initialize optimizer plan/state, sync live GPU step clocks, & sync any stale BF16 shadows /
                # externally mutated BF16-live masters BEFORE snapshotting (#1635 #7c + #1716 #4)!
                self.opt._init_state_and_plan()
                if hasattr(self.opt, "_sync_steps_from_device_if_needed"):
                    self.opt._sync_steps_from_device_if_needed()
                if hasattr(self.opt, "_ensure_stale_shadows_synced_before_step"):
                    self.opt._ensure_stale_shadows_synced_before_step(self.opt._unique_params)

                init_opt_cpu_step = int(self.opt._cpu_step)
                init_param_steps_gpu = (
                    self.opt._param_steps_buf.detach().clone()
                    if getattr(self.opt, "_param_steps_buf", None) is not None
                    else None
                )
                init_chunk_steps_gpu = (
                    self.opt._chunk_steps_buf.detach().clone()
                    if getattr(self.opt, "_chunk_steps_buf", None) is not None
                    else None
                )
                init_step_buf_gpu = (
                    self.opt._step_buf.detach().clone()
                    if getattr(self.opt, "_step_buf", None) is not None
                    else None
                )
                init_opt_state: dict[nn.Parameter, dict[str, Any]] = {}
                sharded_ids = {id(sp) for sp in getattr(self.opt, "_sharded_params", ())}
                for p in self.opt._unique_params:
                    if p in self.opt.state:
                        init_opt_state[p] = {
                            k: (v.detach().clone() if isinstance(v, torch.Tensor) else v)
                            for k, v in self.opt.state[p].items()
                        }
                    if self.opt.bf16_weight_shadows and hasattr(p, "_gmoe_bf16_shadow"):
                        shadow_cg_params.append(p)

                def _restore_initial_state_inplace(*, on_error: bool) -> None:
                    with torch.no_grad():
                        for p, p0 in init_params:
                            if not p.is_inference() and not torch.equal(p.data, p0):
                                p.data.copy_(p0)
                        _restore_modules_after_capture(
                            snap, keep_persistent_grads=(not on_error), on_error=on_error
                        )
                        self.opt._cpu_step = init_opt_cpu_step
                        for p in self.opt._unique_params:
                            st_cur = self.opt.state.get(p)
                            st0 = init_opt_state.get(p)
                            if st_cur is not None and st0 is not None:
                                for k, v0 in st0.items():
                                    if isinstance(v0, torch.Tensor) and k in st_cur and isinstance(st_cur[k], torch.Tensor):
                                        if k != "master_param" or p.dtype == torch.bfloat16:
                                            st_cur[k].copy_(v0)
                                    else:
                                        st_cur[k] = v0
                                if p.dtype == torch.bfloat16 and "master_param" in st_cur:
                                    ver_now = _safe_version(p)
                                    st_cur["_last_live_ver"] = ver_now
                                    st_cur["master_synced_ver"] = ver_now
                            if not on_error:
                                if (
                                    id(p) in sharded_ids
                                    and self.opt.shard_world_size > 1
                                    and not self.opt.sync_params_after_step
                                ):
                                    if hasattr(p, "_gmoe_bf16_shadow") and not p.is_inference():
                                        p._gmoe_bf16_shadow_ver = -1  # type: ignore[attr-defined]
                                        p._gmoe_shadow_from_ag = False  # type: ignore[attr-defined]
                                else:
                                    mark_bf16_shadow_fresh(p)
                        if on_error:
                            for p, had_ver, ver_v, had_ag, ag_v, sh_v in init_shadow_vers:
                                sh_cur = getattr(p, "_gmoe_bf16_shadow", None)
                                if (
                                    isinstance(sh_cur, torch.Tensor)
                                    and not sh_cur.is_inference()
                                    and isinstance(sh_v, torch.Tensor)
                                    and sh_cur.shape == sh_v.shape
                                ):
                                    sh_cur.copy_(sh_v)
                                if not p.is_inference():
                                    if had_ver:
                                        p._gmoe_bf16_shadow_ver = ver_v  # type: ignore[attr-defined]
                                    elif hasattr(p, "_gmoe_bf16_shadow_ver"):
                                        delattr(p, "_gmoe_bf16_shadow_ver")
                                    if had_ag:
                                        p._gmoe_shadow_from_ag = ag_v  # type: ignore[attr-defined]
                                    elif hasattr(p, "_gmoe_shadow_from_ag"):
                                        delattr(p, "_gmoe_shadow_from_ag")
                        if init_param_steps_gpu is not None and getattr(self.opt, "_param_steps_buf", None) is not None:
                            self.opt._param_steps_buf.copy_(init_param_steps_gpu)
                        if init_chunk_steps_gpu is not None and getattr(self.opt, "_chunk_steps_buf", None) is not None:
                            self.opt._chunk_steps_buf.copy_(init_chunk_steps_gpu)
                        if init_step_buf_gpu is not None and getattr(self.opt, "_step_buf", None) is not None:
                            self.opt._step_buf.copy_(init_step_buf_gpu)

                restore_fn_ref[0] = _restore_initial_state_inplace

                # #1636 #2 & #1635 #7c: Scope _gmoe_shadow_cg_active strictly to warmup+capture and rollback cleanly on error!
                for p in shadow_cg_params:
                    p._gmoe_shadow_cg_active = True  # type: ignore[attr-defined]

                # 1. Warmup on device-local side stream (#1813-6b :951, :977): ALWAYS run >= 1 dry step with full
                # rollback instead of preallocating zero grads on all params when warmup=0 (which would apply
                # AdamW weight decay & advance step counters on unused/frozen-branch parameters!).
                n_warm = max(1, int(warmup))
                s = torch.cuda.Stream(device=dev)
                s.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(s):
                    for _ in range(n_warm):
                        self._run_one_step()
                torch.cuda.current_stream(dev).wait_stream(s)
                torch.cuda.synchronize(dev)

                # Restore exact initial weights/moments/GPU-steps/biases in-place BEFORE capture while keeping static ptrs!
                _restore_initial_state_inplace(on_error=False)

                # Refresh static grad pointers, LR buf, and isolated bias-update descriptor buffers BEFORE capture
                self.opt._refresh_grad_ptrs()
                self.opt.sync_lrs_to_device()
                if self.bias_updater is not None and hasattr(self.bias_updater, "prepare_for_cudagraph_capture"):
                    self.bias_updater.prepare_for_cudagraph_capture()
                elif self.bias_updater is not None:
                    self.bias_updater.step()
                    with torch.no_grad():
                        for b, b0 in snap["buffers"]:
                            if not b.is_inference() and not torch.equal(b.data, b0):
                                b.data.copy_(b0)
                torch.cuda.synchronize(dev)

                pre_cap_grad_ptrs = tuple(
                    None if p.grad is None else (p.grad.data_ptr(), p.grad.dtype)
                    for p in self.opt._unique_params
                )

                # 2. Capture complete training step into ONE static CUDA graph on device-local stream s!
                s.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.graph(self._graph, stream=s):
                    self._static_loss = self._run_one_step()
                torch.cuda.current_stream(dev).wait_stream(s)
                torch.cuda.synchronize(dev)

                post_cap_grad_ptrs = tuple(
                    None if p.grad is None else (p.grad.data_ptr(), p.grad.dtype)
                    for p in self.opt._unique_params
                )
                if post_cap_grad_ptrs != pre_cap_grad_ptrs:
                    raise RuntimeError(
                        "StaticGMoETrainGraph detected param.grad reallocation during capture; "
                        "ensure deterministic parameter participation across warmup and capture."
                    )

                # Clean any Python-side mutations recorded during capture so replay #1 is pure Step 1!
                _restore_initial_state_inplace(on_error=False)
                torch.cuda.synchronize(dev)

                self._captured_model_params = tuple(
                    (
                        id(p),
                        p.data_ptr(),
                        tuple(p.shape),
                        tuple(p.stride()),
                        p.dtype,
                        bool(p.requires_grad),
                        (
                            None
                            if p.grad is None
                            else (
                                p.grad.data_ptr(),
                                tuple(p.grad.shape),
                                tuple(p.grad.stride()),
                                p.grad.dtype,
                                p.grad.is_contiguous(),
                            )
                        ),
                    )
                    for p in self._all_tracked_params
                )
                self._captured_model_buffers = tuple(
                    (id(b), _storage_id(b), int(b.storage_offset()), b.data_ptr(), tuple(b.shape), tuple(b.stride()), b.dtype)
                    for b in _iter_unique_buffers(self._all_roots)
                )
                self._captured_training_sigs = tuple(
                    (id(sub), bool(sub.training)) for sub in _iter_unique_submodules(self._all_roots)
                )
                self._captured_opt_sigs = self._snapshot_opt_sigs()
            except BaseException:
                self.opt.zero_grad_in_step = orig_zero_grad_in_step
                try:
                    torch.cuda.synchronize(dev)
                except Exception:
                    pass
                if restore_fn_ref[0] is not None:
                    restore_fn_ref[0](on_error=True)
                else:
                    _restore_modules_after_capture(snap, keep_persistent_grads=False, on_error=True)
                raise
            finally:
                for p in shadow_cg_params:
                    if hasattr(p, "_gmoe_shadow_cg_active"):
                        delattr(p, "_gmoe_shadow_cg_active")
                torch.cuda.set_stream(orig_stream)

    def _snapshot_opt_sigs(self) -> tuple[Any, ...]:
        per_p = []
        for p in self.opt._unique_params:
            st = self.opt.state.get(p)
            if st is None:
                per_p.append((id(p), None))
            else:
                mp = st.get("master_param")
                ea = st.get("exp_avg")
                eas = st.get("exp_avg_sq")
                sh = st.get("bf16_shadow")
                per_p.append((
                    id(p),
                    mp.data_ptr() if isinstance(mp, torch.Tensor) else None,
                    ea.data_ptr() if isinstance(ea, torch.Tensor) else None,
                    eas.data_ptr() if isinstance(eas, torch.Tensor) else None,
                    sh.data_ptr() if isinstance(sh, torch.Tensor) else None,
                ))
        buf_ptrs = tuple(
            t.data_ptr() if isinstance(t, torch.Tensor) else None
            for t in (
                self.opt._lr_buf,
                self.opt._wd_buf,
                self.opt._b1_buf,
                self.opt._b2_buf,
                self.opt._eps_buf,
                self.opt._step_buf,
                self.opt._param_steps_buf,
                self.opt._chunk_steps_buf,
                self.opt._grad_ptrs,
                self.opt._master_ptrs,
                self.opt._live_ptrs,
            )
        )
        group_flags = tuple(
            (
                bool(g.get("decoupled_weight_decay", True)),
                bool(g.get("amsgrad", False)),
                bool(g.get("maximize", False)),
            )
            for g in self.opt.param_groups
        )
        # #1813-6b (:1061): Compute LIVE _compute_plan_sig() + structural opt flags instead of stale _last_plan_sig!
        return (
            bool(self.opt._plan_built),
            self.opt._compute_plan_sig(),
            bool(self.opt.zero_grad_in_step),
            bool(self.opt.sync_params_after_step),
            float(self.opt.max_grad_norm),
            group_flags,
            tuple(per_p),
            buf_ptrs,
        )

    def _validate_replay_invariants(self) -> None:
        cur_params_list: list[nn.Parameter] = []
        seen_cp: set[int] = set()
        for p in _iter_unique_parameters(self._all_roots):
            seen_cp.add(id(p))
            cur_params_list.append(p)
        for g in self.opt.param_groups:
            for p in g.get("params", ()):
                if isinstance(p, nn.Parameter) and id(p) not in seen_cp:
                    seen_cp.add(id(p))
                    cur_params_list.append(p)
        cur_params = tuple(cur_params_list)
        if len(cur_params) != len(self._captured_model_params):
            raise RuntimeError("StaticGMoETrainGraph detected model parameter count change after capture.")
        for p, (pid, pptr, shp, pst, dt, req, gsig) in zip(cur_params, self._captured_model_params):
            if (
                id(p) != pid
                or p.data_ptr() != pptr
                or tuple(p.shape) != shp
                or tuple(p.stride()) != pst
                or p.dtype != dt
                or bool(p.requires_grad) != req
            ):
                raise RuntimeError(
                    "StaticGMoETrainGraph detected parameter replacement or p.data reallocation after capture."
                )
            cur_gsig = (
                None
                if p.grad is None
                else (
                    p.grad.data_ptr(),
                    tuple(p.grad.shape),
                    tuple(p.grad.stride()),
                    p.grad.dtype,
                    p.grad.is_contiguous(),
                )
            )
            if cur_gsig != gsig:
                raise RuntimeError(
                    "StaticGMoETrainGraph requires persistent param.grad buffers; "
                    "do not call zero_grad(set_to_none=True) or reassign param.grad externally."
                )
        cur_bufs = tuple(_iter_unique_buffers(self._all_roots))
        if len(cur_bufs) != len(self._captured_model_buffers):
            raise RuntimeError("StaticGMoETrainGraph detected model buffer count change after capture.")
        for b, (bid, bst_id, boff, bptr, shp, bst, dt) in zip(cur_bufs, self._captured_model_buffers):
            if (
                id(b) != bid
                or _storage_id(b) != bst_id
                or int(b.storage_offset()) != boff
                or b.data_ptr() != bptr
                or tuple(b.shape) != shp
                or tuple(b.stride()) != bst
                or b.dtype != dt
            ):
                raise RuntimeError("StaticGMoETrainGraph detected model buffer reallocation after capture.")
        cur_subs = tuple(_iter_unique_submodules(self._all_roots))
        if len(cur_subs) != len(self._captured_training_sigs):
            raise RuntimeError("StaticGMoETrainGraph detected submodule count change after capture.")
        for sub, (sid, tr) in zip(cur_subs, self._captured_training_sigs):
            if id(sub) != sid or bool(sub.training) != tr:
                raise RuntimeError(
                    "StaticGMoETrainGraph detected model train/eval mode change after capture; re-create graph."
                )
        if self._snapshot_opt_sigs() != self._captured_opt_sigs:
            raise RuntimeError(
                "StaticGMoETrainGraph detected optimizer state/plan reallocation (e.g. load_state_dict or "
                "add_param_group) after capture; re-create StaticGMoETrainGraph."
            )

    def _run_one_step(self) -> torch.Tensor:
        with torch.autocast(
            "cuda",
            enabled=self.use_bf16_autocast,
            dtype=torch.bfloat16,
            cache_enabled=False,
        ):
            if self.loss_fn is not None:
                loss = self.loss_fn(self.model, self._static_x, self._static_y)
            else:
                _, loss = self.model(self._static_x, self._static_y)
            aux = self.model.aux_loss() if hasattr(self.model, "aux_loss") else None
            obj = loss + (aux if aux is not None else 0.0)
        obj.backward()
        # Clear transient non-leaf aux_loss refs so AccumulateGrad nodes aren't pinned across streams!
        for m in self._moe_layers:
            m.aux_loss = None
        self.opt.step()
        if self.bias_updater is not None:
            self.bias_updater.step()
        return loss.detach()

    def set_lrs(self, lrs: list[float] | tuple[float, ...] | float) -> None:
        if isinstance(lrs, (int, float)):
            new_lrs = [float(lrs) * float(g.get("lr_mult", 1.0)) for g in self.opt.param_groups]
        else:
            lrs_seq = list(lrs)
            if len(lrs_seq) != len(self.opt.param_groups):
                raise ValueError(
                    f"set_lrs expected {len(self.opt.param_groups)} LRs matching opt.param_groups, got {len(lrs_seq)}"
                )
            new_lrs = [float(v) for v in lrs_seq]
        dev = self._static_x.device
        with self._lock, torch.cuda.device(dev):
            cur_s = torch.cuda.current_stream(dev)
            _wait_cross_stream(cur_s, self._replay_event, self._last_replay_stream_id)
            for g, lr_val in zip(self.opt.param_groups, new_lrs):
                g["lr"] = lr_val
            self.opt.sync_lrs_to_device()
            self._last_replay_stream_id = _record_stream_fence(cur_s, self._replay_event)

    def step(self, x: torch.Tensor | None = None, y: torch.Tensor | None = None) -> torch.Tensor:
        self._validate_replay_invariants()
        if x is not None:
            if x.shape != self._static_x.shape or x.dtype != self._static_x.dtype or x.device != self._static_x.device:
                raise ValueError(
                    f"StaticGMoETrainGraph x mismatch: expected {tuple(self._static_x.shape)} {self._static_x.dtype} "
                    f"{self._static_x.device}, got {tuple(x.shape)} {x.dtype} {x.device}"
                )
        if y is not None:
            if y.shape != self._static_y.shape or y.dtype != self._static_y.dtype or y.device != self._static_y.device:
                raise ValueError(
                    f"StaticGMoETrainGraph y mismatch: expected {tuple(self._static_y.shape)} {self._static_y.dtype} "
                    f"{self._static_y.device}, got {tuple(y.shape)} {y.dtype} {y.device}"
                )
        dev = self._static_x.device
        with self._lock, torch.cuda.device(dev):
            cur_s = torch.cuda.current_stream(dev)
            _wait_cross_stream(cur_s, self._replay_event, self._last_replay_stream_id)
            if x is not None:
                self._static_x.copy_(x, non_blocking=True)
            if y is not None:
                self._static_y.copy_(y, non_blocking=True)
            self.opt.sync_lrs_to_device()
            # #1636 #2b + #1716 #4 + #1813-4a: Sync any externally mutated p.data into _gmoe_bf16_shadow /
            # BF16 master BEFORE replay()!
            if hasattr(self.opt, "_ensure_stale_shadows_synced_before_step"):
                self.opt._ensure_stale_shadows_synced_before_step(self.opt._unique_params)
            self._graph.replay()
            self.opt.bump_versions_after_graph_replay()
            if self.bias_updater is not None and hasattr(self.bias_updater, "bump_versions_after_graph_replay"):
                self.bias_updater.bump_versions_after_graph_replay()
            loss_out = self._static_loss.clone()
            self._last_replay_stream_id = _record_stream_fence(cur_s, self._replay_event)
            return loss_out


# =============================================================================
# 4. Regional torch.compile Helper (Preserves Exact state_dict() Keys — Zero _orig_mod.*!)
# =============================================================================


_REGIONAL_COMPILED_UNBOUND_CACHE: dict[tuple[Any, str], Any] = {}
_REGIONAL_COMPILED_LOCK = threading.Lock()


def _get_compiled_unbound_fn(unbound_fn: Any, mode: str) -> Any:
    key = (unbound_fn, str(mode))
    with _REGIONAL_COMPILED_LOCK:
        cached = _REGIONAL_COMPILED_UNBOUND_CACHE.get(key)
    if cached is not None:
        return cached
    comp = torch.compile(unbound_fn, mode=mode)
    with _REGIONAL_COMPILED_LOCK:
        return _REGIONAL_COMPILED_UNBOUND_CACHE.setdefault(key, comp)


class _BoundRegionalCompiledForward:
    """Rebindable/picklable per-instance regional ``torch.compile`` wrapper (#1901 [P1-6a]).

    Dispatches ``torch.compile(unbound_forward, mode=mode)(self._mod, *args, **kwargs)`` so
    ``copy.copy``, ``copy.deepcopy``, ``pickle``, and ``DataParallel`` / ``replicate`` always
    execute against the target submodule's own parameters, buffers, and device!
    """

    def __init__(
        self,
        mod: nn.Module,
        mode: str,
        *,
        custom_unbound: Any = None,
        custom_bound: Any = None,
    ):
        self._mod = mod
        self._mode = str(mode)
        self._custom_unbound = custom_unbound
        self._custom_bound = custom_bound
        self._compiled_bound: Any = None

    @property
    def __self__(self) -> nn.Module:
        return self._mod

    @property
    def __func__(self) -> Any:
        return self._custom_unbound if self._custom_unbound is not None else type(self._mod).forward

    @property
    def _torchdynamo_orig_callable(self) -> Any:
        if self._custom_bound is not None:
            return self._custom_bound
        return types.MethodType(self.__func__, self._mod)

    def _rebind_to_module(self, new_mod: nn.Module) -> "_BoundRegionalCompiledForward":
        if self._custom_bound is not None:
            if hasattr(self._custom_bound, "_rebind_to_module"):
                new_cb = self._custom_bound._rebind_to_module(new_mod)
            elif (
                getattr(self._custom_bound, "__self__", None) is self._mod
                and callable(getattr(self._custom_bound, "__func__", None))
            ):
                new_cb = types.MethodType(self._custom_bound.__func__, new_mod)
            else:
                new_cb = copy.copy(self._custom_bound)
            return _BoundRegionalCompiledForward(
                new_mod, self._mode, custom_unbound=None, custom_bound=new_cb
            )
        return _BoundRegionalCompiledForward(
            new_mod, self._mode, custom_unbound=self._custom_unbound, custom_bound=None
        )

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self._custom_bound is not None:
            if self._compiled_bound is None:
                self._compiled_bound = torch.compile(self._custom_bound, mode=self._mode)
            return self._compiled_bound(*args, **kwargs)
        ub = self._custom_unbound if self._custom_unbound is not None else type(self._mod).forward
        comp = _get_compiled_unbound_fn(ub, self._mode)
        return comp(self._mod, *args, **kwargs)

    def __copy__(self) -> "_BoundRegionalCompiledForward":
        return self._rebind_to_module(self._mod)

    def __deepcopy__(self, memo: dict[int, Any]) -> "_BoundRegionalCompiledForward":
        res = _BoundRegionalCompiledForward.__new__(_BoundRegionalCompiledForward)
        memo[id(self)] = res
        res._mod = copy.deepcopy(self._mod, memo)
        res._mode = self._mode
        res._custom_unbound = (
            copy.deepcopy(self._custom_unbound, memo) if self._custom_unbound is not None else None
        )
        res._custom_bound = (
            copy.deepcopy(self._custom_bound, memo) if self._custom_bound is not None else None
        )
        res._compiled_bound = None
        return res

    def __getstate__(self) -> tuple[Any, ...]:
        return (self._mod, self._mode, self._custom_unbound, self._custom_bound)

    def __setstate__(self, state: tuple[Any, ...]) -> None:
        self._mod, self._mode, self._custom_unbound, self._custom_bound = state
        self._compiled_bound = None


class _BoundRegionalReplicateForDP:
    """Rebinds ``_BoundRegionalCompiledForward`` on ``DataParallel`` / ``replicate`` clones (#1901 [P1-6a])."""

    def __init__(self, mod: nn.Module, orig_unbound: Any = None, prev_rebindable: Any = None):
        self._mod = mod
        self._orig_unbound = orig_unbound
        self._prev_rebindable = prev_rebindable

    @property
    def __self__(self) -> nn.Module:
        return self._mod

    def _rebind_to_module(self, new_mod: nn.Module) -> "_BoundRegionalReplicateForDP":
        new_prev = (
            self._prev_rebindable._rebind_to_module(new_mod)
            if (self._prev_rebindable is not None and hasattr(self._prev_rebindable, "_rebind_to_module"))
            else self._prev_rebindable
        )
        return _BoundRegionalReplicateForDP(new_mod, self._orig_unbound, new_prev)

    def __deepcopy__(self, memo: dict[int, Any]) -> "_BoundRegionalReplicateForDP":
        res = _BoundRegionalReplicateForDP.__new__(_BoundRegionalReplicateForDP)
        memo[id(self)] = res
        res._mod = copy.deepcopy(self._mod, memo)
        res._orig_unbound = (
            copy.deepcopy(self._orig_unbound, memo) if self._orig_unbound is not None else None
        )
        res._prev_rebindable = (
            copy.deepcopy(self._prev_rebindable, memo) if self._prev_rebindable is not None else None
        )
        return res

    def __call__(self, *args: Any, **kwargs: Any) -> nn.Module:
        if self._prev_rebindable is not None:
            rep = self._prev_rebindable(*args, **kwargs)
        elif self._orig_unbound is not None:
            rep = self._orig_unbound(self._mod, *args, **kwargs)
        else:
            rep = nn.Module._replicate_for_data_parallel(self._mod, *args, **kwargs)
        _rebind_regional_wrappers_on_clone(rep)
        return rep


def _rebind_regional_wrappers_on_clone(clone_mod: nn.Module) -> nn.Module:
    cur_fwd = clone_mod.__dict__.get("forward")
    if isinstance(cur_fwd, _BoundRegionalCompiledForward) and cur_fwd._mod is not clone_mod:
        clone_mod.forward = cur_fwd._rebind_to_module(clone_mod)  # type: ignore[method-assign]
    cur_dp = clone_mod.__dict__.get("_replicate_for_data_parallel")
    if isinstance(cur_dp, _BoundRegionalReplicateForDP) and cur_dp._mod is not clone_mod:
        clone_mod._replicate_for_data_parallel = cur_dp._rebind_to_module(clone_mod)  # type: ignore[method-assign]
    cur_rex = clone_mod.__dict__.get("__reduce_ex__")
    if isinstance(cur_rex, _BoundRegionalCopyReduceEx) and cur_rex._mod is not clone_mod:
        clone_mod.__dict__["__reduce_ex__"] = cur_rex._rebind_to_module(clone_mod)
    return clone_mod


def _isolate_shallow_module_containers(obj: nn.Module, src_mod: nn.Module | None = None) -> None:
    src_d = src_mod.__dict__ if src_mod is not None else None
    for attr in ("_parameters", "_buffers", "_modules"):
        d_val = obj.__dict__.get(attr)
        if isinstance(d_val, dict) and (src_d is None or d_val is src_d.get(attr)):
            obj.__dict__[attr] = dict(d_val)
    np_set = obj.__dict__.get("_non_persistent_buffers_set")
    if isinstance(np_set, set) and (src_d is None or np_set is src_d.get("_non_persistent_buffers_set")):
        obj.__dict__["_non_persistent_buffers_set"] = set(np_set)


def _reconstruct_shallow_regional_copy(base_rv: tuple[Any, ...]) -> nn.Module:
    func = base_rv[0]
    args = base_rv[1]
    has_state = len(base_rv) >= 3
    state = base_rv[2] if len(base_rv) >= 3 else None
    listitems = base_rv[3] if len(base_rv) >= 4 else None
    dictitems = base_rv[4] if len(base_rv) >= 5 else None
    state_setter = base_rv[5] if len(base_rv) >= 6 else None
    obj = func(*args)
    if listitems is not None:
        obj.extend(listitems)
    if dictitems is not None:
        for k, v in dictitems:
            obj[k] = v
    if has_state:
        if state_setter is not None:
            state_setter(obj, state)
        elif hasattr(obj, "__setstate__"):
            obj.__setstate__(state)
        elif isinstance(state, dict):
            obj.__dict__.update(state)
        elif isinstance(state, tuple) and len(state) == 2:
            d_st, s_st = state
            if d_st:
                obj.__dict__.update(d_st)
            if s_st:
                for k, v in s_st.items():
                    setattr(obj, k, v)
    if isinstance(obj, nn.Module):
        _isolate_shallow_module_containers(obj)
        _rebind_regional_wrappers_on_clone(obj)
    return obj


def _ensure_custom_copy_dispatch_hook(cls_m: type) -> None:
    copy_disp = getattr(copy, "_copy_dispatch", None)
    if not isinstance(copy_disp, dict):
        return
    has_custom = cls_m in copy_disp or any("__copy__" in anc.__dict__ for anc in cls_m.__mro__)
    if not has_custom:
        return
    cur_disp = copy_disp.get(cls_m)
    if getattr(cur_disp, "_gmoe_regional_copy_disp", False):
        return

    def _regional_copy_disp(x: Any, _prev: Any = cur_disp) -> Any:
        if _prev is not None:
            y = _prev(x)
        else:
            raw_d = None
            for anc in type(x).__mro__:
                if "__copy__" in anc.__dict__:
                    raw_d = anc.__dict__["__copy__"]
                    break
            if raw_d is not None:
                y = raw_d.__get__(None, type(x))(x) if hasattr(raw_d, "__get__") else raw_d(x)
            else:
                rv = x.__reduce_ex__(4)
                y = _reconstruct_shallow_regional_copy(rv) if isinstance(rv, tuple) else copy.deepcopy(x)
        if isinstance(x, nn.Module) and isinstance(y, nn.Module):
            x_d = x.__dict__
            if (
                isinstance(x_d.get("forward"), _BoundRegionalCompiledForward)
                or isinstance(x_d.get("_replicate_for_data_parallel"), _BoundRegionalReplicateForDP)
                or isinstance(x_d.get("__reduce_ex__"), _BoundRegionalCopyReduceEx)
            ):
                _isolate_shallow_module_containers(y, src_mod=x)
                _rebind_regional_wrappers_on_clone(y)
        return y

    _regional_copy_disp._gmoe_regional_copy_disp = True  # type: ignore[attr-defined]
    copy_disp[cls_m] = _regional_copy_disp


class _BoundRegionalCopyReduceEx:
    """Ensures shallow ``copy.copy(submod)`` isolates dicts & rebinds regional wrappers to the copy (#1901 [P1-6a])."""

    def __init__(self, mod: nn.Module, prev_rex: Any = None):
        self._mod = mod
        self._prev_rex = prev_rex

    @property
    def __self__(self) -> nn.Module:
        return self._mod

    def _rebind_to_module(self, new_mod: nn.Module) -> "_BoundRegionalCopyReduceEx":
        new_prev = (
            self._prev_rex._rebind_to_module(new_mod)
            if (self._prev_rex is not None and hasattr(self._prev_rex, "_rebind_to_module"))
            else self._prev_rex
        )
        return _BoundRegionalCopyReduceEx(new_mod, new_prev)

    def __deepcopy__(self, memo: dict[int, Any]) -> "_BoundRegionalCopyReduceEx":
        res = _BoundRegionalCopyReduceEx.__new__(_BoundRegionalCopyReduceEx)
        memo[id(self)] = res
        res._mod = copy.deepcopy(self._mod, memo)
        res._prev_rex = copy.deepcopy(self._prev_rex, memo) if self._prev_rex is not None else None
        return res

    def __call__(self, proto: int = 4) -> Any:
        is_shallow_copy = False
        try:
            f = sys._getframe(1)
            for _ in range(8):
                if f is None:
                    break
                if f.f_code is copy.copy.__code__ and f.f_locals.get("x") is self._mod:
                    is_shallow_copy = True
                    break
                f = f.f_back
        except Exception:
            is_shallow_copy = False
        base_rv = (
            self._prev_rex(proto)
            if self._prev_rex is not None
            else type(self._mod).__reduce_ex__(self._mod, proto)
        )
        if is_shallow_copy and isinstance(base_rv, tuple) and len(base_rv) >= 2:
            return (_reconstruct_shallow_regional_copy, (base_rv,))
        return base_rv


def _compile_module_forward_inplace(submod: nn.Module, *, mode: str) -> None:
    existing_fwd = submod.__dict__.get("forward")
    if isinstance(existing_fwd, _BoundRegionalCompiledForward):
        submod.forward = _BoundRegionalCompiledForward(  # type: ignore[method-assign]
            submod,
            mode,
            custom_unbound=existing_fwd._custom_unbound,
            custom_bound=existing_fwd._custom_bound,
        )
    elif existing_fwd is not None:
        if getattr(existing_fwd, "__self__", None) is submod and callable(getattr(existing_fwd, "__func__", None)):
            submod.forward = _BoundRegionalCompiledForward(  # type: ignore[method-assign]
                submod, mode, custom_unbound=existing_fwd.__func__, custom_bound=None
            )
        else:
            submod.forward = _BoundRegionalCompiledForward(  # type: ignore[method-assign]
                submod, mode, custom_unbound=None, custom_bound=existing_fwd
            )
    else:
        submod.forward = _BoundRegionalCompiledForward(submod, mode)  # type: ignore[method-assign]

    prev_dp = submod.__dict__.get("_replicate_for_data_parallel")
    if not isinstance(prev_dp, _BoundRegionalReplicateForDP):
        if prev_dp is not None and hasattr(prev_dp, "_rebind_to_module"):
            submod._replicate_for_data_parallel = _BoundRegionalReplicateForDP(  # type: ignore[method-assign]
                submod, orig_unbound=None, prev_rebindable=prev_dp
            )
        elif prev_dp is not None and getattr(prev_dp, "__self__", None) is submod and callable(getattr(prev_dp, "__func__", None)):
            submod._replicate_for_data_parallel = _BoundRegionalReplicateForDP(  # type: ignore[method-assign]
                submod, orig_unbound=prev_dp.__func__, prev_rebindable=None
            )
        else:
            cls_dp = getattr(type(submod), "_replicate_for_data_parallel", nn.Module._replicate_for_data_parallel)
            orig_ub = None if cls_dp is nn.Module._replicate_for_data_parallel else cls_dp
            submod._replicate_for_data_parallel = _BoundRegionalReplicateForDP(  # type: ignore[method-assign]
                submod, orig_unbound=orig_ub, prev_rebindable=None
            )

    prev_rex = submod.__dict__.get("__reduce_ex__")
    if not isinstance(prev_rex, _BoundRegionalCopyReduceEx):
        submod.__dict__["__reduce_ex__"] = _BoundRegionalCopyReduceEx(
            submod,
            prev_rex=prev_rex if (prev_rex is not None and hasattr(prev_rex, "_rebind_to_module")) else None,
        )
    _ensure_custom_copy_dispatch_hook(type(submod))


def compile_backbone_regional(model: nn.Module, *, mode: str = "default") -> int:
    """Compile non-MoE backbone submodules (attention, RMSNorm, head norm) regionally in-place on ``.forward``
    without wrapping modules in ``OptimizedModule`` (100% preserves ``model.state_dict()`` key names!)."""
    compiled = 0
    if hasattr(model, "blocks"):
        for blk in model.blocks:
            for attr in ("attn", "n1", "n2"):
                sub = getattr(blk, attr, None)
                if isinstance(sub, nn.Module):
                    _compile_module_forward_inplace(sub, mode=mode)
                    compiled += 1
    if isinstance(getattr(model, "norm", None), nn.Module) and hasattr(model, "head"):
        _compile_module_forward_inplace(model.norm, mode=mode)
        compiled += 1
    return compiled


# =============================================================================
# 5. Pillar 4: Batch / Microbatch Roofline Optimizer & GMoE-FS M=32 Frame Packing
# =============================================================================


@dataclass(frozen=True)
class RooflinePlan:
    workload: str
    tokens_per_step: int
    groups: int
    experts_per_group: int
    active_experts_per_group: int
    top_k: int
    d_sub: int
    expert_ffn: int
    avg_rows_per_expert: float
    recommended_bm: int
    tcgen05_m_tile_efficiency: float
    unique_expert_weights_bf16_mib: float
    unique_expert_weights_nvfp4_mib: float
    fits_gb300_l2_bf16: bool
    fits_gb300_l2_nvfp4: bool
    recommended_microbatch_frames: int


def compute_gmoe_roofline_schedule(
    *,
    workload: str,
    tokens_per_step: int,
    groups: int,
    experts_per_group: int,
    top_k: int,
    d_sub: int,
    expert_ffn: int,
    n_moe_layers: int,
    act: str = "swiglu",
    frame_subset_m: int | None = None,
    tokens_per_frame: int = 1028,
    gb300_l2_mib: float = 115.5,
) -> RooflinePlan:
    """Compute exact Blackwell sm_103 tcgen05 M-tile saturation & L2 residency schedule."""
    e_active_pg = frame_subset_m if frame_subset_m is not None else experts_per_group
    routed_rows_per_group = tokens_per_step * top_k
    avg_rows = routed_rows_per_group / max(e_active_pg, 1)
    # BM=64 halves tail padding waste whenever avg_rows < 512!
    rec_bm = 64 if avg_rows < 512.0 else 128
    # Exact math.ceil M-tile utilization (#1545 :322)
    tiles = max(1, math.ceil(avg_rows / rec_bm)) if avg_rows > 0.0 else 1
    eff = min(1.0, avg_rows / (tiles * rec_bm)) if avg_rows > 0.0 else 0.0

    # Weight footprint across n_moe_layers for active unique experts
    w_mult = 3 if act == "swiglu" else 2  # SwiGLU: w1 (2*F*D) + w2 (D*F) = 3*D*F; ReLU^2: 2*D*F
    params_per_expert = w_mult * d_sub * expert_ffn
    unique_experts_total = n_moe_layers * groups * e_active_pg
    bf16_mib = (unique_experts_total * params_per_expert * 2.0) / (1024.0 * 1024.0)
    # NVFP4: 0.5 B payload + 1/16 B E4M3 scale = 0.5625 B/param (SPEC_VIDEO_MOE §8.2)
    nvfp4_mib = (unique_experts_total * params_per_expert * 0.5625) / (1024.0 * 1024.0)

    # Optimal video frame batch packing for tcgen05 M>=64 saturation on M=32 GMoE-FS (#1545 :335)
    rows_per_frame_per_active = (tokens_per_frame * top_k) / max(e_active_pg, 1)
    rec_frames = max(1, math.ceil(64.0 / rows_per_frame_per_active)) if rows_per_frame_per_active > 0.0 else 1

    return RooflinePlan(
        workload=workload,
        tokens_per_step=int(tokens_per_step),
        groups=int(groups),
        experts_per_group=int(experts_per_group),
        active_experts_per_group=int(e_active_pg),
        top_k=int(top_k),
        d_sub=int(d_sub),
        expert_ffn=int(expert_ffn),
        avg_rows_per_expert=float(avg_rows),
        recommended_bm=int(rec_bm),
        tcgen05_m_tile_efficiency=float(eff),
        unique_expert_weights_bf16_mib=float(bf16_mib),
        unique_expert_weights_nvfp4_mib=float(nvfp4_mib),
        fits_gb300_l2_bf16=bool(bf16_mib <= gb300_l2_mib),
        fits_gb300_l2_nvfp4=bool(nvfp4_mib <= gb300_l2_mib),
        recommended_microbatch_frames=int(rec_frames),
    )


def pack_video_frames_for_tcgen05(
    frames_btnd: torch.Tensor,
    *,
    num_prefix: int = 0,
    pad_to_multiple: int = 64,
) -> tuple[torch.Tensor, dict[str, int]]:
    """Coalesced video token packing for Blackwell tcgen05 M-tile alignment (returns packed [B*L_pad, D] & meta)."""
    if frames_btnd.ndim == 4:
        b, t, nf, d = frames_btnd.shape
        flat = frames_btnd.reshape(b * t * nf, d)
        meta = {"B": int(b), "T": int(t), "N_frame": int(nf), "R": int(num_prefix), "orig_rows": int(b * t * nf)}
    elif frames_btnd.ndim == 3:
        b, l_tot, d = frames_btnd.shape
        flat = frames_btnd.reshape(b * l_tot, d)
        meta = {"B": int(b), "T": 1, "N_frame": int(l_tot - num_prefix), "R": int(num_prefix), "orig_rows": int(b * l_tot)}
    else:
        raise ValueError(f"Expected 3D or 4D video tensor, got {tuple(frames_btnd.shape)}")
    orig = meta["orig_rows"]
    rem = orig % pad_to_multiple
    pad = (pad_to_multiple - rem) if rem != 0 else 0
    meta["pad_rows"] = int(pad)
    if pad == 0:
        return flat.contiguous(), meta
    out = torch.zeros((orig + pad, flat.shape[1]), device=flat.device, dtype=flat.dtype)
    out[:orig].copy_(flat)
    return out, meta


__all__ = [
    "RegionalGMoECUDAGraph",
    "RooflinePlan",
    "StaticGMoEInferGraph",
    "StaticGMoETrainGraph",
    "compile_backbone_regional",
    "compute_gmoe_roofline_schedule",
    "pack_video_frames_for_tcgen05",
]
