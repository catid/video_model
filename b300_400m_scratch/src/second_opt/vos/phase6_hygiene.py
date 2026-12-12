"""Phase-6 mega-manifest hygiene & stability helpers (G19-B).

- `ShardFDLRUPool` / `PreadFilePool`: thread-safe, fork-safe LRU pool of PINNED read-only FDs (default 512).
- `compute_budget_scaled_domain_probs` / `budget_scale_clip_probs`: exact FP64 water-filling repeat cap
  `p_d * total_budget_clips <= repeat_limit_d * eligible_rows_d`.
- `resolve_gmoe_bias_freeze_frac`: GMoE route-bias freeze fraction aligned with the FP8->BF16 cooldown.
- `nan_safe_zero_anchor` / `nan_safe_param_zero_anchor`: exact-zero, NaN/Inf-safe DDP(static_graph=True) anchors.
"""

from __future__ import annotations

# ==== G19-CORE-BEGIN ====
import errno
try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]
import io
import math
import os
import sys
import threading
import warnings
import weakref
from collections import OrderedDict
from contextlib import contextmanager
from fractions import Fraction
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch

DEFAULT_MAX_OPEN_FDS: int = 512
FD_POOL_WARN_DATASETS: int = 25
GMOE_LEGACY_BIAS_FREEZE_FRAC: float = 0.90
GMOE_PURE_BF16_BIAS_FREEZE_FRAC: float = 0.995


class G19BudgetInfeasibleWarning(RuntimeWarning):
    """`sum_d repeat_limit_d * eligible_rows_d < total_budget_clips`: caps cannot all hold; `.report` has details."""

    def __init__(self, message: str, report: dict[str, Any]) -> None:
        super().__init__(message)
        self.report = report


class GMoEBiasFreezeMisalignmentWarning(RuntimeWarning):
    """GMoE route biases freeze BEFORE the FP8 -> BF16 cooldown starts (dead-expert drift risk)."""


class FDPoolCapacityWarning(RuntimeWarning):
    """`max_open_fds < 512` with >= 25 datasets: expect LRU thrash / reopen churn."""


class _FDLease(int):
    """`int` file descriptor carrying its `ShardFDLRUPool` fork generation (`isinstance(fd, int) == True`)."""

    def __new__(cls, fd: int, fork_gen: int | None = None) -> "_FDLease":
        obj = super().__new__(cls, int(fd))
        obj._fork_gen = None if fork_gen is None else int(fork_gen)
        return obj

    def __reduce__(self) -> tuple[Any, tuple[int, int | None]]:
        return (_FDLease, (int(self), self._fork_gen))


# ---------------------------------------------------------------------------
# Exact CPython 3.13 `sys.monitoring` Return-Unwind Guard (`Astra Pass-22..23 P0 #1/#5`)
# ---------------------------------------------------------------------------
# Uses `PY_START` + `PY_RETURN` (local to the ~9 guarded code objects) and global `PY_UNWIND`
# across tool IDs `(5, 4, 3, 2, 1, 0)` (trying `5..1` first to leave `DEBUGGER_ID=0` free when possible,
# and using `0` cleanly when `1..5` are occupied — fully compatible with `sys.settrace`/`sys.setprofile`!):
# - Because CPython fires `PY_RETURN` in descending tool-ID order `[5, 4, 3, 2, 1, 0]`, `_mon_on_return`
#   transfers `(fid, cb)` from `_MON_ARMED` into `_MON_RETURNING` keyed by exact frame identity `id(frame)`
#   and `RETURN_VALUE` bytecode offset rather than discarding it early!
# - If ANY other monitoring tool (`0..5`), `sys.settrace`, or `sys.setprofile` raises during `PY_RETURN`,
#   CPython fires `PY_UNWIND` for that exact frame & offset BEFORE leaving the callee -> synchronous rollback!
# - If ALL `PY_RETURN` observers succeed (even retaining the frame forever), `PY_UNWIND` NEVER fires ->
#   ZERO false rollbacks, and `PY_START` materializes each call's `PyFrameObject` so live `id(frame)`s are unique!

_MON = getattr(sys, "monitoring", None)
_MON_TOOL_ID: int | None = None
_MON_LOCK = threading.RLock()
_MON_GUARDED_CODES: set[Any] = set()
_MON_ARMED: dict[tuple[int, Any, int], tuple[Any, bool]] = {}
_MON_RETURNING: dict[tuple[int, Any], dict[int, tuple[int, Any]]] = {}
_MON_PENDING_FORK_ROLLBACKS: list[Any] = []


def _mon_on_start(code: Any, _offset: int) -> None:
    tid = threading.get_ident()
    fid = id(sys._getframe(1))
    _MON_ARMED.pop((tid, code, fid), None)
    d_ret = _MON_RETURNING.get((tid, code))
    if d_ret is not None:
        d_ret.pop(fid, None)


def _mon_on_return(code: Any, offset: int, _retval: Any) -> None:
    tid = threading.get_ident()
    fid = id(sys._getframe(1))
    item = _MON_ARMED.pop((tid, code, fid), None)
    if item is not None:
        cb, _fork_rb = item
        key = (tid, code)
        off_i = int(offset)
        try:
            def _evict_ret(_wref: Any, _k: tuple[int, Any] = key, _f: int = fid) -> None:
                d_r = _MON_RETURNING.get(_k)
                if d_r is not None:
                    cur_r = d_r.get(_f)
                    if cur_r is not None and cur_r[1] is _wref:
                        d_r.pop(_f, None)
                        if not d_r:
                            _MON_RETURNING.pop(_k, None)

            wref_cb: Any = weakref.ref(cb, _evict_ret)
        except TypeError:
            wref_cb = None
        if wref_cb is not None:
            d_ret = _MON_RETURNING.get(key)
            if d_ret is None:
                _MON_RETURNING[key] = {fid: (off_i, wref_cb)}
            else:
                d_ret[fid] = (off_i, wref_cb)
                if len(d_ret) > 8:
                    live_fids: set[int] = set()
                    fr: Any = sys._getframe(1)
                    while fr is not None:
                        live_fids.add(id(fr))
                        fr = fr.f_back
                    for stale_fid in [k_f for k_f in d_ret if k_f not in live_fids]:
                        d_ret.pop(stale_fid, None)


def _mon_on_unwind(code: Any, offset: int, _exc: BaseException) -> None:
    if code not in _MON_GUARDED_CODES:
        return
    tid = threading.get_ident()
    fid = id(sys._getframe(1))
    d_ret = _MON_RETURNING.get((tid, code))
    if d_ret is not None:
        ret_item = d_ret.pop(fid, None)
        if not d_ret:
            _MON_RETURNING.pop((tid, code), None)
        if ret_item is not None and ret_item[0] == int(offset):
            cb_ret = ret_item[1]() if callable(ret_item[1]) else None
            if callable(cb_ret):
                cb_ret()
            return
    arm_item = _MON_ARMED.pop((tid, code, fid), None)
    if arm_item is not None and callable(arm_item[0]):
        arm_item[0]()


def _init_return_unwind_monitoring() -> None:
    global _MON_TOOL_ID
    if _MON is None or _MON_TOOL_ID is not None:
        return
    with _MON_LOCK:
        if _MON_TOOL_ID is not None:
            return
        for cand in (5, 4, 3, 2, 1, 0):
            if _MON.get_tool(cand) is None:
                try:
                    _MON.use_tool_id(cand, "walnut_return_unwind_guard")
                    _MON.register_callback(cand, _MON.events.PY_START, _mon_on_start)
                    _MON.register_callback(cand, _MON.events.PY_RETURN, _mon_on_return)
                    _MON.register_callback(cand, _MON.events.PY_UNWIND, _mon_on_unwind)
                    _MON.set_events(cand, _MON.events.PY_UNWIND)
                    _MON_TOOL_ID = cand
                    for g_code in list(_MON_GUARDED_CODES):
                        _MON.set_local_events(
                            cand,
                            g_code,
                            _MON.events.PY_START | _MON.events.PY_RETURN,
                        )
                    return
                except ValueError:
                    continue


_init_return_unwind_monitoring()


def register_return_guarded(fn: Any) -> Any:
    """Register `fn.__code__` for exact `PY_START` / `PY_RETURN` / `PY_UNWIND` return-event rollback."""
    code = getattr(fn, "__code__", None)
    if code is not None:
        if _MON_TOOL_ID is None:
            _init_return_unwind_monitoring()
        if code not in _MON_GUARDED_CODES:
            _MON_GUARDED_CODES.add(code)
            if _MON is not None and _MON_TOOL_ID is not None:
                _MON.set_local_events(
                    _MON_TOOL_ID,
                    code,
                    _MON.events.PY_START | _MON.events.PY_RETURN,
                )
    return fn


def arm_return_unwind(
    code: Any,
    on_abort: Any,
    *,
    target_fid: int | None = None,
    fork_rollback: bool = False,
) -> None:
    """Arm `on_abort()` to run synchronously if the current call (or `target_fid`) of `code` unwinds via
    exception (including at literal `event == 'return'` under ANY monitoring tool/tracer/profiler)."""
    if _MON_TOOL_ID is None:
        _init_return_unwind_monitoring()
    tid = threading.get_ident()
    fid = int(target_fid) if target_fid is not None else id(sys._getframe(1))
    _MON_ARMED[(tid, code, fid)] = (on_abort, bool(fork_rollback))


def disarm_return_unwind(code: Any, *, target_fid: int | None = None) -> None:
    """Disarm any armed return-unwind callback for the current call (or `target_fid`) of `code`."""
    tid = threading.get_ident()
    fid = int(target_fid) if target_fid is not None else id(sys._getframe(1))
    _MON_ARMED.pop((tid, code, fid), None)
    d_ret = _MON_RETURNING.get((tid, code))
    if d_ret is not None:
        d_ret.pop(fid, None)


def _prune_return_unwind_after_fork_child() -> None:
    """Drop dead parent peer threads' return-guard entries in a forked child, deferring `fork_rollback=True`
    callbacks until `data._reset_vos_quota_locks_after_fork_child()` resets loader/pool locks (`Astra Pass-23 P0 #5`)."""
    global _MON_LOCK
    _MON_LOCK = threading.RLock()
    cur_tid = threading.get_ident()
    for k in [k for k in _MON_ARMED if k[0] != cur_tid]:
        item = _MON_ARMED.pop(k, None)
        if item is not None and item[1] and callable(item[0]):
            _MON_PENDING_FORK_ROLLBACKS.append(item[0])
    for k in [k for k in _MON_RETURNING if k[0] != cur_tid]:
        _MON_RETURNING.pop(k, None)


def run_dead_thread_fork_rollbacks_after_fork_child() -> None:
    """Execute deferred dead-parent-thread return-unwind rollbacks once child loader/pool locks are reset."""
    cur_tid = threading.get_ident()
    # Also sweep any `fork_rollback=True` entries still in `_MON_ARMED` (pre-return; NEVER `_MON_RETURNING`,
    # which holds already-completed normal returns!).
    cbs = list(_MON_PENDING_FORK_ROLLBACKS)
    _MON_PENDING_FORK_ROLLBACKS.clear()
    for k in [k for k in _MON_ARMED if k[0] != cur_tid]:
        item = _MON_ARMED.pop(k, None)
        if item is not None and item[1] and callable(item[0]):
            cbs.append(item[0])
    for k in [k for k in _MON_RETURNING if k[0] != cur_tid]:
        _MON_RETURNING.pop(k, None)
    for cb in cbs:
        try:
            cb()
        except Exception:
            pass


class _FDEntry:
    __slots__ = (
        "fd",
        "pins",
        "_closed",
        "_fileio",
        "_fileio_inited",
        "owner_tid",
        "accepted_gens",
    )

    def __init__(self, fd: int) -> None:
        self.fd = fd
        self.pins = 0
        self._closed = False
        self._fileio: io.FileIO | None = None
        self._fileio_inited: bool = False
        self.owner_tid: int = 0
        self.accepted_gens: set[int] = set()

    @property
    def closed(self) -> bool:
        if self._closed:
            return True
        fio = self._fileio
        if fio is not None:
            if not fio.closed:
                return False
            if self._fileio_inited:
                return True
            return self.fd < 0
        return False

    @closed.setter
    def closed(self, val: bool) -> None:
        self._closed = bool(val)

    def has_open_fd(self) -> bool:
        if self._closed:
            return False
        fio = self._fileio
        if fio is not None:
            if not fio.closed:
                return True
            if self._fileio_inited:
                return False
        return self.fd >= 0

    def attach_fileio(self, mode: str) -> None:
        if self.fd >= 0 and self._fileio is None and not self._closed:
            for cand_mode in (mode, "rb", "wb"):
                try:
                    self._fileio = io.FileIO(self.fd, cand_mode, closefd=True)
                    self._fileio_inited = True
                    return
                except OSError as exc:
                    if exc.errno == errno.EBADF:
                        self._closed = True
                        return
                    continue


_RAW_OS_OPEN = os.open
_DEFAULT_RDONLY_CLOEXEC = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
_SETFL_MASK = (
    getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_APPEND", 0)
    | getattr(os, "O_NOATIME", 0)
    | getattr(os, "O_DIRECT", 0)
    | getattr(os, "O_ASYNC", 0)
)
_RDONLY_FILEIO_MASK = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | _SETFL_MASK


_POOLS_LOCK = threading.RLock()
_LIVE_POOLS: "weakref.WeakSet[ShardFDLRUPool]" = weakref.WeakSet()
_FORK_HELD_POOLS: list["ShardFDLRUPool"] = []


def _before_fork_lock_all() -> None:
    """Acquire module & live-pool locks in canonical order before `fork()` (reentrant RLock prevents self-deadlock on open audit hooks, `Astra Pass-18 P0 #11`)."""
    _DEFAULT_POOL_LOCK.acquire()
    _POOLS_LOCK.acquire()
    pools = sorted(_LIVE_POOLS, key=id)
    _FORK_HELD_POOLS.clear()
    for pool in pools:
        pool._lock.acquire()
        _FORK_HELD_POOLS.append(pool)


def _after_fork_unlock_all() -> None:
    for pool in reversed(_FORK_HELD_POOLS):
        try:
            pool._lock.release()
        except RuntimeError:
            pass
    _FORK_HELD_POOLS.clear()
    try:
        _POOLS_LOCK.release()
    except RuntimeError:
        pass
    try:
        _DEFAULT_POOL_LOCK.release()
    except RuntimeError:
        pass


def _after_fork_in_child() -> None:
    global _DEFAULT_POOL_LOCK, _POOLS_LOCK
    held = list(_FORK_HELD_POOLS)
    _FORK_HELD_POOLS.clear()
    _DEFAULT_POOL_LOCK = threading.RLock()
    _POOLS_LOCK = threading.RLock()
    _prune_return_unwind_after_fork_child()
    seen: set[int] = set()
    for pool in held + list(_LIVE_POOLS):
        if id(pool) in seen:
            continue
        seen.add(id(pool))
        try:
            pool._reset_after_fork()
        except Exception:  # noqa: BLE001 - never break a fork
            pass


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_before_fork_lock_all,
        after_in_parent=_after_fork_unlock_all,
        after_in_child=_after_fork_in_child,
    )


class ShardFDLRUPool:
    """Thread-safe, fork-safe LRU pool of read-only file descriptors with pin/refcount semantics.

    `acquire(path)` returns a PINNED fd (open or reused); `release(path, fd)` unpins it. Only unpinned descriptors are
    ever closed (LRU eviction above `max_open_fds`, `discard`, `close_all`); a descriptor that is pinned while being
    evicted / discarded / `close_all`-ed is retired and closed by its last `release`. The pool may therefore exceed
    `max_open_fds` only transiently, by the number of concurrently pinned descriptors (`overflow_events`).
    """

    def __init__(self, max_open_fds: int = DEFAULT_MAX_OPEN_FDS, *, n_datasets: int | None = None,
                 flags: int | None = None) -> None:
        max_open_fds = int(max_open_fds)
        if max_open_fds < 1:
            raise ValueError(f"max_open_fds must be >= 1, got {max_open_fds}")
        self.max_open_fds = max_open_fds
        self._flags = (os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)) if flags is None else int(flags)
        _accmode = self._flags & getattr(os, "O_ACCMODE", 3)
        self._io_mode = "r+b" if _accmode == os.O_RDWR else ("wb" if _accmode == os.O_WRONLY else "rb")
        self._lock = threading.RLock()
        self._lru: "OrderedDict[str, _FDEntry]" = OrderedDict()
        self._retired: dict[int, _FDEntry] = {}
        self._transferring_entry: _FDEntry | None = None
        self._pending_open_entries: set[_FDEntry] = set()
        self._pid = os.getpid()
        self._fork_gen = 0
        self._stats = {"hits": 0, "misses": 0, "evictions": 0, "opens": 0, "closes": 0, "open_errors": 0,
                       "peak_open": 0, "overflow_events": 0, "fork_resets": 0}
        self._warned_capacity = False
        with _POOLS_LOCK:
            _LIVE_POOLS.add(self)
        if n_datasets is not None:
            self.note_datasets(n_datasets)

    # ------------------------------------------------------------------------------------------- bookkeeping
    def note_datasets(self, n_datasets: int) -> None:
        if (not self._warned_capacity and self.max_open_fds < DEFAULT_MAX_OPEN_FDS
                and int(n_datasets) >= FD_POOL_WARN_DATASETS):
            self._warned_capacity = True
            warnings.warn(f"ShardFDLRUPool(max_open_fds={self.max_open_fds}) < {DEFAULT_MAX_OPEN_FDS} with "
                          f"{int(n_datasets)} datasets: expect LRU eviction churn", FDPoolCapacityWarning, stacklevel=2)

    def _n_open_locked(self) -> int:
        n = len(self._lru) + len(self._retired)
        t_ent = self._transferring_entry
        if t_ent is not None and not t_ent.closed:
            if (
                self._retired.get(t_ent.fd) is not t_ent
                and not any(e is t_ent for e in self._lru.values())
            ):
                n += 1
        if self._pending_open_entries:
            for p_ent in list(self._pending_open_entries):
                if (
                    p_ent.has_open_fd()
                    and p_ent is not t_ent
                    and self._retired.get(p_ent.fd) is not p_ent
                    and not any(e is p_ent for e in self._lru.values())
                ):
                    n += 1
        return n

    def _close_pending_entry(self, p_ent: _FDEntry | None) -> None:
        """Close an unindexed open `_FDEntry` at most once without FD-number aliasing (`Astra Pass-20..22`)."""
        if p_ent is None:
            return
        try:
            self._close_entry_once(p_ent)
        finally:
            self._pending_open_entries.discard(p_ent)

    @staticmethod
    def _close_entry_once(entry: _FDEntry) -> bool:
        """Close `entry` at most once via C-atomic `io.FileIO.close()` (`Astra Pass-21 P1 #5`, `Pass-22 P0 #12`).

        Handles BOTH pre-attached `FileIO` (even when `entry.fd == -1` mid-open) AND raw-FD entries without
        pre-attached `FileIO` by attaching `io.FileIO(fd, closefd=True)` BEFORE calling `fio.close()`, NEVER
        marking `entry._closed = True` ahead of the close syscall!"""
        if entry._closed:
            return False
        fio = entry._fileio
        if fio is not None:
            if not fio.closed:
                entry._fileio_inited = True
                try:
                    fio.close()
                except OSError:
                    pass
                if fio.closed:
                    entry._closed = True
                return True
            if entry._fileio_inited:
                entry._closed = True
                return False
            # Uninitialized `FileIO.__new__` placeholder: if `_opener` already recorded `entry.fd >= 0`
            # before aborting prior to C binding, clear placeholder and fall through to raw-FD close.
            if entry.fd < 0:
                return False
            entry._fileio = None
        if entry.fd < 0:
            return False
        # Raw-FD entry without attached `FileIO`: attach C-atomic `io.FileIO` FIRST so even an interrupt
        # right before `fio.close()` leaves `entry.closed == False` and retry closes it cleanly (`Astra Pass-22 P0 #12`)!
        fd_val = entry.fd
        for cand_mode in ("rb", "wb"):
            try:
                fio = io.FileIO(fd_val, cand_mode, closefd=True)
                entry._fileio = fio
                entry._fileio_inited = True
                break
            except OSError as exc:
                if exc.errno == errno.EBADF:
                    entry._closed = True
                    return False
                continue
        if entry._fileio is not None:
            fio = entry._fileio
            if fio.closed:
                entry._closed = True
                return False
            try:
                fio.close()
            except OSError:
                pass
            if fio.closed:
                entry._closed = True
            return True
        # Non-FileIO descriptor fallback (e.g. directory FD): close FIRST, THEN mark `_closed = True`.
        try:
            os.close(fd_val)
        except OSError as exc:
            if exc.errno == errno.EBADF:
                entry._closed = True
                return False
        entry._closed = True
        return True

    def _collect_returning_entries_on_stack(self) -> list[tuple[Any, _FDEntry, int]]:
        """Inspect surviving thread's stack for `acquire()` / `_acquire_with_gen()` frames already committed to
        returning a pinned `_FDEntry` so child `_reset_after_fork()` can rebind via `os.dup2` preserving exact
        `str | bytes` path keys (`Astra Pass-21 P0 #12`, `Pass-22 P0 #13`)."""
        out: list[tuple[Any, _FDEntry, int]] = []
        seen_ids: set[int] = set()
        try:
            f = sys._getframe(1)
        except ValueError:
            return out
        while f is not None:
            co_name = f.f_code.co_name
            if co_name in ("acquire", "_acquire_with_gen"):
                loc = f.f_locals
                if loc.get("self") is self and loc.get("_ready_to_return"):
                    pb = loc.get("pin_box")
                    if isinstance(pb, list) and pb and pb[0] is not None:
                        item = pb[0]
                        if (
                            isinstance(item, tuple)
                            and len(item) >= 3
                            and isinstance(item[1], _FDEntry)
                            and item[1].fd >= 0
                            and not item[1].closed
                            and id(item[1]) not in seen_ids
                        ):
                            seen_ids.add(id(item[1]))
                            out.append((item[0], item[1], int(item[2])))
            f = f.f_back
        return out

    def _rebind_returning_entries_in_child(
        self, returning_entries: Sequence[tuple[Any, _FDEntry, int]]
    ) -> None:
        """Rebind returning leases in child via `os.dup2(fresh_fd, e_ret.fd, inheritable=...)` onto child-private
        open file descriptions preserving exact parent inheritability & `str | bytes` keys (`Astra Pass-21..23`)."""
        for k_ret, e_ret, old_gen in returning_entries:
            try:
                want_inheritable = bool(os.get_inheritable(e_ret.fd))
            except OSError:
                want_inheritable = False
            try:
                fresh_fd = os.open(k_ret, self._flags)
                try:
                    if fresh_fd != e_ret.fd:
                        os.dup2(fresh_fd, e_ret.fd, inheritable=want_inheritable)
                    else:
                        try:
                            os.set_inheritable(e_ret.fd, want_inheritable)
                        except OSError:
                            pass
                finally:
                    if fresh_fd != e_ret.fd:
                        try:
                            os.close(fresh_fd)
                        except OSError:
                            pass
            except OSError:
                pass
            if e_ret._fileio is None and e_ret.fd >= 0 and not e_ret._closed:
                e_ret.attach_fileio(self._io_mode)
            e_ret.pins = 1
            e_ret.accepted_gens.add(old_gen)
            e_ret.accepted_gens.add(self._fork_gen)
            self._lru[k_ret] = e_ret

    def _close_transferring_locked(self) -> int:
        t_ent = self._transferring_entry
        if t_ent is None:
            return 0
        # Only close if not still referenced by `_lru` or `_retired` (those own their own cleanup).
        if t_ent.closed:
            self._transferring_entry = None
            return 0
        if (
            self._retired.get(t_ent.fd) is t_ent
            or any(e is t_ent for e in self._lru.values())
        ):
            self._transferring_entry = None
            return 0
        closed = self._close_entry_once(t_ent)
        self._transferring_entry = None
        if closed:
            self._stats["closes"] += 1
            return 1
        return 0

    def _reset_after_fork(self) -> None:
        """Child side of `fork()`: fresh reentrant lock, close all inherited pool descriptors (including any
        pre-attached C-atomic `FileIO` in `_pending_open_entries` — ZERO `/proc/self/fd` scanning or false-positive
        sweeps, `Astra Pass-22 P0 #11`), and rebind returning leases (`Astra Pass-21 P0 #12`)."""
        self._lock = threading.RLock()
        returning_entries = self._collect_returning_entries_on_stack()
        returning_obj_ids = {id(e_r) for _, e_r, _ in returning_entries}
        t_ent = self._transferring_entry
        self._transferring_entry = None
        if t_ent is not None and id(t_ent) not in returning_obj_ids:
            self._close_entry_once(t_ent)
        while self._lru:
            _, e = self._lru.popitem()
            if id(e) not in returning_obj_ids:
                self._close_entry_once(e)
        while self._retired:
            _, e = self._retired.popitem()
            if id(e) not in returning_obj_ids:
                self._close_entry_once(e)
        while self._pending_open_entries:
            p_ent = self._pending_open_entries.pop()
            if id(p_ent) in returning_obj_ids:
                continue
            if p_ent.has_open_fd():
                self._close_entry_once(p_ent)
        self._pid = os.getpid()
        self._fork_gen += 1
        self._stats["fork_resets"] += 1
        if returning_entries:
            self._rebind_returning_entries_in_child(returning_entries)

    def _drain_stale_pid_locked(self) -> int:
        """Close inherited parent FDs in-place with ZERO `/proc/self/fd` scanning and recoverable ownership before detach (`Astra Pass-18..22`)."""
        cur_pid = os.getpid()
        if self._pid == cur_pid:
            return self._close_transferring_locked()
        n_closed = 0
        returning_entries = self._collect_returning_entries_on_stack()
        returning_obj_ids = {id(e_r) for _, e_r, _ in returning_entries}
        t_ent = self._transferring_entry
        if t_ent is not None:
            if id(t_ent) not in returning_obj_ids and self._close_entry_once(t_ent):
                n_closed += 1
                self._stats["closes"] += 1
            if self._transferring_entry is t_ent:
                self._transferring_entry = None
        while self._lru:
            k_lru = next(iter(self._lru))
            e_lru = self._lru[k_lru]
            if id(e_lru) in returning_obj_ids:
                del self._lru[k_lru]
                continue
            # Establish recoverable ownership in `_transferring_entry` BEFORE detaching from `_lru` (`Astra Pass-19 P1 #7`)!
            try:
                self._transferring_entry = e_lru
                del self._lru[k_lru]
                if self._close_entry_once(e_lru):
                    n_closed += 1
                    self._stats["closes"] += 1
            finally:
                if not e_lru.closed and self._lru.get(k_lru) is not e_lru:
                    if self._close_entry_once(e_lru):
                        n_closed += 1
                        self._stats["closes"] += 1
                if self._transferring_entry is e_lru:
                    self._transferring_entry = None
        while self._retired:
            k_ret = next(iter(self._retired))
            e_ret = self._retired[k_ret]
            if id(e_ret) in returning_obj_ids:
                del self._retired[k_ret]
                continue
            try:
                self._transferring_entry = e_ret
                del self._retired[k_ret]
                if self._close_entry_once(e_ret):
                    n_closed += 1
                    self._stats["closes"] += 1
            finally:
                if not e_ret.closed and self._retired.get(k_ret) is not e_ret:
                    if self._close_entry_once(e_ret):
                        n_closed += 1
                        self._stats["closes"] += 1
                if self._transferring_entry is e_ret:
                    self._transferring_entry = None
        while self._pending_open_entries:
            p_ent = next(iter(self._pending_open_entries))
            if id(p_ent) not in returning_obj_ids and p_ent.has_open_fd():
                if self._close_entry_once(p_ent):
                    n_closed += 1
                    self._stats["closes"] += 1
            self._pending_open_entries.discard(p_ent)
        self._pid = cur_pid
        self._fork_gen += 1
        self._stats["fork_resets"] += 1
        if returning_entries:
            self._rebind_returning_entries_in_child(returning_entries)
        return n_closed

    def _check_pid_locked(self) -> list[int]:
        if self._pid == os.getpid():
            self._close_transferring_locked()
            return []
        self._drain_stale_pid_locked()
        return []

    def _evict_locked(self) -> int:
        n_closed = 0
        if self._n_open_locked() <= self.max_open_fds:
            return 0
        for key in list(self._lru):
            if self._n_open_locked() <= self.max_open_fds:
                break
            e_ev = self._lru.get(key)
            if e_ev is not None and e_ev.pins == 0:
                try:
                    self._transferring_entry = e_ev
                    del self._lru[key]
                    if self._close_entry_once(e_ev):
                        n_closed += 1
                        self._stats["evictions"] += 1
                        self._stats["closes"] += 1
                finally:
                    if not e_ev.closed and self._lru.get(key) is not e_ev:
                        if self._close_entry_once(e_ev):
                            n_closed += 1
                            self._stats["evictions"] += 1
                            self._stats["closes"] += 1
                    if self._transferring_entry is e_ev:
                        self._transferring_entry = None
        if self._n_open_locked() > self.max_open_fds:
            self._stats["overflow_events"] += 1
        return n_closed

    def _evict_all_idle_locked(self) -> int:
        """Evict every unpinned LRU entry (used to recover from `EMFILE`/`ENFILE` under tight FD limits)."""
        n_closed = 0
        for key in list(self._lru):
            e_ev = self._lru.get(key)
            if e_ev is not None and e_ev.pins == 0:
                try:
                    self._transferring_entry = e_ev
                    del self._lru[key]
                    if self._close_entry_once(e_ev):
                        n_closed += 1
                        self._stats["evictions"] += 1
                        self._stats["closes"] += 1
                finally:
                    if not e_ev.closed and self._lru.get(key) is not e_ev:
                        if self._close_entry_once(e_ev):
                            n_closed += 1
                            self._stats["evictions"] += 1
                            self._stats["closes"] += 1
                    if self._transferring_entry is e_ev:
                        self._transferring_entry = None
        return n_closed

    def _close_fds(self, fds: list[int]) -> None:
        # Consume caller-owned list directly with ZERO extra copy allocation (`Astra Pass-18 P1 #8`).
        rem = fds if isinstance(fds, list) else list(fds)
        n_tot = len(rem)
        while rem:
            fd_cur = -1
            try:
                fd_cur = rem.pop()
                os.close(fd_cur)
            except OSError:
                pass
            except BaseException:
                if fd_cur >= 0:
                    try:
                        os.close(fd_cur)
                    except OSError:
                        pass
                while rem:
                    try:
                        os.close(rem.pop())
                    except OSError:
                        pass
                raise
        if n_tot:
            self._stats["closes"] += n_tot

    # --------------------------------------------------------------------------------------------- pin API
    def _unpin_abandoned_entry(self, entry_info: tuple[str, _FDEntry, int]) -> None:
        """Release a pinned `_FDEntry` if a wrapper (`acquire` / `_acquire_with_gen`) aborts before returning (`Astra Pass-21 P1 #6`)."""
        k_ab, e_ab, gen_ab = entry_info
        with self._lock:
            if self._pid != os.getpid():
                self._drain_stale_pid_locked()
                return
            if gen_ab != self._fork_gen and gen_ab not in e_ab.accepted_gens:
                return
            if e_ab.closed:
                return
            if self._lru.get(k_ab) is e_ab:
                e_ab.pins = max(0, e_ab.pins - 1)
                if e_ab.pins == 0:
                    self._evict_locked()
            elif self._retired.get(e_ab.fd) is e_ab:
                e_ab.pins = max(0, e_ab.pins - 1)
                if e_ab.pins == 0:
                    try:
                        self._transferring_entry = e_ab
                        del self._retired[e_ab.fd]
                        if self._close_entry_once(e_ab):
                            self._stats["closes"] += 1
                    finally:
                        if not e_ab.closed and self._retired.get(e_ab.fd) is not e_ab:
                            if self._close_entry_once(e_ab):
                                self._stats["closes"] += 1
                        if self._transferring_entry is e_ab:
                            self._transferring_entry = None

    def _acquire_core(self, path: Any, *, wrap_lease: bool, _pin_box: list[Any] | None = None) -> Any:
        key = os.fspath(path)
        while True:
            with self._lock:
                self._drain_stale_pid_locked()
                gen = self._fork_gen
                e = self._lru.get(key)
                if e is not None and not e.closed:
                    res_hit: Any = _FDLease(e.fd, gen) if wrap_lease else (e.fd, gen)
                    self._lru.move_to_end(key)
                    self._stats["hits"] += 1
                    # Guard `e.pins = p0 + 1; return res_hit` inside `try ... except BaseException` so
                    # even a `KeyboardInterrupt` at the `return` line restores `e.pins` (`Astra Pass-15 P1 #13`).
                    p0 = e.pins
                    try:
                        e.pins = p0 + 1
                        if _pin_box is not None:
                            _pin_box[0] = (key, e, gen)
                        if self._fork_gen == gen and not e.closed and self._lru.get(key) is e:
                            return res_hit
                        if _pin_box is not None:
                            _pin_box[0] = None
                        if self._lru.get(key) is e:
                            e.pins = p0
                        continue
                    except BaseException:
                        if _pin_box is not None:
                            _pin_box[0] = None
                        e.pins = p0
                        raise
                self._stats["misses"] += 1
                # Evict down below capacity BEFORE releasing lock & opening so EMFILE cannot trigger when idle FDs exist.
                if self._n_open_locked() >= self.max_open_fds:
                    for k_ev in list(self._lru):
                        if self._n_open_locked() < self.max_open_fds:
                            break
                        ev_popped = self._lru.get(k_ev)
                        if ev_popped is not None and ev_popped.pins == 0:
                            try:
                                self._transferring_entry = ev_popped
                                del self._lru[k_ev]
                                if self._close_entry_once(ev_popped):
                                    self._stats["evictions"] += 1
                                    self._stats["closes"] += 1
                            finally:
                                if not ev_popped.closed and self._lru.get(k_ev) is not ev_popped:
                                    if self._close_entry_once(ev_popped):
                                        self._stats["evictions"] += 1
                                        self._stats["closes"] += 1
                                if self._transferring_entry is ev_popped:
                                    self._transferring_entry = None
                pre_open_pid = os.getpid()
                pre_open_gen = self._fork_gen
            # Pre-allocate & register `_FDEntry(-1)` with a pre-created `io.FileIO.__new__(io.FileIO)` BEFORE
            # `open(2)` runs so C stores `self->fd` directly onto `p_ent._fileio` atomically inside `FileIO.__init__`
            # — ZERO `os.open` C-return gap, ZERO `/proc/self/fd` scanning, ZERO false-positive FD closes, and
            # C-atomic `FileIO.close()` across forks, audit hooks, and losing-opener races (`Astra Pass-22 P0 #11/#12`)!
            fd = -1
            p_ent: _FDEntry | None = None
            e_new: _FDEntry | None = None
            try:
                p_ent = _FDEntry(-1)
                p_ent.owner_tid = threading.get_ident()
                self._pending_open_entries.add(p_ent)

                def _open_into_pending(ent_o: _FDEntry) -> int:
                    fio_o = io.FileIO.__new__(io.FileIO)
                    ent_o._fileio = fio_o
                    ent_o._fileio_inited = False
                    if (
                        os.open is _RAW_OS_OPEN
                        and (self._flags & getattr(os, "O_ACCMODE", 3)) == os.O_RDONLY
                        and (self._flags & ~_RDONLY_FILEIO_MASK) == 0
                    ):
                        fio_o.__init__(key, self._io_mode, closefd=True)
                        ent_o._fileio_inited = True
                        fd_o = fio_o.fileno()
                        ent_o.fd = fd_o
                        extra_fl = self._flags & _SETFL_MASK
                        if extra_fl and fcntl is not None:
                            cur_fl = fcntl.fcntl(fd_o, fcntl.F_GETFL)
                            fcntl.fcntl(fd_o, fcntl.F_SETFL, cur_fl | extra_fl)
                        return fd_o

                    def _opener(_p: Any, _f: int, _fl: int = self._flags, _e: _FDEntry = ent_o) -> int:
                        _fd_r = os.open(_p, _fl)
                        _e.fd = _fd_r
                        return _fd_r

                    fio_o.__init__(
                        key,
                        self._io_mode,
                        closefd=True,
                        opener=_opener,
                    )
                    ent_o._fileio_inited = True
                    fd_o = fio_o.fileno()
                    ent_o.fd = fd_o
                    return fd_o

                try:
                    fd = _open_into_pending(p_ent)
                except OSError as exc:
                    if exc.errno in (errno.EMFILE, errno.ENFILE):
                        with self._lock:
                            evicted_any = self._evict_all_idle_locked() > 0
                        if evicted_any:
                            try:
                                fd = _open_into_pending(p_ent)
                            except OSError:
                                with self._lock:
                                    self._stats["open_errors"] += 1
                                raise
                        else:
                            with self._lock:
                                self._stats["open_errors"] += 1
                            raise
                    else:
                        with self._lock:
                            self._stats["open_errors"] += 1
                        raise
                # If a fork occurred across `open(2)` (e.g. `"open"` audit hook), close our post-hook
                # `p_ent` in the child via C-atomic `FileIO.close()` and re-acquire cleanly (`Astra Pass-21 P1 #4`).
                if os.getpid() != pre_open_pid:
                    self._close_pending_entry(p_ent)
                    p_ent = None
                    fd = -1
                    continue
                with self._lock:
                    self._drain_stale_pid_locked()
                    if self._fork_gen != pre_open_gen or os.getpid() != pre_open_pid or p_ent.closed:
                        self._close_pending_entry(p_ent)
                        p_ent = None
                        fd = -1
                        continue
                    existing = self._lru.get(key)
                    if existing is not None and not existing.closed:
                        # Another thread raced and opened `key` while we were in `open(2)`: close our spare FD via C-atomic FileIO!
                        self._close_pending_entry(p_ent)
                        p_ent = None
                        fd = -1
                        gen_ex = self._fork_gen
                        res_ex: Any = _FDLease(existing.fd, gen_ex) if wrap_lease else (existing.fd, gen_ex)
                        self._lru.move_to_end(key)
                        p0_ex = existing.pins
                        try:
                            existing.pins = p0_ex + 1
                            if _pin_box is not None:
                                _pin_box[0] = (key, existing, gen_ex)
                            if self._fork_gen == gen_ex and not existing.closed and self._lru.get(key) is existing:
                                return res_ex
                            if _pin_box is not None:
                                _pin_box[0] = None
                            if self._lru.get(key) is existing:
                                existing.pins = p0_ex
                            continue
                        except BaseException:
                            if _pin_box is not None:
                                _pin_box[0] = None
                            existing.pins = p0_ex
                            raise
                    gen_ins = self._fork_gen
                    e_new = p_ent
                    e_new.pins = 1
                    self._lru[key] = e_new
                    self._pending_open_entries.discard(e_new)
                    p_ent = None
                    fd = -1
                    self._stats["opens"] += 1
                    self._evict_locked()
                    self._stats["peak_open"] = max(self._stats["peak_open"], self._n_open_locked())
                    res_new: Any = _FDLease(e_new.fd, gen_ins) if wrap_lease else (e_new.fd, gen_ins)
                    if _pin_box is not None:
                        _pin_box[0] = (key, e_new, gen_ins)
                    if self._fork_gen == gen_ins and not e_new.closed and self._lru.get(key) is e_new:
                        return res_new
                    if _pin_box is not None:
                        _pin_box[0] = None
                    if self._lru.get(key) is e_new:
                        del self._lru[key]
                    self._close_pending_entry(e_new)
                    e_new = None
                    continue
            except BaseException:
                if _pin_box is not None:
                    _pin_box[0] = None
                if e_new is not None:
                    with self._lock:
                        if self._lru.get(key) is e_new:
                            del self._lru[key]
                    self._close_pending_entry(e_new)
                if p_ent is not None and p_ent is not e_new:
                    self._close_pending_entry(p_ent)
                raise

    @register_return_guarded
    def _acquire_with_gen(self, path: Any) -> tuple[int, int]:
        code_wg = ShardFDLRUPool._acquire_with_gen.__code__
        while True:
            pin_box: list[Any] = [None]
            _ready_to_return = False
            unpin_done = [False]

            def _unpin_once(_s: "ShardFDLRUPool" = self, _pb: list[Any] = pin_box, _d: list[bool] = unpin_done) -> None:
                if not _d[0]:
                    _d[0] = True
                    e_u = _pb[0]
                    _pb[0] = None
                    if e_u is not None:
                        _s._unpin_abandoned_entry(e_u)

            try:
                pair = self._acquire_core(path, wrap_lease=False, _pin_box=pin_box)
                _ready_to_return = True
                if self._pid == os.getpid() and (
                    pair[1] == self._fork_gen
                    or (pin_box[0] is not None and pair[1] in pin_box[0][1].accepted_gens)
                ):
                    if pin_box[0] is not None:
                        arm_return_unwind(code_wg, _unpin_once)
                else:
                    _ready_to_return = False
                    _unpin_once()
                    continue
            except BaseException:
                disarm_return_unwind(code_wg)
                _unpin_once()
                raise
            return pair

    @register_return_guarded
    def acquire(self, path: Any) -> int:
        code_aq = ShardFDLRUPool.acquire.__code__
        while True:
            pin_box: list[Any] = [None]
            _ready_to_return = False
            unpin_done = [False]

            def _unpin_once(_s: "ShardFDLRUPool" = self, _pb: list[Any] = pin_box, _d: list[bool] = unpin_done) -> None:
                if not _d[0]:
                    _d[0] = True
                    e_u = _pb[0]
                    _pb[0] = None
                    if e_u is not None:
                        _s._unpin_abandoned_entry(e_u)

            try:
                lease = self._acquire_core(path, wrap_lease=True, _pin_box=pin_box)
                _ready_to_return = True
                l_gen = getattr(lease, "_fork_gen", None)
                if self._pid == os.getpid() and (
                    l_gen == self._fork_gen
                    or (pin_box[0] is not None and l_gen in pin_box[0][1].accepted_gens)
                ):
                    if pin_box[0] is not None:
                        arm_return_unwind(code_aq, _unpin_once)
                else:
                    _ready_to_return = False
                    _unpin_once()
                    continue
            except BaseException:
                disarm_return_unwind(code_aq)
                _unpin_once()
                raise
            return lease

    def _release_with_gen(self, path: Any, fd: int, gen: int | None) -> None:
        key = os.fspath(path)
        with self._lock:
            if self._pid != os.getpid():
                self._drain_stale_pid_locked()
                return
            e = self._lru.get(key)
            if e is not None and e.fd == fd:
                if gen is not None and gen != self._fork_gen and gen not in e.accepted_gens:
                    return
                e.pins = max(0, e.pins - 1)
                if e.pins == 0:
                    self._evict_locked()
            else:
                r = self._retired.get(fd)
                if r is not None:
                    if gen is not None and gen != self._fork_gen and gen not in r.accepted_gens:
                        return
                    r.pins = max(0, r.pins - 1)
                    if r.pins == 0:
                        try:
                            self._transferring_entry = r
                            del self._retired[fd]
                            if self._close_entry_once(r):
                                self._stats["closes"] += 1
                        finally:
                            if not r.closed and self._retired.get(fd) is not r:
                                if self._close_entry_once(r):
                                    self._stats["closes"] += 1
                            if self._transferring_entry is r:
                                self._transferring_entry = None

    def release(self, path: Any, fd: int) -> None:
        gen = getattr(fd, "_fork_gen", None)
        self._release_with_gen(path, int(fd), gen)

    @contextmanager
    def pinned(self, path: Any) -> Iterator[int]:
        fd = -1
        gen: int | None = None
        try:
            fd, gen = self._acquire_with_gen(path)
            yield fd
        finally:
            if fd >= 0:
                self._release_with_gen(path, fd, gen)

    # ------------------------------------------------------------------------------------------ helpers
    def pread(self, path: Any, n: int, offset: int) -> bytes:
        with self.pinned(path) as fd:
            return os.pread(fd, int(n), int(offset))

    def read_exact(self, path: Any, n: int, offset: int) -> bytes:
        """`pread` loop until `n` bytes (short reads) -- raises `EOFError` past end of file."""
        n, offset = int(n), int(offset)
        chunks: list[bytes] = []
        with self.pinned(path) as fd:
            got = 0
            while got < n:
                b = os.pread(fd, n - got, offset + got)
                if not b:
                    raise EOFError(f"{os.fspath(path)}: wanted {n} bytes at {offset}, got {got}")
                chunks.append(b)
                got += len(b)
        return b"".join(chunks)

    def fadvise(self, path: Any, offset: int, length: int, advice: int | None = None) -> bool:
        if not hasattr(os, "posix_fadvise"):
            return False
        adv = getattr(os, "POSIX_FADV_WILLNEED", None) if advice is None else advice
        if adv is None:
            return False
        try:
            with self.pinned(path) as fd:
                os.posix_fadvise(fd, int(offset), int(length), adv)
            return True
        except OSError:
            return False

    def discard(self, path: Any) -> None:
        """Forget `path`: close now if unpinned, else retire (closed by the last release)."""
        key = os.fspath(path)
        with self._lock:
            self._drain_stale_pid_locked()
            e = self._lru.get(key)
            if e is not None:
                if e.pins == 0:
                    try:
                        self._transferring_entry = e
                        del self._lru[key]
                        if self._close_entry_once(e):
                            self._stats["closes"] += 1
                    finally:
                        if not e.closed and self._lru.get(key) is not e:
                            if self._close_entry_once(e):
                                self._stats["closes"] += 1
                        if self._transferring_entry is e:
                            self._transferring_entry = None
                else:
                    # Register `_transferring_entry` BEFORE detaching from `_lru` so a fork or interrupt
                    # at ANY line retains recoverable ownership (`Astra Pass-19 P1 #7`)!
                    gen_mv = self._fork_gen
                    e_mv: _FDEntry | None = None
                    try:
                        self._transferring_entry = e
                        del self._lru[key]
                        e_mv = e
                        if self._fork_gen == gen_mv and not e_mv.closed:
                            self._retired[e_mv.fd] = e_mv
                        if self._transferring_entry is e_mv:
                            self._transferring_entry = None
                    except BaseException:
                        if self._fork_gen == gen_mv and not e.closed and e.fd not in self._retired:
                            self._lru[key] = e
                        if self._transferring_entry is e:
                            self._transferring_entry = None
                        raise

    def evict_idle_fds(self) -> int:
        """Close all currently unpinned idle FDs in this pool (e.g. for external `EMFILE` recovery)."""
        with self._lock:
            n_stale = self._drain_stale_pid_locked()
            n_ev = self._evict_all_idle_locked()
            return n_stale + n_ev

    def close_all(self) -> None:
        with self._lock:
            self._drain_stale_pid_locked()
            for key in list(self._lru):
                e = self._lru.get(key)
                if e is None:
                    continue
                if e.pins == 0:
                    c_popped: _FDEntry | None = None
                    try:
                        self._transferring_entry = e
                        del self._lru[key]
                        c_popped = e
                        if self._close_entry_once(c_popped):
                            self._stats["closes"] += 1
                    finally:
                        if not e.closed and self._lru.get(key) is not e:
                            if self._close_entry_once(e):
                                self._stats["closes"] += 1
                        if self._transferring_entry is e:
                            self._transferring_entry = None
                else:
                    # Register `_transferring_entry` BEFORE detaching from `_lru` (`Astra Pass-19 P1 #7`)!
                    gen_mv = self._fork_gen
                    try:
                        self._transferring_entry = e
                        del self._lru[key]
                        if self._fork_gen == gen_mv and not e.closed:
                            self._retired[e.fd] = e
                        if self._transferring_entry is e:
                            self._transferring_entry = None
                    except BaseException:
                        if self._fork_gen == gen_mv and not e.closed and e.fd not in self._retired:
                            self._lru[key] = e
                        if self._transferring_entry is e:
                            self._transferring_entry = None
                        raise

    def open_fds(self) -> int:
        with self._lock:
            return self._n_open_locked()

    def stats(self) -> dict[str, int]:
        with self._lock:
            s = dict(self._stats)
            s["open_fds"] = self._n_open_locked()
            s["pinned"] = sum(1 for e in self._lru.values() if e.pins) + len(self._retired)
            s["max_open_fds"] = self.max_open_fds
            return s

    def __del__(self) -> None:
        try:
            if self._pid == os.getpid():
                t_ent = getattr(self, "_transferring_entry", None)
                if t_ent is not None:
                    self._close_entry_once(t_ent)
                for e in list(self._lru.values()):
                    self._close_entry_once(e)
                for e in list(self._retired.values()):
                    self._close_entry_once(e)
                for p_ent in list(getattr(self, "_pending_open_entries", ())):
                    self._close_pending_entry(p_ent)
        except Exception:  # noqa: BLE001 - interpreter teardown
            pass


class PreadFilePool(ShardFDLRUPool):
    """`ShardFDLRUPool` for direct tar-wave mega-manifests (`pread` / `read_exact` at arbitrary offsets)."""


_DEFAULT_POOL_LOCK = threading.RLock()
_DEFAULT_POOL: list[ShardFDLRUPool | None] = [None]


def get_default_shard_fd_pool() -> ShardFDLRUPool:
    """Process-wide pool used by `VOSShardHandle` (`VOS_SHARD_MAX_OPEN_FDS` env overrides 512)."""
    p = _DEFAULT_POOL[0]
    if p is None:
        with _DEFAULT_POOL_LOCK:
            p = _DEFAULT_POOL[0]
            if p is None:
                n = int(os.environ.get("VOS_SHARD_MAX_OPEN_FDS", DEFAULT_MAX_OPEN_FDS) or DEFAULT_MAX_OPEN_FDS)
                p = ShardFDLRUPool(max_open_fds=n)
                _DEFAULT_POOL[0] = p
    return p


def evict_default_fd_pool_idle() -> int:
    """Evict all unpinned idle FDs from live pools (returns number of FDs freed, for `EMFILE` recovery)."""
    with _POOLS_LOCK:
        pools = list(_LIVE_POOLS)
    freed = 0
    for pool in pools:
        freed += pool.evict_idle_fds()
    return freed


def set_default_shard_fd_pool(pool: ShardFDLRUPool | None) -> ShardFDLRUPool | None:
    """Swap the process-wide pool (returns the previous one; the caller owns closing it)."""
    with _DEFAULT_POOL_LOCK:
        prev = _DEFAULT_POOL[0]
        _DEFAULT_POOL[0] = pool
    return prev


def compute_budget_scaled_domain_probs(
    base_probs: Mapping[str, float],
    eligible_rows: Mapping[str, int],
    total_budget_clips: float,
    repeat_limit: float | Mapping[str, float] = 5.0,
    *,
    return_report: bool = False,
) -> dict[str, float] | tuple[dict[str, float], dict[str, Any]]:
    """Exact FP64 water-filling of domain probabilities under per-domain repeat caps.

    `cap_d = repeat_limit_d * eligible_rows_d / total_budget_clips`; returns `p` with `sum(p) == 1` (FP64 rounding) and
    `p_d <= cap_d` for every domain whenever `sum_d cap_d >= 1` (feasible). Water-filling: repeatedly lock every domain
    whose proportional share `rem * b_d / sum_free b` exceeds its cap at exactly `cap_d`, redistribute the rest in
    proportion to the base weights. Keys are processed in sorted order with `math.fsum`, so the result is independent of
    dict order and bit-identical across ranks. Infeasible -> `p_d = cap_d / sum(cap)` + `G19BudgetInfeasibleWarning`.
    `eligible_rows_d == 0` or `base_d <= 0` (or non-finite) -> `p_d = 0.0`.
    """
    budget = float(total_budget_clips)
    if not math.isfinite(budget) or budget <= 0.0:
        raise ValueError(f"total_budget_clips must be finite and > 0, got {total_budget_clips!r}")
    keys = sorted({str(k) for k in base_probs} | {str(k) for k in eligible_rows})
    bp = {str(k): v for k, v in base_probs.items()}
    er = {str(k): v for k, v in eligible_rows.items()}

    def _limit_exact(k: str) -> Fraction:
        r_raw = repeat_limit.get(k, repeat_limit.get("*", 0.0)) if isinstance(repeat_limit, Mapping) else repeat_limit
        if isinstance(r_raw, Fraction):
            if r_raw < 0:
                raise ValueError(f"repeat_limit for {k!r} must be >= 0, got {r_raw!r}")
            return r_raw
        r = float(r_raw)
        if not math.isfinite(r) or r < 0.0:
            raise ValueError(f"repeat_limit for {k!r} must be finite and >= 0, got {r!r}")
        return Fraction(r)

    budget_exact = (
        total_budget_clips
        if isinstance(total_budget_clips, Fraction)
        else (
            Fraction(total_budget_clips)
            if isinstance(total_budget_clips, int) and not isinstance(total_budget_clips, bool)
            else Fraction(budget)
        )
    )
    base: dict[str, float] = {}
    caps: dict[str, float] = {}
    lims_exact: dict[str, Fraction] = {}
    for k in keys:
        n = int(er.get(k, 0) or 0)
        b = float(bp.get(k, 0.0) or 0.0)
        if not math.isfinite(b) or b < 0.0:
            b = 0.0
        if n <= 0:
            b = 0.0
        base[k] = b
        lim_ex = _limit_exact(k) * max(n, 0)
        lims_exact[k] = lim_ex
        cap_ex = lim_ex / budget_exact
        try:
            lim_f = float(lim_ex)
        except OverflowError:
            lim_f = math.inf
        try:
            c = float(cap_ex)
        except OverflowError:
            c = math.inf
        if math.isfinite(c):
            while c > 0.0 and math.isfinite(lim_f) and c * budget > lim_f:  # strict in FP64: fl(cap * budget) <= lim
                c = math.nextafter(c, 0.0)
        caps[k] = c
    active = [k for k in keys if base[k] > 0.0]
    out = {k: 0.0 for k in keys}
    report: dict[str, Any] = {"total_budget_clips": budget, "feasible": True, "caps": dict(caps), "locked": [],
                              "infeasible_mass": 0.0}
    if not active:
        report["domain_probs"] = dict(out)
        return (out, report) if return_report else out
    # Rescale positive base weights by their max so `math.fsum` never overflows on 1e308 weights!
    max_b = max(base[k] for k in active)
    base_norm = {k: (base[k] / max_b if max_b > 0.0 else 0.0) for k in active}
    lim_sum_exact = sum((lims_exact[k] for k in active), Fraction(0))
    cap_sum_clamped = math.fsum(min(caps[k], 1.0) for k in active)
    if lim_sum_exact < budget_exact:
        report["feasible"] = False
        report["infeasible_mass"] = max(0.0, float(Fraction(1) - lim_sum_exact / budget_exact))
        if lim_sum_exact <= 0:
            tot = math.fsum(base_norm[k] for k in active)
            for k in active:
                out[k] = base_norm[k] / tot
        else:
            for k in active:
                out[k] = float(lims_exact[k] / lim_sum_exact)
        if lim_sum_exact > 0:
            try:
                report["max_repeat_factor"] = float(budget_exact / lim_sum_exact)
            except OverflowError:
                report["max_repeat_factor"] = math.inf
        else:
            report["max_repeat_factor"] = math.inf
        report["domain_probs"] = dict(out)
        warnings.warn(G19BudgetInfeasibleWarning(
            f"budget-scaled repeat cap infeasible: sum(repeat_limit_d * eligible_rows_d) = {float(lim_sum_exact):.6g} < "
            f"total_budget_clips = {budget:.6g}; using proportional cap normalisation (every domain exceeds its cap by "
            f"x{report['max_repeat_factor']:.4g})", report), stacklevel=2)
        return (out, report) if return_report else out
    if cap_sum_clamped < 1.0:
        # Respect reported downward-rounded caps strictly (`out[k] <= report["caps"][k]`)
        for k in active:
            out[k] = min(caps[k], float(lims_exact[k] / lim_sum_exact))
        report["locked"] = list(active)
        report["max_repeat_factor"] = 1.0
        report["domain_probs"] = dict(out)
        return (out, report) if return_report else out
    min_pos_f64 = math.nextafter(0.0, 1.0)
    locked: dict[str, float] = {}
    free = list(active)
    while free:
        rem = 1.0 - math.fsum(locked.values())
        if rem <= 0.0:
            # Preserve positive eligibility for remaining active domains with positive caps when FP64 rounding exhausted `rem` (`Astra Pass-8 P1 #4`).
            for k in free:
                locked[k] = min(caps[k], min_pos_f64) if (base[k] > 0.0 and caps[k] > 0.0) else 0.0
            break
        # Rescale remaining free weights by max(free) on EVERY iteration so extreme ratios like
        # `[1e308, 1e-320]` never underflow remaining positive domains after the dominant domain locks
        # (`Astra Pass-6 P1 #17`).
        max_free = max(base[k] for k in free)
        if max_free <= 0.0:
            for k in free:
                locked[k] = 0.0
            break
        free_norm = {k: base[k] / max_free for k in free}
        wsum = math.fsum(free_norm[k] for k in free)
        if wsum <= 0.0:
            for k in free:
                locked[k] = 0.0
            break
        # Check BOTH FP64 trial share AND exact Fraction share against `caps[k]` so 1-ULP IEEE-754
        # division deficits (`0.6 / 1.6 < 0.375`) never skip locking a binding cap (`Astra Pass-7 P1 #18`).
        rem_ex = Fraction(rem)
        base_free_ex = {k: Fraction(base[k]) for k in free}
        wsum_ex = sum(base_free_ex.values(), Fraction(0))
        viol = [
            k
            for k in free
            if (rem * (free_norm[k] / wsum) > caps[k])
            or (math.isfinite(caps[k]) and wsum_ex > 0 and rem_ex * base_free_ex[k] > Fraction(caps[k]) * wsum_ex)
        ]
        if viol:
            for k in viol:
                locked[k] = caps[k]
            report["locked"] += viol
            free = [k for k in free if k not in locked]
            continue
        for k in free:
            val_k = min(caps[k], rem * (free_norm[k] / wsum))
            if val_k == 0.0 and base[k] > 0.0 and caps[k] > 0.0 and rem > 0.0:
                val_k = min(caps[k], min_pos_f64)
            locked[k] = val_k
        break
    out.update(locked)
    report["domain_probs"] = dict(out)
    return (out, report) if return_report else out


def budget_scale_clip_probs(
    probs: "np.ndarray | None",
    dataset_ids: "np.ndarray",
    dataset_names: Sequence[str],
    total_budget_clips: int | float,
    repeat_limit: float | Fraction | Mapping[str, float | Fraction] = 5.0,
    *,
    raw_domain_weights: Mapping[str, float] | None = None,
) -> tuple["np.ndarray", dict[str, Any]]:
    """Per-clip probabilities with the budget-scaled per-domain repeat cap applied (`DistributedVOSLoader`).

    Domain shares come from `probs` (natural `N_d / N` when `None`, or `raw_domain_weights` when provided to
    avoid pre-waterfill subnormal underflow on extreme weight ratios like `[1e308, 1e-320]`); eligible rows
    are the domain's rows with `p > 0` (all rows when `None`). Each domain's clip probabilities are rescaled
    by `p_new_d / p_old_d` (within-domain proportions preserved). When no cap binds (feasible, nothing locked,
    and input per-clip domain sums already obey FP64 caps) the input is returned UNCHANGED."""
    ids = np.asarray(dataset_ids, dtype=np.int64)
    n = int(ids.shape[0])
    n_ds = len(dataset_names)
    shares: dict[str, float] = {}
    elig: dict[str, int] = {}
    valid_mask = (ids >= 0) & (ids < n_ds)
    valid_ids = ids[valid_mask]
    if probs is None:
        cnts = np.bincount(valid_ids, minlength=n_ds)
        inv_n = 1.0 / float(max(1, n))
        for ds_i, name in enumerate(dataset_names):
            cnt = int(cnts[ds_i])
            shares[str(name)] = float(cnt) * inv_n
            elig[str(name)] = cnt
    else:
        p_arr = np.asarray(probs, dtype=np.float64)
        p_valid = p_arr[valid_mask]
        pos_valid = p_valid > 0.0
        elig_cnts = np.bincount(valid_ids[pos_valid], minlength=n_ds)
        # Exact sorted FP64 per-domain sums without O(rows * domains) mask retention
        buckets: list[list[float]] = [[] for _ in range(n_ds)]
        for ds_val, pv in zip(valid_ids.tolist(), p_valid.tolist()):
            buckets[ds_val].append(pv)
        for ds_i, name in enumerate(dataset_names):
            shares[str(name)] = math.fsum(buckets[ds_i])
            elig[str(name)] = int(elig_cnts[ds_i])
    wf_base: dict[str, float] = dict(shares)
    if raw_domain_weights is not None:
        for ds_i, name in enumerate(dataset_names):
            sname = str(name)
            if elig[sname] > 0 and sname in raw_domain_weights:
                rw = float(raw_domain_weights[sname])
                if math.isfinite(rw) and rw >= 0.0:
                    wf_base[sname] = rw
    new, report = compute_budget_scaled_domain_probs(wf_base, elig, total_budget_clips, repeat_limit,
                                                     return_report=True)
    report["domain_probs"] = new
    report["domain_shares_before"] = shares
    report["eligible_rows"] = elig
    budget_f = float(total_budget_clips)

    def _lim_d_f(sname: str) -> float:
        r_raw = repeat_limit.get(sname, repeat_limit.get("*", 0.0)) if isinstance(repeat_limit, Mapping) else repeat_limit
        r_ex = r_raw if isinstance(r_raw, Fraction) else Fraction(float(r_raw))
        try:
            return float(r_ex * elig[sname])
        except OverflowError:
            return math.inf

    input_violates_cap = False
    if report["feasible"]:
        for name in dataset_names:
            sname = str(name)
            if elig[sname] <= 0:
                continue
            cap_d = report["caps"][sname]
            lim_d_f = _lim_d_f(sname)
            if (math.isfinite(cap_d) and shares[sname] > cap_d) or (
                math.isfinite(lim_d_f) and shares[sname] * budget_f > lim_d_f
            ):
                input_violates_cap = True
                break
    report["applied"] = bool(report["locked"]) or (not report["feasible"]) or input_violates_cap
    if not report["applied"] and raw_domain_weights is None:
        return probs, report
    min_pos_f64 = math.nextafter(0.0, 1.0)
    if probs is None:
        per_ds_val = np.zeros(n_ds, dtype=np.float64)
        for ds_i, name in enumerate(dataset_names):
            sname = str(name)
            cnt_d = elig[sname]
            if cnt_d > 0:
                v_d = new[sname] / float(cnt_d)
                if new[sname] > 0.0 and v_d == 0.0:
                    cap_d = report["caps"][sname]
                    lim_d_f = _lim_d_f(sname)
                    if (not report["feasible"]) or (
                        (not math.isfinite(cap_d) or math.fsum([min_pos_f64] * cnt_d) <= cap_d)
                        and (not math.isfinite(lim_d_f) or math.fsum([min_pos_f64] * cnt_d) * budget_f <= lim_d_f)
                    ):
                        v_d = min_pos_f64
                if report["feasible"]:
                    cap_d = report["caps"][sname]
                    lim_d_f = _lim_d_f(sname)
                    # Strictly enforce per-clip FP64 domain sum bound (`Astra Pass-6 P1 #18`).
                    while v_d > 0.0 and (
                        (math.isfinite(cap_d) and math.fsum([v_d] * cnt_d) > cap_d)
                        or (math.isfinite(lim_d_f) and math.fsum([v_d] * cnt_d) * budget_f > lim_d_f)
                    ):
                        v_d = math.nextafter(v_d, 0.0)
                per_ds_val[ds_i] = v_d
        out = np.zeros(n, dtype=np.float64)
        out[valid_mask] = per_ds_val[valid_ids]
    else:
        out = np.zeros(n, dtype=np.float64)
        p_arr = np.asarray(probs, dtype=np.float64)
        for ds_i, name in enumerate(dataset_names):
            sname = str(name)
            target_d = new[sname]
            if target_d <= 0.0:
                continue
            dm = (ids == ds_i) & (p_arr > 0.0)
            p_sub = p_arr[dm]
            if p_sub.size == 0:
                continue
            # Scale by max(p_sub) first so subnormal rows (e.g. 1e-320) never overflow `target / share` to inf * 1e-320 -> NaN!
            p_max = float(p_sub.max())
            if p_max <= 0.0:
                continue
            w_sub = p_sub / p_max
            w_sum = math.fsum(w_sub.tolist())
            if w_sum > 0.0:
                sub_out = target_d * (w_sub / w_sum)
                if np.any(sub_out == 0.0):
                    # Preserve positive eligibility on subnormal target_d so feasible integer domain caps stay active (`Astra Pass-8 P1 #4`).
                    cap_d = report["caps"][sname]
                    lim_d_f = _lim_d_f(sname)
                    cand_out = np.where(sub_out > 0.0, sub_out, min_pos_f64)
                    cand_sum = math.fsum(cand_out.tolist())
                    if (not report["feasible"]) or (
                        (not math.isfinite(cap_d) or cand_sum <= cap_d)
                        and (not math.isfinite(lim_d_f) or cand_sum * budget_f <= lim_d_f)
                    ):
                        sub_out = cand_out
                if report["feasible"]:
                    cap_d = report["caps"][sname]
                    lim_d_f = _lim_d_f(sname)
                    dom_sum = math.fsum(sub_out.tolist())
                    while dom_sum > 0.0 and (
                        (math.isfinite(cap_d) and dom_sum > cap_d)
                        or (math.isfinite(lim_d_f) and dom_sum * budget_f > lim_d_f)
                    ):
                        sub_out = np.nextafter(sub_out, 0.0)
                        dom_sum = math.fsum(sub_out.tolist())
                out[dm] = sub_out
    tot = math.fsum(out.tolist())
    if tot > 0.0 and abs(tot - 1.0) > 1e-12:
        if report["feasible"]:
            # Distribute tiny slack onto unlocked domains with cap headroom instead of pushing locked domains over cap.
            locked_set = set(report.get("locked", ()))
            slack = 1.0 - tot
            if slack > 0.0:
                for ds_i, name in enumerate(dataset_names):
                    sname = str(name)
                    if sname in locked_set or elig[sname] <= 0:
                        continue
                    dm = (ids == ds_i) & (out > 0.0)
                    cnt_d = int(np.count_nonzero(dm))
                    if cnt_d <= 0:
                        continue
                    cap_d = report["caps"][sname]
                    cur_d = math.fsum(out[dm].tolist())
                    room = (cap_d - cur_d) if math.isfinite(cap_d) else slack
                    add_d = min(slack, max(0.0, room))
                    if add_d > 0.0:
                        out[dm] = out[dm] + (add_d / float(cnt_d))
                        slack -= add_d
                    if slack <= 1e-15:
                        break
            else:
                out = out / tot
        else:
            out = out / tot
    return out, report


def resolve_gmoe_bias_freeze_frac(spec: float | str | None, fp8_bf16_cooldown_frac: float | None, *,
                                  fp8_enabled: bool = True, warn: bool = True) -> float:
    """GMoE route-bias freeze fraction: `None`/"legacy" -> 0.90, "auto" -> `1 - cooldown` when FP8 cooldown is
    configured, `0.995` on Pure-BF16 (`fp8_enabled=False`, avoiding premature dead-expert drift), and `0.90` when
    FP8 is enabled with `cooldown == 0`; or an explicit float in (0, 1]. Warns (`GMoEBiasFreezeMisalignmentWarning`)
    when FP8 is enabled, a BF16 cooldown is configured and the freeze precedes it (`freeze < 1 - cooldown`)."""
    c = float(fp8_bf16_cooldown_frac or 0.0)
    if not math.isfinite(c) or c < 0.0 or c >= 1.0:
        raise ValueError(f"fp8_bf16_cooldown_frac must be in [0, 1), got {fp8_bf16_cooldown_frac!r}")
    s = "legacy" if spec is None else spec
    if isinstance(s, str):
        low = s.strip().lower()
        if low in ("", "legacy"):
            f = GMOE_LEGACY_BIAS_FREEZE_FRAC
        elif low == "auto":
            if not fp8_enabled:
                f = GMOE_PURE_BF16_BIAS_FREEZE_FRAC
            elif c > 0.0:
                f = 1.0 - c
            else:
                f = GMOE_LEGACY_BIAS_FREEZE_FRAC
        else:
            f = float(low)
    else:
        f = float(s)
    if not math.isfinite(f) or f <= 0.0 or f > 1.0:
        raise ValueError(f"gmoe_bias_freeze_frac must be in (0, 1], 'legacy' or 'auto'; got {spec!r}")
    if warn and fp8_enabled and c > 0.0 and f < (1.0 - c) - 1e-12:
        warnings.warn(
            f"GMoE route-bias freeze at progress {f:.4f} PRECEDES the FP8->BF16 cooldown at {1.0 - c:.4f} "
            f"(--fp8-bf16-cooldown-frac {c:g}): biases stay frozen for {100.0 * ((1.0 - c) - f):.2f}% of the run while "
            "FP8 is still active (dead-expert drift, g24b). Use --gmoe-bias-freeze-frac auto to align.",
            GMoEBiasFreezeMisalignmentWarning, stacklevel=2)
    return f


def nan_safe_zero_anchor(t: torch.Tensor) -> torch.Tensor:
    """Exact `+-0.0` scalar that keeps `t`'s producers in the autograd graph with exactly-zero grads.

    Uses one element through `nan_to_num`, so a NaN/Inf anywhere in `t` can neither poison the loss (`0 * inf`) nor the
    grads; no full-tensor reduction. Dynamo-safe (pure tensor ops, no data-dependent control flow)."""
    if t.numel() == 0:
        x = t.sum()
    elif t.ndim == 0:
        x = t
    else:
        x = t[(0,) * t.ndim]
    return torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0) * 0.0


def nan_safe_param_zero_anchor(
    params: Sequence[torch.Tensor],
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Exact `+-0.0` parameter-level anchor for `DDP(static_graph=True)` (never traverses non-finite activations).

    Anchoring leaf `nn.Parameter`s directly guarantees finite 0.0 loss AND finite 0.0 parameter gradients even if an
    inactive/dropped head produced NaN/Inf intermediate activations (e.g. `tanh(NaN)` backward `0 * NaN = NaN`)."""
    acc: torch.Tensor | None = None
    for p in params:
        if p is None or not p.requires_grad:
            continue
        term = nan_safe_zero_anchor(p)
        acc = term if acc is None else (acc + term)
    if acc is None:
        return torch.zeros((), device=device, dtype=torch.float32)
    return acc
# ==== G19-CORE-END ====
