"""G19-B: Phase-6 mega-manifest hygiene & stability -- reversible, refcounted, transactional runtime drop-in.

Three Phase-6 prerequisites (cherry-pick patch: `g19_phase6_hygiene_and_manifest.patch`; this module is the in-process
drop-in for an UNMODIFIED `b300_400m_scratch/`). The implementation core between the `G19-CORE` markers is shipped
byte-identically by the patch as `second_opt/vos/phase6_hygiene.py` (tests assert identity).

(1) `ShardFDLRUPool` / `PreadFilePool`: thread-safe, fork-safe `OrderedDict` LRU pool of read-only FDs
    (default `max_open_fds=512`). Every `os.pread` / `os.posix_fadvise` runs on a PINNED descriptor: eviction and
    `close_all()` only ever close unpinned FDs (a pinned FD is closed by its last release), so a concurrent eviction can
    never produce `EBADF` or hit a recycled descriptor number. Hit/miss/eviction telemetry; `O_CLOEXEC`; after
    `fork()` the child drops (closes) inherited descriptors and starts with a fresh lock.
    Wiring: `VOSShardHandle` stops holding 2 lazily-opened FDs per shard for `use_fadvise=True` (unbounded across
    908+ shards: 1,816 FDs) and borrows pinned FDs from the process-wide pool instead; `use_fadvise=False` keeps 0 FDs.
(2) `compute_budget_scaled_domain_probs`: exact FP64 sorted-key water-filling so that the expected draws of every
    domain satisfy `p_d * total_budget_clips <= repeat_limit_d * eligible_rows_d`; dict-order / rank independent;
    infeasible budgets -> proportional cap normalisation + structured `G19BudgetInfeasibleWarning`; `eligible_rows_d == 0`
    -> `p_d == 0.0`; a small non-empty domain never collapses to 0. Wired into `DistributedVOSLoader` when
    `total_budget_clips` is given (legacy behaviour when `None`).
(3a) `resolve_gmoe_bias_freeze_frac`: replaces the hard-coded GMoE route-bias freeze at `progress >= 0.90` with a
    resolved fraction ("legacy" = 0.90, "auto" = `1 - fp8_bf16_cooldown_frac`, or an explicit float) and warns loudly
    when the freeze precedes the BF16 cooldown (`0.90 < 1 - 0.06 = 0.94`: route biases frozen for 4% of the run while FP8
    is still active -> the g24b dead-expert drift). Legacy 0.90 is exact for cooldown 0.0 and 0.10.
(3b) `nan_safe_zero_anchor`: exact-zero, NaN/Inf-safe graph anchor (`0 * inf == NaN` is avoided with `nan_to_num` on a
    single element) so `iter_corr.pass1_mask_head` / `unc_head` (and `pointrend_head`) always receive (zero) grads
    under `DDP(static_graph=True)`. Root cause: `train_vos` anchored those heads only when IT predicted the criterion
    would ignore them (`*_weight <= 0` or criterion lacks the kwargs), but the criterion also drops them internally:
    `VOSLossQ4` needs `t_len > 1` and, for `unc_logits`, a non-None `pass1_mask_logits_s4`; `_VOSQ4S4FullFn.backward`
    returns `None` for `p1_in` when the pass-1 term is disabled; `VOSMultiObjLossQ4` skips both when
    `mo_obj_weight <= 0`. The existing `0.0 * x.sum()` anchors are also NaN-unsafe (one `inf` logit -> NaN loss).
    The patch anchors those heads unconditionally in `train_vos` (exact `+-0.0` loss delta, exact grads);
    the drop-in wraps the criterion classes' `forward`.

Drop-in API: `install_g19_phase6_hygiene(*, fd_pool=None, gmoe_freeze=None)` / `uninstall_g19_phase6_hygiene()`.
Never clobbers: if someone patched on top of one of our replacements, uninstall leaves that replacement in place
(benign: pooled FDs / exact-zero anchors) and lists it in `_STATE["buried"]`. The criterion wrapper anchors the
`unc_logits` / `pass1_mask_logits_s4` / `point_logits` KEYWORD arguments (train_vos passes them as keywords);
nested wrapped forwards (e.g. a subclass calling `super().forward`) anchor twice, still exactly 0.
Limits of the drop-in (fixed only by the patch, documented): the inline `0.90` in `train_vos.train()` can only be
re-aligned through an explicit `GMoEBiasFreezeSchedule` (it needs the step schedule), and `train_vos`'s own
`0.0 * x.sum()` anchors (taken when `*_weight <= 0`) stay NaN-unsafe.
"""

from __future__ import annotations

# ==== G19-CORE-BEGIN ====
import math
import os
import threading
import warnings
import weakref
from collections import OrderedDict
from contextlib import contextmanager
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch

DEFAULT_MAX_OPEN_FDS: int = 512
FD_POOL_WARN_DATASETS: int = 25
GMOE_LEGACY_BIAS_FREEZE_FRAC: float = 0.90


class G19BudgetInfeasibleWarning(RuntimeWarning):
    """`sum_d repeat_limit_d * eligible_rows_d < total_budget_clips`: caps cannot all hold; `.report` has details."""

    def __init__(self, message: str, report: dict[str, Any]) -> None:
        super().__init__(message)
        self.report = report


class GMoEBiasFreezeMisalignmentWarning(RuntimeWarning):
    """GMoE route biases freeze BEFORE the FP8 -> BF16 cooldown starts (dead-expert drift risk)."""


class FDPoolCapacityWarning(RuntimeWarning):
    """`max_open_fds < 512` with >= 25 datasets: expect LRU thrash / reopen churn."""


class _FDEntry:
    __slots__ = ("fd", "pins")

    def __init__(self, fd: int) -> None:
        self.fd = fd
        self.pins = 0


_LIVE_POOLS: "weakref.WeakSet[ShardFDLRUPool]" = weakref.WeakSet()


def _after_fork_in_child() -> None:
    for pool in list(_LIVE_POOLS):
        try:
            pool._reset_after_fork()
        except Exception:  # noqa: BLE001 - never break a fork
            pass


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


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
        self._lock = threading.Lock()
        self._lru: "OrderedDict[str, _FDEntry]" = OrderedDict()
        self._retired: dict[int, _FDEntry] = {}
        self._pid = os.getpid()
        self._stats = {"hits": 0, "misses": 0, "evictions": 0, "opens": 0, "closes": 0, "open_errors": 0,
                       "peak_open": 0, "overflow_events": 0, "fork_resets": 0}
        self._warned_capacity = False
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
        return len(self._lru) + len(self._retired)

    def _reset_after_fork(self) -> None:
        """Child side of `fork()`: fresh lock (the parent's may have been held), close inherited descriptors."""
        self._lock = threading.Lock()
        fds = [e.fd for e in self._lru.values()] + [e.fd for e in self._retired.values()]
        self._lru = OrderedDict()
        self._retired = {}
        self._pid = os.getpid()
        self._stats["fork_resets"] += 1
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass

    def _check_pid_locked(self) -> list[int]:
        if self._pid == os.getpid():
            return []
        fds = [e.fd for e in self._lru.values()] + [e.fd for e in self._retired.values()]
        self._lru = OrderedDict()
        self._retired = {}
        self._pid = os.getpid()
        self._stats["fork_resets"] += 1
        return fds

    def _evict_locked(self) -> list[int]:
        to_close: list[int] = []
        if self._n_open_locked() <= self.max_open_fds:
            return to_close
        for key in list(self._lru):
            if self._n_open_locked() - len(to_close) <= self.max_open_fds:
                break
            e = self._lru[key]
            if e.pins == 0:
                del self._lru[key]
                to_close.append(e.fd)
                self._stats["evictions"] += 1
        if self._n_open_locked() - len(to_close) > self.max_open_fds:
            self._stats["overflow_events"] += 1
        return to_close

    def _close_fds(self, fds: list[int]) -> None:
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass
            self._stats["closes"] += 1

    # --------------------------------------------------------------------------------------------- pin API
    def acquire(self, path: Any) -> int:
        key = os.fspath(path)
        with self._lock:
            stale = self._check_pid_locked()
            e = self._lru.get(key)
            if e is not None:
                e.pins += 1
                self._lru.move_to_end(key)
                self._stats["hits"] += 1
                hit_fd = e.fd
            else:
                hit_fd = -1
                self._stats["misses"] += 1
        self._close_fds(stale)
        if hit_fd >= 0:
            return hit_fd
        try:
            fd = os.open(key, self._flags)
        except OSError:
            with self._lock:
                self._stats["open_errors"] += 1
            raise
        dup_close: list[int] = []
        with self._lock:
            stale = self._check_pid_locked()
            e = self._lru.get(key)
            if e is not None:                       # raced with another opener: keep theirs
                e.pins += 1
                self._lru.move_to_end(key)
                dup_close.append(fd)
                fd = e.fd
            else:
                e = _FDEntry(fd)
                e.pins = 1
                self._lru[key] = e
                self._stats["opens"] += 1
                dup_close += self._evict_locked()
                self._stats["peak_open"] = max(self._stats["peak_open"], self._n_open_locked())
        self._close_fds(stale + dup_close)
        return fd

    def release(self, path: Any, fd: int) -> None:
        key = os.fspath(path)
        to_close: list[int] = []
        with self._lock:
            e = self._lru.get(key)
            if e is not None and e.fd == fd:
                e.pins = max(0, e.pins - 1)
                if e.pins == 0:
                    to_close = self._evict_locked()
            else:
                r = self._retired.get(fd)
                if r is not None:
                    r.pins = max(0, r.pins - 1)
                    if r.pins == 0:
                        del self._retired[fd]
                        to_close = [fd]
        self._close_fds(to_close)

    @contextmanager
    def pinned(self, path: Any) -> Iterator[int]:
        fd = self.acquire(path)
        try:
            yield fd
        finally:
            self.release(path, fd)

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
        to_close: list[int] = []
        with self._lock:
            e = self._lru.pop(key, None)
            if e is not None:
                if e.pins == 0:
                    to_close.append(e.fd)
                else:
                    self._retired[e.fd] = e
        self._close_fds(to_close)

    def close_all(self) -> None:
        to_close: list[int] = []
        with self._lock:
            for key in list(self._lru):
                e = self._lru.pop(key)
                if e.pins == 0:
                    to_close.append(e.fd)
                else:
                    self._retired[e.fd] = e
        self._close_fds(to_close)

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
            fds = [e.fd for e in self._lru.values()] + [e.fd for e in self._retired.values()]
            if self._pid == os.getpid():
                for fd in fds:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
        except Exception:  # noqa: BLE001 - interpreter teardown
            pass


class PreadFilePool(ShardFDLRUPool):
    """`ShardFDLRUPool` for direct tar-wave mega-manifests (`pread` / `read_exact` at arbitrary offsets)."""


_DEFAULT_POOL_LOCK = threading.Lock()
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

    def _limit(k: str) -> float:
        r = float(repeat_limit.get(k, 0.0)) if isinstance(repeat_limit, Mapping) else float(repeat_limit)
        if not math.isfinite(r) or r < 0.0:
            raise ValueError(f"repeat_limit for {k!r} must be finite and >= 0, got {r!r}")
        return r

    base: dict[str, float] = {}
    caps: dict[str, float] = {}
    for k in keys:
        n = int(er.get(k, 0) or 0)
        b = float(bp.get(k, 0.0) or 0.0)
        if not math.isfinite(b) or b < 0.0:
            b = 0.0
        if n <= 0:
            b = 0.0
        base[k] = b
        lim = _limit(k) * float(max(n, 0))
        c = lim / budget
        while c > 0.0 and c * budget > lim:      # strict in FP64: fl(cap * budget) <= repeat_limit * eligible_rows
            c = math.nextafter(c, 0.0)
        caps[k] = c
    active = [k for k in keys if base[k] > 0.0]
    out = {k: 0.0 for k in keys}
    report: dict[str, Any] = {"total_budget_clips": budget, "feasible": True, "caps": dict(caps), "locked": [],
                              "infeasible_mass": 0.0}
    if not active:
        return (out, report) if return_report else out
    cap_sum = math.fsum(caps[k] for k in active)
    if cap_sum < 1.0:
        report["feasible"] = False
        report["infeasible_mass"] = 1.0 - cap_sum
        if cap_sum <= 0.0:
            tot = math.fsum(base[k] for k in active)
            for k in active:
                out[k] = base[k] / tot
        else:
            for k in active:
                out[k] = caps[k] / cap_sum
        report["max_repeat_factor"] = (1.0 / cap_sum) if cap_sum > 0.0 else math.inf
        warnings.warn(G19BudgetInfeasibleWarning(
            f"budget-scaled repeat cap infeasible: sum(repeat_limit_d * eligible_rows_d) = {cap_sum * budget:.6g} < "
            f"total_budget_clips = {budget:.6g}; using proportional cap normalisation (every domain exceeds its cap by "
            f"x{report['max_repeat_factor']:.4g})", report), stacklevel=2)
        return (out, report) if return_report else out
    locked: dict[str, float] = {}
    free = list(active)
    while free:
        rem = 1.0 - math.fsum(locked.values())
        wsum = math.fsum(base[k] for k in free)
        if rem <= 0.0 or wsum <= 0.0:
            for k in free:
                locked[k] = 0.0
            break
        viol = [k for k in free if rem * (base[k] / wsum) > caps[k]]
        if viol:
            for k in viol:
                locked[k] = caps[k]
            report["locked"] += viol
            free = [k for k in free if k not in locked]
            continue
        for k in free:
            locked[k] = rem * (base[k] / wsum)
        break
    out.update(locked)
    return (out, report) if return_report else out


def budget_scale_clip_probs(
    probs: "np.ndarray | None",
    dataset_ids: "np.ndarray",
    dataset_names: Sequence[str],
    total_budget_clips: float,
    repeat_limit: float | Mapping[str, float] = 5.0,
) -> tuple["np.ndarray", dict[str, Any]]:
    """Per-clip probabilities with the budget-scaled per-domain repeat cap applied (`DistributedVOSLoader`).

    Domain shares come from `probs` (natural `N_d / N` when `None`); eligible rows are the domain's rows with `p > 0`
    (all rows when `None`). Each domain's clip probabilities are rescaled by `p_new_d / p_old_d` (within-domain
    proportions preserved). When no cap binds (feasible, nothing locked) the input is returned UNCHANGED (also
    `None`: the loader keeps its legacy permutation / no-replacement order); a binding cap yields explicit per-clip
    probabilities, i.e. with-replacement sampling. Renormalisation is skipped when the FP64 sum is within 1e-12 of 1,
    so capped domains keep `fl(p_d * B) <= r_d * n_d` at clip level too."""
    ids = np.asarray(dataset_ids)
    n = int(ids.shape[0])
    shares: dict[str, float] = {}
    elig: dict[str, int] = {}
    masks: dict[str, np.ndarray] = {}
    for ds_i, name in enumerate(dataset_names):
        dm = ids == ds_i
        masks[str(name)] = dm
        if probs is None:
            cnt = int(dm.sum())
            shares[str(name)] = float(cnt) / float(max(1, n))
            elig[str(name)] = cnt
        else:
            pd = np.asarray(probs, dtype=np.float64)[dm]
            shares[str(name)] = math.fsum(pd.tolist())
            elig[str(name)] = int((pd > 0.0).sum())
    new, report = compute_budget_scaled_domain_probs(shares, elig, total_budget_clips, repeat_limit,
                                                     return_report=True)
    report["domain_probs"] = new
    report["domain_shares_before"] = shares
    report["eligible_rows"] = elig
    report["applied"] = bool(report["locked"]) or not report["feasible"]
    if not report["applied"]:
        return probs, report
    out = np.zeros(n, dtype=np.float64) if probs is None else np.asarray(probs, dtype=np.float64).copy()
    for name in sorted(masks):
        dm = masks[name]
        if probs is None:
            out[dm] = (new[name] / float(elig[name])) if elig[name] > 0 else 0.0
        elif shares[name] > 0.0:
            out[dm] = out[dm] * (new[name] / shares[name])
    tot = math.fsum(out.tolist())
    if tot > 0.0 and abs(tot - 1.0) > 1e-12:
        out = out / tot
    return out, report


def resolve_gmoe_bias_freeze_frac(spec: float | str | None, fp8_bf16_cooldown_frac: float | None, *,
                                  fp8_enabled: bool = True, warn: bool = True) -> float:
    """GMoE route-bias freeze fraction: `None`/"legacy" -> 0.90, "auto" -> `1 - cooldown` (0.90 when cooldown is 0 or
    FP8 is disabled),
    or an explicit float in (0, 1]. Warns (`GMoEBiasFreezeMisalignmentWarning`) when FP8 is enabled, a BF16 cooldown is
    configured and the freeze precedes it (`freeze < 1 - cooldown`)."""
    c = float(fp8_bf16_cooldown_frac or 0.0)
    if not math.isfinite(c) or c < 0.0 or c >= 1.0:
        raise ValueError(f"fp8_bf16_cooldown_frac must be in [0, 1), got {fp8_bf16_cooldown_frac!r}")
    s = "legacy" if spec is None else spec
    if isinstance(s, str):
        low = s.strip().lower()
        if low in ("", "legacy"):
            f = GMOE_LEGACY_BIAS_FREEZE_FRAC
        elif low == "auto":                         # aligned with the cooldown; legacy when there is none
            f = (1.0 - c) if (c > 0.0 and fp8_enabled) else GMOE_LEGACY_BIAS_FREEZE_FRAC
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
# ==== G19-CORE-END ====


# =================================================================================================== drop-in
import functools  # noqa: E402
import importlib  # noqa: E402
import inspect  # noqa: E402
import sys  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from typing import Callable  # noqa: E402

__all__ = [
    "DEFAULT_MAX_OPEN_FDS",
    "G19BudgetInfeasibleWarning",
    "GMoEBiasFreezeMisalignmentWarning",
    "FDPoolCapacityWarning",
    "ShardFDLRUPool",
    "PreadFilePool",
    "get_default_shard_fd_pool",
    "set_default_shard_fd_pool",
    "compute_budget_scaled_domain_probs",
    "resolve_gmoe_bias_freeze_frac",
    "nan_safe_zero_anchor",
    "GMoEBiasFreezeSchedule",
    "budget_scale_clip_probs",
    "budget_scale_loader_probs",
    "G19Handle",
    "install_g19_phase6_hygiene",
    "uninstall_g19_phase6_hygiene",
    "g19_installed",
    "upstream_g19_patch_applied",
]

G19_PATCH_TAG = "# G19-B:"
_VOS = "second_opt.vos."
_ANCHOR_KWARGS = ("unc_logits", "pass1_mask_logits_s4", "point_logits")


def upstream_g19_patch_applied() -> bool:
    """True when the imported upstream `second_opt.vos` already carries the G19 patch (`phase6_hygiene` module)."""
    try:
        importlib.import_module(_VOS + "phase6_hygiene")
        return True
    except ImportError:
        return False


# ------------------------------------------------------------------------------------------ (1) shard wiring
def _shard_paths(h: Any) -> tuple[str, str]:
    return os.fspath(h.shard_dir / "rgb.bin"), os.fspath(h.shard_dir / "masks.bin")


def _pool_for(_h: Any) -> ShardFDLRUPool:
    return _STATE["pool"] if _STATE["pool"] is not None else get_default_shard_fd_pool()


def _g19_ensure_fadvise_fds(self: Any) -> None:
    """G19: no per-shard persistent FDs; descriptors are borrowed (pinned) from the process-wide LRU pool."""
    return None


def _g19_close_fadvise_fds(self: Any) -> None:
    """G19: release this shard's pooled descriptors (pinned ones close on their last release) + legacy FDs."""
    with self._lock:
        for attr in ("_rgb_fd", "_masks_fd"):
            fd = getattr(self, attr, None)
            if fd is not None and fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            setattr(self, attr, None)
    pool = _pool_for(self)
    for p in _shard_paths(self):
        pool.discard(p)


def _g19_advise_masks_willneed(self: Any, local_idx: int, *, use_fadvise: bool = False) -> None:
    if local_idx < 0 or local_idx >= self.n_clips:
        return
    m_row = self.t_len * self.height * self.packed_w
    off_m = local_idx * m_row
    if use_fadvise and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_WILLNEED"):
        if _pool_for(self).fadvise(_shard_paths(self)[1], off_m, m_row, os.POSIX_FADV_WILLNEED):
            return
    _madvise(self, [(self._masks_mmap_idx, off_m, m_row)], need=self._masks_mmap_idx + 1)


def _g19_advise_willneed(self: Any, local_idx: int, *, use_fadvise: bool = False) -> None:
    if local_idx < 0 or local_idx >= self.n_clips:
        return
    rgb_row = self.t_len * self.height * self.width * 3
    off_r = local_idx * rgb_row
    m_row = self.t_len * self.height * self.packed_w
    off_m = local_idx * m_row
    if use_fadvise and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_WILLNEED"):
        pool = _pool_for(self)
        rp, mp = _shard_paths(self)
        did_r = pool.fadvise(rp, off_r, rgb_row, os.POSIX_FADV_WILLNEED)
        pool.fadvise(mp, off_m, m_row, os.POSIX_FADV_WILLNEED)
        if did_r:
            return
    _madvise(self, [(0, off_r, rgb_row), (1, off_m, m_row)], need=2)


def _madvise(self: Any, spans: list[tuple[int, int, int]], *, need: int) -> None:
    import mmap

    if not hasattr(mmap, "MADV_WILLNEED"):
        return
    if not self._opened:
        try:
            self._ensure_open()
        except Exception:  # noqa: BLE001 - hint only
            return
    if len(self._mmaps) < need:
        return
    try:
        ps = mmap.PAGESIZE
        for idx, off, ln in spans:
            al = (off // ps) * ps
            self._mmaps[idx].madvise(mmap.MADV_WILLNEED, al, ln + (off - al))
    except Exception:  # noqa: BLE001 - hint only
        pass


_SHARD_METHODS = {
    "_ensure_fadvise_fds": _g19_ensure_fadvise_fds,
    "close_fadvise_fds": _g19_close_fadvise_fds,
    "advise_masks_willneed": _g19_advise_masks_willneed,
    "advise_willneed": _g19_advise_willneed,
}


# ------------------------------------------------------------------------------------ (2) loader budget cap
def budget_scale_loader_probs(loader: Any, total_budget_clips: float, repeat_limit: float | Mapping[str, float] = 5.0,
                              ) -> dict[str, Any]:
    """Apply the budget-scaled repeat cap to an already-built `DistributedVOSLoader` and rebuild its epoch-0 order
    (identical to the patched `__init__`, which applies the cap right before its first `_reset_epoch()`)."""
    ds = loader.dataset
    loader._probs, report = budget_scale_clip_probs(loader._probs, ds.dataset_ids, ds.dataset_names,
                                                    total_budget_clips, repeat_limit)
    loader._domain_budget_report = report
    loader._next_epoch_future = None
    loader._next_epoch_num = -1
    loader._epoch = 0
    loader._reset_epoch()
    return report


def _wrap_loader_init(orig: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(orig)
    def g19_loader_init(self: Any, *args: Any, total_budget_clips: float | None = None,
                        domain_repeat_limit: float | Mapping[str, float] = 5.0, **kwargs: Any) -> None:
        orig(self, *args, **kwargs)
        self._domain_budget_report = None
        if total_budget_clips is not None:
            budget_scale_loader_probs(self, total_budget_clips, domain_repeat_limit)

    sig = inspect.signature(orig)
    params = list(sig.parameters.values())
    params += [inspect.Parameter("total_budget_clips", inspect.Parameter.KEYWORD_ONLY, default=None),
               inspect.Parameter("domain_repeat_limit", inspect.Parameter.KEYWORD_ONLY, default=5.0)]
    g19_loader_init.__signature__ = sig.replace(parameters=params)  # type: ignore[attr-defined]
    return g19_loader_init


# ------------------------------------------------------------------------------------ (3a) freeze schedule
@dataclass
class GMoEBiasFreezeSchedule:
    """Drop-in re-alignment of the inline `progress >= 0.90` GMoE route-bias freeze (patch-free).

    Wraps `second_opt.vos.gmoe.update_route_biases` (imported by `train_vos.train()` at call time). `progress` comes from
    `progress_fn()` or, if absent, from the call count: `train()` calls it exactly once per optimizer step with
    `progress = (step - 1) / total_steps`. New freeze = `progress >= freeze_frac` OR the FP8->BF16 cooldown is active
    (`fp8_enabled and cooldown > 0 and progress >= 1 - cooldown`) OR (`progress < 0.90` and the caller froze: only the
    cooldown term can set it there).

    Prefer `progress_fn` (e.g. a closure over the trainer's step / total_steps): call counting drifts if
    `total_steps` changes mid-run or a step skips the bias update, and the FP8 term is reconstructed as
    `progress >= 1 - cooldown` (it ignores train_vos's short-calibration-probe guard). The patch has none of these
    limits."""

    freeze_frac: float | str | None
    fp8_bf16_cooldown_frac: float
    fp8_enabled: bool
    total_steps: int | None = None
    start_step: int = 1
    progress_fn: Callable[[], float] | None = None
    calls: int = 0
    resolved: float = field(default=GMOE_LEGACY_BIAS_FREEZE_FRAC)

    def __post_init__(self) -> None:
        self.resolved = resolve_gmoe_bias_freeze_frac(self.freeze_frac, self.fp8_bf16_cooldown_frac,
                                                      fp8_enabled=self.fp8_enabled)
        if self.progress_fn is None and not self.total_steps:
            raise ValueError("GMoEBiasFreezeSchedule needs total_steps (call counting) or progress_fn")

    def progress(self) -> float:
        if self.progress_fn is not None:
            return float(self.progress_fn())
        return float(self.start_step - 1 + self.calls) / float(max(1, int(self.total_steps or 1)))

    def decide(self, caller_freeze: bool) -> bool:
        p = self.progress()
        c = float(self.fp8_bf16_cooldown_frac or 0.0)
        cooldown = bool(self.fp8_enabled and c > 0.0 and p >= 1.0 - c)
        return bool(p >= self.resolved or cooldown or (caller_freeze and p < GMOE_LEGACY_BIAS_FREEZE_FRAC))


# ---------------------------------------------------------------------------------- (3b) criterion anchors
def _wrap_criterion_forward(orig: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(orig)
    def g19_anchored_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        out = orig(self, *args, **kwargs)
        if not torch.is_grad_enabled():
            return out
        anchors = [nan_safe_zero_anchor(kwargs[k]) for k in _ANCHOR_KWARGS
                   if isinstance(kwargs.get(k), torch.Tensor) and kwargs[k].requires_grad]
        if not anchors:
            return out
        a = anchors[0]
        for x in anchors[1:]:
            a = a + x
        if isinstance(out, tuple) and out and isinstance(out[0], torch.Tensor):
            return (out[0] + a.to(out[0].dtype),) + tuple(out[1:])
        if isinstance(out, torch.Tensor):
            return out + a.to(out.dtype)
        return out

    g19_anchored_forward.__g19_self__ = g19_anchored_forward  # type: ignore[attr-defined]
    g19_anchored_forward.__g19_orig__ = orig  # type: ignore[attr-defined]
    return g19_anchored_forward


_CRITERIA = (
    (_VOS + "loss_kernels_q4", "VOSLossQ4"),
    (_VOS + "loss_kernels_q4", "VOSMultiObjLossQ4"),
    (_VOS + "regional_compile", "CompilableVOSLoss"),
    (_VOS + "metrics", "VOSLoss"),
    ("gb300_speedup_lab.walnut_h4k4_lab.vos_loss_q4_gen20d", "VOSLossQ4Gen20D"),
)


# ------------------------------------------------------------------------------------------- install state
@dataclass
class _Patch:
    owner: Any
    name: str
    orig: Any
    new: Any


_LOCK = threading.RLock()
_STATE: dict[str, Any] = {"refs": 0, "patches": [], "pool": None, "prev_pool": None, "schedule": None}


@dataclass
class G19Handle:
    report: dict[str, Any] = field(default_factory=dict)
    _live: bool = True

    def uninstall(self) -> None:
        if self._live:
            self._live = False
            uninstall_g19_phase6_hygiene()


def g19_installed() -> bool:
    return _STATE["refs"] > 0


def _set(owner: Any, name: str, new: Any, patches: list[_Patch]) -> None:
    orig = owner.__dict__[name] if isinstance(owner, type) else getattr(owner, name)
    setattr(owner, name, new)
    patches.append(_Patch(owner, name, orig, new))


def _restore(patches: list[_Patch]) -> list[str]:
    buried = []
    for p in reversed(patches):
        cur = p.owner.__dict__.get(p.name) if isinstance(p.owner, type) else getattr(p.owner, p.name, None)
        if cur is p.new:
            setattr(p.owner, p.name, p.orig)
        else:                                       # someone patched on top of us: never clobber
            buried.append(f"{getattr(p.owner, '__name__', p.owner)}.{p.name}")
    return buried


def install_g19_phase6_hygiene(*, fd_pool: ShardFDLRUPool | None = None,
                               gmoe_freeze: GMoEBiasFreezeSchedule | None = None,
                               criteria: bool = True) -> G19Handle:
    """Process-wide, refcounted, transactional. On a G19-patched upstream only the optional `gmoe_freeze` schedule is
    applied (everything else is native). `fd_pool` replaces the process-wide pool while installed."""
    with _LOCK:
        if _STATE["refs"] > 0:
            if fd_pool is not None or gmoe_freeze is not None:
                raise RuntimeError("install_g19_phase6_hygiene: already installed; options apply only to the first "
                                   "install")
            _STATE["refs"] += 1
            return G19Handle(report=dict(_STATE["report"]))
        patches: list[_Patch] = []
        native = upstream_g19_patch_applied()
        report: dict[str, Any] = {"native": native, "patched": [], "criteria": []}
        try:
            data = importlib.import_module(_VOS + "data")
            if not native:
                for name, fn in _SHARD_METHODS.items():
                    _set(data.VOSShardHandle, name, fn, patches)
                    report["patched"].append(f"VOSShardHandle.{name}")
                _set(data.DistributedVOSLoader, "__init__", _wrap_loader_init(data.DistributedVOSLoader.__dict__["__init__"]),
                     patches)
                report["patched"].append("DistributedVOSLoader.__init__")
                if criteria:
                    for mname, cname in _CRITERIA:
                        mod = sys.modules.get(mname)
                        if mod is None:
                            try:
                                mod = importlib.import_module(mname)
                            except Exception:  # noqa: BLE001 - optional criterion module
                                continue
                        cls = getattr(mod, cname, None)
                        if not isinstance(cls, type) or "forward" not in cls.__dict__:
                            continue
                        _set(cls, "forward", _wrap_criterion_forward(cls.__dict__["forward"]), patches)
                        report["criteria"].append(f"{cname}.forward")
            if gmoe_freeze is not None:
                gm = importlib.import_module(_VOS + "gmoe")
                orig_urb = gm.update_route_biases
                sched = gmoe_freeze

                @functools.wraps(orig_urb)
                def g19_update_route_biases(layers: Any, counts: Any, *a: Any, freeze: bool = False, **k: Any) -> Any:
                    eff = sched.decide(bool(freeze))
                    sched.calls += 1
                    return orig_urb(layers, counts, *a, freeze=eff, **k)

                _set(gm, "update_route_biases", g19_update_route_biases, patches)
                report["patched"].append("gmoe.update_route_biases")
                report["gmoe_freeze_frac"] = sched.resolved
            prev = None
            if fd_pool is not None and native:
                prev = importlib.import_module(_VOS + "phase6_hygiene").set_default_shard_fd_pool(fd_pool)
            _STATE.update(patches=patches, pool=fd_pool if not native else None, prev_pool=prev,
                          schedule=gmoe_freeze, report=report, native_pool_swapped=bool(native and fd_pool is not None))
        except BaseException:
            _restore(patches)
            raise
        _STATE["refs"] = 1
        return G19Handle(report=dict(report))


def uninstall_g19_phase6_hygiene(handle: G19Handle | None = None) -> None:
    if handle is not None:
        handle.uninstall()
        return
    with _LOCK:
        if _STATE["refs"] <= 0:
            return
        _STATE["refs"] -= 1
        if _STATE["refs"] > 0:
            return
        buried = _restore(_STATE["patches"])
        if _STATE.get("native_pool_swapped"):
            importlib.import_module(_VOS + "phase6_hygiene").set_default_shard_fd_pool(_STATE["prev_pool"])
        elif not _STATE["report"].get("native"):
            (_STATE["pool"] or get_default_shard_fd_pool()).close_all()   # pinned FDs close on their last release
        _STATE.update(patches=[], pool=None, prev_pool=None, schedule=None, native_pool_swapped=False)
        _STATE["buried"] = buried
