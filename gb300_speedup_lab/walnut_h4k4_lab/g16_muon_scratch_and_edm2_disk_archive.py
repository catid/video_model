#!/usr/bin/env python3
"""Task G16-B: Stage-0 Muon/OKLS optimizer-scratch zero-init + disk-backed 7-date EDM2 tail archive.

Part 1 -- optimizer scratch zero-init (hygiene only; zero edits to `b300_400m_scratch/` or frozen modules)
-----------------------------------------------------------------------------------------------------------
Upstream plan builders allocate write-before-read scratch with `torch.empty`. Before the first optimizer step of a
fresh build / fork reload (`MuonOptimizer.load_state_dict` and `OKLSOptimizer.load_state_dict` rebuild their plans
immediately) those buffers hold whatever the CUDA caching allocator recycled: NaN payloads that trip NaN scanners and
differ across ranks (G15-A saw 7 NaN Muon `A_buf`/`B_buf` after reload). Upstream scratch sites (muon.py):
`_build_padded_superbucket_plan` L2171 `U_flat`, L2180 `V_mean_flat`, L2216-2217 `A_buf`/`B_buf`, L2236 `g_ptrs_dev`;
`_get_or_build_plan` L2411-2414 `X0_buf`/`X1_buf`/`A_buf`/`B_buf`, L2424 `U_buf`, L2479 `g_ptrs_dev`, L2482
`norms_buf`, L2484 `v_mean_buf`; and the OKLS plan builder (okls.py `_get_or_build_plan`, L1546 ff.).

`install_g16_muon_scratch_zero_init()` (refcounted, buried-safe, record-once) replaces the `torch` global of
`muon.py`, `okls.py` and `opt_wave2.py` with a forwarding proxy whose `empty` / `empty_like` / `empty_strided`
return ZERO-FILLED tensors iff the caller is (within 3 frames) one of the registered builder CODE OBJECTS
(`MuonOptimizer._get_or_build_plan`, `MuonOptimizer._build_padded_superbucket_plan`, `OKLSOptimizer._get_or_build_plan`,
opt_wave2's `_step_cov_cadence_native` lazy `V_buf`). Matching code objects (not class attributes) matters: the
production OKLS instances carry an instance-level `opt_wave5` `_g9_s3_get_or_build_plan` wrapper that calls the
ORIGINAL bound builder, which a class-attribute wrapper would never see. Nothing is zeroed after the fact, so
restored state (momentum / NorMuon / covariances copied into the new buffers) is never touched; every other attribute
is forwarded and cached (steady-state cost = a plain module getattr); transient `torch.empty` calls outside the
builders pass through untouched. Uninstall restores the original `torch` object: zero residue.
`zero_init_muon_scratch_buffers(optimizer)` zeroes the documented scratch fields of plans that were built BEFORE
install (Muon whitelist above; OKLS staging via G14-A's helper when available).

Part 2 -- `DiskBackedEDM2Archive`
---------------------------------
7-date EDM2 tail archive for `ShardedPowerModelEMA` + `_attach_gmoe_buffer_shadow` under `out_dir/edm2_archive/`
(must resolve under `/home`). Each date is split into <= `shard_bytes` shards (model state_dict chunks, one shard
group per EMA / SWA shadow, a small meta shard with counters + GMoE buffer shadows, i.e. the `_ema_fork_state`
layout). Each shard is CPU-copied (`train_vos._to_cpu_tree` semantics), written to `<name>.tmp.<pid>.<n>`, fsynced,
`os.replace`d into place, and its CPU tensors are released before the next shard: host RAM stays bounded by one
shard. A date becomes visible only when its manifest (bit-exact per-tensor digests) is atomically replaced in last;
`recover()` drops orphan tmp / unreferenced shards after a crash. `verify()` reloads every shard with
`torch.load(weights_only=True)` and compares digests; `load_date()` reassembles `{"model_state_dict", "ema"}` with
`ema` in `_ema_fork_state` layout (feeds `train_vos._load_ema_fork_state`).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import os
import random
import sys
import threading
import time
import types
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "16")   # AGENTS.md: cap CPU worker pools (<= 16-24)

import torch  # noqa: E402

LAB = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("G16_CACHE_DIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_g16b"))

# =============================================================================
# Part 1: zero-at-birth scratch for optimizer plan builders
# =============================================================================

G16_STATS: dict[str, int] = {"zeroed_allocs": 0, "zeroed_bytes": 0, "passthrough_allocs": 0, "helper_zeroed": 0}
# builder code object -> how many caller frames up it may sit (1 = must call torch.empty* itself; 2 = also covers
# small constructors it calls, e.g. muon's `_EventGuardedPinnedRing`). Allocator-layer frames (`empty*` of any
# torch-like proxy stacked on the module global) are skipped, not counted.
_BUILDER_CODES: dict[Any, int] = {}
_PROBE_DEPTH = 2
_ALLOC_NAMES = frozenset({"empty", "empty_like", "empty_strided", "_g16_alloc"})


def _from_builder(f: Any) -> bool:
    d = skips = 0
    while f is not None:
        code = f.f_code
        if code.co_name in _ALLOC_NAMES and skips < 64:
            skips += 1
            f = f.f_back
            continue
        lim = _BUILDER_CODES.get(code)
        if lim is not None and d < lim:
            return True
        d += 1
        if d >= _PROBE_DEPTH:
            return False
        f = f.f_back
    return False


_MODULE_KEEP = ("__name__", "__doc__", "__package__", "__loader__", "__spec__")


class _ZeroAllocTorch(types.ModuleType):
    """The `torch` global of a builder module while G16 is installed. Every attribute forwards to (and is cached
    from) the delegate (`torch`, or whatever the slot held); `empty` / `empty_like` / `empty_strided` zero-fill their
    result iff the slot is active AND the caller is (within `_PROBE_DEPTH` frames) a registered plan builder. Matching
    on the builder's CODE OBJECT -- not on the class attribute -- also covers builders reached through bound originals
    captured by instance-level wrappers (e.g. Walnut's `opt_wave5` `_g9_s3_get_or_build_plan` on each OKLS instance)."""

    def __init__(self, slot: "_Slot") -> None:
        super().__init__("torch")
        object.__setattr__(self, "_g16_slot", slot)

    def __getattr__(self, k: str) -> Any:
        if k.startswith("_g16_"):
            raise AttributeError(k)
        v = getattr(object.__getattribute__(self, "_g16_slot").orig, k)
        object.__setattr__(self, k, v)                  # cache: steady-state lookups cost a plain module getattr
        return v

    def _g16_flush(self) -> None:
        for k in list(self.__dict__):
            if not k.startswith("_g16_") and k not in _MODULE_KEEP:
                del self.__dict__[k]

    def _g16_alloc(self, name: str, caller: Any, a: Any, kw: Any) -> Any:
        slot = object.__getattribute__(self, "_g16_slot")
        t = getattr(slot.orig, name)(*a, **kw)
        if slot.active and _from_builder(caller):
            if isinstance(t, torch.Tensor):
                if t.numel() and t.device.type != "meta":
                    t.zero_()
                    G16_STATS["zeroed_allocs"] += 1
                    G16_STATS["zeroed_bytes"] += int(t.numel() * t.element_size())
            elif callable(getattr(t, "zero_", None)):    # duck-typed stand-ins (fuzz)
                t.zero_()
                G16_STATS["zeroed_allocs"] += 1
        else:
            G16_STATS["passthrough_allocs"] += 1
        return t

    def empty(self, *a: Any, **kw: Any) -> Any:
        return self._g16_alloc("empty", sys._getframe(1), a, kw)

    def empty_like(self, *a: Any, **kw: Any) -> Any:
        return self._g16_alloc("empty_like", sys._getframe(1), a, kw)

    def empty_strided(self, *a: Any, **kw: Any) -> Any:
        return self._g16_alloc("empty_strided", sys._getframe(1), a, kw)


@contextlib.contextmanager
def builder_scope(*fns: Any, depth: int = 2) -> Iterator[None]:
    """Temporarily register extra builder code objects (tests / fuzz)."""
    codes = [getattr(f, "__code__", f) for f in fns]
    new = [c for c in codes if c not in _BUILDER_CODES]
    for c in new:
        _BUILDER_CODES[c] = int(depth)
    try:
        yield
    finally:
        for c in new:
            _BUILDER_CODES.pop(c, None)


class _Slot:
    """One module's `torch` global. Buried-safe layering (same contract as G14-A / G14-B):
    * install: on top -> reactivate; buried and the module again holds the object we delegate to, or the genuine
      `torch` package (which never delegates), i.e. we are provably out of the chain -> re-wrap; buried otherwise ->
      reactivate in place (we are still reachable below a foreign layer; never re-wrap, which would create a cycle);
      fresh -> record the current object once and wrap it.
    * uninstall: on top -> restore the delegate; else -> stay in the chain as an inactive pass-through (buried)."""

    def __init__(self, modname: str, attr: str = "torch") -> None:
        self.modname, self.attr = modname, attr
        self.orig: Any = None
        self.true_orig: Any = None
        self.active = False
        self.buried = False
        self.dropin = _ZeroAllocTorch(self)

    def mod(self) -> Any:
        return sys.modules[self.modname]

    def install(self) -> str:
        m = self.mod()
        cur = getattr(m, self.attr)
        if cur is self.dropin:
            status = "patched"
        elif self.buried and cur is not self.orig and cur is not torch:
            status = "buried-reactivated"
        else:
            self.orig = cur
            if self.true_orig is None:
                self.true_orig = cur
            self.dropin._g16_flush()
            setattr(m, self.attr, self.dropin)
            status = "patched"
        self.buried = status != "patched"
        self.active = True
        return status

    def uninstall(self) -> str:
        m = self.mod()
        self.active = False
        if getattr(m, self.attr) is self.dropin:
            setattr(m, self.attr, self.orig)
            self.buried = False
            return "restored"
        self.buried = True
        return "buried"


_MUON = "second_opt.optimizers.muon"
_OKLS = "second_opt.optimizers.okls"
_WAVE2 = "gb300_speedup_lab.opt_ema.opt_wave2"
# Modules whose `torch` global is proxied, and the builder code objects inside them (upstream line refs: module doc).
PROXY_MODULES: tuple[str, ...] = (_MUON, _OKLS, _WAVE2)
# (module, class or "" for a nested closure, function name, caller-depth limit)
BUILDER_SITES: tuple[tuple[str, str, str, int], ...] = (
    (_MUON, "MuonOptimizer", "_get_or_build_plan", 2),
    (_MUON, "MuonOptimizer", "_build_padded_superbucket_plan", 2),
    (_OKLS, "OKLSOptimizer", "_get_or_build_plan", 2),
    # opt_wave2 L2048: a STEP wrapper that lazily allocates the OKLS dim-bucket `V_buf` itself. Depth 1 so only its
    # own direct allocations are zeroed, never the transient allocations of the wrapped step underneath it.
    (_WAVE2, "", "_step_cov_cadence_native", 1),
)
_LOCK = threading.Lock()
_STATE: dict[str, Any] = {"refs": 0, "codes": {}}
_SLOTS: dict[str, _Slot] = {}


def _nested_codes(code: Any, name: str) -> list[Any]:
    out = []
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            if c.co_name == name:
                out.append(c)
            out.extend(_nested_codes(c, name))
    return out


def _resolve_builder_codes() -> dict[str, Any]:
    """Record-once: the TRUE builder code objects (class-dict function, `__wrapped__` chain followed, must live in
    the defining module's file), or nested code objects for closures. Missing sites are reported, never guessed."""
    found: dict[str, Any] = {}
    for modname, clsname, name, _depth in BUILDER_SITES:
        key = f"{modname.rsplit('.', 1)[-1]}:{clsname + '.' if clsname else ''}{name}"
        mod = sys.modules.get(modname)
        if mod is None:
            found[key] = None
            continue
        fname = getattr(mod, "__file__", None)
        codes: list[Any] = []
        if clsname:
            fn = getattr(mod, clsname).__dict__.get(name)
            seen = 0
            while fn is not None and seen < 16:
                c = getattr(fn, "__code__", None)
                if c is not None and c.co_name == name and c.co_filename == fname:
                    codes.append(c)
                fn = getattr(fn, "__wrapped__", None)
                seen += 1
        else:
            for v in list(vars(mod).values()):
                c = getattr(v, "__code__", None)
                if isinstance(c, types.CodeType) and c.co_filename == fname:
                    codes.extend(_nested_codes(c, name))
        found[key] = codes[0] if codes else None
    return found


def install_g16_muon_scratch_zero_init() -> dict[str, Any]:
    """Refcounted. Install BEFORE the optimizer builds its plans (construction is lazy; `load_state_dict` builds
    immediately) -- or call `zero_init_muon_scratch_buffers(opt)` for plans that already exist. Modules in
    `PROXY_MODULES` that are not imported yet are skipped (reported)."""
    with _LOCK:
        rep: dict[str, Any] = {}
        if _STATE["refs"] == 0:
            codes = _resolve_builder_codes()
            depth = {f"{m.rsplit('.', 1)[-1]}:{c + '.' if c else ''}{n}": d for m, c, n, d in BUILDER_SITES}
            for k, c in codes.items():
                if c is not None and k not in _STATE["codes"]:
                    _STATE["codes"][k] = c                     # recorded once
            for k, c in _STATE["codes"].items():
                _BUILDER_CODES[c] = depth[k]
            rep["builders"] = {k: (c is not None) for k, c in codes.items()}
            slots = {}
            for mn in PROXY_MODULES:
                if mn not in sys.modules:
                    slots[mn] = "module-not-loaded"
                    continue
                sl = _SLOTS.setdefault(mn, _Slot(mn))
                slots[mn] = sl.install()
            rep["slots"] = slots
        _STATE["refs"] += 1
        rep["refs"] = _STATE["refs"]
        return rep


def uninstall_g16_muon_scratch_zero_init() -> dict[str, Any]:
    with _LOCK:
        rep: dict[str, Any] = {}
        if _STATE["refs"] == 0:
            return {"refs": 0}
        _STATE["refs"] -= 1
        if _STATE["refs"] == 0:
            rep["slots"] = {mn: sl.uninstall() for mn, sl in _SLOTS.items() if sl.active}
            for c in _STATE["codes"].values():
                _BUILDER_CODES.pop(c, None)
        rep["refs"] = _STATE["refs"]
        return rep


def refresh_g16_proxy_cache() -> int:
    """The proxies cache forwarded `torch` attributes (steady-state cost = plain module getattr). A process-wide
    `torch.<attr>` monkeypatch applied AFTER install is therefore not seen inside the proxied modules until this is
    called (every (re)install also flushes). Returns the number of proxies flushed."""
    n = 0
    for sl in _SLOTS.values():
        sl.dropin._g16_flush()
        n += 1
    return n


def g16_state() -> dict[str, Any]:
    return {"refs": _STATE["refs"], "builders": sorted(k for k, c in _STATE["codes"].items() if c is not None),
            "slots": {mn: {"active": s.active, "buried": s.buried,
                           "on_top": mn in sys.modules and getattr(sys.modules[mn], s.attr) is s.dropin}
                      for mn, s in _SLOTS.items()}}


# Documented FLOAT scratch fields of upstream plan dataclasses (muon.py line refs in the module docstring).
# Restored-state fields (`M_flat`, `V_flat`, `M_buf`, `V_buf`, `Scale_flat`, `NormSq_buf`, ...) are NOT listed, and
# neither is any device POINTER table (`g_ptrs_dev` / `p_ptrs_dev`, G17-A1 fix #1): muon.py refreshes those only when
# the host-side `cached_g_ptrs` / `cached_p_ptrs` tuple changes (L2628-2634, L3009-3012), so zeroing a table while
# its cached tuple still matches the live (stable) grad / param storage hands NULL pointers to the next step's kernel.
# Pointer tables are integers (never NaN) and are fully rewritten on every cache miss, so they are not scratch.
MUON_SCRATCH_FIELDS: dict[str, tuple[str, ...]] = {
    "_PaddedSuperBucket": ("U_flat", "V_mean_flat", "A_buf", "B_buf"),
    "_CanonicalBucket": ("X0_buf", "X1_buf", "A_buf", "B_buf"),
    "_OrientationSlice": ("U_buf", "norms_buf", "v_mean_buf"),
}
# Device pointer table -> host cache tuple that gates its refresh. If a pointer table is ever cleared, its cache
# MUST be reset in the same breath (see `_zero_field`), forcing a full refresh on the next step.
PTR_CACHE_PAIRS: dict[str, str] = {"g_ptrs_dev": "cached_g_ptrs", "p_ptrs_dev": "cached_p_ptrs"}


def _zero_field(o: Any, f: str) -> bool:
    t = getattr(o, f, None)
    if not (isinstance(t, torch.Tensor) and t.numel()):
        return False
    t.zero_()
    cache = PTR_CACHE_PAIRS.get(f)
    if cache is not None and hasattr(o, cache):
        setattr(o, cache, ())                       # never leave a zeroed pointer table behind a matching cache
    return True


def iter_optimizer_nodes(optimizer: Any) -> list[Any]:
    """Every optimizer object in a composite tree (train_vos `_FORK_CHILD_ATTRS` + `sub_optimizers` / `optimizers`)."""
    out, seen, stack = [], set(), [optimizer]
    while stack:
        n = stack.pop()
        if n is None or id(n) in seen:
            continue
        seen.add(id(n))
        out.append(n)
        for a in ("matrix_opt", "aux_opt", "post_aux_conv_opt", "attn_opt", "mlp_opt", "inner", "optimizer",
                  "_optimizer"):
            c = getattr(n, a, None)
            if c is not None and c is not n:
                stack.append(c)
        subs = getattr(n, "sub_optimizers", None)
        if not isinstance(subs, (list, tuple)):
            subs = getattr(n, "optimizers", None)
        if isinstance(subs, (list, tuple)):
            stack.extend(subs)
    return out


def zero_init_muon_scratch_buffers(optimizer: Any) -> int:
    """Zero the documented Muon scratch fields of already-built plans (+ OKLS staging via G14-A's helper when that
    module is importable). Scratch is fully written before it is read, so step outputs are unchanged. Returns the
    number of tensors zeroed. Call between steps (never while a step / CUDA-graph capture is in flight)."""
    muon = sys.modules.get(_MUON)
    n = 0
    for node in iter_optimizer_nodes(optimizer):
        if muon is not None and isinstance(node, muon.MuonOptimizer):
            for plan in list(getattr(node, "_group_plans", {}).values()):
                objs: list[Any] = list(getattr(plan, "super_buckets", []) or [])
                for cb in getattr(plan, "canonical_buckets", []) or []:
                    objs.append(cb)
                    objs.extend(getattr(cb, "slices", []) or [])
                for o in objs:
                    for f in MUON_SCRATCH_FIELDS.get(type(o).__name__, ()):
                        n += int(_zero_field(o, f))
    try:
        from gb300_speedup_lab.walnut_h4k4_lab import g14_det_ddp_cpp_and_okls_sm103 as g14a

        n += int(g14a.zero_init_okls_staging_buffers(optimizer))
    except ImportError:  # pragma: no cover
        pass
    G16_STATS["helper_zeroed"] += n
    return n


# =============================================================================
# NaN-poisoned caching allocator + scanners (gate tooling)
# =============================================================================


def poison_cuda_caching_allocator(dev: torch.device, *, large_gib: float = 48.0, small_mib: float = 256.0,
                                  byte: int = 0xFF) -> dict[str, Any]:
    """Fill-and-free: allocate `large_gib` of large-pool blocks (1 GiB, plus a ladder of smaller large sizes) and
    `small_mib` of small-pool blocks (< 1 MiB), fill every byte with `byte` (0xFF = NaN for fp32 / bf16 / fp16, -1 for
    ints) and free them back to the caching allocator, so later allocations are carved out of poisoned memory."""
    torch.cuda.synchronize(dev)
    hold: list[torch.Tensor] = []
    sizes: list[int] = []
    gib = 1 << 30
    n_big = max(0, int(large_gib) - 2)
    sizes += [gib] * n_big
    for s in (512 << 20, 256 << 20, 128 << 20, 64 << 20, 32 << 20, 16 << 20, 8 << 20, 4 << 20, 2 << 20):
        sizes += [s] * max(1, int((2 * gib) / s / 9))
    small_total = int(small_mib * (1 << 20))
    for s in (512 << 10, 256 << 10, 64 << 10, 16 << 10, 4 << 10):
        sizes += [s] * max(1, small_total // 5 // s)
    total = 0
    for s in sizes:
        t = torch.empty(s, dtype=torch.uint8, device=dev)
        t.fill_(byte)
        hold.append(t)
        total += s
    torch.cuda.synchronize(dev)
    n = len(hold)
    del hold
    return {"blocks": n, "bytes": total, "byte": byte, "reserved_after_gib": round(torch.cuda.memory_reserved(dev) / gib, 2)}


def collect_optimizer_tensors(optimizer: Any) -> dict[str, torch.Tensor]:
    """Every CUDA tensor reachable from the optimizer tree (attributes / dicts / lists), stable path names."""
    out: dict[str, torch.Tensor] = {}
    seen: set[int] = set()

    def walk(x: Any, path: str, depth: int) -> None:
        if depth > 14 or id(x) in seen:
            return
        if isinstance(x, torch.Tensor):
            seen.add(id(x))
            if x.is_cuda:
                out[path] = x
            return
        if isinstance(x, (torch.nn.Module, type, types.FunctionType, types.MethodType, types.ModuleType)):
            return
        seen.add(id(x))
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, f"{path}/{k if not isinstance(k, torch.Tensor) else 'p'}", depth + 1)
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                walk(v, f"{path}/{i}", depth + 1)
        elif hasattr(x, "__dict__") and not isinstance(x, (str, bytes, int, float, bool)):
            for k, v in vars(x).items():
                if k in ("param_groups_ref", "_model", "model"):
                    continue
                walk(v, f"{path}.{k}", depth + 1)

    walk(optimizer, "opt", 0)
    return out


def nan_scan(tensors: dict[str, torch.Tensor]) -> dict[str, Any]:
    bad = [k for k, t in tensors.items() if t.is_floating_point() and t.numel() and bool(torch.isnan(t).any())]
    neg1 = [k for k, t in tensors.items() if t.dtype in (torch.int64, torch.int32) and t.numel()
            and bool((t == -1).all()) and "ptr" in k.lower()]
    return {"n_tensors": len(tensors), "n_float": sum(t.is_floating_point() for t in tensors.values()),
            "n_nan_tensors": len(bad), "nan_tensors": bad, "n_all_minus1_ptr_tables": len(neg1)}


# =============================================================================
# Part 2: disk-backed 7-date EDM2 tail archive
# =============================================================================


def _rss() -> dict[str, int]:
    out = {}
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(("VmRSS:", "VmHWM:")):
                k, v = line.split(":", 1)
                out[k] = int(v.split()[0]) * 1024
    return out


def reset_peak_rss() -> bool:
    """Linux >= 4.0: writing 5 to /proc/self/clear_refs resets VmHWM to the current RSS."""
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        return True
    except OSError:
        return False


def _digest(t: torch.Tensor) -> list[Any]:
    """Bit-exact tensor digest (G15 `tensor_digest`) in its JSON-normalized form (manifests are JSON)."""
    from gb300_speedup_lab.walnut_h4k4_lab.g15_fast_stack_lifecycle_stress import tensor_digest

    return json.loads(json.dumps(list(tensor_digest(t))))


def _fsync_dir(d: Path) -> None:
    fd = os.open(str(d), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_torch_save(obj: Any, final: Path) -> int:
    """`torch.save` to `<final>.tmp.<pid>.<uuid>` in the same directory, fsync, `os.replace`, fsync the directory.
    A crash at any point leaves either the previous `final` or no `final`, never a partial one."""
    tmp = final.with_name(f"{final.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        with open(tmp, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, final)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()
        raise
    _fsync_dir(final.parent)
    return final.stat().st_size


def atomic_write_json(obj: Any, final: Path) -> None:
    tmp = final.with_name(f"{final.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        with open(tmp, "w") as f:
            json.dump(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, final)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()
        raise
    _fsync_dir(final.parent)


def _check_home(p: Path) -> Path:
    r = p.expanduser().resolve()
    if not (str(r) == "/home" or str(r).startswith("/home/")):
        raise ValueError(f"archive dir must live under /home (got {r}); never /tmp or the OS disk")
    return r


class DiskBackedEDM2Archive:
    """See module docstring (Part 2). Usage::

        arc = DiskBackedEDM2Archive(out_dir, dates=7)
        arc.snap(model, ema, step, tag)        # x7, between training steps
        arc.verify(); d = arc.load_date(3); arc.cleanup()
    """

    def __init__(self, out_dir: str | Path, *, dates: int = 7, shard_bytes: int = 2 << 30, resume: bool = True,
                 overwrite: bool = False) -> None:
        """An existing archive in `out_dir` is resumed by default (committed manifests are the source of truth, the
        next snap appends after them); `resume=False` raises instead; `overwrite=True` wipes it first."""
        self.root = _check_home(Path(out_dir)) / "edm2_archive"
        self.root.mkdir(parents=True, exist_ok=True)
        self.dates = int(dates)
        self.shard_bytes = int(shard_bytes)
        self.rss_log: list[dict[str, Any]] = []
        if overwrite:
            for q in list(self.root.iterdir()):
                q.unlink()
        if self.committed_dates() and not resume:
            raise FileExistsError(f"{self.root} already holds committed dates {self.committed_dates()} "
                                  f"(pass resume=True or overwrite=True)")
        self.manifests: list[dict[str, Any]] = [self._manifest(i) for i in self.committed_dates()]

    # -- writing ---------------------------------------------------------------------------------------------------
    def _write_shard(self, di: int, attempt: str, name: str, payload: dict[str, Any], digests: dict[str, Any]
                     ) -> dict[str, Any]:
        from second_opt.vos.train_vos import _to_cpu_tree

        cpu = _to_cpu_tree(payload)                 # train_vos CPU-copy semantics (pageable `.to("cpu", copy=True)`)
        rss_copy = _rss()["VmRSS"]
        # unique per snap attempt: a file referenced by a committed manifest is never overwritten, so the manifest
        # replace is the ONLY commit point and an aborted attempt leaves only unreferenced files (reaped by recover)
        final = self.root / f"date{di}.{attempt}.{name}.pt"
        nbytes = atomic_torch_save(cpu, final)
        del cpu                                      # release the host copy before the next shard
        rec = {"file": final.name, "bytes": nbytes, "digests": digests}
        self.rss_log.append({"date": di, "shard": name, "rss_after_copy": rss_copy, **_rss()})
        return rec

    def _chunks(self, items: Sequence[tuple[Any, torch.Tensor]]) -> list[list[tuple[Any, torch.Tensor]]]:
        out, cur, cur_b = [], [], 0
        for k, t in items:
            b = t.numel() * t.element_size()
            if cur and cur_b + b > self.shard_bytes:
                out.append(cur)
                cur, cur_b = [], 0
            cur.append((k, t))
            cur_b += b
        if cur:
            out.append(cur)
        return out

    def snap(self, model: torch.nn.Module, ema: Any, step: int, tag: str) -> dict[str, Any]:
        committed = self.committed_dates()              # disk is the source of truth (restart / retry safe)
        di = (committed[-1] + 1) if committed else 0
        if len(committed) >= self.dates:
            raise RuntimeError(f"archive already holds {self.dates} dates")
        try:
            return self._snap(di, uuid.uuid4().hex[:8], model, ema, step, tag)
        finally:
            self.manifests = [self._manifest(i) for i in self.committed_dates()]

    def _snap(self, di: int, attempt: str, model: torch.nn.Module, ema: Any, step: int, tag: str) -> dict[str, Any]:
        shards: list[dict[str, Any]] = []
        raw = getattr(model, "module", model)
        raw = getattr(raw, "_orig_mod", raw)
        sd = raw.state_dict()
        for ci, chunk in enumerate(self._chunks([(k, v) for k, v in sd.items() if isinstance(v, torch.Tensor)])):
            payload = {"kind": "model", "tensors": dict(chunk)}
            shards.append(self._write_shard(di, attempt, f"model{ci}", payload, {k: _digest(v) for k, v in chunk}))
        non_tensor = {k: v for k, v in sd.items() if not isinstance(v, torch.Tensor)}
        del sd
        meta: dict[str, Any] = {"kind": "ema_meta", "class": type(ema).__name__ if ema is not None else None,
                                "non_tensor_state": non_tensor}
        if ema is not None:
            for nm in ("shadows", "swa_shadows"):
                for ki, (key, lst) in enumerate((getattr(ema, nm, None) or {}).items()):
                    items = list(enumerate(lst if isinstance(lst, (list, tuple)) else [lst]))
                    for ci, chunk in enumerate(self._chunks(items)):
                        payload = {"kind": nm, "key": key, "n": len(items), "tensors": dict(chunk)}
                        # filename uses the key's INDEX (keys are data, never path components)
                        shards.append(self._write_shard(di, attempt, f"{nm}{ki}_{ci}", payload,
                                                        {str(i): _digest(t) for i, t in chunk}))
            for nm in ("swa_counts", "_swa_started"):
                v = getattr(ema, nm, None)
                if isinstance(v, dict):
                    meta[nm] = dict(v)
            for nm in ("num_updates", "_num_updates", "_step", "step_count"):
                v = getattr(ema, nm, None)
                if isinstance(v, (int, float)):
                    meta[nm] = v
            bs = getattr(ema, "_gmoe_buf_shadow", None)
            if bs is not None and getattr(bs, "buffers", None):
                meta["gmoe_buf_shadows"] = {k: list(v) for k, v in bs.shadows.items()}
                meta["gmoe_buf_swa_shadows"] = {k: list(v) for k, v in bs.swa_shadows.items()}
                meta["gmoe_buf_last_swa_counts"] = dict(bs._last_swa_counts)
        meta_dig = {}
        for nm in ("gmoe_buf_shadows", "gmoe_buf_swa_shadows"):
            for k, v in meta.get(nm, {}).items():
                for i, t in enumerate(v):
                    meta_dig[f"{nm}/{k}/{i}"] = _digest(t)
        shards.append(self._write_shard(di, attempt, "meta", meta, meta_dig))
        man = {"date": di, "attempt": attempt, "step": int(step), "tag": tag, "shards": shards, "time": time.time()}
        atomic_write_json(man, self.root / f"date{di}.manifest.json")   # commit point
        gc.collect()
        return man

    # -- reading ---------------------------------------------------------------------------------------------------
    def committed_dates(self) -> list[int]:
        return sorted(int(p.name[4:].split(".")[0]) for p in self.root.glob("date*.manifest.json"))

    def _manifest(self, di: int) -> dict[str, Any]:
        return json.loads((self.root / f"date{di}.manifest.json").read_text())

    def verify(self) -> dict[str, Any]:
        """Reload every shard of every committed date with `torch.load(weights_only=True)` (one shard in RAM at a
        time) and compare bit-exact digests against the ones taken from the live GPU tensors at snap time."""
        n, bad, files = 0, 0, 0
        for di in self.committed_dates():
            for sh in self._manifest(di)["shards"]:
                obj = torch.load(self.root / sh["file"], map_location="cpu", weights_only=True)
                files += 1
                if obj.get("kind") == "ema_meta":
                    tens = {f"{nm}/{k}/{i}": t for nm in ("gmoe_buf_shadows", "gmoe_buf_swa_shadows")
                            for k, v in obj.get(nm, {}).items() for i, t in enumerate(v)}
                else:
                    tens = {str(k): t for k, t in obj["tensors"].items()}
                for k, d in sh["digests"].items():
                    n += 1
                    bad += int(k not in tens or _digest(tens[k]) != d)
                bad += len(set(tens) - set(sh["digests"]))
                del obj, tens
        return {"dates": len(self.committed_dates()), "files": files, "tensors_compared": n, "mismatch": bad}

    def load_date(self, di: int) -> dict[str, Any]:
        """{"model_state_dict": ..., "ema": `_ema_fork_state`-layout dict} (CPU tensors)."""
        man = self._manifest(di)
        msd: dict[str, Any] = {}
        ema: dict[str, Any] = {"shadows": {}, "swa_shadows": {}}
        for sh in man["shards"]:
            obj = torch.load(self.root / sh["file"], map_location="cpu", weights_only=True)
            kind = obj["kind"]
            if kind == "model":
                msd.update(obj["tensors"])
            elif kind in ("shadows", "swa_shadows"):
                lst = ema[kind].setdefault(obj["key"], [None] * int(obj["n"]))
                for i, t in obj["tensors"].items():
                    lst[int(i)] = t
            else:
                msd.update(obj.get("non_tensor_state", {}))
                ema["class"] = obj.get("class")
                for k, v in obj.items():
                    if k not in ("kind", "class", "non_tensor_state"):
                        ema[k] = v
        return {"step": man["step"], "tag": man["tag"], "model_state_dict": msd, "ema": ema}

    @staticmethod
    def recover(out_dir: str | Path) -> dict[str, Any]:
        """Crash recovery: delete `*.tmp.*` and shard files not referenced by a committed manifest."""
        root = _check_home(Path(out_dir)) / "edm2_archive"
        if not root.exists():
            return {"removed_tmp": 0, "removed_orphans": 0, "committed": []}
        keep: set[str] = set()
        committed = []
        for m in sorted(root.glob("date*.manifest.json")):
            man = json.loads(m.read_text())
            committed.append(int(man["date"]))
            keep.update(sh["file"] for sh in man["shards"])
        rt = ro = 0
        for p in root.iterdir():
            if ".tmp." in p.name:
                p.unlink()
                rt += 1
            elif p.suffix == ".pt" and p.name not in keep:
                p.unlink()
                ro += 1
        return {"removed_tmp": rt, "removed_orphans": ro, "committed": committed}

    def refresh(self) -> list[int]:
        self.manifests = [self._manifest(i) for i in self.committed_dates()]
        return self.committed_dates()

    def cleanup(self) -> dict[str, Any]:
        n = 0
        b = 0
        if self.root.exists():
            for p in list(self.root.iterdir()):
                b += p.stat().st_size
                p.unlink()
                n += 1
            self.root.rmdir()
        self.manifests.clear()
        return {"removed_files": n, "removed_bytes": b, "dir_exists": self.root.exists()}


# =============================================================================
# Buried-layering spawn fuzz (CPU)
# =============================================================================


class _FakeTensor:
    def __init__(self) -> None:
        self.zeroed = False

    def zero_(self) -> "_FakeTensor":
        self.zeroed = True
        return self

    def numel(self) -> int:
        return 1


def fuzz_buried_layering(n_seq: int = 2000, n_ops: int = 40, seed: int = 0, *,
                         slot_factory: Callable[[str], Any] | None = None) -> dict[str, Any]:
    """Random install/uninstall interleavings of our module-global slot with two foreign buried-safe `torch` layers
    (X: removes its newest layer; Y: removes its OLDEST layer) on a fake builder module. Invariants per call:
    terminates (no recursion), the real allocator runs exactly once, and the builder's allocation is zeroed iff our
    refcount > 0. After every party fully uninstalls, the chain is inert down to the real allocator."""
    rng = random.Random(seed)
    fails: list[dict[str, Any]] = []
    modname = f"_g16_fuzz_mod_{os.getpid()}"
    for si in range(n_seq):
        mod = types.ModuleType(modname)
        calls = {"n": 0}

        class _Real:                                    # the "real" torch of the fake module
            float32 = "f32"

            @staticmethod
            def empty(*a: Any, **kw: Any) -> Any:
                calls["n"] += 1
                return _FakeTensor()

        mod.torch = _Real
        exec("def build():\n    return torch.empty(1)\n", mod.__dict__)  # noqa: S102 (fake builder in its module)
        sys.modules[modname] = mod
        slot = slot_factory(modname) if slot_factory else _Slot(modname)
        refs = 0
        foreign: dict[str, list[Any]] = {"X": [], "Y": []}

        class _Foreign:
            def __init__(self, prev: Any) -> None:
                self.prev, self.active = prev, True

            def __getattr__(self, k: str) -> Any:
                return getattr(self.prev, k)

            def empty(self, *a: Any, **kw: Any) -> Any:
                return self.prev.empty(*a, **kw)

        def f_install(name: str) -> None:
            w = _Foreign(mod.torch)
            mod.torch = w
            foreign[name].append(w)

        def f_uninstall(name: str) -> None:
            w = foreign[name].pop() if name == "X" else foreign[name].pop(0)
            w.active = False
            if mod.torch is w:
                mod.torch = w.prev

        ops: list[str] = []
        try:
            with builder_scope(mod.build):
                for _ in range(n_ops):
                    op = rng.choice(["i", "u", "Xi", "Xu", "Yi", "Yu", "call"])
                    ops.append(op)
                    if op == "i":
                        if refs == 0:
                            slot.install()
                        refs += 1
                    elif op == "u" and refs > 0:
                        refs -= 1
                        if refs == 0:
                            slot.uninstall()
                    elif op in ("Xi", "Yi"):
                        f_install(op[0])
                    elif op in ("Xu", "Yu") and foreign[op[0]]:
                        f_uninstall(op[0])
                    if op == "call" or rng.random() < 0.3:
                        calls["n"] = 0
                        out = mod.build()
                        if calls["n"] != 1 or bool(getattr(out, "zeroed", False)) != (refs > 0):
                            raise AssertionError(f"calls={calls['n']} zeroed={getattr(out, 'zeroed', None)} "
                                                 f"refs={refs}")
                        if mod.torch.float32 != "f32":
                            raise AssertionError("attribute forwarding broken")
                while refs:
                    refs -= 1
                    if refs == 0:
                        slot.uninstall()
                for nm in ("X", "Y"):
                    while foreign[nm]:
                        f_uninstall(nm)
                calls["n"] = 0
                out = mod.build()
                if calls["n"] != 1 or getattr(out, "zeroed", False) or slot.active:
                    raise AssertionError("terminal chain is not inert")
                if not (mod.torch is _Real or mod.torch is slot.dropin or isinstance(mod.torch, _Foreign)):
                    raise AssertionError("terminal attribute is an unknown object")
        except RecursionError:
            fails.append({"seq": si, "err": "recursion", "ops": ops[-12:]})
        except AssertionError as e:
            fails.append({"seq": si, "err": str(e)[:160], "ops": ops[-12:]})
        finally:
            sys.modules.pop(modname, None)
    return {"sequences": n_seq, "ops_per_seq": n_ops, "seed": seed, "failures": len(fails), "examples": fails[:5]}


def _fuzz_entry(q: Any, n_seq: int, n_ops: int, seed: int) -> None:
    q.put(fuzz_buried_layering(n_seq, n_ops, seed))


def spawn_fuzz(n_seq: int = 2000, n_ops: int = 40, seed: int = 0, timeout: float = 600.0) -> dict[str, Any]:
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_fuzz_entry, args=(q, n_seq, n_ops, seed))
    p.start()
    r = q.get(timeout=timeout)
    p.join(timeout=30)
    return r


# =============================================================================
# GPU gate drivers (real 400M H4-K4 prod build + walnut_fast_stack_v1, single GPU)
# =============================================================================


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def files_sha256() -> dict[str, str]:
    names = ["g16_muon_scratch_and_edm2_disk_archive.py", "test_g16_muon_scratch_and_edm2_disk_archive.py",
             "g15_fast_stack_lifecycle_stress.py", "g13_walnut_fast_stack_v1.py", "g14_det_ddp_cpp_and_okls_sm103.py",
             "g14_opt_step_sm103.py", "g13_det_muon_zclip_sm103.py", "stack_435353a_on_h4k4.py"]
    return {n: _sha(LAB / n) for n in names if (LAB / n).exists()}


def _build(dev: torch.device) -> dict[str, Any]:
    from second_opt.vos import ema_clip as ec

    from gb300_speedup_lab.walnut_h4k4_lab import g13_walnut_fast_stack_v1 as fs
    from gb300_speedup_lab.walnut_h4k4_lab import g15_fast_stack_lifecycle_stress as g15

    b = g15.build_base(dev)
    b["h"] = fs.apply_walnut_fast_stack_v1(b["model"], b["opt"])
    b["zc"] = ec.FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
    if not ec.attach_clip_scale_to_optimizer(b["opt"], b["zc"]):
        raise RuntimeError("attach_clip_scale_to_optimizer failed")
    b["params"] = [p for p in b["model"].parameters() if p.requires_grad]
    return b


def _real_step(b: dict[str, Any], dev: torch.device, step: int, shape: tuple[int, int, int] = (2, 8, 256)) -> float:
    from second_opt.vos.gmoe import gmoe_aux_z_loss_scope

    from gb300_speedup_lab.walnut_h4k4_lab import g15_fast_stack_lifecycle_stress as g15

    B, T, S = shape
    x = g15.make_batch(B, T, S, 0, step, dev)
    b["opt"].zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as acc:
        out = b["model"](x["frames"], x["prompt"], return_aux=True)
        loss, _ = b["crit"](out["mask_logits"], x["targets"], occ_logits=out.get("occ_logits"),
                            aux_mask_logits=out.get("aux_mask_logits"), corr_aux_dict=out.get("corr_aux"),
                            pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"), unc_logits=out.get("unc_logits"),
                            return_metrics=False)
        loss = loss + acc.value(device=dev) / float(max(1, acc.count))
    loss.backward()
    b["zc"].clip(b["params"])
    b["opt"].step()
    for gl_ in b["gmoe"]:
        gl_.update_route_biases()
    torch.cuda.synchronize(dev)
    return float(loss.detach())


def _synthetic_steps(b: dict[str, Any], dev: torch.device, k: int) -> None:
    """Optimizer-only steps on deterministic synthetic grads, so arms can be compared bit-for-bit. The 400M fwd+bwd
    is not run-to-run bit-deterministic, and neither is the standalone `FusedGPUZClip.clip()` norm outside the DDP
    comm hook (G13-A makes the HOOK path deterministic), so the clip scale stays at its loaded value here."""
    for s in range(k):
        for i, p in enumerate(b["params"]):
            g = torch.Generator(device=dev).manual_seed(1_000_003 * (s + 1) + i)
            p.grad = (torch.randn(p.shape, device=dev, dtype=torch.float32, generator=g) * 1e-3).to(p.dtype)
        b["opt"].step()
    torch.cuda.synchronize(dev)


def _seed_all(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _opt_state_tensors(opt: Any) -> dict[str, torch.Tensor]:
    """Numerical optimizer state = every leaf's `state_dict()["state"]` tensors (train_vos fork leaves)."""
    from second_opt.vos import train_vos as tv

    out = {}
    for path, leaf in tv._iter_stateful_optimizer_leaves(opt):
        for pid, st in leaf.state_dict().get("state", {}).items():
            for k, v in (st.items() if isinstance(st, dict) else []):
                if isinstance(v, torch.Tensor):
                    out[f"{path}/{pid}/{k}"] = v
    return out


def run_prep(a: argparse.Namespace) -> dict[str, Any]:
    from second_opt.vos import train_vos as tv

    dev = torch.device("cuda")
    b = _build(dev)
    losses = [_real_step(b, dev, s) for s in range(1, 3)]
    fork = Path(a.fork)
    fork.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": tv._to_cpu_tree(b["model"].state_dict())}, fork / "model.pt")
    torch.save({"optimizer": tv._optimizer_fork_state(b["opt"]), "zclip": tv._zclip_fork_state(b["zc"])},
               fork / "rank0.pt")
    return {"losses": losses, "fork": str(fork), "bytes": {p.name: p.stat().st_size for p in fork.glob("*.pt")}}


def _scan_arm(arm: str, fork: Path, k: int, poison_gib: float) -> dict[str, Any]:
    """One arm: fresh 400M build + stack -> [install G16] -> [poison allocator] -> train_vos fork load -> [helper] ->
    NaN scan of every optimizer / zclip tensor BEFORE step 1 -> K synthetic steps -> digests -> full teardown."""
    from second_opt.vos import train_vos as tv

    from gb300_speedup_lab.walnut_h4k4_lab import g13_walnut_fast_stack_v1 as fs
    from gb300_speedup_lab.walnut_h4k4_lab.g15_fast_stack_lifecycle_stress import digest_state

    dev = torch.device("cuda")
    base_arm = arm.rstrip("0123456789")
    b = _build(dev)
    fp0 = fs.patch_surface_fingerprint(None)
    rep: dict[str, Any] = {"arm": arm, "patched": base_arm in ("P", "PP"), "poisoned": base_arm in ("UP", "PP", "H"),
                           "helper": base_arm == "H"}
    if rep["patched"]:
        rep["install"] = install_g16_muon_scratch_zero_init()
    if rep["poisoned"]:
        rep["poison"] = poison_cuda_caching_allocator(dev, large_gib=poison_gib)
    blob = torch.load(fork / "model.pt", map_location="cpu", weights_only=True)
    b["model"].load_state_dict(blob["model_state_dict"], strict=True)
    del blob
    rb = torch.load(fork / "rank0.pt", map_location=dev, weights_only=True)
    s0 = dict(G16_STATS)
    loaded, fresh = tv._load_optimizer_fork_state(b["opt"], rb["optimizer"])
    tv._load_zclip_fork_state(b["zc"], rb["zclip"])
    del rb
    rep["opt_loaded"], rep["opt_fresh"] = loaded, fresh
    rep["g16_stats_during_load"] = {kk: G16_STATS[kk] - s0.get(kk, 0) for kk in G16_STATS}
    if rep["helper"]:
        rep["helper_zeroed"] = zero_init_muon_scratch_buffers(b["opt"])
    torch.cuda.synchronize(dev)
    tens = collect_optimizer_tensors(b["opt"])
    tens.update({f"zclip.{kk}": v for kk, v in vars(b["zc"]).items() if isinstance(v, torch.Tensor) and v.is_cuda})
    sc = nan_scan(tens)
    sc["muon_nan"] = sum(".super_buckets/" in n or ".canonical_buckets/" in n for n in sc["nan_tensors"])
    sc["okls_nan"] = sum(".matrix_buckets/" in n or ".dim_buckets/" in n for n in sc["nan_tensors"])
    rep["scan_before_step1"] = sc
    s1 = dict(G16_STATS)
    _seed_all(4242)                                     # optimizer sketches draw from the global RNG streams
    _synthetic_steps(b, dev, int(k))
    rep["g16_stats_during_steps"] = {kk: G16_STATS[kk] - s1.get(kk, 0) for kk in G16_STATS}
    tens = collect_optimizer_tensors(b["opt"])
    rep["scan_after_steps"] = nan_scan(tens)
    rep["digests"] = {"params": digest_state({n: p.data for n, p in b["model"].named_parameters()}),
                      "opt_state": digest_state(_opt_state_tensors(b["opt"])),
                      "zclip": digest_state({kk: v for kk, v in vars(b["zc"]).items()
                                             if isinstance(v, torch.Tensor) and v.is_cuda}),
                      "all_opt_tensors": digest_state(tens)}
    if rep["patched"]:
        rep["uninstall"] = uninstall_g16_muon_scratch_zero_init()
        d = fs.fingerprint_diff(fp0, fs.patch_surface_fingerprint(None), common_only=False)
        rep["residue"] = sorted(set(d["changed"] + d["removed"]))[:20]
        rep["residue_n"] = len(set(d["changed"] + d["removed"]))
        rep["g16_state_after"] = g16_state()
        rep["modules_torch_restored"] = {mn: sys.modules[mn].torch is torch for mn in PROXY_MODULES if mn in sys.modules}
    b["h"].uninstall()
    del b, tens
    gc.collect()
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()
    return rep


def run_scan(a: argparse.Namespace) -> dict[str, Any]:
    """All arms in ONE process (identical autotune / allocator history; the first arm is repeated as a run-to-run
    determinism control). Arms: U unpatched/clean, UP unpatched/poisoned, PP patched/poisoned, P patched/clean,
    H unpatched/poisoned + `zero_init_muon_scratch_buffers` helper."""
    arms = [x for x in a.arms.split(",") if x]
    out: dict[str, Any] = {"arms": arms, "k": int(a.k), "poison_gib": float(a.poison_gib)}
    for arm in arms:
        out[arm] = _scan_arm(arm, Path(a.fork), int(a.k), float(a.poison_gib))
    out["files_sha256"] = files_sha256()
    return out


def run_archive(a: argparse.Namespace) -> dict[str, Any]:
    from second_opt.vos.train_vos import ShardedPowerModelEMA, _attach_gmoe_buffer_shadow, _load_ema_fork_state

    from gb300_speedup_lab.walnut_h4k4_lab.g15_fast_stack_lifecycle_stress import digest_state

    dev = torch.device("cuda")
    b = _build(dev)
    ema = ShardedPowerModelEMA(b["model"], [0.05, 0.10], update_every=1, sharding=None, shard_ema=False,
                               swa_tail_fracs=[0.05, 0.10, 0.15], swa_update_every=1)
    shadow = _attach_gmoe_buffer_shadow(ema, b["gmoe"])
    step = 0
    for _ in range(2):
        step += 1
        _real_step(b, dev, step)
        ema.update(step, progress=0.96)
        if shadow is not None:
            shadow.sync_step(step)
    out_dir = Path(a.out_dir)
    arc = DiskBackedEDM2Archive(out_dir, dates=7)
    rep: dict[str, Any] = {"ema_keys": [list(ema.shadows), list(getattr(ema, "swa_shadows", {}) or {})],
                           "n_params": sum(p.numel() for p in b["params"])}
    # warm the (one-time, module-cached) digest weight table on the largest tensor so it is not booked as drift
    big = max((t for t in list(b["model"].state_dict().values()) if isinstance(t, torch.Tensor)), key=lambda t: t.numel())
    _digest(big)
    gc.collect()
    torch.cuda.synchronize(dev)
    rss0 = _rss()
    rep["peak_reset_ok"] = reset_peak_rss()
    rss_base = _rss()
    samp = {"max": rss_base["VmRSS"], "min": rss_base["VmRSS"], "stop": False, "n": 0}

    def _sampler() -> None:                          # independent cross-check of VmHWM (50 ms polling)
        while not samp["stop"]:
            r = _rss()["VmRSS"]
            samp["max"] = max(samp["max"], r)
            samp["min"] = min(samp["min"], r)
            samp["n"] += 1
            time.sleep(0.05)

    th = threading.Thread(target=_sampler, daemon=True)
    th.start()
    per = []
    t0 = time.time()
    for di in range(7):
        step += 1
        _real_step(b, dev, step)
        ema.update(step, progress=0.96)
        if shadow is not None:
            shadow.sync_step(step)
        torch.cuda.synchronize(dev)
        al0, rs0 = torch.cuda.memory_allocated(dev), torch.cuda.memory_reserved(dev)
        ts = time.time()
        man = arc.snap(b["model"], ema, step, f"d{di}")
        torch.cuda.synchronize(dev)
        al1, rs1 = torch.cuda.memory_allocated(dev), torch.cuda.memory_reserved(dev)
        per.append({"date": di, "step": step, "shards": len(man["shards"]),
                    "bytes": sum(s["bytes"] for s in man["shards"]), "write_s": round(time.time() - ts, 2),
                    "vram_alloc_delta": al1 - al0, "vram_reserved_delta": rs1 - rs0, **_rss()})
    samp["stop"] = True
    th.join()
    rss_end = _rss()
    rep["dates"] = per
    rep["host_peak_rss_sampled_overhead_gib"] = round((samp["max"] - rss_base["VmRSS"]) / 2 ** 30, 3)
    # conservative (#2592): the pre-archive base still held resident-but-free malloc pages that the shard copies
    # reused, so also report peak minus the LOWEST resident level seen during the archive (~ one shard)
    rss_min = min([samp["min"], rss_base["VmRSS"]] + [r["VmRSS"] for r in arc.rss_log] + [d["VmRSS"] for d in per])
    rep["host_rss_min_during_archive_gib"] = round(rss_min / 2 ** 30, 3)
    rep["host_peak_rss_overhead_conservative_gib"] = round((max(rss_end["VmHWM"], samp["max"]) - rss_min) / 2 ** 30, 3)
    rep["rss_samples"] = samp["n"]
    rep["host_peak_rss_after_copy_overhead_gib"] = round(
        (max(r["rss_after_copy"] for r in arc.rss_log) - rss_base["VmRSS"]) / 2 ** 30, 3)
    rep["host_rss_before"] = rss0
    rep["host_rss_base_after_reset"] = rss_base
    rep["host_peak_rss_overhead_gib"] = round((rss_end["VmHWM"] - rss_base["VmRSS"]) / 2 ** 30, 3)
    rep["host_rss_end_minus_base_gib"] = round((rss_end["VmRSS"] - rss_base["VmRSS"]) / 2 ** 30, 3)
    rep["max_shard_bytes"] = max(s["bytes"] for m in arc.manifests for s in m["shards"])
    rep["archive_bytes"] = sum(d["bytes"] for d in per)
    rep["archive_wall_s"] = round(time.time() - t0, 1)
    rep["vram_alloc_drift_bytes"] = max(abs(d["vram_alloc_delta"]) for d in per)
    rep["vram_reserved_note"] = ("reserved grows on the first dates only (caching-allocator blocks for the GPU digest "
                                 "temporaries), then stays flat; allocated returns to the same value after every date")
    rep["verify"] = arc.verify()
    # load the last date back through train_vos's own EMA loader into a fresh EMA and compare with the live shadows
    last = arc.load_date(6)
    ema2 = ShardedPowerModelEMA(b["model"], [0.05, 0.10], update_every=1, sharding=None, shard_ema=False,
                                swa_tail_fracs=[0.05, 0.10, 0.15], swa_update_every=1)
    _attach_gmoe_buffer_shadow(ema2, b["gmoe"])
    n_loaded = _load_ema_fork_state(ema2, last["ema"])

    def shadows_of(e: Any) -> dict[str, torch.Tensor]:
        o = {}
        for nm in ("shadows", "swa_shadows"):
            for k, v in (getattr(e, nm, None) or {}).items():
                for i, t in enumerate(v):
                    o[f"{nm}/{k}/{i}"] = t
        return o

    d_live, d_back = digest_state(shadows_of(ema)), digest_state(shadows_of(ema2))
    rep["load_date6_into_fresh_ema"] = {"tensors_loaded": int(n_loaded),
                                        "mismatch_vs_live": sum(d_live[k] != d_back.get(k) for k in d_live)}
    msd = {k: v for k, v in last["model_state_dict"].items() if isinstance(v, torch.Tensor)}
    live = {k: v for k, v in b["model"].state_dict().items() if isinstance(v, torch.Tensor)}
    dm, dl = digest_state(msd), digest_state(live)
    rep["load_date6_model_mismatch_vs_live"] = sum(dl[k] != dm.get(k) for k in dl)
    del last, ema2, msd
    gc.collect()
    # crash-safety at real scale: a failure mid-date leaves no partial final file and no committed manifest
    crash_dir = Path(a.out_dir + "_crash")
    arc2 = DiskBackedEDM2Archive(crash_dir, dates=1)
    real_replace, n_calls = os.replace, {"n": 0}

    def flaky_replace(src: Any, dst: Any) -> None:
        n_calls["n"] += 1
        if n_calls["n"] == 2:
            raise OSError("injected crash during os.replace")
        real_replace(src, dst)

    os.replace = flaky_replace  # type: ignore[assignment]
    try:
        arc2.snap(b["model"], ema, step, "crash")
        crash = {"raised": False}
    except OSError as e:
        crash = {"raised": True, "err": str(e)}
    finally:
        os.replace = real_replace  # type: ignore[assignment]
    files = sorted(p.name for p in arc2.root.iterdir())
    crash.update({"files_after_crash": files, "tmp_left": sum(".tmp." in f for f in files),
                  "committed": arc2.committed_dates(), "recover": DiskBackedEDM2Archive.recover(crash_dir)})
    crash["clean_after_recover"] = not any(arc2.root.iterdir())
    arc2.cleanup()
    rep["crash_safety"] = crash
    rep["cleanup"] = arc.cleanup()
    rep["cleanup"]["out_dir_children"] = sorted(p.name for p in out_dir.iterdir()) if out_dir.exists() else []
    rep["files_sha256"] = files_sha256()
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", required=True, choices=["prep", "scan", "archive", "fuzz"])
    ap.add_argument("--arms", default="U,U2,UP,PP,P,H")
    ap.add_argument("--fork", default=str(CACHE / "fork_prep"))
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--poison-gib", type=float, default=48.0)
    ap.add_argument("--out-dir", default=str(CACHE / "archive_run"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--key", default=None)
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if a.mode == "prep":
        res = run_prep(a)
    elif a.mode == "scan":
        res = run_scan(a)
    elif a.mode == "archive":
        res = run_archive(a)
    else:
        res = {"spawn": spawn_fuzz(2000, 40, 0), "spawn_seed1": spawn_fuzz(2000, 40, 1), "files_sha256": files_sha256()}
    res["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    print("G16B " + json.dumps(res, default=str)[:4000], flush=True)
    if a.out:
        p = Path(a.out)
        d = json.loads(p.read_text()) if p.exists() else {}
        d[a.key or a.mode] = res
        tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(d, indent=1, default=str))
        os.replace(tmp, p)


__all__ = [
    "DiskBackedEDM2Archive",
    "G16_STATS",
    "MUON_SCRATCH_FIELDS",
    "PTR_CACHE_PAIRS",
    "BUILDER_SITES",
    "PROXY_MODULES",
    "atomic_torch_save",
    "collect_optimizer_tensors",
    "fuzz_buried_layering",
    "g16_state",
    "install_g16_muon_scratch_zero_init",
    "nan_scan",
    "refresh_g16_proxy_cache",
    "poison_cuda_caching_allocator",
    "spawn_fuzz",
    "uninstall_g16_muon_scratch_zero_init",
    "builder_scope",
    "zero_init_muon_scratch_buffers",
]


if __name__ == "__main__":
    main()
