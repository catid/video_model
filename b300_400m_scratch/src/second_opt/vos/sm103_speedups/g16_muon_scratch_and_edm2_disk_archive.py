#!/usr/bin/env python3
"""Task G16-B: Stage-0 Muon/OKLS optimizer-scratch zero-init (hygiene only; zero edits to upstream optimizers).

Upstream plan builders allocate write-before-read scratch with `torch.empty`. Before the first optimizer step of a
fresh build / fork reload (`MuonOptimizer.load_state_dict` and `OKLSOptimizer.load_state_dict` rebuild their plans
immediately) those buffers hold whatever the CUDA caching allocator recycled: NaN payloads that trip NaN scanners and
differ across ranks (G15-A saw 7 NaN Muon `A_buf`/`B_buf` after reload). Upstream scratch sites (muon.py):
`_build_padded_superbucket_plan` `U_flat`, `V_mean_flat`, `A_buf`/`B_buf`, `g_ptrs_dev`; `_get_or_build_plan`
`X0_buf`/`X1_buf`/`A_buf`/`B_buf`, `U_buf`, `g_ptrs_dev`, `norms_buf`, `v_mean_buf`; and the OKLS plan builder
(`okls.py` `_get_or_build_plan`).

`install_g16_muon_scratch_zero_init()` (refcounted, buried-safe, record-once) replaces the `torch` global of
`second_opt.optimizers.muon` and `second_opt.optimizers.okls` with a forwarding proxy whose `empty` / `empty_like` /
`empty_strided` return ZERO-FILLED tensors iff the caller is (within `_PROBE_DEPTH` frames) one of the registered
builder CODE OBJECTS (`MuonOptimizer._get_or_build_plan`, `MuonOptimizer._build_padded_superbucket_plan`,
`OKLSOptimizer._get_or_build_plan`). Matching code objects (not class attributes) covers builders reached through
bound originals captured by instance-level wrappers. Nothing is zeroed after the fact, so restored state is never
touched; every other attribute is forwarded and cached (steady-state cost = a plain module getattr); transient
`torch.empty` calls outside the builders pass through untouched. Uninstall restores the original `torch` object: zero
residue. `zero_init_muon_scratch_buffers(optimizer)` zeroes the documented scratch fields of plans built BEFORE
install (invalidating host pointer caches in lockstep when `g_ptrs_dev` is zeroed, and delegating OKLS staging to
G14-A's helper when importable).
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import os
import random
import sys
import threading
import types
from pathlib import Path
from typing import Any, Callable, Iterator

import torch

LAB = Path(__file__).resolve().parent
_DEFAULT_CACHE = Path(__file__).resolve().parents[4] / ".cache" / "tmp_g16b"
CACHE = Path(os.environ.get("G16_CACHE_DIR", str(_DEFAULT_CACHE)))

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
    result iff the slot is active AND the caller is (within `_PROBE_DEPTH` frames) a registered plan builder."""

    def __init__(self, slot: "_Slot") -> None:
        super().__init__("torch")
        object.__setattr__(self, "_g16_slot", slot)

    def __getattr__(self, k: str) -> Any:
        if k.startswith("_g16_"):
            raise AttributeError(k)
        v = getattr(object.__getattribute__(self, "_g16_slot").orig, k)
        object.__setattr__(self, k, v)  # cache: steady-state lookups cost a plain module getattr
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
            elif callable(getattr(t, "zero_", None)):  # duck-typed stand-ins (fuzz)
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
PROXY_MODULES: tuple[str, ...] = (_MUON, _OKLS)
BUILDER_SITES: tuple[tuple[str, str, str, int], ...] = (
    (_MUON, "MuonOptimizer", "_get_or_build_plan", 2),
    (_MUON, "MuonOptimizer", "_build_padded_superbucket_plan", 2),
    (_OKLS, "OKLSOptimizer", "_get_or_build_plan", 2),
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
    immediately) -- or call `zero_init_muon_scratch_buffers(opt)` for plans that already exist. Eagerly imports
    `PROXY_MODULES` so plan builders are always covered with zero silent skips."""
    with _LOCK:
        rep: dict[str, Any] = {}
        if _STATE["refs"] == 0:
            for mn in PROXY_MODULES:
                if mn not in sys.modules:
                    importlib.import_module(mn)
            codes = _resolve_builder_codes()
            depth = {f"{m.rsplit('.', 1)[-1]}:{c + '.' if c else ''}{n}": d for m, c, n, d in BUILDER_SITES}
            for k, c in codes.items():
                if c is not None and k not in _STATE["codes"]:
                    _STATE["codes"][k] = c  # recorded once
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
    """Flush cached forwarded `torch` attributes on all active G16 module proxies."""
    n = 0
    for sl in _SLOTS.values():
        sl.dropin._g16_flush()
        n += 1
    return n


def g16_state() -> dict[str, Any]:
    return {
        "refs": _STATE["refs"],
        "builders": sorted(k for k, c in _STATE["codes"].items() if c is not None),
        "slots": {
            mn: {
                "active": s.active,
                "buried": s.buried,
                "on_top": mn in sys.modules and getattr(sys.modules[mn], s.attr) is s.dropin,
            }
            for mn, s in _SLOTS.items()
        },
    }


# Documented scratch fields of upstream plan dataclasses. Restored-state fields (`M_flat`, `V_flat`, `M_buf`, `V_buf`,
# `Scale_flat`, `NormSq_buf`, pointer tables built from params, ...) are deliberately NOT listed.
MUON_SCRATCH_FIELDS: dict[str, tuple[str, ...]] = {
    "_PaddedSuperBucket": ("U_flat", "V_mean_flat", "A_buf", "B_buf", "g_ptrs_dev"),
    "_CanonicalBucket": ("X0_buf", "X1_buf", "A_buf", "B_buf"),
    "_OrientationSlice": ("U_buf", "norms_buf", "v_mean_buf", "g_ptrs_dev"),
}


def iter_optimizer_nodes(optimizer: Any) -> list[Any]:
    """Every optimizer object in a composite tree (train_vos `_FORK_CHILD_ATTRS` + `sub_optimizers` / `optimizers`)."""
    out, seen, stack = [], set(), [optimizer]
    while stack:
        n = stack.pop()
        if n is None or id(n) in seen:
            continue
        seen.add(id(n))
        out.append(n)
        for a in ("matrix_opt", "aux_opt", "post_aux_conv_opt", "attn_opt", "mlp_opt", "inner", "optimizer", "_optimizer"):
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
                        t = getattr(o, f, None)
                        if isinstance(t, torch.Tensor) and t.numel():
                            t.zero_()
                            n += 1
                            # Invalidate host pointer cache in lockstep whenever a device pointer table is zeroed
                            # so the next optimizer step refreshes live gradient pointers instead of passing NULL.
                            if f == "g_ptrs_dev" and hasattr(o, "cached_g_ptrs"):
                                o.cached_g_ptrs = ()
                            elif f == "p_ptrs_dev" and hasattr(o, "cached_p_ptrs"):
                                o.cached_p_ptrs = ()
    try:
        from second_opt.vos.sm103_speedups import g14_det_ddp_cpp_and_okls_sm103 as g14a

        n += int(g14a.zero_init_okls_staging_buffers(optimizer))
    except ImportError:  # pragma: no cover
        pass
    G16_STATS["helper_zeroed"] += n
    return n


# =============================================================================
# NaN-poisoned caching allocator + scanners + digests (gate tooling)
# =============================================================================


def poison_cuda_caching_allocator(dev: torch.device, *, large_gib: float = 48.0, small_mib: float = 256.0,
                                  byte: int = 0xFF) -> dict[str, Any]:
    """Fill-and-free: allocate `large_gib` of large-pool blocks and `small_mib` of small-pool blocks, fill every byte
    with `byte` (0xFF = NaN for fp32 / bf16 / fp16, -1 for ints) and free them back to the caching allocator."""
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
    return {
        "n_tensors": len(tensors),
        "n_float": sum(t.is_floating_point() for t in tensors.values()),
        "n_nan_tensors": len(bad),
        "nan_tensors": bad,
        "n_all_minus1_ptr_tables": len(neg1),
    }


def _stream_tensor_bytes_into_hash(h: "hashlib._Hash", t: torch.Tensor) -> None:
    tc = t.detach().contiguous()
    if tc.numel() <= 0:
        return
    flat = tc.reshape(-1)
    raw = flat.to(torch.uint8) if flat.dtype == torch.bool else flat.view(torch.uint8)
    chunk_bytes = 16 << 20
    total = int(raw.numel())
    for off in range(0, total, chunk_bytes):
        sl = raw[off : off + chunk_bytes]
        if sl.device.type != "cpu":
            sl = sl.to("cpu", non_blocking=False)
        h.update(memoryview(sl.numpy()).tobytes())


def tensor_digest(t: torch.Tensor) -> tuple[Any, ...]:
    """Cryptographic bit-exact fingerprint: (shape, dtype, sha256_hex) over the raw tensor bytes."""
    tc = t.detach().contiguous()
    h = hashlib.sha256()
    h.update(str(tc.dtype).encode("ascii"))
    h.update(b":")
    h.update(repr(tuple(int(d) for d in tc.shape)).encode("ascii"))
    h.update(b":")
    _stream_tensor_bytes_into_hash(h, tc)
    return (tuple(int(d) for d in tc.shape), str(tc.dtype), h.hexdigest())


def digest_state(st: dict[str, torch.Tensor]) -> dict[str, tuple[Any, ...]]:
    return {k: tensor_digest(v) for k, v in st.items() if isinstance(v, torch.Tensor)}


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
    """Random install/uninstall interleavings of our module-global slot with two foreign buried-safe `torch` layers."""
    rng = random.Random(seed)
    fails: list[dict[str, Any]] = []
    modname = f"_g16_fuzz_mod_{os.getpid()}"
    for si in range(n_seq):
        mod = types.ModuleType(modname)
        calls = {"n": 0}

        class _Real:
            float32 = "f32"

            @staticmethod
            def empty(*a: Any, **kw: Any) -> Any:
                calls["n"] += 1
                return _FakeTensor()

        mod.torch = _Real
        exec("def build():\n    return torch.empty(1)\n", mod.__dict__)  # noqa: S102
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
                            raise AssertionError(f"calls={calls['n']} zeroed={getattr(out, 'zeroed', None)} refs={refs}")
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


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def files_sha256() -> dict[str, str]:
    names = [
        "g16_muon_scratch_and_edm2_disk_archive.py",
        "g13_walnut_fast_stack_v1.py",
        "g14_det_ddp_cpp_and_okls_sm103.py",
        "g14_opt_step_sm103.py",
        "g13_det_muon_zclip_sm103.py",
    ]
    return {n: _sha(LAB / n) for n in names if (LAB / n).exists()}


__all__ = [
    "G16_STATS",
    "MUON_SCRATCH_FIELDS",
    "BUILDER_SITES",
    "PROXY_MODULES",
    "collect_optimizer_tensors",
    "digest_state",
    "fuzz_buried_layering",
    "g16_state",
    "install_g16_muon_scratch_zero_init",
    "nan_scan",
    "refresh_g16_proxy_cache",
    "poison_cuda_caching_allocator",
    "spawn_fuzz",
    "tensor_digest",
    "uninstall_g16_muon_scratch_zero_init",
    "builder_scope",
    "zero_init_muon_scratch_buffers",
]
