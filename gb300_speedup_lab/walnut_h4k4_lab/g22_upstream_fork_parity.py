"""G22-B2: upstream fork-parity fixes found by G21-B -- standalone helpers, in-process drop-in, and the patch core.

The section between the `G22-CORE` markers is shipped byte-identically by `g22_upstream_fork_parity.patch` as the new
upstream module `second_opt/vos/fork_parity.py` (tests assert identity); the patch wires it into `train_vos.py`.

Fix 1  `criterion_fork_state` / `load_criterion_fork_state`: the per-call Lovasz tie-break seed of `VOSLossQ4`
       (`_py_lov_seed` host counter + `_buf_lov_seed` device mirror, every owner inside the criterion). Missing from the
       train_vos fork payload, so a resume restarted the Lovasz gradient's random stream. Legacy payloads (no key)
       load as a no-op with a structured report.
Fix 2  `StateSnapshot` + `ddp_static_graph_resume_warmup`: `DDP(static_graph=True)` runs its first TWO iterations with
       one delayed-all-reduce bucket, then rebuilds (42 buckets on the 400M H4-K4). The hook-path ZClip norms are summed
       per DDP bucket in FP32 slots, so the first steps of a freshly built (resumed) DDP group the squared norms
       differently -> last-bit different muon clip scale. The warm-up runs `iters` full fwd+bwd passes through DDP on
       the first real batch and restores every touched state bit-exactly (module tensors incl. NVFP4 / S15 rings and
       FP8 histories, NVFP4 global SR state, CPU / CUDA / extra generator RNG, criterion Lovasz seed, grads, ZClip
       hook slots / hook state). The patch implements it as a replay of the first resumed step (same cached batches)
       inside the train loop, so the loss path / DDP param usage is exactly the training one.
Fix 3  `optimizer_internal_fork_state` / `load_optimizer_internal_fork_state`: versioned, CPU-staged payload of every
       optimizer tensor that is NOT per-parameter `state[p]` (OKLS dim-bucket `V_buf` / `N_buf` / `omega*` / `eta_*` /
       `Z*` / `rng_seed_*`, Muon / NorMuon super-bucket buffers, `_refresh_reject_counts`, ...), restored IN PLACE by
       collector path (identity kept: CUDA graphs / fused kernels hold these tensors), lazily-created per-device dict
       entries recreated. Address / pointer tables (integer `*ptr*` / `*addr*` / `*off*` / `*ring*`, or any integer
       value >= 2**40) are never saved. Legacy payloads load as a no-op. Not covered: the Python descriptor of an
       in-flight OKLS background refresh (`stag_bg_pending`); a fork that lands mid bg-refresh resumes without folding
       that one slice (its `stag_bg_*` tensors are lazily rebuilt and reported as `missing`).

Drop-in (unmodified upstream): `install_g22_fork_parity(criterion=...)` wraps train_vos's module-level
`_optimizer_fork_state` / `_load_optimizer_fork_state` so the existing fork payload ALSO carries Fix 1 + Fix 3 under
reserved keys (`__g22_optimizer_internals__`, `__g22_criterion__`; legacy-compatible both ways); Fix 2 is the helper
(the trainer calls it). Refcounted, reversible, never clobbers a foreign wrapper.

Verification (`--mode lifecycle`): the audited G21-B 4-stack lifecycle (`g21_phase6_4stack_composition_verify`) with its
fork save / load and DDP warm-up replaced at runtime by THIS module's implementations (train_vos helpers + drop-in +
core), incl. legacy-payload arms. Read-only imports; zero edits to `b300_400m_scratch/`.
"""

from __future__ import annotations

# ==== G22-CORE-BEGIN ====
import re
import types
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn

FORK_PARITY_VERSION: int = 1
# integer tables that hold per-process device / host ADDRESSES or offsets into them: never part of fork state
_ADDRESS_MARKERS: tuple[str, ...] = ("ptr", "addr", "off", "ring")
_SKIP_ATTRS: frozenset[str] = frozenset({"state", "param_groups", "param_groups_ref", "_model", "model", "defaults"})
# Lazily created, write-before-read scratch / staging that a freshly built optimizer only allocates on its first step
# (rebuilt bitwise there): the ONLY paths allowed to be absent at restore time. Anything else missing is reported as
# `missing_unexpected` (a new real-state field would fail loudly).
LAZY_SCRATCH_PATTERNS: tuple[str, ...] = (
    r"\._sync_plans/", r"\._bf16_sync_plan\.", r"\._fast_plan\.", r"_scalars?_ring\.", r"\._wave2_aol_d_buf$",
    r"\._norms_buf$", r"\._v_mean_buf$", r"\.stag_bg_", r"\._grad_scalers/",
)


def is_lazy_scratch_path(path: str) -> bool:
    return any(re.search(p, path) for p in LAZY_SCRATCH_PATTERNS)


# ------------------------------------------------------------------------------------------ Fix 1: Lovasz seed
def lovasz_seed_owners(criterion: Any) -> list[tuple[str, Any]]:
    """Every object inside `criterion` carrying the per-call Lovasz seed (`_py_lov_seed` + `_buf_lov_seed`)."""
    out: list[tuple[str, Any]] = []
    seen: set[int] = set()

    def walk(x: Any, path: str, depth: int) -> None:
        if depth > 3 or x is None or id(x) in seen or isinstance(x, (torch.Tensor, str, bytes, int, float, bool)):
            return
        seen.add(id(x))
        if hasattr(x, "_py_lov_seed") and isinstance(getattr(x, "_buf_lov_seed", None), torch.Tensor):
            out.append((path, x))
        if isinstance(x, nn.Module):
            for n, m in x.named_children():
                walk(m, f"{path}.{n}", depth + 1)
        if hasattr(x, "__dict__"):
            for k, v in list(vars(x).items()):
                if not isinstance(v, (nn.Module, type, types.ModuleType)) and hasattr(v, "__dict__"):
                    walk(v, f"{path}.{k}", depth + 1)

    walk(criterion, "criterion", 0)
    return out


def criterion_fork_state(criterion: Any) -> dict[str, Any] | None:
    """Versioned, CPU-staged criterion fork payload (None when the criterion has no Lovasz seed)."""
    owners = lovasz_seed_owners(criterion)
    if not owners:
        return None
    return {"version": FORK_PARITY_VERSION,
            "lovasz": {p: {"py": int(o._py_lov_seed), "buf": o._buf_lov_seed.detach().to("cpu", copy=True)}
                       for p, o in owners}}


def load_criterion_fork_state(criterion: Any, st: dict[str, Any] | None) -> dict[str, Any]:
    """Restore the Lovasz seed(s); a legacy payload (None / no `lovasz` key) keeps the fresh seed (reported)."""
    if not isinstance(st, dict) or not isinstance(st.get("lovasz"), dict):
        return {"legacy": True, "restored": 0, "missing": []}
    saved = st["lovasz"]
    n, seen = 0, set()
    with torch.no_grad():
        for p, o in lovasz_seed_owners(criterion):
            if p in saved:
                o._py_lov_seed = int(saved[p]["py"])
                o._buf_lov_seed.copy_(saved[p]["buf"].to(o._buf_lov_seed.device))
                n += 1
                seen.add(p)
    return {"legacy": False, "restored": n, "missing": sorted(set(saved) - seen)}


# ---------------------------------------------------------------------------------- Fix 3: optimizer internals
def _is_address_table(path: str, t: torch.Tensor) -> bool:
    """Integer tables of per-process addresses: by name (`ptr` / `addr` / `off` / `ring`) OR by value (any |v| >= 2**40,
    which no counter / seed / index reaches but every device / pinned-host address does)."""
    if t.is_floating_point() or t.is_complex():
        return False
    if any(m in path.lower() for m in _ADDRESS_MARKERS):
        return True
    if t.dtype == torch.uint64:
        return True                                  # conservative: never restore raw 64-bit unsigned tables
    if t.dtype == torch.int64 and t.numel() > 0:
        return bool(t.detach().abs().max().item() >= 2 ** 40)
    return False


def _state_tensor_ids(root: Any) -> set[int]:
    """ids of every tensor inside any `state` dict reachable from the optimizer (carried by `state_dict()`)."""
    ids: set[int] = set()
    seen: set[int] = set()

    def add(x: Any, depth: int) -> None:
        if depth > 4:
            return
        if isinstance(x, torch.Tensor):
            ids.add(id(x))
        elif isinstance(x, dict):
            for v in x.values():
                add(v, depth + 1)
        elif isinstance(x, (list, tuple)):
            for v in x:
                add(v, depth + 1)

    def walk(x: Any, depth: int) -> None:
        if depth > 14 or id(x) in seen or isinstance(x, (torch.Tensor, nn.Module, type, types.ModuleType, str, bytes)):
            return
        seen.add(id(x))
        st = getattr(x, "state", None)
        if isinstance(st, dict):
            add(st, 0)
        for pg in getattr(x, "param_groups", None) or []:
            if isinstance(pg, dict):
                for p in pg.get("params", []):
                    if isinstance(p, torch.Tensor):
                        ids.add(id(p))
        if isinstance(x, dict):
            for v in x.values():
                walk(v, depth + 1)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v, depth + 1)
        elif hasattr(x, "__dict__"):
            for k, v in vars(x).items():
                if k not in _SKIP_ATTRS:
                    walk(v, depth + 1)

    walk(root, 0)
    return ids


def optimizer_internal_tensors(optimizer: Any, *, exclude_ids: set[int] | None = None) -> dict[str, torch.Tensor]:
    """path -> tensor for every optimizer tensor that is not per-parameter state / a parameter / an address table.
    Paths: `opt` root, `.attr` for attributes, `/key` for dict keys and list indices (stable across rebuilds)."""
    skip = set(exclude_ids or ()) | _state_tensor_ids(optimizer)
    out: dict[str, torch.Tensor] = {}
    seen: set[int] = set()

    def walk(x: Any, path: str, depth: int) -> None:
        if depth > 14 or id(x) in seen:
            return
        if isinstance(x, torch.Tensor):
            seen.add(id(x))
            if id(x) not in skip and not _is_address_table(path, x):
                out[path] = x
            return
        if isinstance(x, (nn.Module, type, types.FunctionType, types.MethodType, types.ModuleType, str, bytes,
                          int, float, bool)) or x is None:
            return
        seen.add(id(x))
        if isinstance(x, dict):
            for k, v in list(x.items()):
                walk(v, f"{path}/{k}", depth + 1)
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                walk(v, f"{path}/{i}", depth + 1)
        elif hasattr(x, "__dict__"):
            for k, v in list(vars(x).items()):
                if k not in _SKIP_ATTRS:
                    walk(v, f"{path}.{k}", depth + 1)

    walk(optimizer, "opt", 0)
    return out


def optimizer_internal_fork_state(optimizer: Any) -> dict[str, Any]:
    """Versioned, CPU-staged payload of every optimizer-internal tensor (see `optimizer_internal_tensors`)."""
    return {"version": FORK_PARITY_VERSION,
            "tensors": {k: v.detach().to("cpu", copy=True) for k, v in optimizer_internal_tensors(optimizer).items()}}


def _resolve_container(root: Any, path: str) -> Any:
    cur = root
    for tk in re.findall(r"[./][^./]+", path[len("opt"):]):
        sep, key = tk[0], tk[1:]
        if sep == ".":
            cur = getattr(cur, key, None)
        elif isinstance(cur, dict):
            hit = [k for k in cur if str(k) == key]
            cur = cur[hit[0]] if hit else None
        elif isinstance(cur, (list, tuple)) and key.isdigit() and int(key) < len(cur):
            cur = cur[int(key)]
        else:
            cur = None
        if cur is None:
            return None
    return cur


def load_optimizer_internal_fork_state(optimizer: Any, st: dict[str, Any] | None) -> dict[str, Any]:
    """In-place restore by path (same shape / dtype; copied only where the value differs) + recreation of lazily-created
    per-device dict entries (`.../<attr>/cuda:N`). Legacy payload (None / no `tensors`) -> no-op report."""
    if not isinstance(st, dict) or not isinstance(st.get("tensors"), dict):
        return {"legacy": True, "n_saved": 0, "n_restored": 0, "restored": [], "created": [], "n_missing": 0,
                "missing": [], "shape_mismatch": [], "n_missing_lazy_scratch": 0, "missing_unexpected": []}
    cur = optimizer_internal_tensors(optimizer)
    restored, created, missing, shape_mismatch = [], [], [], []
    with torch.no_grad():
        for k, v in st["tensors"].items():
            t = cur.get(k)
            if t is None:
                parent, _, key = k.rpartition("/")
                d = _resolve_container(optimizer, parent) if parent else None
                if isinstance(d, dict) and key.startswith("cuda") and not any(str(kk) == key for kk in d):
                    d[torch.device(key)] = v.to(torch.device(key)).clone()
                    created.append(k)
                else:
                    missing.append(k)
                continue
            if tuple(t.shape) != tuple(v.shape) or t.dtype != v.dtype:
                shape_mismatch.append(k)
                continue
            vv = v.to(t.device)
            same = torch.equal(t.view(-1).view(torch.uint8), vv.reshape(-1).contiguous().view(torch.uint8)) \
                if t.is_contiguous() and t.numel() else torch.equal(t, vv)
            if not same:
                t.copy_(vv)
                restored.append(k)
    unstable = [k for k in missing if re.search(r"/\d{9,}(/|\.|$)|/\(", k)]   # id()- / tuple-keyed dict paths
    unexpected = [k for k in missing if not is_lazy_scratch_path(k)]
    return {"legacy": False, "n_saved": len(st["tensors"]), "n_restored": len(restored), "restored": restored,
            "created": created, "n_missing": len(missing), "missing": missing, "shape_mismatch": shape_mismatch,
            "n_missing_unstable_key": len(unstable), "missing_unstable_key": unstable[:40],
            "n_missing_lazy_scratch": len(missing) - len(unexpected), "missing_unexpected": unexpected}


# ------------------------------------------------------------------------- Fix 2: state-neutral DDP warm-up
class StateSnapshot:
    """Bit-exact snapshot of everything a forward + backward can touch outside params / grads / optimizer: every
    non-parameter tensor in a module's `__dict__` or buffers (NVFP4 / S15 delayed-amax rings, FP8 histories, criterion
    buffers, ...), NVFP4 global SR / seeded-ring state, S15 FP8 SDPA global state (`attention_3d` dS side tables +
    seeded mask, via upstream `export_s15_state` / `restore_s15_state`; rings first created during the passes are
    reset to fresh), CPU + CUDA default RNG, extra `torch.Generator`s, and the criterion's host-side Lovasz
    counter(s). `restore()` copies everything back in place (tensor identity kept)."""

    def __init__(self, modules: Sequence[nn.Module], *, criterion: Any = None,
                 generators: Sequence[torch.Generator] = ()) -> None:
        self.tensors: list[tuple[torch.Tensor, torch.Tensor]] = []
        seen: set[int] = set()
        roots = [m for m in modules if isinstance(m, nn.Module)]
        if isinstance(criterion, nn.Module):
            roots.append(criterion)
        for root in roots:
            pids = {id(p) for p in root.parameters()}
            for mod in root.modules():
                items = list(vars(mod).items()) + [(n, b) for n, b in mod.named_buffers(recurse=False)]
                for _k, v in items:
                    if isinstance(v, torch.Tensor) and id(v) not in pids and id(v) not in seen:
                        seen.add(id(v))
                        self.tensors.append((v, v.detach().clone()))
        self.nv = None
        try:
            from second_opt.vos import nvfp4_mlp as _nv  # noqa: PLC0415

            self.nv = _nv
            self.nv_mask = dict(getattr(_nv, "_RING_SEEDED_MASK", {}))
            self.nv_seeds = {k: v.clone() for k, v in getattr(_nv, "_GPU_SR_SEED_BUFS", {}).items()}
            self.nv_ctr = getattr(_nv, "_SR_STEP_COUNTER", None)
            self.nv_rank_seeded = getattr(_nv, "_SR_RANK_SEEDED", None)
        except Exception:  # noqa: BLE001 - NVFP4 module optional
            self.nv = None
        # S15 FP8 SDPA delayed scaling lives in `attention_3d` module globals (`_S15_DS_RINGS` dS side tables and the
        # `_S15_RING_SEEDED_MASK` host dict) next to the per-module amax rings: upstream's own export / restore pair.
        self.a3d, self.s15 = None, []
        try:
            from second_opt.vos import attention_3d as _a3d  # noqa: PLC0415

            if callable(getattr(_a3d, "export_s15_state", None)) and callable(getattr(_a3d, "restore_s15_state", None)):
                self.a3d = _a3d
                self.s15 = [(m, _a3d.export_s15_state(m)) for m in roots]
        except Exception:  # noqa: BLE001 - S15 module optional
            self.a3d, self.s15 = None, []
        self.rng_cpu = torch.get_rng_state()
        self.rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        self.gens = [(g, g.get_state()) for g in generators if g is not None]
        self.lov = [(o, int(o._py_lov_seed)) for _p, o in lovasz_seed_owners(criterion)] if criterion is not None else []

    def restore(self) -> None:
        with torch.no_grad():
            for t, c in self.tensors:
                t.copy_(c)
        if self.nv is not None:
            m = getattr(self.nv, "_RING_SEEDED_MASK", None)
            if isinstance(m, dict):
                m.clear()
                m.update(self.nv_mask)
            bufs = getattr(self.nv, "_GPU_SR_SEED_BUFS", {})
            for k, v in self.nv_seeds.items():
                if k in bufs:
                    bufs[k].copy_(v)
            if self.nv_ctr is not None:
                self.nv._SR_STEP_COUNTER = self.nv_ctr
            if self.nv_rank_seeded is not None:
                self.nv._SR_RANK_SEEDED = self.nv_rank_seeded
        if self.a3d is not None:
            a3d = self.a3d
            for m, st in self.s15:
                a3d.restore_s15_state(m, st)
                saved = set((st or {}).get("modules", {}) or {})
                for name, mod in m.named_modules():        # rings first created during the passes -> fresh again
                    orig = mod
                    while hasattr(orig, "_orig_mod"):
                        orig = orig._orig_mod
                    ring = getattr(orig, "_s15_fp8_sdpa_amax_ring", None)
                    if isinstance(ring, torch.Tensor) and a3d._canonical_s15_module_name(name) not in saved:
                        with torch.no_grad():
                            ring.zero_()
                        key = a3d._s15_ring_key(ring)
                        a3d._S15_RING_SEEDED_MASK.pop(key, None)
                        ds = a3d._S15_DS_RINGS.get(key)
                        if isinstance(ds, torch.Tensor):
                            with torch.no_grad():
                                ds.zero_()
        torch.set_rng_state(self.rng_cpu)
        if self.rng_cuda is not None:
            torch.cuda.set_rng_state_all(self.rng_cuda)
        for g, s in self.gens:
            g.set_state(s)
        for o, v in self.lov:
            o._py_lov_seed = v


def reset_hook_accumulators(zclip: Any = None, hook_state: Any = None) -> None:
    """Drop any partial DDP-hook ZClip accumulation (FusedGPUZClip `_bucket_sq_buf` slots; G18 decoupled pair)."""
    for z in (zclip, getattr(zclip, "muon", None), getattr(zclip, "adamw", None)):
        buf = getattr(z, "_bucket_sq_buf", None) if z is not None else None
        if isinstance(buf, torch.Tensor):
            buf.zero_()
    if hook_state is not None:
        if hasattr(hook_state, "_dirty_gpu_accum"):
            hook_state._dirty_gpu_accum = False
        hook_state.reset_step()


def ddp_static_graph_resume_warmup(fwd_bwd: Callable[[], Any], *, modules: Sequence[nn.Module], optimizer: Any,
                                   criterion: Any = None, zclip: Any = None, hook_state: Any = None,
                                   generators: Sequence[torch.Generator] = (), iters: int = 2) -> dict[str, Any]:
    """`iters` state-neutral passes of the caller's training forward + backward through `DDP(static_graph=True)`
    (call BEFORE the first resumed optimizer step, on the first real batch): advances DDP past its delayed-all-reduce
    iterations so the first resumed step uses the steady-state bucket layout, then restores every touched state."""
    snap = StateSnapshot(modules, criterion=criterion, generators=generators)
    buckets: list[int] = []
    for _ in range(int(iters)):
        optimizer.zero_grad(set_to_none=True)
        reset_hook_accumulators(zclip, hook_state)
        fwd_bwd()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        buckets.append(int(getattr(hook_state, "buckets_accumulated", -1)) if hook_state is not None else -1)
        optimizer.zero_grad(set_to_none=True)
        reset_hook_accumulators(zclip, hook_state)
    snap.restore()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return {"iters": int(iters), "hook_buckets_per_iter": buckets}
# ==== G22-CORE-END ====


# =================================================================================================== drop-in
import functools  # noqa: E402
import hashlib  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

LAB = Path(__file__).resolve().parent
OUT_JSON = "/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g22b2_upstream_fork_parity_gb300_bench.json"
KEY_INTERNALS = "__g22_optimizer_internals__"
KEY_CRITERION = "__g22_criterion__"
G22_PATCH_TAG = "# G22-B2:"

__all__ = [
    "FORK_PARITY_VERSION", "lovasz_seed_owners", "criterion_fork_state", "load_criterion_fork_state",
    "optimizer_internal_tensors", "optimizer_internal_fork_state", "load_optimizer_internal_fork_state",
    "StateSnapshot", "reset_hook_accumulators", "ddp_static_graph_resume_warmup", "install_g22_fork_parity",
    "uninstall_g22_fork_parity", "g22_installed", "upstream_g22_patch_applied",
]

_LOCK = threading.RLock()
_STATE: dict[str, Any] = {"refs": 0, "patches": [], "criterion": None, "last_load": None, "buried": []}


def upstream_g22_patch_applied() -> bool:
    try:
        importlib.import_module("second_opt.vos.fork_parity")
        return True
    except ImportError:
        return False


def _wrap_save(orig: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(orig)
    def g22_optimizer_fork_state(optimizer: Any, *a: Any, **k: Any) -> Any:
        out = orig(optimizer, *a, **k)
        if isinstance(out, dict) and _STATE["refs"] > 0:
            out = dict(out)
            out[KEY_INTERNALS] = optimizer_internal_fork_state(optimizer)
            crit = _STATE["criterion"]
            if crit is not None:
                out[KEY_CRITERION] = criterion_fork_state(crit)
        return out

    g22_optimizer_fork_state.__g22_orig__ = orig  # type: ignore[attr-defined]
    return g22_optimizer_fork_state


def _wrap_load(orig: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(orig)
    def g22_load_optimizer_fork_state(optimizer: Any, leaves: dict[str, Any], *a: Any, **k: Any) -> Any:
        leaves = dict(leaves or {})
        internals = leaves.pop(KEY_INTERNALS, None)
        crit_st = leaves.pop(KEY_CRITERION, None)
        res = orig(optimizer, leaves, *a, **k)
        if _STATE["refs"] > 0:
            rep = {"optimizer_internals": load_optimizer_internal_fork_state(optimizer, internals)}
            crit = _STATE["criterion"]
            rep["criterion"] = load_criterion_fork_state(crit, crit_st) if crit is not None else {"legacy": True,
                                                                                                    "restored": 0}
            _STATE["last_load"] = rep
        return res

    g22_load_optimizer_fork_state.__g22_orig__ = orig  # type: ignore[attr-defined]
    return g22_load_optimizer_fork_state


def g22_installed() -> bool:
    return _STATE["refs"] > 0


def install_g22_fork_parity(*, criterion: Any = None) -> "G22Handle":
    """Process-wide, refcounted. On a G22-patched upstream the payload is native (nothing wrapped); `criterion` is
    the training criterion whose Lovasz seed rides in the optimizer payload (drop-in only)."""
    with _LOCK:
        if _STATE["refs"] > 0:
            if criterion is not None and _STATE["criterion"] is not None and criterion is not _STATE["criterion"]:
                raise RuntimeError("install_g22_fork_parity: already installed for another criterion")
            _STATE["refs"] += 1
            if criterion is not None:
                _STATE["criterion"] = criterion
            return G22Handle()
        tv = importlib.import_module("second_opt.vos.train_vos")
        patches = []
        if not upstream_g22_patch_applied():
            for name, wrap in (("_optimizer_fork_state", _wrap_save), ("_load_optimizer_fork_state", _wrap_load)):
                orig = getattr(tv, name)
                new = wrap(orig)
                setattr(tv, name, new)
                patches.append((tv, name, orig, new))
        _STATE.update(refs=1, patches=patches, criterion=criterion, last_load=None)
        return G22Handle()


def uninstall_g22_fork_parity() -> None:
    with _LOCK:
        if _STATE["refs"] <= 0:
            return
        _STATE["refs"] -= 1
        if _STATE["refs"] > 0:
            return
        buried = []
        for owner, name, orig, new in reversed(_STATE["patches"]):
            if getattr(owner, name, None) is new:
                setattr(owner, name, orig)
            else:
                buried.append(name)
        _STATE.update(patches=[], criterion=None, buried=buried)


class G22Handle:
    def __init__(self) -> None:
        self._live = True

    def uninstall(self) -> None:
        if self._live:
            self._live = False
            uninstall_g22_fork_parity()


# ============================================================================== verification (G21-B lifecycle)
def _g21():
    from gb300_speedup_lab.walnut_h4k4_lab import g21_phase6_4stack_composition_verify as g21

    return g21


def g22_save_fork(tr: Any, fork_dir: Path, step: int) -> dict[str, Any]:
    """G21-B `save_fork` with Fix 1 + Fix 3 carried by train_vos's OWN optimizer payload helper (drop-in wrapped):
    no harness-side criterion / optimizer-internals extensions."""
    import torch.distributed as dist

    from gb300_speedup_lab.walnut_h4k4_lab import g15_fast_stack_lifecycle_stress as G15
    from second_opt.vos import train_vos as tv

    torch.cuda.synchronize()
    if tr.sharding is not None and int(getattr(tr.sharding, "world_size", 1)) > 1 and hasattr(tr.sharding,
                                                                                               "sync_parameters"):
        try:
            tr.sharding.sync_parameters(comm_dtype=torch.float32)
        except TypeError:
            tr.sharding.sync_parameters()
        torch.cuda.synchronize()
    fork_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    meta = {"format_version": tv._FORK_FORMAT_VERSION, "fork_step": int(step), "fork_total_steps": tr.plan.total,
            "fork_progress": tr.plan.progress(step + 1), "world_size": int(tr.ws), "seed": 0,
            "data_calls": tr.data.calls if tr.data is not None else 0}
    if tr.rank == 0:
        torch.save({"meta": meta, "model_state_dict": tv._to_cpu_tree(tr.fs._unwrap(tr.model).state_dict())},
                   fork_dir / "model.pt")
    torch.save({"rank": tr.rank, "world_size": tr.ws, "fork_step": int(step),
                "optimizer": tv._optimizer_fork_state(tr.opt), "ema": tv._ema_fork_state(tr.ema),
                "g18a_zclip": tr.zc.fork_state(), "rng": tv._rng_fork_state(tr.dev),
                "s15_state": tv._s15_fork_state(tr.model), "nvfp4_state": tv._nvfp4_fork_state(tr.model),
                "prev_stage": list(tr.prev_stage) if tr.prev_stage else None},
               fork_dir / f"rank{tr.rank}.pt")
    dist.barrier()
    G15._bcast_file(fork_dir / "model.pt", tr.rank, tr.dev)
    dist.barrier()
    return {"fork_dir": str(fork_dir), "meta": meta,
            "bytes": {p.name: p.stat().st_size for p in sorted(fork_dir.glob("*.pt"))}}


def g22_load_fork(tr: Any, fork_dir: Path, *, skip_optimizer: bool = False, skip_crit: bool = False,
                  deep_opt: bool = True) -> dict[str, Any]:
    """G21-B `load_fork` through train_vos's own (drop-in wrapped) `_load_optimizer_fork_state`. `skip_crit` /
    `deep_opt=False` strip the G22 keys from the payload first = a LEGACY payload (backward-compat arms)."""
    from second_opt.vos import train_vos as tv

    blob = torch.load(fork_dir / "model.pt", map_location="cpu", weights_only=True)
    tr.fs._unwrap(tr.model).load_state_dict(blob["model_state_dict"], strict=True)
    meta = dict(blob["meta"])
    del blob
    rb = torch.load(fork_dir / f"rank{tr.rank}.pt", map_location=tr.dev, weights_only=True)
    leaves = dict(rb.get("optimizer") or {})
    if skip_crit:
        leaves.pop(KEY_CRITERION, None)
    if not deep_opt:
        leaves.pop(KEY_INTERNALS, None)
    _STATE["last_load"] = None
    if skip_optimizer:
        opt_loaded, opt_fresh = [], ["<skipped: negative control>"]
    else:
        opt_loaded, opt_fresh = tv._load_optimizer_fork_state(tr.opt, leaves)
    g22rep = _STATE["last_load"]
    n_ema = tv._load_ema_fork_state(tr.ema, rb.get("ema"))
    tr.zc.load_fork_state(rb["g18a_zclip"])
    s15 = tv._load_s15_fork_state(tr.model, rb.get("s15_state"))
    nv = tv._load_nvfp4_fork_state(tr.model, rb.get("nvfp4_state"))
    rng = tv._load_rng_fork_state(rb.get("rng"), tr.dev)
    tr.prev_stage = tuple(rb["prev_stage"]) if rb.get("prev_stage") else None
    del rb
    if tr.data is not None:
        tr.data.skip_to(int(meta.get("data_calls", 0)))
    oi = (g22rep or {}).get("optimizer_internals") or {}
    return {"meta": meta, "opt_loaded": opt_loaded, "opt_fresh": opt_fresh, "ema_tensors_loaded": int(n_ema),
            "s15_restored": bool(s15), "nvfp4_restored": bool(nv), "rng_restored": bool(rng),
            "crit_lovasz_restored": int(((g22rep or {}).get("criterion") or {}).get("restored", 0)),
            "criterion": (g22rep or {}).get("criterion"),
            "opt_internals": {**{k: oi.get(k) for k in ("legacy", "n_saved", "n_restored", "created", "n_missing",
                                                        "shape_mismatch", "n_missing_lazy_scratch",
                                                        "missing_unexpected", "n_missing_unstable_key")},
                              "restored": (oi.get("restored") or [])[:400],
                              "restored_by_leaf_attr": _group_names(oi.get("restored") or []),
                              "missing_not_restorable": (oi.get("missing") or [])[:60]},
            "data_calls_restored": tr.data.calls if tr.data is not None else None}


def _group_names(names: Sequence[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for n in names:
        k = re.sub(r"/\d+", "/#", n)
        k = k.rsplit(".", 1)[-1] if "." in k else k
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items(), key=lambda x: -x[1]))


def g22_ddp_warmup(self: Any, iters: int = 2) -> dict[str, Any]:
    """`Trainer4.ddp_warmup` replaced by the CORE helper (`ddp_static_graph_resume_warmup`) with the trainer's own loss."""
    from gb300_speedup_lab.walnut_h4k4_lab import g20_pre_mem_vis_head as g20
    from second_opt.vos.gmoe import gmoe_aux_z_loss_scope, zero_gmoe_step_counts

    g21 = _g21()
    B, T, S = self.plan.shape_a
    b = g21.make_batch("normal", B, T, S, rank=98, step=4243, dev=self.dev)

    def fwd_bwd() -> None:
        zero_gmoe_step_counts(self.gmoe, self.gmoe_counts)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
            out = self.ddp(b["frames"], b["prompt"], return_aux=True)
            lv, _ = self.crit(out["mask_logits"], b["targets"], occ_logits=out.get("occ_logits"),
                              valid_frame_mask=b["valid_frame_mask"], aux_mask_logits=out.get("aux_mask_logits"),
                              corr_aux_dict=out.get("corr_aux"), pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"),
                              unc_logits=out.get("unc_logits"), unc_weight=0.15, pass1_aux_weight=0.25,
                              return_metrics=False)
            loss = lv + aux_acc.value(device=self.dev) / float(max(1, aux_acc.count))
            if self.stacks:
                lvis, _ = g20.pre_vis_occ_loss(out["pre_occ_logits"], b["targets"],
                                               valid_frame_mask=b["valid_frame_mask"], compiled=True)
                loss = loss + g21.VIS_PRE_OCC_WEIGHT * lvis
        loss.backward()
        zero_gmoe_step_counts(self.gmoe, self.gmoe_counts)

    rep = ddp_static_graph_resume_warmup(fwd_bwd, modules=[self.model], optimizer=self.opt, criterion=self.crit,
                                         zclip=self.zc, hook_state=self.hook_state, iters=iters)
    rep["ran"] = True
    return rep


def run_lifecycle(a: Any) -> dict[str, Any]:
    """G21-B lifecycle with G22's save / load / warm-up (each Trainer4 installs the drop-in for its criterion)."""
    g21 = _g21()
    orig_init = g21.Trainer4.__init__

    def init_with_g22(self: Any, *args: Any, **kw: Any) -> None:
        torch.cuda.reset_peak_memory_stats()
        orig_init(self, *args, **kw)
        self.h22 = install_g22_fork_parity(criterion=self.crit)

    orig_teardown = g21.Trainer4.teardown

    def teardown_with_g22(self: Any) -> dict[str, Any]:
        h = getattr(self, "h22", None)
        if h is not None:
            h.uninstall()
        cont = sorted(self.step_ms[-6:])
        perf = {"cont_step_ms_median": round(cont[len(cont) // 2], 3) if cont else None,
                "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)}
        rep = orig_teardown(self)
        rep.update(perf)
        rep["g22_uninstalled"] = not g22_installed()
        return rep

    saved = (g21.save_fork, g21.load_fork, g21.Trainer4.ddp_warmup, g21.Trainer4.__init__, g21.Trainer4.teardown)
    g21.save_fork, g21.load_fork = g22_save_fork, g22_load_fork
    g21.Trainer4.ddp_warmup = g22_ddp_warmup
    g21.Trainer4.__init__, g21.Trainer4.teardown = init_with_g22, teardown_with_g22
    try:
        out = g21.run_lifecycle(a)
    finally:
        (g21.save_fork, g21.load_fork, g21.Trainer4.ddp_warmup, g21.Trainer4.__init__, g21.Trainer4.teardown) = saved
    out["g22_gate"] = g22_gate(out)
    return out


def g22_gate(out: dict[str, Any]) -> dict[str, Any]:
    """G22-specific checks on top of the G21-B gates, per rank, for the gated resume AND the replay arm."""
    per = []
    for r in out.get("ranks", []):
        f = r.get("fork", {}) or {}
        loads = [f.get("load") or {}, (f.get("replay") or {}).get("load") or {}]
        oi = [x.get("opt_internals") or {} for x in loads]
        cr = [x.get("criterion") or {} for x in loads]
        wu = f.get("ddp_warmup") or {}
        checks = {
            "g21_gates_pass": bool((r.get("gate") or {}).get("pass")),
            "fix1_criterion_restored": all(c.get("legacy") is False and c.get("restored", 0) >= 1 for c in cr),
            "fix3_internals_restored": all(o.get("legacy") is False and (o.get("n_restored") or 0) > 0 for o in oi),
            "fix3_missing_only_lazy_scratch": all(o.get("missing_unexpected") == [] for o in oi),
            "fix3_no_shape_mismatch": all(o.get("shape_mismatch") == [] for o in oi),
            "fix2_warmup_state_neutral": (wu.get("state_neutral") or {}).get("n_mismatch") == 0
            and (wu.get("state_neutral") or {}).get("n_compared", 0) > 0,
            "fix2_warmup_ran_delayed_passes": wu.get("hook_buckets_per_iter") == [1, 1],
        }
        per.append({"rank": r.get("rank"), "checks": checks, "pass": all(checks.values())})
    return {"per_rank": per, "pass": bool(per) and all(p["pass"] for p in per)}


def files_sha256() -> dict[str, str]:
    names = ["g22_upstream_fork_parity.py", "g22_upstream_fork_parity.patch", "tests/test_g22_upstream_fork_parity.py",
             "g21_phase6_4stack_composition_verify.py", "g18_decoupled_zclip_sm103.py"]
    return {n: hashlib.sha256((LAB / n).read_bytes()).hexdigest() for n in names if (LAB / n).exists()}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", default="lifecycle", choices=["lifecycle"])
    ap.add_argument("--n-a", type=int, default=12)
    ap.add_argument("--n-post-eval", type=int, default=2)
    ap.add_argument("--n-b", type=int, default=8)
    ap.add_argument("--n-cont", type=int, default=6)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--key", default=None)
    a = ap.parse_args()
    g21 = _g21()
    g21.CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    out = run_lifecycle(a)
    if int(os.environ.get("RANK", "0")) == 0:
        print("G22B2_DONE " + json.dumps({"wall_s": round(time.time() - t0, 1), "files_sha256": files_sha256()}),
              flush=True)
        if a.out:
            p = Path(a.out)
            d = json.loads(p.read_text()) if p.exists() else {}
            d[a.key or "lifecycle"] = {"result": g21._jsonable(out), "g22_files_sha256": files_sha256(),
                                       "time": time.strftime("%Y-%m-%d %H:%M:%S"), "torch": torch.__version__}
            p.write_text(json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
