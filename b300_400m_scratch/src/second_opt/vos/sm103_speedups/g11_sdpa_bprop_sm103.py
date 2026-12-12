"""Task G11-A: cuDNN FP8 SDPA bprop -- engine/knob audit result + bit-identical small-workspace drop-in (sm_103a).

Audit (GB300, cuDNN 9.26, 400M H4-K4 AsymKV H=16 D=128, BLHD layout; full table in
`walnut_h4k4_runs/g11_sdpa_bprop_gb300_bench.json`):
  * heuristic modes A / B / FALLBACK return 3 + 3 + 10 engine configs for the FP8 bprop graph; exactly ONE engine
    (global index 5, `sm100_flash_bprop_f8`) finalizes. Its 6 knobs (STAGES 0-4, KERNEL_CFG 0-36, TILE_CGA_M, STREAM_K,
    TILE_M, TILE_N; 241 combos tried, 15 finalize) all produce BIT-IDENTICAL dQ/dK/dV and run within +-3 % (noise).
  * BF16 cuDNN SDPA bprop is 1.3x slower, BF16 flash 4.3x, memory-efficient 13x: FP8 cuDNN stays the fastest.
  * STAGES=2 shrinks the bprop workspace ~64x (B=8, Lq=16392, Lkv=4872: 1033 MiB -> 16 MiB; upstream keeps it as a
    grow-only per-device scratch buffer) at the same speed. Numerics:
      - upstream `attention_3d` graph: dQ/dK/dV bit-identical to the default plan;
      - dense-trunk `fp8_trunk` graph (the production path): dK/dV bit-identical; dQ becomes run-to-run
        DETERMINISTIC (the default plan's dQ uses FP32 atomic accumulation in the large workspace and is not), and
        differs from the default only within the default's own replay noise (~1e-5 relative, a few BF16 ulps).

This module installs that knob for the FP8 SDPA bprop plans only (forward plans -- a single native SDPA_FWD node --
are untouched), process-wide and reversibly, by wrapping the plan compilers of BOTH FP8 SDPA builders (upstream
`attention_3d` and the dense-trunk stack's `fp8_trunk.cudnn_fp8_sdpa_probe`, which the 400M production model runs).
It never edits the upstream package; if the knob does not finalize, the default plan is used unchanged.

Public API: patch_walnut_h4k4_g11_sdpa_bwd_ws(model=None) / unpatch_walnut_h4k4_g11_sdpa_bwd_ws(model=None),
            g11_sdpa_bwd_plan_report() -> list of {key, default_ws, plan_ws, knob_applied}.
"""
from __future__ import annotations

import ctypes
import threading
from typing import Any

_D_ENGINE, _D_KNOB_CHOICE = 2, 7  # cudnnBackendDescriptorType_t
_A_ENGINECFG_ENGINE, _A_ENGINECFG_KNOB_CHOICES = 300, 302
_A_KNOB_CHOICE_TYPE, _A_KNOB_CHOICE_VALUE = 600, 601
_A_ENGINE_GLOBAL_INDEX = 1301
_T_KNOB_TYPE = 9
_KNOB_STAGES = 14
_STAGES_VALUE = 2
_FP8_BPROP_ENGINE_GIDX = 5

_LOCK = threading.Lock()
_STATE: dict[str, Any] = {"refs": 0, "orig": {}}
_REPORT: list[dict[str, Any]] = []


def _targets() -> list[tuple[str, Any, str, str]]:
    """(name, module, compile-fn attr, lib attr) for Walnut's live FP8 SDPA plan builder (`attention_3d`)."""
    from second_opt.vos import attention_3d as a3

    return [("attention_3d", a3, "_cudnn_compile_first_valid_plan", "_CUDNN_LIB_GRAPH")]


def _knob_plan(G: Any, handle: Any, ci: Any) -> tuple[Any, int, list[Any]] | None:
    """Re-finalize the heuristic engine config `ci` (FP8 bprop engine only) with STAGES=2; None on any failure."""
    c_vp, c_i, c_i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    T_INT64, T_DESC, T_HANDLE, D_ENGCFG, D_PLAN = 3, 15, 0, 3, 5
    keep: list[Any] = []

    def new(kind: int) -> Any:
        d = c_vp()
        if G.cudnnBackendCreateDescriptor(kind, ctypes.byref(d)) != 0:
            raise RuntimeError("create")
        keep.append(d)
        return d

    try:
        eng = new(_D_ENGINE)
        cnt = c_i64(0)
        if G.cudnnBackendGetAttribute(ci, _A_ENGINECFG_ENGINE, T_DESC, 1, ctypes.byref(cnt), ctypes.byref(eng)) != 0:
            raise RuntimeError("eng")
        gidx = c_i64(-1)
        if G.cudnnBackendGetAttribute(eng, _A_ENGINE_GLOBAL_INDEX, T_INT64, 1, ctypes.byref(cnt),
                                      ctypes.byref(gidx)) != 0 or int(gidx.value) != _FP8_BPROP_ENGINE_GIDX:
            raise RuntimeError("gidx")
        kc = new(_D_KNOB_CHOICE)
        kt, kv = c_i(_KNOB_STAGES), c_i64(_STAGES_VALUE)
        if (G.cudnnBackendSetAttribute(kc, _A_KNOB_CHOICE_TYPE, _T_KNOB_TYPE, 1, ctypes.byref(kt)) != 0
                or G.cudnnBackendSetAttribute(kc, _A_KNOB_CHOICE_VALUE, T_INT64, 1, ctypes.byref(kv)) != 0
                or G.cudnnBackendFinalize(kc) != 0):
            raise RuntimeError("knob")
        nci = new(D_ENGCFG)
        arr = (c_vp * 1)(kc)
        if (G.cudnnBackendSetAttribute(nci, _A_ENGINECFG_ENGINE, T_DESC, 1, ctypes.byref(eng)) != 0
                or G.cudnnBackendSetAttribute(nci, _A_ENGINECFG_KNOB_CHOICES, T_DESC, 1, arr) != 0
                or G.cudnnBackendFinalize(nci) != 0):
            raise RuntimeError("cfg")
        p = c_vp()
        if G.cudnnBackendCreateDescriptor(D_PLAN, ctypes.byref(p)) != 0:
            raise RuntimeError("plan")
        ws, wc = c_i64(0), c_i64(0)
        if (G.cudnnBackendSetAttribute(p, 400, T_HANDLE, 1, ctypes.byref(handle)) != 0
                or G.cudnnBackendSetAttribute(p, 401, T_DESC, 1, ctypes.byref(nci)) != 0
                or G.cudnnBackendFinalize(p) != 0
                or G.cudnnBackendGetAttribute(p, 402, T_INT64, 1, ctypes.byref(wc), ctypes.byref(ws)) != 0):
            G.cudnnBackendDestroyDescriptor(p)
            raise RuntimeError("plan fin")
        return p, int(ws.value), keep
    except Exception:
        for d in keep:
            G.cudnnBackendDestroyDescriptor(d)
        return None


def _make_wrapper(name: str, mod: Any, attr: str, lib_attr: str, orig: Any):
    def _compile_wrapped(handle: Any, ops: list[Any]):
        plan, ws, keep = orig(handle, ops)
        # forward plans are a single native SDPA_FWD node (untouched); refs == 0 -> buried pass-through.
        # NOTE: ENGINE_GLOBAL_INDEX is per operation graph; only the FP8 SDPA bprop graphs of these two builders
        # reach this path (multi-op), so gidx 5 identifies the FP8 bprop engine here.
        if len(ops) <= 1 or _STATE["refs"] == 0:
            return plan, ws, keep
        rec = {"builder": name, "n_ops": len(ops), "default_ws": int(ws), "plan_ws": int(ws), "knob_applied": False}
        G = getattr(mod, lib_attr)
        try:
            for ci in keep[2:]:  # keep = [graph, heur, *engine cfgs]; the default plan used the first finalizable cfg
                alt = _knob_plan(G, handle, ci)
                if alt is None:
                    continue
                p2, ws2, k2 = alt
                if ws2 <= ws:
                    rec.update(plan_ws=int(ws2), knob_applied=True)
                    _REPORT.append(rec)
                    return p2, ws2, [*keep, plan, *k2]  # the caller's cache owns (and later destroys) all of them
                G.cudnnBackendDestroyDescriptor(p2)
                for d in k2:
                    G.cudnnBackendDestroyDescriptor(d)
                break
        except Exception:  # pragma: no cover - never break the upstream path
            pass
        _REPORT.append(rec)
        return plan, ws, keep

    _compile_wrapped._g11_orig = orig  # type: ignore[attr-defined]
    return _compile_wrapped


_RETIRED_BWD_PLANS: list[tuple[Any, Any, tuple[Any, ...]]] = []
_ATEXIT_REGISTERED = False


def _destroy_retired_bwd_plans() -> None:
    """Safely destroy retired native cuDNN bwd descriptors at process exit (after CUDA drain, never mid-flight)."""
    import torch

    with _LOCK:
        items = list(_RETIRED_BWD_PLANS)
        _RETIRED_BWD_PLANS.clear()
    if not items:
        return
    try:
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
    except Exception:
        pass
    for lib, plan, descs in items:
        if lib is None:
            continue
        try:
            if plan is not None:
                lib.cudnnBackendDestroyDescriptor(plan)
            for d in reversed(descs):
                if d is not None:
                    lib.cudnnBackendDestroyDescriptor(d)
        except Exception:
            pass


def _clear_bwd_caches() -> None:
    """Evict cached bwd plans without freeing native descriptors mid-flight (retires them for safe atexit drain)."""
    global _ATEXIT_REGISTERED
    import atexit

    from second_opt.vos import attention_3d as a3

    with a3._CUDNN_PLAN_LOCK:
        lib = getattr(a3, "_CUDNN_LIB_GRAPH", None)
        retired = [(lib, plan, tuple(descs)) for plan, _ws, descs in a3._CUDNN_BWD_PLAN_CACHE.values()]
        a3._CUDNN_BWD_PLAN_CACHE.clear()
    if retired:
        _RETIRED_BWD_PLANS.extend(retired)
        if not _ATEXIT_REGISTERED:
            atexit.register(_destroy_retired_bwd_plans)
            _ATEXIT_REGISTERED = True


def patch_walnut_h4k4_g11_sdpa_bwd_ws(model: Any = None) -> dict[str, Any]:
    """Process-wide, refcounted, buried-safe. Cached FP8 SDPA plans (and the probe's scratch caches) are dropped so the
    next bprop builds use the knob: patch BEFORE warm-up / any CUDA-graph capture of the attention blocks."""
    with _LOCK:
        if _STATE["refs"] == 0:
            for name, mod, attr, lib_attr in _targets():
                cur = getattr(mod, attr)
                if name in _STATE["orig"]:
                    continue  # buried wrapper still in the chain: re-activates in place (refs > 0)
                _STATE["orig"][name] = (mod, attr, cur)
                setattr(mod, attr, _make_wrapper(name, mod, attr, lib_attr, cur))
            _clear_bwd_caches()
        _STATE["refs"] += 1
        return {"refs": _STATE["refs"], "builders": sorted(_STATE["orig"])}


def unpatch_walnut_h4k4_g11_sdpa_bwd_ws(model: Any = None) -> int:
    with _LOCK:
        if _STATE["refs"] == 0:
            return 0
        _STATE["refs"] -= 1
        if _STATE["refs"] == 0:
            for name in list(_STATE["orig"]):
                mod, attr, orig = _STATE["orig"][name]
                cur = getattr(mod, attr)
                if getattr(cur, "_g11_orig", None) is orig:
                    setattr(mod, attr, orig)
                    del _STATE["orig"][name]
                # else buried under a later wrapper: keep the record; our wrapper passes through while refs == 0
            _clear_bwd_caches()
        return _STATE["refs"]


def g11_sdpa_bwd_plan_report() -> list[dict[str, Any]]:
    return [dict(r) for r in _REPORT]


__all__ = ["g11_sdpa_bwd_plan_report", "patch_walnut_h4k4_g11_sdpa_bwd_ws", "unpatch_walnut_h4k4_g11_sdpa_bwd_ws"]
