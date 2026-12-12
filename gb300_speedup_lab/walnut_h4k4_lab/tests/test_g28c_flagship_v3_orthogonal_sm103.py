#!/usr/bin/env python3
"""Tests + GB300 gates for Wave G28-C1 (FV3 400M GMoE expert-backward T-4/T-5 drop-in, sm_103a).

CPU (CUDA_VISIBLE_DEVICES="" pytest -p no:cacheprovider <this file>): install lifecycle (pristine check, refcount,
foreign-wrapper refusal, buried restore, idempotent handle), provenance-registry semantics (identity, `_version`, GC,
bounded size), fast-path gating (every rejection path falls through to the original), ZeroTensor / neg-view
materialisation, patch-surface fingerprint.
GPU modes (flock /tmp/gb300_gpu1.lock + safe_run_guarded.sh):
  parity   chained dAu -> dW2 -> dW1 vs the original `triton_grouped` chain, BITWISE (dH / Aw rows < offs[-1], dgate,
           src_w2, dW1, dW2), over synthetic geometries (E, skew, F in {128..512}, Dout in {64..512}, sentinel rows,
           empty experts, R % 128 != 0) incl. adversarial inputs (dead dY rows, NaN dY, Inf h, Inf W2, gate == 0,
           invalid src / slot), the real dumped FV3 1024:16 call, FP64 gold, fallbacks (act=1, fp16, strided h,
           ZeroTensor / neg-view inputs) == original on materialised inputs
  op       full `expert_ffn` custom op fwd+bwd installed vs not (bitwise grads), torch.library.opcheck on both fast ops,
           torch.compile(fullgraph=True) 0 breaks / 0 recompiles (+ positive control), DDP(static_graph=True) w/ compile
  micro    per-call ms on the real dumped FV3 call (orig vs G28-C1) + sub-kernel breakdown
  spills   ptxas 0/0/0 B (-O3 and -O3 -lineinfo --regAllocOptLevel=2), divergent barriers, atomics, div64, SMEM for every
           `_g28c_` specialisation (PTX saved); imported Walnut G14 kernels reported alongside
  e2e      FV3 400M 1024:16 mbs2 ga2, full G27 + G28-A1 stack +/- G28-C1: interleaved A/B ms/step, peak VRAM, dynamo
           graph-break / recompile counters across arm toggles, grad agreement vs the run-to-run noise floor
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import traceback
import types
import weakref
from pathlib import Path
from typing import Any

import torch

_HERE = Path(__file__).resolve().parent
_LAB = _HERE.parent
_REPO = _LAB.parents[1]
FV3_SRC = Path("/home/catid/gb300_runs/alf_128m/cache/walnut_fv3_src")
for _p in (str(_REPO), str(FV3_SRC)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import second_opt.vos.gmoe.triton_grouped as TG  # noqa: E402
from gb300_speedup_lab.walnut_h4k4_lab import g28c_flagship_v3_orthogonal_sm103 as M  # noqa: E402

ORIG_WGRAD = TG.wgrad_exact
ORIG_DAU = TG.gather_dau_dswiglu_fast
RUNS = Path("/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs")
SCRATCH = Path("/home/catid/gb300_runs/alf_128m/cache/tmp_g28c1")
DUMPS = SCRATCH / "dumps"
PTX_DIR = RUNS / "g28c1_ptx_sm103a"
OUT_JSON = RUNS / "g28c1_fv3_orthogonal_gb300_bench.json"


def _write(out_json: str, key: str, rec: dict[str, Any]) -> None:
    rec = {**rec, "files_sha256": M.files_sha256(), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "host": os.uname().nodename, "torch": torch.__version__,
           "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    p = Path(out_json)
    old = json.loads(p.read_text()) if p.exists() else {}
    old[key] = rec
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(old, indent=1, sort_keys=True, default=str))
    os.replace(tmp, p)


# =====================================================================================================================
# CPU tests
# =====================================================================================================================

def _fresh() -> None:
    while M.g28c1_state()["refs"] > 0:
        M._release()
    if TG.wgrad_exact is not ORIG_WGRAD or TG.gather_dau_dswiglu_fast is not ORIG_DAU:
        TG.wgrad_exact, TG.gather_dau_dswiglu_fast = ORIG_WGRAD, ORIG_DAU
    M._ORIG.clear()
    assert TG.wgrad_exact is ORIG_WGRAD and TG.gather_dau_dswiglu_fast is ORIG_DAU
    M.reset_g28c1_stats()


def test_install_lifecycle_refcount() -> None:
    _fresh()
    h1 = M.install_g28c1(None)
    assert TG.wgrad_exact is M.g28c_wgrad_exact and TG.gather_dau_dswiglu_fast is M.g28c_gather_dau_dswiglu_fast
    h2 = M.install_g28c1(None)
    assert M.g28c1_state()["refs"] == 2
    assert h1.uninstall()["refs"] == 1 and TG.wgrad_exact is M.g28c_wgrad_exact
    assert h1.uninstall()["uninstalled"] is False          # idempotent handle
    r = h2.uninstall()
    assert r["restored"] == ["wgrad_exact", "gather_dau_dswiglu_fast"] and r["buried"] == []
    assert TG.wgrad_exact is ORIG_WGRAD and TG.gather_dau_dswiglu_fast is ORIG_DAU
    with M.install_g28c1(None):
        assert TG.wgrad_exact is M.g28c_wgrad_exact
    assert TG.wgrad_exact is ORIG_WGRAD


def test_refuses_foreign_and_wraps_copies() -> None:
    _fresh()
    import functools

    @functools.wraps(ORIG_WGRAD)
    def foreign(*a, **k):
        return ORIG_WGRAD(*a, **k)

    clone = types.FunctionType(ORIG_WGRAD.__code__, ORIG_WGRAD.__globals__, "other_name")
    for bad in (foreign, clone, lambda *a, **k: None):
        TG.wgrad_exact = bad
        try:
            try:
                M.install_g28c1(None)
                raise AssertionError("installed over a non-pristine attr")
            except RuntimeError:
                pass
            assert M.g28c1_state()["refs"] == 0 and TG.wgrad_exact is bad
        finally:
            TG.wgrad_exact = ORIG_WGRAD
    # foreign wrapper installed ON TOP of ours: second install refuses, uninstall leaves it buried (no clobber), the
    # buried wrapper is a pure pass-through to the original while uninstalled, and when the foreign wrapper later
    # unwinds (our fn resurfaces) a re-install adopts it and a final uninstall restores the original
    h = M.install_g28c1(None)
    ours = TG.wgrad_exact
    TG.wgrad_exact = lambda *a, **k: ours(*a, **k)
    top = TG.wgrad_exact
    try:
        try:
            M.install_g28c1(None)
            raise AssertionError("re-install over a foreign wrapper")
        except RuntimeError:
            pass
        r = h.uninstall()
        assert r["buried"] == ["wgrad_exact"] and TG.wgrad_exact is top
        assert TG.gather_dau_dswiglu_fast is ORIG_DAU
        assert M._ORIG.get("wgrad_exact") is ORIG_WGRAD and M.g28c1_state()["inert"]
        seen = []
        M._ORIG["wgrad_exact"] = lambda *a, **k: seen.append(1) or "orig"     # observe the pass-through
        M.reset_g28c1_stats()
        x = torch.randn(4, 4)
        assert top(x._neg_view(), x, torch.zeros(1, dtype=torch.int32), 1) == "orig" and seen == [1]
        assert M.G28C1_STATS == {}                                            # inert: no stats, no materialise
        M._ORIG["wgrad_exact"] = ORIG_WGRAD
        TG.wgrad_exact = ours                                                  # foreign teardown -> resurfaced
        st = M.g28c1_state()
        assert st["refs"] == 0 and st["inert"] and st["patched"]["wgrad_exact"]
        h2 = M.install_g28c1(None)                                             # not wedged
        assert TG.wgrad_exact is M.g28c_wgrad_exact and TG.gather_dau_dswiglu_fast is M.g28c_gather_dau_dswiglu_fast
        assert M._ORIG["wgrad_exact"] is ORIG_WGRAD and not M.g28c1_state()["inert"]
        r2 = h2.uninstall()
        assert r2["buried"] == [] and TG.wgrad_exact is ORIG_WGRAD and TG.gather_dau_dswiglu_fast is ORIG_DAU
        assert M._ORIG == {}
    finally:
        TG.wgrad_exact = ORIG_WGRAD
        M._ORIG.clear()


def test_handle_copy_deepcopy_pickle_gc() -> None:
    import copy
    import pickle

    _fresh()
    h1, h2 = M.install_g28c1(None), M.install_g28c1(None)
    for dup in (copy.copy(h1), copy.deepcopy(h1), pickle.loads(pickle.dumps(h1))):
        assert not dup.active and dup.uninstall()["uninstalled"] is False
    assert M.g28c1_state()["refs"] == 2 and h1.active and h2.active
    h1.uninstall()
    assert M.g28c1_state()["refs"] == 1 and TG.wgrad_exact is M.g28c_wgrad_exact
    del h2                                                       # a dropped live handle releases its reference
    gc.collect()
    assert M.g28c1_state()["refs"] == 0 and TG.wgrad_exact is ORIG_WGRAD
    h3 = M.install_g28c1(None)                                   # GC while the install lock is held -> deferred
    with M._ILOCK:
        M._handle_gc(h3._tok)
        assert M._ISTATE["refs"] == 1 and len(M._PENDING_REL) == 1
    assert M.g28c1_state()["refs"] == 0 and TG.wgrad_exact is ORIG_WGRAD and not h3.active
    assert h3.uninstall()["uninstalled"] is False


def test_inactive_handle_on_incompatible_tree() -> None:
    _fresh()
    real = M._mods
    M._mods = lambda: (_ for _ in ()).throw(ModuleNotFoundError("no second_opt.vos.sm103_speedups"))
    try:
        h = M.install_g28c1(None)
        assert not h.active and h.report["installed"] is False and "ModuleNotFoundError" in h.report["reason"]
        assert h.uninstall()["uninstalled"] is False and M.g28c1_state()["refs"] == 0
    finally:
        M._mods = real


def test_finalizer_never_locks_and_inference_tensors() -> None:
    _fresh()
    with M._RLOCK:                                   # a GC finalizer firing while _RLOCK is held must not block
        M._reg_drop(12345, weakref.ref(M._DauRecord()))
    assert M.registry_size() == 0 and len(M._DROPS) == 0
    with torch.inference_mode():
        t = torch.zeros(8, dtype=torch.int32)
        M._register(t, torch.zeros(8, 128), torch.zeros(8, 256), torch.zeros(2, dtype=torch.int32), t, torch.ones(8),
                    torch.arange(2, dtype=torch.int32), 4, 8, 2, 128, 32)
    assert M.registry_size() == 0 and M._lookup(t) is None       # inference tensors are never trusted, no crash


def test_g14_row_stride_gate_and_parameter_materialize() -> None:
    base = torch.zeros(4096, dtype=torch.bfloat16)
    assert not M._g14_rows_ok(base[:513].view(1, 513)[:, :512])          # [1,512] stride (513,1): is_contiguous!
    assert base[:513].view(1, 513)[:, :512].is_contiguous()
    assert not M._g14_rows_ok(base[:272].view(2, 136)[:, :128])          # stride (136, 1)
    assert M._g14_rows_ok(base[:288].view(2, 144)[:, :128])              # stride (144, 1)
    assert M._g14_rows_ok(base[:1024].view(2, 512))
    p = torch.nn.Parameter(torch.randn(3, 4))
    pn = torch.nn.Parameter(p.detach().neg()._neg_view())
    assert pn.is_neg() and M._needs_materialize(pn) and torch.equal(M._materialize(pn), p.detach())
    pz = torch.nn.Parameter(torch._efficientzerotensor((3, 4)))
    assert M._needs_materialize(pz) and not M._materialize(pz)._is_zerotensor()
    st = torch.randn(4, 8)[:, ::2]
    assert M._needs_materialize(st) and M._materialize(st).is_contiguous() and torch.equal(M._materialize(st), st)
    assert not M._needs_materialize(torch.randn(5, 1)[:, 0:1], torch.randn(1))   # numel==1 rows / scalars untouched


def test_registry_identity_version_gc_and_bound() -> None:
    _fresh()
    r, s, e = 64, 16, 4
    src_w2 = torch.zeros(r, dtype=torch.int32)
    aw, dh, offs = torch.zeros(r, 128), torch.zeros(r, 256), torch.tensor([16, 32, 48, 64], dtype=torch.int32)
    M._register(src_w2, aw, dh, offs, src_w2.clone(), torch.ones(r), torch.arange(e, dtype=torch.int32), s, r, e, 128, 32)
    rec = M._lookup(src_w2)
    assert rec is not None and rec.aw_ref() is aw and M.registry_size() == 1
    assert M._lookup(src_w2.clone()) is None                    # identity, not value
    src_w2.add_(0)                                              # in-place bump invalidates
    assert M._lookup(src_w2) is None
    del src_w2, rec
    gc.collect()
    assert M.registry_size() == 0                               # weakref.finalize drops the record
    keep = []
    for _ in range(M._REG_MAX + 10):
        keep.append(torch.zeros(4, dtype=torch.int32))
        M._register(keep[-1], aw, dh, offs, keep[-1].clone(), torch.ones(4), torch.arange(e, dtype=torch.int32), s, 4,
                    e, 128, 32)
    assert M.registry_size() == M._REG_MAX
    keep.clear()
    gc.collect()
    assert M.registry_size() == 0


def test_wgrad_fast_gating_rejections_cpu() -> None:
    _fresh()
    r, s, e = 64, 16, 4
    src_w2 = torch.zeros(r, dtype=torch.int32)
    aw, dh = torch.zeros(r, 128, dtype=torch.bfloat16), torch.zeros(r, 256, dtype=torch.bfloat16)
    offs = torch.tensor([16, 32, 48, 64], dtype=torch.int32)
    dout = torch.zeros(s, 32, dtype=torch.bfloat16)
    M._register(src_w2, aw, dh, offs, src_w2, torch.ones(r), torch.arange(e, dtype=torch.int32), s, r, e, 128, 32)
    f32 = torch.float32
    assert M._wgrad_fast(dout, aw, offs, e, None, None, f32) is None                 # no src
    assert M._wgrad_fast(dout, aw, offs, e, src_w2, src_w2, f32) is None             # both srcs
    assert M._wgrad_fast(dout, aw, offs, e, src_w2, None, torch.bfloat16) is None    # non-FP32 out
    assert M._wgrad_fast(dout, aw.clone(), offs, e, src_w2, None, f32) is None       # direct operand not ours
    assert M._wgrad_fast(dout, aw, offs.clone(), e, src_w2, None, f32) is None       # different offs
    assert M._wgrad_fast(dout, aw, offs, e + 1, src_w2, None, f32) is None           # different E
    assert M._wgrad_fast(dout, aw, offs, e, src_w2, None, f32) is None               # CPU -> not plain CUDA
    aw.add_(0)
    assert M._wgrad_fast(dout, aw, offs, e, src_w2, None, f32) is None               # mutated direct operand
    M._REG.clear()


def test_capture_and_device_context_guard_cpu() -> None:
    """CPU mock regression for #3242 P1: `_wgrad_fast` enters `torch.cuda.device(direct.device)` BEFORE querying
    `is_current_stream_capturing()`, declines same-stream eager->capture, capture->eager, and Graph-A->Graph-B on the
    same stream, and admits only matching `(stream_id, capture_id)`."""
    import contextlib

    _fresh()
    r, s, e = 64, 16, 4
    src_w2 = torch.zeros(r, dtype=torch.int32)
    aw = torch.zeros(r, 128, dtype=torch.bfloat16)
    dh = torch.zeros(r, 256, dtype=torch.bfloat16)
    offs = torch.tensor([16, 32, 48, 64], dtype=torch.int32)
    dout = torch.zeros(s, 128, dtype=torch.bfloat16)
    M._register(src_w2, aw, dh, offs, src_w2.clone(), torch.ones(r), torch.arange(e, dtype=torch.int32), s, r, e, 128, 128)
    rec = M._lookup(src_w2)
    assert rec is not None
    rec.stream_id = 777
    active_dev = [torch.device("cpu")]
    cap_state: dict[str, Any] = {"stream": 777, "cap_id": None, "cap_checked_on": []}

    class _FakeStream:
        def __init__(self, sid: int):
            self.cuda_stream = sid

    class _FakeG14W:
        @staticmethod
        def supported_dw2(*_a, **_k) -> bool:
            return True

        @staticmethod
        def g14_wgrad_dw2_gather(*_a, **_k) -> str:
            return "g14-dw2"

    @contextlib.contextmanager
    def fake_dev_ctx(dev):
        prev = active_dev[0]
        active_dev[0] = dev
        try:
            yield
        finally:
            active_dev[0] = prev

    def fake_cap_id(stream_ptr: int):
        cap_state["cap_checked_on"].append((active_dev[0], stream_ptr))
        return cap_state["cap_id"]

    saved = (M._plain, M._g14_rows_ok, M._mods, M._stream_capture_id, torch.cuda.device, torch.cuda.current_stream)
    M._plain = lambda t: isinstance(t, torch.Tensor)
    M._g14_rows_ok = lambda t: True
    M._mods = lambda: (TG, _FakeG14W, None)
    M._stream_capture_id = fake_cap_id
    torch.cuda.device = fake_dev_ctx
    torch.cuda.current_stream = lambda _dev=None: _FakeStream(cap_state["stream"])
    try:
        active_dev[0] = "wrong_ambient_device"
        # 1. Eager dAu (capture_id=None) -> eager wgrad on same stream: admitted, device switched BEFORE capture query
        rec.capture_id = None
        cap_state.update(stream=777, cap_id=None, cap_checked_on=[])
        assert M._wgrad_fast(dout, aw, offs, e, src_w2, None, torch.float32) == "g14-dw2"
        assert cap_state["cap_checked_on"] == [(aw.device, 777)]
        # 2. Eager dAu (capture_id=None) -> captured wgrad on SAME stream 777: MUST decline (#3242 P1)!
        cap_state.update(stream=777, cap_id=42, cap_checked_on=[])
        assert M._wgrad_fast(dout, aw, offs, e, src_w2, None, torch.float32) is None
        assert cap_state["cap_checked_on"] == [(aw.device, 777)]
        # 3. Captured dAu (capture_id=42) -> eager wgrad on SAME stream 777: MUST decline!
        rec.capture_id = 42
        cap_state.update(stream=777, cap_id=None)
        assert M._wgrad_fast(dout, aw, offs, e, src_w2, None, torch.float32) is None
        # 4. Captured dAu in Graph A (42) -> captured wgrad in DIFFERENT Graph B (43) on SAME stream 777: MUST decline!
        cap_state.update(stream=777, cap_id=43)
        assert M._wgrad_fast(dout, aw, offs, e, src_w2, None, torch.float32) is None
        # 5. Invalidated capture (-1): MUST fail closed even if rec had -1!
        rec.capture_id = -1
        cap_state.update(stream=777, cap_id=-1)
        assert M._wgrad_fast(dout, aw, offs, e, src_w2, None, torch.float32) is None
        # 6. Captured dAu in Graph A (42) -> captured wgrad in SAME Graph A (42) on SAME stream 777: admitted!
        rec.capture_id = 42
        cap_state.update(stream=777, cap_id=42)
        assert M._wgrad_fast(dout, aw, offs, e, src_w2, None, torch.float32) == "g14-dw2"
        # 7. Same capture_id (impossible in CUDA, defensive) on DIFFERENT stream 888: MUST decline!
        cap_state.update(stream=888, cap_id=42)
        assert M._wgrad_fast(dout, aw, offs, e, src_w2, None, torch.float32) is None
    finally:
        (M._plain, M._g14_rows_ok, M._mods, M._stream_capture_id, torch.cuda.device, torch.cuda.current_stream) = saved
        M._REG.clear()


def test_dau_fast_gating_cpu_and_materialize() -> None:
    _fresh()
    z = torch._efficientzerotensor((3, 4))
    assert z._is_zerotensor() and M._needs_materialize(z)
    mz = M._materialize(z)
    assert not mz._is_zerotensor() and torch.equal(mz, torch.zeros(3, 4))
    x = torch.randn(3, 4)
    nv = x._neg_view()
    assert nv.is_neg() and M._needs_materialize(nv)
    mn = M._materialize(nv)
    assert not mn.is_neg() and torch.equal(mn, -x)
    assert not M._needs_materialize(x, None, 3)
    dy, h = torch.zeros(8, 64, dtype=torch.bfloat16), torch.zeros(16, 256, dtype=torch.bfloat16)
    src, slot = torch.zeros(16, dtype=torch.int32), torch.zeros(16, dtype=torch.int32)
    w2, offs, gate = torch.zeros(2, 64, 128, dtype=torch.bfloat16), torch.tensor([8, 16], dtype=torch.int32), torch.ones(8, 2)
    assert not M._dau_fast_ok(dy, src, slot, w2, offs, h, gate, 8, 2, 0)            # CPU
    assert not M._dau_fast_ok(dy, src, slot, w2, offs, h, gate, 8, 2, 1)            # relu2


def test_cpu_wrappers_fall_through_to_original() -> None:
    _fresh()
    seen = {}

    def fake_w(a, b, offs, e, src_a=None, src_b=None, out_dtype=None):
        seen["w"] = (a.is_neg(), a._is_zerotensor())
        return "orig-w"

    def fake_d(*a, act=0):
        seen["d"] = act
        return "orig-d"

    h = M.install_g28c1(None)                      # live (refs 1): wrappers active, originals observed via _ORIG
    real = dict(M._ORIG)
    M._ORIG.update(wgrad_exact=fake_w, gather_dau_dswiglu_fast=fake_d)
    try:
        x = torch.randn(4, 4)
        assert M.g28c_wgrad_exact(x._neg_view(), x, torch.zeros(1, dtype=torch.int32), 1) == "orig-w"
        assert seen["w"] == (False, False)                      # neg view resolved before the original sees it
        assert M.g28c_wgrad_exact(torch._efficientzerotensor((4, 4)), x, torch.zeros(1, dtype=torch.int32), 1) == "orig-w"
        assert seen["w"] == (False, False)
        assert M.g28c_gather_dau_dswiglu_fast(x, x, x, x, x, x, x, 1, 1, act=1) == "orig-d" and seen["d"] == 1
        st = M.G28C1_STATS
        assert st["wgrad_fallback"] == 2 and st["dau_fallback"] == 1 and st["wgrad_materialized"] == 2
    finally:
        M._ORIG.clear()
        M._ORIG.update(real)
        h.uninstall()
    assert TG.wgrad_exact is ORIG_WGRAD and M._ORIG == {}


def test_patch_surface_fingerprint_clean() -> None:
    _fresh()
    from gb300_speedup_lab.walnut_h4k4_lab.g13_walnut_fast_stack_v1 import fingerprint_diff, patch_surface_fingerprint

    M._mods()                                   # import every module we touch before the first snapshot
    a = patch_surface_fingerprint(None)
    h = M.install_g28c1(None)
    mid = patch_surface_fingerprint(None)
    h.uninstall()
    b = patch_surface_fingerprint(None)
    d_ab = fingerprint_diff(a, b)
    assert not d_ab["changed"], d_ab
    d_am = fingerprint_diff(a, mid)["changed"]
    assert d_am == sorted(f"{M._TG_MOD}:{n}" for n, _ in M._TARGETS), d_am   # exactly our 2 attrs while installed
    assert TG.wgrad_exact is ORIG_WGRAD


def test_own_files_and_no_env_knobs() -> None:
    src = (_LAB / "g28c_flagship_v3_orthogonal_sm103.py").read_text()
    assert "os.environ" not in src
    assert set(M.files_sha256()) == set(M.OWN_FILES)
    for bad in ("subquadratic_ops_torch", "nvsubquadratic", "quack", "warp-lang", "tvm_ffi", ".gemini"):
        assert bad not in src.lower()


def cpu_pytest(a: Any) -> dict[str, Any]:
    import pytest

    rc = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__).resolve())])
    assert rc == 0, rc
    return {"pytest_rc": int(rc)}


# =====================================================================================================================
# GPU helpers
# =====================================================================================================================

def _eq(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bitwise equality of finite values, identical NaN positions (NaN payloads are not compared)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.is_floating_point():
        na, nb = torch.isnan(a), torch.isnan(b)
        if not torch.equal(na, nb):
            return False
        return torch.equal(torch.where(na, torch.zeros_like(a), a).view(torch.int16 if a.element_size() == 2 else
                                                                           torch.int32),
                           torch.where(nb, torch.zeros_like(b), b).view(torch.int16 if b.element_size() == 2 else
                                                                         torch.int32))
    return torch.equal(a, b)


def _make_case(S=4096, k=4, E=16, Dout=512, F=384, skew=2.0, seed=0, sentinel_frac=0.0, dead_frac=0.0,
               nan_rows=0, gate0_frac=0.0, bad_src=0, bad_slot=0, inf_h=0, inf_w2=False, dev="cuda"):
    from second_opt.vos.gmoe import expert_ops as EO

    g = torch.Generator(device="cpu").manual_seed(seed)
    w = torch.rand(E, generator=g) ** skew + 1e-3
    idx = torch.multinomial(w.expand(S, E), k, replacement=False, generator=g).to(torch.int32)
    if sentinel_frac > 0:
        m = torch.rand(S, k, generator=g) < sentinel_frac
        idx = torch.where(m, torch.full_like(idx, E), idx)          # zero-expert sentinel -> rows >= offs[-1]
    idx = idx.to(dev)
    _perm, src, slot, _inv, offs = EO._route_meta_full(idx, E)
    src, slot, offs = src.to(torch.int32).contiguous(), slot.to(torch.int32).contiguous(), offs.to(torch.int32).contiguous()
    r = int(src.numel())
    gd = torch.Generator(device=dev).manual_seed(seed + 1)
    dy = (torch.randn(S, Dout, device=dev, generator=gd) * 0.05).to(torch.bfloat16)
    h = torch.randn(r, 2 * F, device=dev, generator=gd).to(torch.bfloat16)
    w2 = (torch.randn(E, Dout, F, device=dev, generator=gd) * 0.05).to(torch.bfloat16)
    gate = torch.rand(S, k, device=dev, generator=gd)
    x = torch.randn(S, 512, device=dev, generator=gd).to(torch.bfloat16)
    if dead_frac > 0:
        dy[torch.rand(S, device=dev, generator=gd) < dead_frac] = 0
    if nan_rows:
        dy[torch.randint(0, S, (nan_rows,), device=dev, generator=gd), 3] = float("nan")
    if gate0_frac > 0:
        gate[torch.rand(S, k, device=dev, generator=gd) < gate0_frac] = 0
    if bad_src:
        ii = torch.randint(0, r, (bad_src,), device=dev, generator=gd)
        src[ii[: bad_src // 2]] = -1
        src[ii[bad_src // 2:]] = S + 7
    if bad_slot:
        slot[torch.randint(0, r, (bad_slot,), device=dev, generator=gd)] = k + 3
    if inf_h:
        h[torch.randint(0, r, (inf_h,), device=dev, generator=gd), 5] = float("inf")
    if inf_w2:
        w2[0, 7, 11] = float("inf")
    return dict(dy=dy, src=src, slot=slot, w2=w2, offs=offs, h=h, gate=gate, s=S, k=k, x=x, E=E)


def _chain(c: dict, dau, wgrad) -> tuple:
    dh, aw, dg, sw2 = dau(c["dy"], c["src"], c["slot"], c["w2"], c["offs"], c["h"], c["gate"], c["s"], c["k"], act=0)
    dw2 = wgrad(c["dy"], aw, c["offs"], c["E"], src_a=sw2, out_dtype=torch.float32)
    dw1 = wgrad(dh, c["x"], c["offs"], c["E"], src_b=sw2, out_dtype=torch.float32)
    return dh, aw, dg, sw2, dw2, dw1


def _cmp_chain(ref: tuple, got: tuple, offs: torch.Tensor) -> dict[str, bool]:
    nv = int(offs[-1]) if offs.numel() else 0
    names = ("dh", "aw", "dgate", "src_w2", "dw2", "dw1")
    out = {}
    for i, (nm, a, b) in enumerate(zip(names, ref, got)):
        if i < 2:
            a, b = a[:nv], b[:nv]
        out[nm] = _eq(a, b)
    return out


PARITY_CASES = [
    dict(name="fv3_like_E16", S=8192, k=4, E=16, Dout=512, F=384, skew=3.0),
    dict(name="E256_skew8", S=16384, k=4, E=256, Dout=512, F=384, skew=6.0, seed=1),
    dict(name="F128_D64", S=4096, k=2, E=8, Dout=64, F=128, seed=2),
    dict(name="F256_D256", S=3001, k=4, E=24, Dout=256, F=256, seed=3),
    dict(name="F512_D512", S=4100, k=4, E=12, Dout=512, F=512, seed=4),
    dict(name="sentinel_rows", S=5000, k=4, E=32, Dout=512, F=384, seed=5, sentinel_frac=0.2),
    dict(name="empty_experts", S=2048, k=1, E=64, Dout=128, F=384, skew=12.0, seed=6),
    dict(name="adversarial", S=6000, k=4, E=20, Dout=512, F=384, seed=7, dead_frac=0.1, nan_rows=5, gate0_frac=0.1,
         bad_src=40, bad_slot=20, inf_h=7, inf_w2=True),
    dict(name="all_dead_dy", S=2048, k=4, E=8, Dout=128, F=128, seed=8, dead_frac=1.01),
    dict(name="all_gate0", S=2048, k=4, E=8, Dout=128, F=256, seed=9, gate0_frac=1.01),
    dict(name="k1_E1", S=4096, k=1, E=1, Dout=512, F=384, seed=10),
]


def _gold_case(c: dict) -> dict[str, float]:
    """FP64 gold for dH / Aw / dgate (from the same bf16 inputs) and dW1 / dW2 (from the bf16 dH / Aw)."""
    dy, src, slot, w2, offs, h, gate, s, k = (c[n] for n in ("dy", "src", "slot", "w2", "offs", "h", "gate", "s", "k"))
    r = src.numel()
    F_ = w2.shape[2]
    nv = int(offs[-1])
    cnt = torch.diff(offs.long(), prepend=offs.new_zeros(1).long())
    eid = torch.repeat_interleave(torch.arange(w2.shape[0], device=dy.device), cnt)[:nv]
    sl = src[:nv].long()
    dau = torch.einsum("rd,rdf->rf", dy[sl].double(), w2[eid].double())
    gr = gate.reshape(-1)[sl * k + slot[:nv].long()].double()[:, None]
    g, u = h[:nv, :F_].double(), h[:nv, F_:].double()
    sg = torch.sigmoid(g)
    da = dau * gr
    dg = da * u * sg * (1 + g * (1 - sg))
    du = da * g * sg
    a = (g * sg * u).to(torch.bfloat16).double()
    aw = a * gr
    dgate = (dau * a).sum(1)
    return dict(dh=torch.cat([dg, du], 1), aw=aw, dgate=dgate, sl=sl, slot=slot[:nv].long(), nv=nv, eid=eid)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    return float((a - b).norm() / b.norm().clamp_min(1e-300))


# =====================================================================================================================
# GPU: parity
# =====================================================================================================================

def parity(a: Any) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    res: dict[str, Any] = {"cases": {}}
    for spec in PARITY_CASES:
        spec = dict(spec)
        name = spec.pop("name")
        c = _make_case(**spec)
        M.reset_g28c1_stats()
        ref = _chain(c, ORIG_DAU, ORIG_WGRAD)
        got = _chain(c, M.g28c_gather_dau_dswiglu_fast, M.g28c_wgrad_exact)
        cmpd = _cmp_chain(ref, got, c["offs"])
        st = dict(M.G28C1_STATS)
        dw2_ok = c["dy"].shape[1] % 128 == 0           # G14 wgrad tiles need Dout % 128 == 0 (else exact fallback)
        fast = (st.get("dau_fast", 0) == 1 and st.get("wgrad_fast_dw1", 0) == 1
                and (st.get("wgrad_fast_dw2", 0) == 1 if dw2_ok else st.get("wgrad_fallback", 0) == 1))
        res["cases"][name] = {"bitwise": cmpd, "fast_path": fast, "stats": st, "R": int(c["src"].numel()),
                              "nv": int(c["offs"][-1])}
        assert all(cmpd.values()) and fast, (name, cmpd, st)
        print("[g28c1] parity", name, json.dumps(res["cases"][name]), flush=True)
    # FP64 gold on two clean cases (both implementations are identical bits, so one rel-err applies to both)
    gold = {}
    for spec in (PARITY_CASES[0], PARITY_CASES[3]):
        spec = dict(spec)
        name = spec.pop("name")
        c = _make_case(**spec)
        dh, aw, dg, sw2, dw2, dw1 = _chain(c, M.g28c_gather_dau_dswiglu_fast, M.g28c_wgrad_exact)
        G = _gold_case(c)
        nv = G["nv"]
        dgate_g = torch.zeros(c["s"] * c["k"], dtype=torch.float64, device=dg.device)
        dgate_g[G["sl"] * c["k"] + G["slot"]] = G["dgate"]
        E, F_ = c["E"], c["w2"].shape[2]
        dw2_g = torch.zeros(E, c["dy"].shape[1], F_, dtype=torch.float64, device=dg.device)
        dw1_g = torch.zeros(E, 2 * F_, c["x"].shape[1], dtype=torch.float64, device=dg.device)
        live = (sw2[:nv] >= 0)
        for e in range(E):
            m = (G["eid"] == e) & live
            dw2_g[e] = c["dy"][G["sl"][m]].double().t() @ aw[:nv][m].double()
            dw1_g[e] = dh[:nv][m].double().t() @ c["x"][G["sl"][m]].double()
        gold[name] = {"dh_rel": _rel(dh[:nv], G["dh"]), "aw_rel": _rel(aw[:nv], G["aw"]),
                      "dgate_rel": _rel(dg.reshape(-1), dgate_g), "dw2_rel": _rel(dw2, dw2_g), "dw1_rel": _rel(dw1, dw1_g)}
        assert gold[name]["dh_rel"] < 1e-2 and gold[name]["aw_rel"] < 1e-2 and gold[name]["dgate_rel"] < 1e-4, gold[name]
        assert gold[name]["dw2_rel"] < 1e-5 and gold[name]["dw1_rel"] < 1e-5, gold[name]
    res["fp64_gold"] = gold
    print("[g28c1] gold", json.dumps(gold), flush=True)
    # no host syncs on the fast chain + CUDA-graph capture/replay == eager (bitwise)
    c = _make_case(**{k: v for k, v in PARITY_CASES[1].items() if k != "name"})
    fast_chain = lambda: _chain(c, M.g28c_gather_dau_dswiglu_fast, M.g28c_wgrad_exact)  # noqa: E731
    eager = fast_chain()
    torch.cuda.synchronize()
    M.reset_g28c1_stats()
    torch.cuda.set_sync_debug_mode("error")
    try:
        fast_chain()
        sync_ok, sync_err = True, None
    except RuntimeError as ex:
        sync_ok, sync_err = False, repr(ex)[:300]
    finally:
        torch.cuda.set_sync_debug_mode(0)
    torch.cuda.synchronize()
    sy_stats = dict(M.G28C1_STATS)
    s_side = torch.cuda.Stream()
    s_side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_side):
        fast_chain()
    torch.cuda.current_stream().wait_stream(s_side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    M.reset_g28c1_stats()
    with torch.cuda.graph(graph):
        g_out = fast_chain()
    cap_stats = dict(M.G28C1_STATS)
    for _ in range(2):
        graph.replay()
    torch.cuda.synchronize()
    res["no_sync_and_cudagraph"] = {"sync_debug_error_mode_ok": sync_ok, "sync_err": sync_err, "sync_stats": sy_stats,
                                    "capture_stats": cap_stats,
                                    "graph_replay_bitwise": _cmp_chain(eager, g_out, c["offs"])}
    print("[g28c1] sync/graph", json.dumps(res["no_sync_and_cudagraph"]), flush=True)
    assert sync_ok and sy_stats.get("dau_fast") == 1 and sy_stats.get("wgrad_fast_dw1") == 1, res["no_sync_and_cudagraph"]
    assert cap_stats.get("wgrad_fast_dw2") == 1 and all(res["no_sync_and_cudagraph"]["graph_replay_bitwise"].values())
    del graph, g_out, eager
    # multi-stream: dAu on stream A, wgrad on stream B (after B.wait_stream(A)) -> private buffers record_stream'ed,
    # bitwise == same-stream; capture on a foreign stream after an eager dAu -> declines (exact original path)
    ref_ms = _chain(c, ORIG_DAU, ORIG_WGRAD)
    sa, sb = torch.cuda.Stream(), torch.cuda.Stream()
    M.reset_g28c1_stats()
    sa.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(sa):
        dh, aw, dg, sw2 = M.g28c_gather_dau_dswiglu_fast(c["dy"], c["src"], c["slot"], c["w2"], c["offs"], c["h"],
                                                         c["gate"], c["s"], c["k"], act=0)
    sb.wait_stream(sa)
    with torch.cuda.stream(sb):
        for t in (dh, aw, dg, sw2):
            t.record_stream(sb)
        dw2 = M.g28c_wgrad_exact(c["dy"], aw, c["offs"], c["E"], src_a=sw2, out_dtype=torch.float32)
        dw1 = M.g28c_wgrad_exact(dh, c["x"], c["offs"], c["E"], src_b=sw2, out_dtype=torch.float32)
    torch.cuda.current_stream().wait_stream(sb)
    del sw2                                                     # drop the registry key while sb may still run
    torch.cuda.synchronize()
    ms_stats = dict(M.G28C1_STATS)
    ms_ok = {"dw2": _eq(ref_ms[4], dw2), "dw1": _eq(ref_ms[5], dw1)}
    dh2, aw2_, dg2, sw2b = M.g28c_gather_dau_dswiglu_fast(c["dy"], c["src"], c["slot"], c["w2"], c["offs"], c["h"],
                                                          c["gate"], c["s"], c["k"], act=0)
    torch.cuda.synchronize()
    M.reset_g28c1_stats()
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        cap_dw2 = M.g28c_wgrad_exact(c["dy"], aw2_, c["offs"], c["E"], src_a=sw2b, out_dtype=torch.float32)
    g2.replay()
    torch.cuda.synchronize()
    cap2 = dict(M.G28C1_STATS)
    # eager dAu on stream S, then a capture of wgrad on the SAME stream S -> declines (private eager-pool buffers
    # must never be baked into a graph); and a capture-time dAu is never consumed eagerly
    s_same = torch.cuda.Stream()
    s_same.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_same):
        dh3, aw3, dg3, sw3 = M.g28c_gather_dau_dswiglu_fast(c["dy"], c["src"], c["slot"], c["w2"], c["offs"], c["h"],
                                                            c["gate"], c["s"], c["k"], act=0)
    s_same.synchronize()
    M.reset_g28c1_stats()
    g3 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g3, stream=s_same):
        cap3_dw2 = M.g28c_wgrad_exact(c["dy"], aw3, c["offs"], c["E"], src_a=sw3, out_dtype=torch.float32)
    g3.replay()
    torch.cuda.synchronize()
    cap3 = dict(M.G28C1_STATS)
    g4 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g4):
        dh4, aw4, dg4, sw4 = M.g28c_gather_dau_dswiglu_fast(c["dy"], c["src"], c["slot"], c["w2"], c["offs"], c["h"],
                                                            c["gate"], c["s"], c["k"], act=0)
    g4.replay()
    torch.cuda.synchronize()
    M.reset_g28c1_stats()
    eag4 = M.g28c_wgrad_exact(c["dy"], aw4, c["offs"], c["E"], src_a=sw4, out_dtype=torch.float32)
    torch.cuda.synchronize()
    cap4 = dict(M.G28C1_STATS)
    # Graph A captures dAu on s_same, then a SEPARATE Graph B captures wgrad on the SAME s_same -> declines (different
    # cudaStreamGetCaptureInfo session IDs!)
    g5a, g5b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(g5a, stream=s_same):
        dh5, aw5, dg5, sw5 = M.g28c_gather_dau_dswiglu_fast(c["dy"], c["src"], c["slot"], c["w2"], c["offs"], c["h"],
                                                            c["gate"], c["s"], c["k"], act=0)
    g5a.replay()
    s_same.synchronize()
    M.reset_g28c1_stats()
    with torch.cuda.graph(g5b, stream=s_same):
        cap5_dw2 = M.g28c_wgrad_exact(c["dy"], aw5, c["offs"], c["E"], src_a=sw5, out_dtype=torch.float32)
    g5b.replay()
    torch.cuda.synchronize()
    cap5 = dict(M.G28C1_STATS)
    res["multi_stream"] = {"cross_stream_bitwise": ms_ok, "cross_stream_stats": ms_stats,
                           "foreign_capture_stats": cap2, "foreign_capture_bitwise": _eq(ref_ms[4], cap_dw2),
                           "same_stream_capture_after_eager_dau_stats": cap3,
                           "same_stream_capture_after_eager_dau_bitwise": _eq(ref_ms[4], cap3_dw2),
                           "eager_wgrad_after_captured_dau_stats": cap4,
                           "eager_wgrad_after_captured_dau_bitwise": _eq(ref_ms[4], eag4),
                           "separate_graph_same_stream_stats": cap5,
                           "separate_graph_same_stream_bitwise": _eq(ref_ms[4], cap5_dw2)}
    print("[g28c1] multi_stream", json.dumps(res["multi_stream"]), flush=True)
    assert all(ms_ok.values()) and ms_stats.get("wgrad_cross_stream") == 2 and ms_stats.get("wgrad_fast_dw1") == 1
    assert cap2.get("wgrad_fallback") == 1 and res["multi_stream"]["foreign_capture_bitwise"], res["multi_stream"]
    assert cap3 == {"wgrad_fallback": 1} and res["multi_stream"]["same_stream_capture_after_eager_dau_bitwise"]
    assert cap4 == {"wgrad_fallback": 1} and res["multi_stream"]["eager_wgrad_after_captured_dau_bitwise"]
    assert cap5 == {"wgrad_fallback": 1} and res["multi_stream"]["separate_graph_same_stream_bitwise"]
    del g2, cap_dw2, g3, g4, g5a, g5b, cap5_dw2
    # fallbacks: outputs == original on (materialised) inputs, fast path not taken where ineligible
    c = _make_case(**{k: v for k, v in PARITY_CASES[2].items() if k != "name"})
    fb = {}
    M.reset_g28c1_stats()
    args = (c["dy"], c["src"], c["slot"], c["w2"], c["offs"], c["h"], c["gate"], c["s"], c["k"])
    h_r = torch.randn(c["h"].shape[0], c["h"].shape[1] // 2, device="cuda").to(torch.bfloat16)  # relu2: H has F cols
    ref1 = ORIG_DAU(c["dy"], c["src"], c["slot"], c["w2"], c["offs"], h_r, c["gate"], c["s"], c["k"], act=1)
    got1 = M.g28c_gather_dau_dswiglu_fast(c["dy"], c["src"], c["slot"], c["w2"], c["offs"], h_r, c["gate"], c["s"],
                                          c["k"], act=1)
    fb["act1"] = all(_eq(x[: int(c["offs"][-1])], y[: int(c["offs"][-1])]) if i < 2 else _eq(x, y)
                     for i, (x, y) in enumerate(zip(ref1, got1)))
    hs = torch.empty(c["h"].shape[0], c["h"].shape[1] * 2, device="cuda", dtype=torch.bfloat16)[:, ::2]
    hs.copy_(c["h"])
    a2 = list(args)
    a2[5] = hs
    nv = int(c["offs"][-1])
    ref2, got2 = ORIG_DAU(*args, act=0), M.g28c_gather_dau_dswiglu_fast(*a2, act=0)   # strided h -> normalised
    fb["strided_h"] = all(_eq(x[:nv], y[:nv]) if i < 2 else _eq(x, y) for i, (x, y) in enumerate(zip(ref2, got2)))
    a3 = list(args)
    a3[0] = c["dy"].neg()._neg_view()                 # logical values == dy, stored negated with the neg bit set
    ref3 = ORIG_DAU(*args, act=0)
    got3 = M.g28c_gather_dau_dswiglu_fast(*a3, act=0)
    fb["neg_view_dy"] = all(_eq(x[:nv], y[:nv]) if i < 2 else _eq(x, y) for i, (x, y) in enumerate(zip(ref3, got3)))
    a4 = list(args)
    a4[0] = torch._efficientzerotensor(c["dy"].shape, dtype=c["dy"].dtype, device="cuda")
    a4z = list(args)
    a4z[0] = torch.zeros_like(c["dy"])
    ref4 = ORIG_DAU(*a4z, act=0)
    got4 = M.g28c_gather_dau_dswiglu_fast(*a4, act=0)
    fb["zerotensor_dy"] = all(_eq(x[:nv], y[:nv]) if i < 2 else _eq(x, y) for i, (x, y) in enumerate(zip(ref4, got4)))
    dh, aw, dg, sw2 = M.g28c_gather_dau_dswiglu_fast(*args, act=0)
    w_ref = ORIG_WGRAD(c["dy"], aw, c["offs"], c["E"], src_a=sw2, out_dtype=torch.float32)
    fb["wgrad_bf16_out"] = _eq(ORIG_WGRAD(c["dy"], aw, c["offs"], c["E"], src_a=sw2, out_dtype=torch.bfloat16),
                               M.g28c_wgrad_exact(c["dy"], aw, c["offs"], c["E"], src_a=sw2, out_dtype=torch.bfloat16))
    fb["wgrad_neg_view_a"] = _eq(w_ref, M.g28c_wgrad_exact(c["dy"].neg()._neg_view(), aw, c["offs"], c["E"], src_a=sw2,
                                                           out_dtype=torch.float32))
    aw2 = aw.clone()
    dy_cm = c["dy"].t().contiguous().t()                       # column-major gathered operand (stride (1, S))
    fb["wgrad_colmajor_gathered"] = _eq(w_ref, M.g28c_wgrad_exact(dy_cm, aw, c["offs"], c["E"], src_a=sw2,
                                                                  out_dtype=torch.float32))
    pdy = torch.nn.Parameter(c["dy"].neg()._neg_view(), requires_grad=False)
    fb["wgrad_parameter_neg_view"] = _eq(w_ref, M.g28c_wgrad_exact(pdy, aw, c["offs"], c["E"], src_a=sw2,
                                                                   out_dtype=torch.float32))
    fb["wgrad_unregistered_direct"] = _eq(w_ref, M.g28c_wgrad_exact(c["dy"], aw2, c["offs"], c["E"], src_a=sw2,
                                                                    out_dtype=torch.float32))
    fb["wgrad_no_src"] = _eq(ORIG_WGRAD(dh, aw, c["offs"], c["E"], out_dtype=torch.float32),
                             M.g28c_wgrad_exact(dh, aw, c["offs"], c["E"], out_dtype=torch.float32))
    res["fallbacks"] = fb
    res["fallback_stats"] = dict(M.G28C1_STATS)
    print("[g28c1] fallbacks", json.dumps(fb), json.dumps(res["fallback_stats"]), flush=True)
    assert all(fb.values()), fb
    # real dumped FV3 1024:16 call (optional: present on gemini1 after `shapes_fv3.py`)
    if (DUMPS / "dau.pt").exists():
        d = torch.load(DUMPS / "dau.pt", map_location="cuda")
        c = dict(dy=d["dy"], src=d["src"], slot=d["slot"], w2=d["w2"], offs=d["offs"], h=d["h"], gate=d["gate"],
                 s=d["s"], k=d["k_slots"], E=int(d["w2"].shape[0]))
        c["x"] = torch.randn(c["s"], 512, device="cuda").to(torch.bfloat16)
        if (DUMPS / "wgrad_b.pt").exists():                    # the real gathered x of the same layer call
            xb = torch.load(DUMPS / "wgrad_b.pt", map_location="cuda")["b"]
            if tuple(xb.shape) == (c["s"], 512):
                c["x"] = xb
        M.reset_g28c1_stats()
        ref = _chain(c, ORIG_DAU, ORIG_WGRAD)
        got = _chain(c, M.g28c_gather_dau_dswiglu_fast, M.g28c_wgrad_exact)
        cm = _cmp_chain(ref, got, c["offs"])
        res["real_fv3_call"] = {"bitwise": cm, "stats": dict(M.G28C1_STATS), "R": int(c["src"].numel()),
                                "E": c["E"], "S": c["s"]}
        assert all(cm.values()) and M.G28C1_STATS.get("dau_fast") == 1, res["real_fv3_call"]
        del d, c, ref, got
    else:
        res["real_fv3_call"] = "skipped: no dump"
    print("[g28c1] parity real", json.dumps(res["real_fv3_call"]), flush=True)
    return res


# =====================================================================================================================
# GPU: custom-op level (bitwise grads, opcheck, fullgraph compile, DDP)
# =====================================================================================================================

def _op_inputs(S=4096, k=4, E=16, D=512, F=384, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(S, D, device="cuda", generator=g).to(torch.bfloat16)
    w = torch.rand(E, device="cuda", generator=g) ** 3 + 1e-3
    idx = torch.multinomial(w.expand(S, E), k, replacement=False, generator=g).to(torch.int32)
    gate = torch.rand(S, k, device="cuda", generator=g)
    w1 = torch.randn(E, 2 * F, D, device="cuda", generator=g) * 0.04
    w2 = torch.randn(E, D, F, device="cuda", generator=g) * 0.04
    return x, idx, gate, w1, w2


def _op_grads(fn, x, idx, gate, w1, w2, gy):
    xs, gs, w1s, w2s = (t.detach().clone().requires_grad_(True) for t in (x, gate, w1, w2))
    y = fn(xs, idx, gs, w1s, w2s)
    y.backward(gy)
    return [y.detach()] + [t.grad.detach().clone() for t in (xs, gs, w1s, w2s)]


def op(a: Any) -> dict[str, Any]:
    from second_opt.vos.gmoe import expert_ops as EO

    res: dict[str, Any] = {}
    x, idx, gate, w1, w2 = _op_inputs()
    gy = (torch.randn(x.shape[0], w2.shape[1], device="cuda") * 0.1).to(torch.bfloat16)
    fn = lambda xx, ii, gg, a1, a2: EO.expert_ffn(xx, ii, gg, a1, a2, "swiglu")  # noqa: E731
    base = _op_grads(fn, x, idx, gate, w1, w2, gy)
    h = M.install_g28c1(None)
    try:
        M.reset_g28c1_stats()
        got = _op_grads(fn, x, idx, gate, w1, w2, gy)
        res["eager_bitwise"] = [_eq(p, q) for p, q in zip(base, got)]
        res["eager_stats"] = dict(M.G28C1_STATS)
        assert all(res["eager_bitwise"]) and res["eager_stats"].get("dau_fast") == 1, res
        # opcheck on both fast ops with the patch live (schema / fake / autograd / aot_dispatch)
        from torch.library import opcheck

        fwd = torch.ops.second_opt.gmoe_expert_ffn_fast_fwd.default
        empty = x.new_empty((0,))
        ei = idx.new_empty((0,))
        fargs = (x, idx, gate.requires_grad_(True), w1.requires_grad_(True), w2.requires_grad_(True), empty, empty,
                 False, False, ei, ei, ei, ei, 0)
        f_utils = ("test_schema", "test_autograd_registration", "test_faketensor", "test_aot_dispatch_dynamic")
        oc = opcheck(fwd, fargs, test_utils=f_utils, raise_exception=False)
        res["opcheck_fwd"] = {k_: str(v) for k_, v in oc.items()}
        with torch.no_grad():
            outs = fwd(x, idx, gate, w1, w2, empty, empty, False, False, ei, ei, ei, ei, 0)
        _, hh, _, _, osrc, oslot, oinv, ooffs, te, ts, xs = outs
        bwd = torch.ops.second_opt.gmoe_expert_ffn_fast_bwd.default
        w1c, w2c = w1.detach().to(torch.bfloat16), w2.detach().to(torch.bfloat16)
        bargs = (gy, x, gate.detach(), w1c, w2c, hh, osrc, oslot, oinv, ooffs, te, ts, xs, 4, 0, True, True)
        b_utils = ("test_schema", "test_faketensor", "test_aot_dispatch_dynamic")
        ob = opcheck(bwd, bargs, test_utils=b_utils, raise_exception=False)
        res["opcheck_bwd"] = {k_: str(v) for k_, v in ob.items()}
        h.uninstall()                                   # the same opcheck with the original kernels (baseline status)
        h = None
        res["opcheck_fwd_baseline"] = {k_: str(v) for k_, v in opcheck(fwd, fargs, test_utils=f_utils,
                                                                        raise_exception=False).items()}
        res["opcheck_bwd_baseline"] = {k_: str(v) for k_, v in opcheck(bwd, bargs, test_utils=b_utils,
                                                                        raise_exception=False).items()}
        h = M.install_g28c1(None)
        assert all(v == "SUCCESS" for v in res["opcheck_fwd"].values()), res
        assert all(v == "SUCCESS" for v in res["opcheck_bwd"].values()), res
        gate.requires_grad_(False), w1.requires_grad_(False), w2.requires_grad_(False)
        # fullgraph compile: 0 breaks, 0 steady-state recompiles across install toggles, grads bitwise == eager
        import torch._dynamo as dynamo
        from torch._dynamo.utils import counters

        dynamo.reset()
        counters.clear()
        cfn = torch.compile(fn, fullgraph=True, dynamic=False)
        c1 = _op_grads(cfn, x, idx, gate, w1, w2, gy)
        n_frames0 = int(counters["stats"]["unique_graphs"])
        h.uninstall()
        h = None
        c0 = _op_grads(cfn, x, idx, gate, w1, w2, gy)
        h = M.install_g28c1(None)
        c1b = _op_grads(cfn, x, idx, gate, w1, w2, gy)
        res["compile"] = {"graph_breaks": int(sum(counters["graph_break"].values())),
                          "unique_graphs_first": n_frames0, "unique_graphs_after_toggles": int(counters["stats"]["unique_graphs"]),
                          "compiled_vs_eager_bitwise_on": [_eq(p, q) for p, q in zip(got, c1)],
                          "compiled_vs_eager_bitwise_off": [_eq(p, q) for p, q in zip(base, c0)],
                          "compiled_on_repeat_bitwise": [_eq(p, q) for p, q in zip(c1, c1b)]}
        # positive control: a real graph break IS counted
        counters.clear()
        try:
            torch.compile(lambda t: torch.tensor(t.sum().item()) + t, fullgraph=False)(torch.ones(3, device="cuda"))
            pc = int(sum(counters["graph_break"].values()))
            pc_err = None
        except Exception as ex:  # pragma: no cover
            pc, pc_err = -1, repr(ex)
        res["compile"]["positive_control_breaks"] = pc
        res["compile"]["positive_control_err"] = pc_err
        cc = res["compile"]
        assert cc["graph_breaks"] == 0 and cc["unique_graphs_first"] == cc["unique_graphs_after_toggles"] == 1, cc
        assert all(cc["compiled_vs_eager_bitwise_on"] + cc["compiled_vs_eager_bitwise_off"]
                   + cc["compiled_on_repeat_bitwise"]), cc
        assert pc >= 1 and pc_err is None, cc
        # direct fullgraph compile of the PATCHED module attributes behaves exactly like compiling the originals
        cs = _make_case(S=2048, k=2, E=8, Dout=128, F=128, seed=3)
        dargs = tuple(cs[n] for n in ("dy", "src", "slot", "w2", "offs", "h", "gate", "s", "k"))
        r_dau = ORIG_DAU(*dargs, act=0)
        r_w = ORIG_WGRAD(cs["dy"], r_dau[1], cs["offs"], cs["E"], src_a=r_dau[3], out_dtype=torch.float32)
        dc = {}
        for tag, wfn, dfn in (("original", ORIG_WGRAD, ORIG_DAU), ("patched", TG.wgrad_exact, TG.gather_dau_dswiglu_fast)):
            dynamo.reset()
            counters.clear()
            try:
                ow = torch.compile(lambda a1, a2, o, s2: wfn(a1, a2, o, cs["E"], src_a=s2, out_dtype=torch.float32),
                                   fullgraph=True)(cs["dy"], r_dau[1], cs["offs"], r_dau[3])
                od = torch.compile(lambda *aa: dfn(*aa, act=0), fullgraph=True)(*dargs)
                dc[tag] = {"ok": True, "wgrad_bitwise_vs_eager_orig": _eq(ow, r_w),
                           "dau_bitwise_vs_eager_orig": all(_eq(p[: int(cs["offs"][-1])], q[: int(cs["offs"][-1])])
                                                            if i < 2 else _eq(p, q)
                                                            for i, (p, q) in enumerate(zip(od, r_dau))),
                           "graph_breaks": int(sum(counters["graph_break"].values()))}
            except Exception as ex:
                dc[tag] = {"ok": False, "err": repr(ex)[:300]}
        res["direct_compile_patched_attrs"] = dc
        assert dc["patched"]["ok"] == dc["original"]["ok"], dc
        if dc["patched"]["ok"]:
            assert dc["patched"]["wgrad_bitwise_vs_eager_orig"] and dc["patched"]["dau_bitwise_vs_eager_orig"], dc
            assert dc["patched"]["graph_breaks"] == 0, dc
        dynamo.reset()
        res["ddp"] = _ddp_gate(x, idx, gate, w1, w2, gy)
        assert res["ddp"]["graph_breaks"] == 0 and res["ddp"]["recompiles"] == 0 and res["ddp"]["bitwise_vs_eager"], res
    finally:
        if h is not None:
            h.uninstall()
    print("[g28c1] op", json.dumps(res, default=str), flush=True)
    return res


def _ddp_gate(x, idx, gate, w1, w2, gy) -> dict[str, Any]:
    import torch.distributed as dist
    import torch.nn as nn
    from torch._dynamo.utils import counters
    from torch.nn.parallel import DistributedDataParallel as DDP

    from second_opt.vos.gmoe import expert_ops as EO

    class Experts(nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = nn.Parameter(w1.clone())
            self.w2 = nn.Parameter(w2.clone())

        def forward(self, xx, ii, gg):
            return EO.expert_ffn(xx, ii, gg, self.w1, self.w2, "swiglu")

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(29500 + os.getpid() % 2000))
    own = not dist.is_initialized()
    if own:
        dist.init_process_group("nccl", rank=0, world_size=1, device_id=torch.device("cuda", 0))
    try:
        torch._dynamo.reset()
        ref_m = Experts().cuda()
        ref_m(x, idx, gate).backward(gy)
        inner = Experts().cuda()
        inner.compile(fullgraph=True, dynamic=False)        # regional-compile pattern: compiled module inside DDP
        m = DDP(inner, static_graph=True)
        cm = m
        counters.clear()
        grads = None
        recompiles = []
        for i in range(4):
            m.zero_grad(set_to_none=True)
            cm(x, idx, gate).backward(gy)
            grads = [m.module.w1.grad.clone(), m.module.w2.grad.clone()]
            recompiles.append(int(counters["stats"]["unique_graphs"]))
        return {"graph_breaks": int(sum(counters["graph_break"].values())),
                "graph_break_reasons": dict(counters["graph_break"]),
                "recompiles": int(recompiles[-1] - recompiles[0]), "unique_graphs": recompiles,
                "bitwise_vs_eager": _eq(grads[0], ref_m.w1.grad) and _eq(grads[1], ref_m.w2.grad),
                "stats": dict(M.G28C1_STATS)}
    finally:
        if own:
            dist.destroy_process_group()


# =====================================================================================================================
# GPU: micro
# =====================================================================================================================

def _tms(fn, it=10, warm=2) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(it):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return round(statistics.median(ts), 3)


def micro(a: Any) -> dict[str, Any]:
    if not (DUMPS / "dau.pt").exists():
        return {"skipped": "no dump"}
    d = torch.load(DUMPS / "dau.pt", map_location="cuda")
    c = dict(dy=d["dy"], src=d["src"], slot=d["slot"], w2=d["w2"], offs=d["offs"], h=d["h"], gate=d["gate"], s=d["s"],
             k=d["k_slots"], E=int(d["w2"].shape[0]))
    c["x"] = torch.randn(c["s"], 512, device="cuda").to(torch.bfloat16)
    args = tuple(c[n] for n in ("dy", "src", "slot", "w2", "offs", "h", "gate", "s", "k"))
    res = {"R": int(c["src"].numel()), "S": c["s"], "E": c["E"], "Dout": int(c["w2"].shape[1]), "F": int(c["w2"].shape[2])}
    res["dau_orig_ms"] = _tms(lambda: ORIG_DAU(*args, act=0))
    res["dau_g28c_ms"] = _tms(lambda: M.g28c_gather_dau_dswiglu_fast(*args, act=0))
    dh, aw, dg, sw2 = M.g28c_gather_dau_dswiglu_fast(*args, act=0)
    res["dw2_orig_ms"] = _tms(lambda: ORIG_WGRAD(c["dy"], aw, c["offs"], c["E"], src_a=sw2, out_dtype=torch.float32))
    res["dw2_g28c_ms"] = _tms(lambda: M.g28c_wgrad_exact(c["dy"], aw, c["offs"], c["E"], src_a=sw2,
                                                         out_dtype=torch.float32))
    res["dw1_orig_ms"] = _tms(lambda: ORIG_WGRAD(dh, c["x"], c["offs"], c["E"], src_b=sw2, out_dtype=torch.float32))
    res["dw1_g28c_ms"] = _tms(lambda: M.g28c_wgrad_exact(dh, c["x"], c["offs"], c["E"], src_b=sw2,
                                                         out_dtype=torch.float32))
    res["chain_orig_ms"] = _tms(lambda: _chain(c, ORIG_DAU, ORIG_WGRAD))
    res["chain_g28c_ms"] = _tms(lambda: _chain(c, M.g28c_gather_dau_dswiglu_fast, M.g28c_wgrad_exact))
    res["saved_per_layer_microstep_ms"] = round(res["chain_orig_ms"] - res["chain_g28c_ms"], 3)
    res["projected_saved_ms_per_step_4layers_ga2"] = round(8 * res["saved_per_layer_microstep_ms"], 1)
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        _chain(c, M.g28c_gather_dau_dswiglu_fast, M.g28c_wgrad_exact)
        torch.cuda.synchronize()
    res["g28c_kernels_ms"] = {e.key[:60]: round(e.device_time_total / 1e3, 3) for e in prof.key_averages()
                              if e.device_time_total > 0}
    print("[g28c1] micro", json.dumps(res), flush=True)
    return res


# =====================================================================================================================
# GPU: spills
# =====================================================================================================================

def spills_inner() -> None:
    """Compile every `_g28c_` specialisation reachable from production + tests (int==1 / divisibility classes)."""
    for spec in PARITY_CASES:
        spec = dict(spec)
        spec.pop("name")
        c = _make_case(**spec)
        _chain(c, M.g28c_gather_dau_dswiglu_fast, M.g28c_wgrad_exact)
        if spec.get("F", 384) in (128, 256, 384, 512) and spec.get("seed", 0) in (0, 2, 3, 4):
            hb = torch.empty(c["h"].numel() + 1, device="cuda", dtype=torch.bfloat16)   # 2-byte-misaligned h base
            hu = hb[1:].view(c["h"].shape)
            hu.copy_(c["h"])
            c["h"] = hu
            _chain(c, M.g28c_gather_dau_dswiglu_fast, M.g28c_wgrad_exact)
    big = torch.empty(2 ** 31 + 128, device="cuda", dtype=torch.bfloat16)   # int64 row stride for the rownz kernel
    dy64 = big.as_strided((2, 64), (2 ** 31, 1))
    nz64 = torch.empty(2, device="cuda", dtype=torch.int8)
    M._g28c_rownz_kernel[(1,)](dy64, nz64, 2, 64, dy64.stride(0), BR=32, BD=128, num_warps=4)
    del big, dy64
    for S, E in ((1, 1), (2, 3), (17, 129), (4096, 1000)):     # S == 1 / E == 1 specialisation classes of the helpers
        dy = torch.randn(S, 64, device="cuda").to(torch.bfloat16)
        nz = torch.empty(S, device="cuda", dtype=torch.int8)
        M._g28c_rownz_kernel[(triton_cdiv(S, 32),)](dy, nz, S, 64, dy.stride(0), BR=32, BD=128, num_warps=4)
        offs = torch.cumsum(torch.randint(0, 5, (E,), device="cuda"), 0).to(torch.int32)
        order = torch.empty(E, device="cuda", dtype=torch.int32)
        M._g28c_lpt_order_kernel[(triton_cdiv(E, 64),)](offs, order, E, int(offs[-1]), BI=64, BJ=32, num_warps=4)
        assert torch.equal(torch.sort(order.long()).values, torch.arange(E, device="cuda"))
    torch.cuda.synchronize()
    print("[g28c1] spills_inner stats", json.dumps(M.G28C1_STATS), flush=True)


def triton_cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def spills(a: Any) -> dict[str, Any]:
    import glob
    import hashlib
    import re

    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    root = SCRATCH / f"spills_{os.getpid()}"
    tdir = root / "triton"
    tdir.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, TRITON_CACHE_DIR=str(tdir))
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "spills_inner"], env=env, check=True,
                   timeout=3600, stdin=subprocess.DEVNULL)
    ptxs = sorted(glob.glob(os.path.join(str(tdir), "**", "*.ptx"), recursive=True))
    atom_re = re.compile(r"^\s*(?:@!?[%$a-zA-Z_][\w$]*\s+)?(?:atom|red)\.", re.M)
    div64_re = re.compile(r"^\s*(?:@!?[%$a-zA-Z_][\w$]*\s+)?(?:div|rem)\.(?:s|u)64\b", re.M)
    rows, imported = [], []
    if PTX_DIR.exists():
        shutil.rmtree(PTX_DIR)
    PTX_DIR.mkdir(parents=True)
    os.chmod(PTX_DIR, 0o755)
    manifest = {}
    for ptx in ptxs:
        txt = Path(ptx).read_text()
        mm = re.search(r"\.entry\s+(\w+)", txt)
        if mm is None:
            continue
        name = mm.group(1)
        meta_p = Path(ptx).with_suffix(".json")
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        smem = int(meta.get("shared", 0))
        if name.startswith("_g28c_"):
            st = {tag: ptxas_stats(ptx, flag_sets=(f,), arch="sm_103a")
                  for tag, f in (("O3", ("-O3",)), ("RA2_lineinfo", ("-O3", "-lineinfo", "--regAllocOptLevel=2")))}
            worst = max(max(v[1:]) for v in st.values())
            h = hashlib.sha256(txt.encode()).hexdigest()
            dst = PTX_DIR / f"{name}_{h[:12]}.ptx"
            dst.write_text(txt)
            manifest[dst.name] = h
            rows.append({"kernel": name, "stats": st, "worst_bytes": worst, "regs": max(v[0] for v in st.values()),
                         "barriers": len(scan(txt)), "atomics": len(atom_re.findall(txt)),
                         "div64": len(div64_re.findall(txt)), "smem": smem,
                         "constants": {k: v for k, v in meta.get("constants", {}).items()} if isinstance(
                             meta.get("constants"), dict) else meta.get("constants")})
        elif name.startswith("_g14_") or name in ("_tile_map_kernel", "_dgate_reduce_scatter_kernel"):
            imported.append({"kernel": name, "smem": smem, "atomics": len(atom_re.findall(txt)),
                             "div64": len(div64_re.findall(txt)), "num_warps": meta.get("num_warps")})
    (PTX_DIR / "g28c1_ptx_manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    per_kernel = sorted({r["kernel"] for r in rows})
    expected = {"_g28c_rownz_kernel", "_g28c_lpt_order_kernel", "_g28c_dswiglu_epi_kernel"}
    res = {"kernels": rows, "n_specialisations": len(rows), "per_kernel": per_kernel, "saved_ptx_dir": str(PTX_DIR),
           "spill_free": all(r["worst_bytes"] == 0 for r in rows),
           "divergent_barrier_free": all(r["barriers"] == 0 for r in rows),
           "atomic_free": all(r["atomics"] == 0 for r in rows), "div64_free": all(r["div64"] == 0 for r in rows),
           "max_smem": max(r["smem"] for r in rows), "max_regs": max(r["regs"] for r in rows),
           "all_kernels_covered": expected <= set(per_kernel),
           "imported_walnut_kernels": imported}
    res["smem_le_99KiB"] = res["max_smem"] <= 99 * 1024
    print("[g28c1] spills", json.dumps({k: v for k, v in res.items() if k != "kernels"}), flush=True)
    bad = [(r["kernel"], r["stats"], r["constants"]) for r in rows if r["worst_bytes"] != 0]
    assert not bad, f"spills: {bad}"
    assert res["divergent_barrier_free"] and res["atomic_free"] and res["div64_free"] and res["smem_le_99KiB"] \
        and res["all_kernels_covered"], res
    shutil.rmtree(root, ignore_errors=True)
    return res


# =====================================================================================================================
# GPU: e2e (FV3 400M 1024:16, full G27 + G28-A1 stack)
# =====================================================================================================================

def e2e(a: Any) -> dict[str, Any]:
    sys.path.insert(0, "/home/catid/gb300_runs/alf_128m/cache/g28a_pilot")
    import run_g28a1_gb300_bench as R
    from torch._dynamo.utils import counters

    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile
    from gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa import patch_fa3d_fused_fp8_sdpa
    from gb300_speedup_lab.fp8_trunk.gluon_mxfp8_s15c_sm103 import patch_trunk_wave13_mxfp8_sm103
    from gb300_speedup_lab.walnut_h4k4_lab import alf_and_query_mask_dropin as ALF
    from gb300_speedup_lab.walnut_h4k4_lab import g28_flagship_v3_compat_fast_teacher_sm103 as g28a
    from gb300_speedup_lab.walnut_h4k4_lab.g25_1024_anchorcv_mfbank_sm103 import install_g25b2
    from gb300_speedup_lab.walnut_h4k4_lab.g25_1024_decoder_stem_fusions_sm103 import install_g25b1
    from gb300_speedup_lab.walnut_h4k4_lab.g26_1024_fp8sdpa_bwd_pad128_sm103 import install_g26a
    from gb300_speedup_lab.walnut_h4k4_lab.g26_1024_gmoe_dau_swiglu_router_sm103 import install_g26c
    from gb300_speedup_lab.walnut_h4k4_lab.g26_1024_hyena_prefft_bwd_sm103 import install_g26b
    from gb300_speedup_lab.walnut_h4k4_lab.g27_1024_conv_okls_sm103 import install_g27c
    from gb300_speedup_lab.walnut_h4k4_lab.g27_1024_mxfp8_dualquant_dswiglu_sm103 import install_g27a

    IMG, T, MBS, GA = a.img, a.T, a.mbs, a.ga
    dev = torch.device("cuda", 0)
    R._verify_fv3_imports()
    torch.manual_seed(7001)
    frames = [torch.randn(MBS, T, 3, IMG, IMG, device=dev, dtype=torch.bfloat16) for _ in range(GA)]
    prompt = [(torch.rand(MBS, 1, IMG, IMG, device=dev) > 0.6).to(torch.bfloat16) for _ in range(GA)]
    gt = [(torch.rand(MBS, T, 1, IMG, IMG, device=dev) > 0.65).float() for _ in range(GA)]
    m = R._build_fv3_400m(dev, img=IMG, t_len=T, use_fp8=True, grad_checkpoint=False, mem_corrupt_prob=0.0,
                          seed=1234).train()
    opt = R._build_cadamw_for_fv3_model(m)
    patch_fa3d_fused_fp8_sdpa(m)
    patch_trunk_wave13_mxfp8_sm103(m)
    handles = [install_g25b1(m), install_g25b2(m), install_g26a(m), install_g26b(m), install_g26c(m), install_g27a(m),
               install_g27c(model=m, optimizer=opt, enable_okls_opt_overhaul=False),
               g28a.install_g28a_flagship_v3_compat(model=m, optimizer=opt)]
    crit = ALF.build_walnut_h4k4_gen20d_criterion(dev)
    apply_regional_compile(m, criterion=crit, mode="default", dynamic=False)
    params = [p for p in m.parameters() if p.requires_grad]

    def fwd_bwd():
        for i in range(GA):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o = m(frames[i], prompt[i], return_aux=True)
                loss, _ = crit(o["mask_logits"], gt[i], occ_logits=o.get("occ_logits"),
                               aux_mask_logits=o.get("aux_mask_logits"),
                               pass1_mask_logits_s4=o.get("pass1_mask_logits_s4"), return_metrics=False)
                lf = loss.float() / GA
            lf.backward()
        return float(lf.detach())

    def step():
        opt.zero_grad(set_to_none=True)
        fwd_bwd()
        opt.step()

    hc: list[Any] = [None]

    def arm(on: bool) -> None:
        if on and hc[0] is None:
            hc[0] = M.install_g28c1(m, optimizer=opt)
        elif not on and hc[0] is not None:
            hc[0].uninstall()
            hc[0] = None

    try:
        t0 = time.time()
        for on in (False, True, False, True):
            arm(on)
            step()
        torch.cuda.synchronize()
        warm = time.time() - t0
        counters.clear()
        uniq0 = int(counters["stats"]["unique_graphs"])
        grads = {}
        for tag, on in (("base1", False), ("c1a", True), ("base2", False), ("c1b", True)):
            arm(on)
            opt.zero_grad(set_to_none=True)
            torch.manual_seed(99)
            lv = fwd_bwd()
            torch.cuda.synchronize()
            grads[tag] = ([p.grad.detach().float().clone() if p.grad is not None else None for p in params], lv)

        def gcmp(x, y):
            cos = []
            num = den_x = den_y = 0.0
            for p, q in zip(x[0], y[0]):
                if p is None or q is None:
                    continue
                pp, qq = p.double().flatten(), q.double().flatten()
                num += float(torch.dot(pp, qq))
                den_x += float(pp.norm() ** 2)
                den_y += float(qq.norm() ** 2)
                if pp.norm() > 0 and qq.norm() > 0:
                    cos.append(float(torch.dot(pp, qq) / (pp.norm() * qq.norm())))
            return {"global_cos": num / max((den_x * den_y) ** 0.5, 1e-300), "median_tensor_cos": statistics.median(cos),
                    "p05_tensor_cos": sorted(cos)[max(0, int(0.05 * len(cos)) - 1)], "loss_a": x[1], "loss_b": y[1]}

        gpar = {"base_vs_base (noise floor)": gcmp(grads["base1"], grads["base2"]),
                "c1_vs_c1 (noise floor)": gcmp(grads["c1a"], grads["c1b"]),
                "base1_vs_c1a": gcmp(grads["base1"], grads["c1a"]), "base2_vs_c1b": gcmp(grads["base2"], grads["c1b"])}
        del grads
        M.reset_g28c1_stats()
        times: dict[str, list[float]] = {"base": [], "c1": []}
        peaks: dict[str, float] = {}
        for rd in range(a.rounds):
            for on in ((False, True) if rd % 2 == 0 else (True, False)):
                arm(on)
                k_ = "c1" if on else "base"
                step()                                              # per-arm warm step
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                for _ in range(a.steps):
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    step()
                    torch.cuda.synchronize()
                    times[k_].append((time.perf_counter() - t1) * 1e3)
                peaks[k_] = max(peaks.get(k_, 0.0), torch.cuda.max_memory_allocated() / 2 ** 30)
        stats = dict(M.G28C1_STATS)
        dyn = {"graph_breaks_after_warmup": int(sum(counters["graph_break"].values())),
               "new_unique_graphs_after_warmup": int(counters["stats"]["unique_graphs"]) - uniq0}
        med = {k_: round(statistics.median(v), 2) for k_, v in times.items()}
        res = {"geometry": {"img": IMG, "T": T, "mbs": MBS, "ga": GA}, "warmup_s": round(warm, 1),
               "stack": "full G27 (G25-B1/B2, G26-A/B/C, G27-A/C) + G28-A1 + fa3d fp8 sdpa + wave13 mxfp8 + regional compile",
               "step_ms_median": med, "step_ms_min": {k_: round(min(v), 2) for k_, v in times.items()},
               "step_ms_all": {k_: [round(x, 1) for x in v] for k_, v in times.items()},
               "saved_ms_per_step": round(med["base"] - med["c1"], 2),
               "saved_pct": round(100 * (med["base"] - med["c1"]) / med["base"], 2),
               "peak_alloc_GiB": {k_: round(v, 2) for k_, v in peaks.items()}, "grad_agreement": gpar,
               "dynamo": dyn, "g28c1_stats_timed": stats}
        print("[g28c1] e2e", json.dumps({k_: v for k_, v in res.items() if k_ != "step_ms_all"}), flush=True)
        assert stats.get("dau_fallback", 0) == 0 and stats.get("wgrad_fallback", 0) == 0, stats
        assert dyn["graph_breaks_after_warmup"] == 0 and dyn["new_unique_graphs_after_warmup"] == 0, dyn
        return res
    finally:
        arm(False)
        for hh in reversed(handles):
            hh.uninstall()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("parity", "op", "micro", "spills", "spills_inner", "e2e", "cpu_pytest"))
    ap.add_argument("--json", default=None)
    ap.add_argument("--key", default=None)
    ap.add_argument("--img", type=int, default=1024)
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--mbs", type=int, default=2)
    ap.add_argument("--ga", type=int, default=2)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=4)
    a = ap.parse_args()
    if a.mode == "spills_inner":
        spills_inner()
        sys.exit(0)
    try:
        r = {"parity": parity, "op": op, "micro": micro, "spills": spills, "e2e": e2e, "cpu_pytest": cpu_pytest}[a.mode](a)
    except BaseException:
        traceback.print_exc()
        raise
    if a.json:
        _write(a.json, a.key or a.mode, {"result": r})
    print(f"[g28c1] {a.mode} done", flush=True)
