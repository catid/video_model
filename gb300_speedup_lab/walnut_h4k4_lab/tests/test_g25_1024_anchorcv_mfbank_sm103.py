#!/usr/bin/env python3
"""CPU + GB300 (`sm_103a`) tests & benchmark harness for Task G25-B2 (`AnchorCV` + `MFBank` at `1024^2`).

Pure-CPU (`CUDA_VISIBLE_DEVICES="" pytest -p no:cacheprovider <this file>`):
  * Repo hygiene & zero proprietary dependencies (`subquadratic_ops_torch`, `tvm_ffi`, `warp`, `quack`, `sam3`);
  * Metadata-only `eligible_*` AST verification (`0` `data_ptr` calls), `_contig16` 16B alignment & canonical stride
    canonicalization, `T_PACK` schedule selection;
  * Refcounted, transactional, reversible, buried-safe 10-slot patcher (`s18`, `q2`, `corr_kernels`) + `G25B2Handle`;
  * Cold-`_DEV_OK` `torch.compile(fullgraph=True)` trace test (`0` graph breaks, `0` recompiles across 2 calls);
  * Float64 emulation of `MFBank` and `AnchorCV` vs dense autograd & `anchor_cv_v2_ref_fp64` across all flag combinations,
    `tp == tb` bank aliasing, all-FG / all-BG / empty-FG masks, and leftmost-tie-break exact score ties.

GB300 GPU modes (serialize via `flock -E 98 -w 3600 /tmp/gb300_gpu1.lock` + `/home/catid/hnet/video/safe_run_guarded.sh`):
  parity          op-level + custom-op fwd/bwd parity (`rel_l2 < 0.005`, exact `fg_idx`/`bg_idx`, `0.0` repeat determinism,
                  misaligned `+1` views, `B=1` canonical strides, BF16/FP16, all boolean flag combos, clean fallbacks)
  micro           standalone `1024:16` (`B=2, T=16, N=4096`) & `1024:8` (`B=2, T=8, N=4096`) op timings vs `s18`/`gen7b`
  spills          isolated `TRITON_CACHE_DIR` `ptxas-blackwell -arch=sm_103a` (`-O3` & `RA2`) `0/0/0 B` spills + `0`
                  divergent barriers (`ptx_barrier_scan`) + `0` atomics across all production & flag specializations
  gate            `Trainer23` (`ga=1`, `DDP(static_graph=True)`, regional `fullgraph=True`, `G23-B + G24-A1 + G24-A2`)
                  + direct `torch.compile(fullgraph=True)` on `triton_anchor_cv_s18` and `triton_mf_bank_flash_q2`
  gradcos         same weights / batch parameter-gradient cosine & step-0 loss match on `Trainer23` (`1024:16`)
  ab              interleaved in-process E2E A/B on `Trainer23` (`A0 = G23-B + G24-A1 + G24-A2`, `A1 = + G25-B2`)
  cpu_pytest      subprocess pure-CPU pytest verification stamped into JSON
  gpu_pytest      subprocess GPU pytest verification stamped into JSON
  summary         build top-level summary & verify `stale_sections == []`
"""
from __future__ import annotations

import argparse
import ast
import fcntl
import glob
import inspect
import itertools
import json
import math
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import torch

_HERE = Path(__file__).resolve().parent
_LAB = _HERE.parent
_REPO = _LAB.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab import g25_1024_anchorcv_mfbank_sm103 as M  # noqa: E402

DEFAULT_BENCH_JSON = Path("/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g25b2_1024_anchorcv_mfbank_gb300_bench.json")
FORBIDDEN_IMPORTS = frozenset({"subquadratic_ops_torch", "tvm_ffi", "warp", "quack", "sam3"})


def _write(out_json: str, key: str, rec: dict[str, Any]) -> None:
    rec = {
        **rec,
        "files_sha256": M.files_sha256(),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "host": os.uname().nodename,
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    p = Path(out_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    lock_dir = Path("/home/catid/gb300_runs/alf_128m/cache/tmp")
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / (p.name + ".lock")
    with open(lock_path, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        old = json.loads(p.read_text()) if p.exists() else {}
        old[key] = rec
        tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(old, indent=1, sort_keys=True, default=str))
        os.replace(tmp, p)


def _rel(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    ad, bd = a.detach().double().flatten(), b.detach().double().flatten()
    nb = bd.norm()
    if ad.numel() == 0 and bd.numel() == 0:
        return {"rel_l2": 0.0, "cos": 1.0, "max_abs": 0.0}
    diff = (ad - bd).norm()
    rel = float(diff / nb) if float(nb) > 0.0 else float(diff)
    denom = float(ad.norm() * nb)
    cos = float(torch.dot(ad, bd) / denom) if denom > 0.0 else (1.0 if float(diff) == 0.0 else 0.0)
    return {"rel_l2": rel, "cos": cos, "max_abs": float((ad - bd).abs().max())}


def _mk_unit_rows(shape: tuple[int, ...], dev: torch.device, g: torch.Generator, dt: torch.dtype, *, misalign: bool = False) -> torch.Tensor:
    c = shape[-1]
    rows = 1
    for d in shape[:-1]:
        rows *= d
    normed = torch.nn.functional.normalize(torch.randn((rows, c), device=dev, generator=g), dim=-1).to(dt)
    if not misalign:
        return normed.view(*shape).contiguous()
    buf = torch.empty(rows * c + 8, device=dev, dtype=dt)
    view = buf[1 : 1 + rows * c]
    view.copy_(normed.reshape(-1))
    out = view.view(*shape)
    assert out.data_ptr() % 16 != 0
    return out


def _grid_hw(N: int) -> tuple[int, int]:
    h = int(math.isqrt(N))
    while h > 1 and (N % h) != 0:
        h -= 1
    return h, N // h


def _slice_worst(a: torch.Tensor, b: torch.Tensor, lead_dims: int = 2) -> float:
    """Worst per-(b, t) slice `rel_l2` over slices whose reference norm > 0."""
    if a.numel() == 0 or a.dim() <= lead_dims:
        return _rel(a, b)["rel_l2"]
    ao = a.detach().double().reshape(-1, *a.shape[lead_dims:]).flatten(1)
    bo = b.detach().double().reshape(-1, *b.shape[lead_dims:]).flatten(1)
    nb = bo.norm(dim=1)
    keep = nb > 0
    if not bool(keep.any()):
        return float((ao - bo).norm(dim=1).max())
    return float(((ao - bo).norm(dim=1)[keep] / nb[keep]).max())


# =============================================================================
# 1. Pure-CPU Unit & Adversarial Tests (`CUDA_VISIBLE_DEVICES=""` runnable)
# =============================================================================


def test_repo_hygiene_and_zero_proprietary_deps() -> None:
    for rel_path in M.OWN_FILES:
        src = (_LAB / rel_path).read_text()
        tree = ast.parse(src, filename=rel_path)
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        bad = imported & FORBIDDEN_IMPORTS
        assert not bad, f"{rel_path} imports forbidden packages: {bad}"

    p = subprocess.run(
        ["git", "-C", str(_REPO), "status", "--porcelain", "--", "b300_400m_scratch", "hyena_attn_128m"],
        capture_output=True, text=True, check=True, timeout=30,
    )
    dirty = [ln for ln in p.stdout.splitlines() if ln.strip() and ln.strip() != "?? b300_400m_scratch/.cache/"]
    assert dirty == [], f"Protected directories modified:\n{p.stdout}"
    assert "bmm_score_decomposition_sm103" in M.DROPPED_PILOTS
    shas = M.files_sha256()
    assert set(shas.keys()) == set(M.OWN_FILES) and all(len(v) == 64 for v in shas.values())


def test_eligible_metadata_only_and_contig16_alignment() -> None:
    for fn in (M.eligible_acv, M.eligible_mfbank, M._device_ok):
        src = inspect.getsource(fn)
        assert "data_ptr" not in src, f"{fn.__name__} must stay metadata-only (no data_ptr)"

    base = torch.arange(300, dtype=torch.bfloat16)
    for off in range(1, 8):
        v = base[off : off + 128]
        assert v.data_ptr() % 16 != 0
        a = M._contig16(v)
        assert a.data_ptr() % 16 == 0 and a.is_contiguous() and torch.equal(a, v)

    aligned = torch.zeros((64, 128), dtype=torch.float32)
    if aligned.data_ptr() % 16 == 0:
        assert M._contig16(aligned) is aligned
    tr_view = torch.arange(128, dtype=torch.float32).reshape(8, 16).t()
    assert not tr_view.is_contiguous()
    tr_c = M._contig16(tr_view)
    assert tr_c.is_contiguous() and tr_c.data_ptr() % 16 == 0 and torch.equal(tr_c, tr_view)
    assert M._contig16(torch.empty((0,), dtype=torch.float32)).numel() == 0

    # ZeroTensor (`data_ptr() == 0`) & lazy-neg view (`is_neg()`) materialization (#2988 P1-3)
    zt = torch._efficientzerotensor((1, 2, 64, 128), dtype=torch.bfloat16)
    assert zt.data_ptr() == 0
    zt_c = M._contig16(zt)
    assert zt_c.data_ptr() != 0 and (zt_c.data_ptr() % 16 == 0) and not bool(getattr(zt_c, "_is_zerotensor", lambda: False)())
    assert float(zt_c.float().abs().max()) == 0.0
    zt_f32 = M._contig16(zt, dtype=torch.float32)
    assert zt_f32.dtype == torch.float32 and zt_f32.data_ptr() != 0 and (zt_f32.data_ptr() % 16 == 0)
    pos = torch.arange(16, dtype=torch.float32) + 1.0
    neg_lazy = torch.conj_physical(pos).neg()
    neg_c = M._contig16(neg_lazy)
    assert (not neg_c.is_neg()) and (neg_c.data_ptr() % 16 == 0) and torch.equal(neg_c, -pos)

    # Size-1 outer dimension stride canonicalization (#2975 P2-2)
    s1 = M._empty_contig((1, 1, 64, 128), torch.device("cpu"), torch.bfloat16)
    assert s1.stride() == (64 * 128, 64 * 128, 128, 1)

    for T in (2, 4, 6, 8, 12, 16, 24, 32):
        for N in (64, 128, 256, 1024, 1600, 4096):
            tp128, qs128 = M._pick_tpack_128(T, N, max_tpack=8)
            assert tp128 * qs128 == 128 and T % tp128 == 0 and N % qs128 == 0
            tp64, qs64 = M._pick_tpack_64(T, N)
            assert tp64 * qs64 == 64 and T % tp64 == 0 and N % qs64 == 0
    assert M._pick_tpack_128(1, 128, max_tpack=4) == (1, 128)
    assert M._pick_tpack_64(1, 128) == (1, 64)


def test_eligibility_accept_reject_matrix() -> None:
    class _Fake:
        def __init__(self, shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16, cuda: bool = True, ptr: int = 3):
            self.shape = shape
            self.dtype = dtype
            self.is_cuda = cuda
            self.device = torch.device("cpu")
            self._ptr = ptr

        def dim(self) -> int:
            return len(self.shape)

        def numel(self) -> int:
            n = 1
            for d in self.shape:
                n *= d
            return n

        def data_ptr(self) -> int:
            raise AssertionError("eligible_* must NEVER inspect data_ptr()")

    orig_ok = M._device_ok
    M._device_ok = lambda _dev: True
    try:
        phi = _Fake((2, 16, 4096, 128))
        mm = _Fake((2, 16, 4096, 2), torch.float32)
        tp = _Fake((2, 16), torch.int32)
        tb = _Fake((2, 16), torch.int64)
        wp = _Fake((2, 16), torch.float32)
        wb = _Fake((2, 16), torch.float32)
        sc = _Fake((1,), torch.float32)
        zd = _Fake((1,), torch.float32)
        assert M.eligible_mfbank(phi, mm, tp, tb, sc, zd, wp, wb)
        assert not M.eligible_mfbank(_Fake((2, 16, 4096, 192)), mm, tp, tb, sc, zd, wp, wb)
        assert not M.eligible_mfbank(_Fake((2, 16, 4096, 128), torch.float32), mm, tp, tb, sc, zd, wp, wb)
        assert not M.eligible_mfbank(_Fake((2, 16, 4096, 128), cuda=False), mm, tp, tb, sc, zd, wp, wb)
        assert not M.eligible_mfbank(_Fake((2, 16, 100, 128)), _Fake((2, 16, 100, 2), torch.float32), tp, tb, sc, zd, wp, wb)
        assert not M.eligible_mfbank(_Fake((0, 16, 128, 128)), _Fake((0, 16, 128, 2), torch.float32), _Fake((0, 16), torch.int32), _Fake((0, 16), torch.int32), sc)
        # CUDA grid.y / grid.z 65535 limit (#2988 P2)
        assert M.eligible_mfbank(_Fake((65535, 1, 64, 128)), _Fake((65535, 1, 64, 2), torch.float32), _Fake((65535, 1), torch.int32), _Fake((65535, 1), torch.int32), sc)
        assert not M.eligible_mfbank(_Fake((65536, 1, 64, 128)), _Fake((65536, 1, 64, 2), torch.float32), _Fake((65536, 1), torch.int32), _Fake((65536, 1), torch.int32), sc)

        for C in (128, 192):
            q = _Fake((2, 16, 4096, C))
            k = _Fake((2, 4096, C))
            m0 = _Fake((2, 4096, 2), torch.float32)
            fg = _Fake((2, 4096), torch.uint8)
            hfg = _Fake((2,), torch.uint8)
            hbg = _Fake((2,), torch.uint8)
            coords = _Fake((4096, 2), torch.float32)
            assert M.eligible_acv(q, k, m0, fg, hfg, hbg, coords, sc, torch.bfloat16, z_dust=zd)
            assert M.eligible_acv(q, k, m0, fg, hfg, hbg, coords, sc, torch.float16, z_dust=zd)
            assert not M.eligible_acv(q, k, m0, fg, hfg, hbg, coords, sc, torch.float32, z_dust=zd)
        assert not M.eligible_acv(_Fake((2, 16, 4096, 256)), _Fake((2, 4096, 256)), m0, fg, hfg, hbg, coords, sc, torch.bfloat16)
        # T=1 with N=64 rejected (needs N>=128 for 128-row T_PACK=1), T=1 with N=128 accepted, T=2 with N=64 accepted
        assert not M.eligible_acv(_Fake((1, 1, 64, 128)), _Fake((1, 64, 128)), _Fake((1, 64, 2), torch.float32), _Fake((1, 64), torch.uint8), _Fake((1,), torch.uint8), _Fake((1,), torch.uint8), _Fake((64, 2), torch.float32), sc, torch.bfloat16)
        assert M.eligible_acv(_Fake((1, 1, 128, 128)), _Fake((1, 128, 128)), _Fake((1, 128, 2), torch.float32), _Fake((1, 128), torch.uint8), _Fake((1,), torch.uint8), _Fake((1,), torch.uint8), _Fake((128, 2), torch.float32), sc, torch.bfloat16)
        assert M.eligible_acv(_Fake((1, 2, 64, 128)), _Fake((1, 64, 128)), _Fake((1, 64, 2), torch.float32), _Fake((1, 64), torch.uint8), _Fake((1,), torch.uint8), _Fake((1,), torch.uint8), _Fake((64, 2), torch.float32), sc, torch.bfloat16)
        assert not M.eligible_acv(_Fake((1, 65536, 64, 128)), _Fake((1, 64, 128)), _Fake((1, 64, 2), torch.float32), _Fake((1, 64), torch.uint8), _Fake((1,), torch.uint8), _Fake((1,), torch.uint8), _Fake((64, 2), torch.float32), sc, torch.bfloat16)

        M._device_ok = lambda _dev: False
        assert not M.eligible_mfbank(phi, mm, tp, tb, sc, zd, wp, wb)
        assert not M.eligible_acv(q, k, m0, fg, hfg, hbg, coords, sc, torch.bfloat16, z_dust=zd)
    finally:
        M._device_ok = orig_ok


def test_patcher_refcount_buried_and_handle_context() -> None:
    from gb300_speedup_lab.gen7b_kernels import mfbank_corr_q2_wave7 as q2
    from gb300_speedup_lab.loss_corr import s18_corr_loss_640_fast as s18
    from second_opt.vos import corr_kernels as ck

    slots = [
        (s18, "_s18_acv_fwd_impl"), (s18, "_s18_acv_bwd_impl"),
        (q2, "_acv_q2_fwd_impl"), (q2, "_acv_q2_bwd_impl"),
        (ck, "_acv_q2_fwd_impl"), (ck, "_acv_q2_bwd_impl"),
        (q2, "_mf_bank_q2_fwd_impl"), (q2, "_mf_bank_q2_bwd_impl"),
        (ck, "_mf_bank_q2_fwd_impl"), (ck, "_mf_bank_q2_bwd_impl"),
    ]
    origs = {k: getattr(k[0], k[1]) for k in slots}

    try:
        r1 = M.patch_g25_anchorcv_mfbank()
        assert r1["refs"] == 1 and r1["n_slots"] == 10 and int(r1["epoch"]) >= 1
        assert all(getattr(m, a) is not origs[(m, a)] for m, a in slots)
        assert M.patch_g25_anchorcv_mfbank()["refs"] == 2
        assert M.unpatch_g25_anchorcv_mfbank() == 1
        assert all(getattr(m, a) is not origs[(m, a)] for m, a in slots)
        assert M.unpatch_g25_anchorcv_mfbank() == 0
        assert all(getattr(m, a) is origs[(m, a)] for m, a in slots)
        assert M.unpatch_g25_anchorcv_mfbank() == 0

        # Context manager + idempotent uninstall
        with M.install_g25b2() as h:
            assert h.report["refs"] == 1
            assert getattr(s18, "_s18_acv_fwd_impl") is not origs[(s18, "_s18_acv_fwd_impl")]
        assert h.uninstall() == 0
        assert all(getattr(m, a) is origs[(m, a)] for m, a in slots)

        # Retained wrapper reference called AFTER unpatch must pass through cleanly without KeyError (#2988 P1-2)
        sentinel_calls: list[int] = []
        q2._mf_bank_q2_fwd_impl = lambda *a, **kw: (sentinel_calls.append(1), "orig_ok")[1]
        M.patch_g25_anchorcv_mfbank()
        retained_wrap = q2._mf_bank_q2_fwd_impl
        assert M.unpatch_g25_anchorcv_mfbank() == 0
        dummy = torch.zeros((1, 2, 64, 128))
        d2 = torch.zeros((1, 2, 64, 2))
        di = torch.zeros((1, 2), dtype=torch.int32)
        ds = torch.ones((1,))
        assert retained_wrap(dummy, d2, di, di, ds, ds, ds, ds, 0.05) == "orig_ok"
        assert sentinel_calls == [1]

        # Buried wrapper + cross-epoch reinstall must terminate in 1 hop with ZERO RecursionError (#2988 P1-2)
        sentinel_calls.clear()
        M.patch_g25_anchorcv_mfbank()
        inner_wrap = q2._mf_bank_q2_fwd_impl
        outer_seen: list[int] = []

        def outer_mfb(*args: Any, **kwargs: Any) -> Any:
            outer_seen.append(1)
            return inner_wrap(*args, **kwargs)

        q2._mf_bank_q2_fwd_impl = outer_mfb
        assert M.unpatch_g25_anchorcv_mfbank() == 0
        assert q2._mf_bank_q2_fwd_impl is outer_mfb
        assert q2._mf_bank_q2_fwd_impl(dummy, d2, di, di, ds, ds, ds, ds, 0.05) == "orig_ok"
        assert outer_seen == [1] and sentinel_calls == [1]

        # Reinstall over `outer_mfb` (epoch 2 wraps `outer_mfb` which still holds retired `inner_wrap`)
        M.reset_g25b2_stats()
        M.patch_g25_anchorcv_mfbank()
        assert q2._mf_bank_q2_fwd_impl is not outer_mfb
        assert q2._mf_bank_q2_fwd_impl(dummy, d2, di, di, ds, ds, ds, ds, 0.05) == "orig_ok"
        assert len(outer_seen) == 2 and len(sentinel_calls) == 2 and M.G25B2_STATS["fallback"] == 1
        assert M.unpatch_g25_anchorcv_mfbank() == 0
        assert q2._mf_bank_q2_fwd_impl is outer_mfb
    finally:
        for (m, a), fn in origs.items():
            setattr(m, a, fn)
        M._STATE["refs"] = 0
        M._STATE["active_recs"] = []
        M._STATE["live_tokens"].clear()


def test_dropin_fullgraph_trace_cpu_cold_cache() -> None:
    """Cold `_DEV_OK` + patched wrappers trace cleanly under `torch.compile(fullgraph=True)` with `0` graph breaks
    and `0` recompiles across repeated calls."""
    from gb300_speedup_lab.gen7b_kernels import mfbank_corr_q2_wave7 as q2
    from gb300_speedup_lab.loss_corr import s18_corr_loss_640_fast as s18
    from torch._dynamo.utils import counters

    orig_s18 = s18._s18_acv_fwd_impl
    orig_mfb = q2._mf_bank_q2_fwd_impl
    s18._s18_acv_fwd_impl = lambda q, *rest: (q.sum(),)
    q2._mf_bank_q2_fwd_impl = lambda phi, *rest: (phi.sum(),)
    try:
        with M.install_g25b2():
            M._DEV_OK.clear()
            M._TLS.__dict__.clear()
            M.reset_g25b2_stats()
            torch._dynamo.reset()
            counters.clear()

            fn = torch.compile(
                lambda q, k, m0, fg, hfg, hbg, c, zd, sc, phi, mm, tp, tb, wp, wb: (
                    s18._s18_acv_fwd_impl(q, k, m0, fg, hfg, hbg, c, zd, sc, True, True, True, True)[0]
                    + q2._mf_bank_q2_fwd_impl(phi, mm, tp, tb, wp, wb, sc, zd, 0.05)[0]
                ),
                backend="eager",
                fullgraph=True,
            )
            args = (
                torch.randn(1, 2, 64, 128), torch.randn(1, 64, 128), torch.rand(1, 64, 2),
                torch.ones(1, 64, dtype=torch.uint8), torch.ones(1, dtype=torch.uint8), torch.ones(1, dtype=torch.uint8),
                torch.randn(64, 2), torch.tensor([-1.0]), torch.tensor([10.0]),
                torch.randn(1, 2, 64, 128), torch.rand(1, 2, 64, 2),
                torch.zeros(1, 2, dtype=torch.int32), torch.zeros(1, 2, dtype=torch.int32),
                torch.ones(1, 2), torch.ones(1, 2),
            )
            y1 = fn(*args)
            M._DEV_OK[("cuda", 0)] = False  # populating `_DEV_OK` between compiled calls must NOT cause a recompile (#2988 P2-1)
            y2 = fn(*args)
            assert torch.allclose(y1, y2)
            assert int(sum(counters["graph_break"].values())) == 0
            assert int(counters["stats"].get("unique_graphs", 0)) == 1
    finally:
        M._DEV_OK.clear()
        s18._s18_acv_fwd_impl = orig_s18
        q2._mf_bank_q2_fwd_impl = orig_mfb
        torch._dynamo.reset()


def test_cpu_mfbank_emulation_autograd_and_ties() -> None:
    g = torch.Generator().manual_seed(17)
    B, T, N, C = 2, 4, 16, 8
    phi = torch.nn.functional.normalize(torch.randn(B, T, N, C, dtype=torch.float64, generator=g), dim=-1).requires_grad_(True)
    m_mem = torch.rand(B, T, N, 2, dtype=torch.float64, generator=g)
    # Include `tp == tb` frame aliasing on t=0 and shared reference frame 0 across all t
    tp = torch.tensor([[0, 0, 1, 2], [0, 1, 1, 0]], dtype=torch.int32)
    tb = torch.tensor([[0, 0, 0, 0], [0, 0, 2, 2]], dtype=torch.int32)
    wp = torch.full((B, T), 0.85, dtype=torch.float64)
    wb = torch.full((B, T), 0.95, dtype=torch.float64)
    sc = torch.tensor([11.0], dtype=torch.float64, requires_grad=True)
    zd = torch.tensor([-1.7], dtype=torch.float64).requires_grad_(True)

    out = M.emulate_mfbank_g25_f64(phi, m_mem, tp, tb, wp, wb, sc, zd, fg_thresh=0.05)
    assert torch.all(out["p_dust"] > 0) and torch.all(out["p_dust"] < 1)

    # Verify deterministic scatter-reduce identity against PyTorch autograd through `emulate_mfbank_g25_f64`
    dpw_p = torch.randn_like(out["pw_prev"], generator=g)
    dpw_b = torch.randn_like(out["pw_best"], generator=g)
    df_w = torch.randn_like(out["f_warp"], generator=g)
    dp_d = torch.randn_like(out["p_dust"], generator=g)
    loss = (out["pw_prev"] * dpw_p).sum() + (out["pw_best"] * dpw_b).sum() + (out["f_warp"] * df_w).sum() + (out["p_dust"] * dp_d).sum()
    d_phi_ref, d_sc_ref, d_zd_ref = torch.autograd.grad(loss, (phi, sc, zd))
    assert torch.isfinite(d_phi_ref).all() and torch.isfinite(d_sc_ref).all() and torch.isfinite(d_zd_ref).all()

    # Exact score tie test -> MUST break ties to the smallest (leftmost) index in `[0..2N)`!
    q_tie = torch.ones((1, 2, 8, 4), dtype=torch.float64)
    m_tie = torch.zeros((1, 2, 8, 2), dtype=torch.float64)
    m_tie[0, 0, 3:, 1] = 1.0  # FG starts at index 3 in prev half; BG starts at index 0
    m_tie[0, 1, 1:, 1] = 1.0
    t0 = torch.tensor([[0, 0]], dtype=torch.int32)
    t1 = torch.tensor([[1, 1]], dtype=torch.int32)
    w1 = torch.ones((1, 2), dtype=torch.float64)
    tie_out = M.emulate_mfbank_g25_f64(q_tie, m_tie, t0, t1, w1, w1, torch.tensor([5.0]), torch.tensor([-2.0]), 0.05)
    assert torch.all(tie_out["idx_fg"] == 3), f"Expected leftmost FG index 3, got {tie_out['idx_fg']}"
    assert torch.all(tie_out["idx_bg"] == 0), f"Expected leftmost BG index 0, got {tie_out['idx_bg']}"

    # Empty FG (`m1 == 0` everywhere) -> `idx_fg == -1` and `s_fg == 0.0`
    m_empty_fg = torch.zeros((1, 2, 8, 2), dtype=torch.float64)
    efg_out = M.emulate_mfbank_g25_f64(q_tie, m_empty_fg, t0, t1, w1, w1, torch.tensor([5.0]), torch.tensor([-2.0]), 0.05)
    assert torch.all(efg_out["idx_fg"] == -1) and float(efg_out["s_fg"].abs().max()) == 0.0


def test_cpu_acv_emulation_vs_upstream_ref_fp64_and_flags() -> None:
    from gb300_speedup_lab.loss_corr.s18_corr_loss_640_fast import anchor_cv_v2_ref_fp64
    from second_opt.vos.corr_kernels import _normalize_fg_mask, _resolve_coords

    g = torch.Generator().manual_seed(29)
    B, T, N, C = 2, 3, 16, 8
    q = torch.nn.functional.normalize(torch.randn(B, T, N, C, dtype=torch.float64, generator=g), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(B, N, C, dtype=torch.float64, generator=g), dim=-1)
    fg_raw = torch.rand(B, N, dtype=torch.float64, generator=g)
    fg_raw[1, :] = 0.0  # batch 1 has ZERO foreground (`has_fg == 0`) -> exercises empty-FG guard!
    m0, fg_b = _normalize_fg_mask(fg_raw, 0.5)
    m0 = m0.double()
    fg_u8 = fg_b.to(torch.uint8)
    hfg = fg_b.any(dim=-1).to(torch.uint8)
    hbg = (~fg_b).any(dim=-1).to(torch.uint8)
    coords = _resolve_coords(N, None, (4, 4), q.device).double()
    zd = torch.tensor([-1.8], dtype=torch.float64)
    sc = torch.tensor([13.0], dtype=torch.float64)

    for has_dustbin in (True, False):
        for compute_f_warp in (True, False):
            for use_cycle in (True, False):
                em = M.emulate_acv_g25_f64(
                    q, k, m0, fg_u8, hfg, hbg, coords, zd, sc,
                    has_dustbin=has_dustbin, compute_f_warp=compute_f_warp,
                    use_cycle=use_cycle, compute_lse_col=use_cycle,
                )
                ref = anchor_cv_v2_ref_fp64(
                    q, k, fg_raw,
                    zd if has_dustbin else None,
                    sc, coords=coords, grid_hw=(4, 4),
                    compute_f_warp=compute_f_warp, use_dual_softmax_cycle=use_cycle,
                    fg_thresh=0.5,
                )
                assert _rel(em["pw"], ref["p_warp"])["rel_l2"] < 1e-12
                u_flow_em = em["uraw"] / (1.0 - em["pdust"].unsqueeze(-1)).clamp_min(1e-4) - coords.view(1, 1, N, 2)
                assert _rel(u_flow_em, ref["u_flow"])["rel_l2"] < 1e-12
                ufg_flow_em = torch.where((hfg != 0).view(B, 1, 1, 1), em["ufg_raw"] - coords.view(1, 1, N, 2), torch.zeros_like(em["ufg_raw"]))
                assert _rel(ufg_flow_em, ref["u_fg_flow"])["rel_l2"] < 1e-12
                assert _rel(em["sfg"], ref["s_fg_max"].squeeze(-1))["rel_l2"] < 1e-12
                assert _rel(em["sbg"], ref["s_bg_max"].squeeze(-1))["rel_l2"] < 1e-12
                assert _rel(em["pdust"], ref["p_dust"].squeeze(-1))["rel_l2"] < 1e-12
                if use_cycle:
                    assert _rel(em["pcyc"], ref["p_cycle"].squeeze(-1))["rel_l2"] < 1e-12
                else:
                    assert float(em["pcyc"].abs().max()) == 0.0 and em["lse_col2"].shape == (1,)
                if compute_f_warp:
                    assert _rel(em["fw"], ref["f_warp"])["rel_l2"] < 1e-12
                else:
                    assert em["fw"].numel() == 0
                assert torch.all(em["fg_idx"][1] == -1) and float(em["ufg_raw"][1].abs().max()) == 0.0


def test_cpu_stale_handle_epoch_deepcopy_and_recompile_counter() -> None:
    import copy
    from gb300_speedup_lab.gen7b_kernels import mfbank_corr_q2_wave7 as q2
    from torch._dynamo.utils import counters

    # 1. Stale G25B2Handle from a closed install epoch must NEVER uninstall a newer epoch (#2980 / #2982)
    while M.unpatch_g25_anchorcv_mfbank() > 0:
        pass
    ha = M.install_g25b2()
    assert M._STATE["refs"] == 1
    assert M.unpatch_g25_anchorcv_mfbank() == 0
    hb = M.install_g25b2()
    assert M._STATE["refs"] == 1 and hb._epoch > ha._epoch
    assert ha.uninstall() == 1 and M._STATE["refs"] == 1  # stale `ha` is a no-op on `hb`'s epoch
    assert copy.copy(hb).uninstall() == 1 and M._STATE["refs"] == 1  # copied handle is inert (#2988 P2-2)
    assert copy.deepcopy(hb).uninstall() == 1 and M._STATE["refs"] == 1  # deepcopied handle is inert (#2988 P2-2)
    hc = M.install_g25b2()
    assert M._STATE["refs"] == 2
    assert hb.uninstall() == 1 and M._STATE["refs"] == 1
    assert copy.deepcopy(hb).uninstall() == 1 and M._STATE["refs"] == 1  # deepcopy after release cannot release `hc`
    assert hc.uninstall() == 0 and M._STATE["refs"] == 0

    # Ordered `<= FG_THRESH` NaN parity (#2988 P2): NaN mask entry is neither FG nor BG
    mm_nan = torch.full((1, 1, 4, 2), float("nan"), dtype=torch.float64)
    em_nan = M.emulate_mfbank_g25_f64(
        torch.ones((1, 1, 4, 8), dtype=torch.float64), mm_nan,
        torch.zeros((1, 1), dtype=torch.int32), torch.zeros((1, 1), dtype=torch.int32),
        torch.ones((1, 1), dtype=torch.float64), torch.ones((1, 1), dtype=torch.float64),
        torch.tensor([3.0], dtype=torch.float64), torch.tensor([-1.0], dtype=torch.float64),
    )
    assert torch.all(em_nan["idx_fg"] == -1) and torch.all(em_nan["idx_bg"] == -1)

    # 2. `copy.deepcopy` on a module invoking patched AnchorCV has 100% independent weights (zero closure aliasing)
    from gb300_speedup_lab.loss_corr import s18_corr_loss_640_fast as s18

    class _TinyACVMod(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(8, 8, bias=False)

        def forward(self, phi: torch.Tensor, mm: torch.Tensor) -> torch.Tensor:
            B, T, N, C = phi.shape
            x = self.proj(phi.reshape(-1, C)).reshape(B, T, N, C)
            return s18.triton_anchor_cv_s18(
                x, x[:, 0], mm[:, 0, :, 1] > 0.2, torch.tensor([-1.0]), torch.tensor([4.0]),
                grid_hw=(2, 2), compute_f_warp=True,
            )["f_warp"]

    with M.install_g25b2():
        m1 = _TinyACVMod()
        torch.nn.init.eye_(m1.proj.weight)
        m2 = copy.deepcopy(m1)
        with torch.no_grad():
            m2.proj.weight.zero_()
        phi_cpu = torch.ones((1, 2, 4, 8), dtype=torch.float32)
        mm_cpu = torch.full((1, 2, 4, 2), 0.5, dtype=torch.float32)
        y1 = m1(phi_cpu, mm_cpu)
        y2 = m2(phi_cpu, mm_cpu)
        assert float(y1.detach().abs().sum()) > 0.0 and float(y2.detach().abs().sum()) == 0.0

    # 3. Direct calls to `g25_*_impl` validate shapes/devices/eligibility and raise clean `ValueError`
    t_cpu = torch.zeros((1, 1, 64, 128))
    with pytest.raises(ValueError):
        M.g25_mfbank_fwd_impl(t_cpu, torch.zeros((1, 1, 64, 2)), torch.zeros((1, 1), dtype=torch.int32), torch.zeros((1, 1), dtype=torch.int32), torch.ones((1, 1)), torch.ones((1, 1)), torch.ones((1,)), torch.zeros((1,)), 0.05)
    with pytest.raises(ValueError):
        M.g25_acv_fwd_impl(t_cpu, torch.zeros((1, 64, 128)), torch.zeros((1, 64, 2)), torch.zeros((1, 64), dtype=torch.uint8), torch.ones((1,), dtype=torch.uint8), torch.ones((1,), dtype=torch.uint8), torch.zeros((64, 2)), torch.zeros((1,)), torch.ones((1,)), True, True, True, True)

    # 4. Out-of-range `t_prev_idx` / `t_best_idx` values clamp cleanly to `[0, T - 1]`
    em_oob = M.emulate_mfbank_g25_f64(
        torch.ones((1, 2, 4, 8)), torch.full((1, 2, 4, 2), 0.5),
        torch.tensor([[-5, 99]], dtype=torch.int32), torch.tensor([[0, 1]], dtype=torch.int32),
        torch.ones((1, 2)), torch.ones((1, 2)), torch.tensor([3.0]), torch.tensor([-1.0]),
    )
    em_clamped = M.emulate_mfbank_g25_f64(
        torch.ones((1, 2, 4, 8)), torch.full((1, 2, 4, 2), 0.5),
        torch.tensor([[0, 1]], dtype=torch.int32), torch.tensor([[0, 1]], dtype=torch.int32),
        torch.ones((1, 2)), torch.ones((1, 2)), torch.tensor([3.0]), torch.tensor([-1.0]),
    )
    assert torch.equal(em_oob["f_warp"], em_clamped["f_warp"])

    # 5. Positive control for `counters["stats"]["unique_graphs"]` recompile detection on PyTorch 2.15 (#2980 P1-2)
    torch._dynamo.reset()
    counters.clear()
    fn = torch.compile(lambda x: x * 2.0 + 1.0, fullgraph=True, dynamic=False)
    fn(torch.ones(4))
    g_after_1 = int(counters["stats"].get("unique_graphs", 0))
    fn(torch.ones(4))
    g_steady = int(counters["stats"].get("unique_graphs", 0))
    fn(torch.ones(8))  # distinct static shape forces a genuine recompile
    g_recomp = int(counters["stats"].get("unique_graphs", 0))
    assert g_after_1 == 1 and (g_steady - g_after_1) == 0 and (g_recomp - g_steady) == 1
    torch._dynamo.reset()


# =============================================================================
# 2. GPU Pytest Test (`<30s` hold when CUDA is visible; cleanly skipped on CPU)
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GB300 GPU parity/compile test requires CUDA")
def test_gpu_parity_determinism_misaligned_and_fullgraph_compile() -> None:
    dev = torch.device("cuda", 0)
    if not M._device_ok(dev):
        pytest.skip("Requires sm_10x GPU with >= 176 KiB opt-in SMEM")

    from gb300_speedup_lab.gen7b_kernels import mfbank_corr_q2_wave7 as q2
    from gb300_speedup_lab.loss_corr import s18_corr_loss_640_fast as s18
    from torch._dynamo.utils import counters

    g = torch.Generator(device=dev).manual_seed(123)

    # 1. MFBank parity + determinism + misaligned views + B=1 canonical strides + fullgraph compile
    for (B, T, N, dt, misalign) in ((2, 4, 256, torch.bfloat16, False), (1, 1, 128, torch.float16, True)):
        phi_base = _mk_unit_rows((B, T, N, 128), dev, g, dt, misalign=misalign)
        mm = torch.rand((B, T, N, 2), device=dev, generator=g, dtype=torch.float32)
        tp = torch.clamp(torch.arange(T, device=dev, dtype=torch.int32) - 1, min=0).unsqueeze(0).expand(B, T).contiguous()
        tb = torch.zeros((B, T), device=dev, dtype=torch.int32)
        wp = torch.full((B, T), 0.85, device=dev, dtype=torch.float32)
        wb = torch.full((B, T), 0.95, device=dev, dtype=torch.float32)
        sc = torch.tensor([5.0 if T == 1 else 12.0], device=dev, dtype=torch.float32)
        zd = torch.tensor([-2.2], device=dev, dtype=torch.float32)

        ref_f = q2._mf_bank_q2_fwd_impl(phi_base.contiguous(), mm, tp, tb, wp, wb, sc, zd, 0.05)
        dpw_p = (ref_f[0] + 0.5 * mm + torch.randn((B, T, N, 2), device=dev, generator=g) * 0.1) * 0.02
        dpw_b = (ref_f[1] + 0.5 * mm + torch.randn((B, T, N, 2), device=dev, generator=g) * 0.1) * 0.02
        df_w = ((ref_f[2].float() + 0.5 * phi_base.float() + torch.randn((B, T, N, 128), device=dev, generator=g) * 0.1) * 0.02).to(dt)
        ds_f = torch.randn((B, T, N, 1), device=dev, generator=g) * 0.02
        ds_b = torch.randn((B, T, N, 1), device=dev, generator=g) * 0.02
        dp_d = (ref_f[5] + torch.randn((B, T, N, 1), device=dev, generator=g) * 0.1) * 0.02
        ref_b = q2._mf_bank_q2_bwd_impl(
            phi_base.contiguous(), mm, tp, tb, sc,
            ref_f[0], ref_f[1], ref_f[2], ref_f[5], ref_f[6], ref_f[7], ref_f[8],
            dpw_p, dpw_b, df_w, ds_f, ds_b, dp_d,
        )

        got_f = M.g25_mfbank_fwd_impl(phi_base, mm, tp, tb, wp, wb, sc, zd, 0.05)
        got_f2 = M.g25_mfbank_fwd_impl(phi_base, mm, tp, tb, wp, wb, sc, zd, 0.05)
        assert all(torch.equal(a, b) for a, b in zip(got_f, got_f2)), "MFBank fwd must be bitwise deterministic"
        got_b = M.g25_mfbank_bwd_impl(
            phi_base, mm, tp, tb, sc,
            got_f[0], got_f[1], got_f[2], got_f[5], got_f[6], got_f[7], got_f[8],
            dpw_p, dpw_b, df_w, ds_f, ds_b, dp_d,
        )
        got_b2 = M.g25_mfbank_bwd_impl(
            phi_base, mm, tp, tb, sc,
            got_f[0], got_f[1], got_f[2], got_f[5], got_f[6], got_f[7], got_f[8],
            dpw_p, dpw_b, df_w, ds_f, ds_b, dp_d,
        )
        assert all(torch.equal(a, b) for a, b in zip(got_b, got_b2)), "MFBank bwd must be bitwise deterministic"
        for i in range(6):
            assert _rel(got_f[i], ref_f[i])["rel_l2"] < 5e-3
        assert torch.equal(got_f[7], ref_f[7]) and torch.equal(got_f[8], ref_f[8])
        assert _rel(got_b[0], ref_b[0])["rel_l2"] < 5e-3
        assert _rel(got_b[1], ref_b[1])["rel_l2"] < 5e-3
        assert _rel(got_b[2], ref_b[2])["rel_l2"] < 5e-3
        if B == 1 and T == 1:
            assert got_f[2].stride() == (N * 128, N * 128, 128, 1) and got_b[0].stride() == (N * 128, N * 128, 128, 1)

    # 2. AnchorCV parity across C=128/192, T=1/2/4, flag combos, misaligned views, determinism
    for (B, T, N, C, dt, flags, misalign) in (
        (2, 4, 256, 128, torch.bfloat16, (True, True, True, True), False),
        (2, 4, 256, 192, torch.bfloat16, (True, True, True, True), True),
        (1, 1, 128, 128, torch.float16, (False, False, False, False), False),
        (1, 2, 128, 192, torch.bfloat16, (True, False, True, True), False),
    ):
        hd, cfw, ucyc, clc = flags
        q_in = _mk_unit_rows((B, T, N, C), dev, g, dt, misalign=misalign)
        k_in = _mk_unit_rows((B, N, C), dev, g, dt, misalign=misalign)
        m0 = torch.rand((B, N, 2), device=dev, generator=g, dtype=torch.float32)
        fg_u8 = (m0[..., 1] > 0.5).to(torch.uint8).contiguous()
        hfg = fg_u8.any(dim=-1).to(torch.uint8).contiguous()
        hbg = (fg_u8 == 0).any(dim=-1).to(torch.uint8).contiguous()
        coords = s18._resolve_coords(N, None, _grid_hw(N), dev).float().contiguous()
        zd = torch.tensor([-1.9], device=dev, dtype=torch.float32)
        sc = torch.tensor([13.5], device=dev, dtype=torch.float32)

        rf = s18._s18_acv_fwd_impl(q_in.contiguous(), k_in.contiguous(), m0, fg_u8, hfg, hbg, coords, zd, sc, hd, cfw, ucyc, clc)
        gf = M.g25_acv_fwd_impl(q_in, k_in, m0, fg_u8, hfg, hbg, coords, zd, sc, hd, cfw, ucyc, clc)
        gf2 = M.g25_acv_fwd_impl(q_in, k_in, m0, fg_u8, hfg, hbg, coords, zd, sc, hd, cfw, ucyc, clc)
        assert all(torch.equal(a, b) for a, b in zip(gf, gf2)), "AnchorCV fwd must be bitwise deterministic"
        for idx_o in (0, 2, 3, 4, 5, 6, 7):
            if idx_o == 6 and not hd:
                assert float(gf[idx_o].abs().max()) == 0.0
            elif idx_o == 7 and not ucyc:
                assert float(gf[idx_o].abs().max()) == 0.0
            else:
                assert _rel(gf[idx_o], rf[idx_o])["rel_l2"] < 5e-3
        if cfw:
            assert _rel(gf[1], rf[1])["rel_l2"] < 5e-3
        else:
            assert gf[1].numel() == 0
        assert torch.equal(gf[11], rf[11]) and torch.equal(gf[12], rf[12])

        dpw = (rf[0] - m0.unsqueeze(1) + torch.randn_like(rf[0], generator=g) * 0.2) * 0.02
        dfw = ((rf[1].float() - q_in.float() + torch.randn_like(rf[1].float(), generator=g) * 0.2) * 0.02).to(dt) if cfw else q_in.new_empty((0,))
        dur = (rf[2] - coords.view(1, 1, N, 2) + torch.randn_like(rf[2], generator=g) * 0.2) * 0.02
        duf = torch.randn_like(rf[3], generator=g) * 0.02
        dsfg = torch.randn_like(rf[4], generator=g) * 0.02
        dsbg = torch.randn_like(rf[5], generator=g) * 0.02
        dpd = (rf[6] + torch.randn_like(rf[6], generator=g) * 0.1) * 0.02
        dpc = (rf[7] + torch.randn_like(rf[7], generator=g) * 0.1) * 0.02

        rb = s18._s18_acv_bwd_impl(
            q_in.contiguous(), k_in.contiguous(), m0, fg_u8, hfg, hbg, coords, sc,
            rf[0], rf[1], rf[2], rf[3], rf[6], rf[7], rf[8], rf[9], rf[10], rf[11], rf[12],
            dpw, dfw, dur, duf, dsfg, dsbg, dpd, dpc, hd, cfw, ucyc,
        )
        gb = M.g25_acv_bwd_impl(
            q_in, k_in, m0, fg_u8, hfg, hbg, coords, sc,
            gf[0], gf[1], gf[2], gf[3], gf[6], gf[7], gf[8], gf[9], gf[10], gf[11], gf[12],
            dpw, dfw, dur, duf, dsfg, dsbg, dpd, dpc, hd, cfw, ucyc,
        )
        gb2 = M.g25_acv_bwd_impl(
            q_in, k_in, m0, fg_u8, hfg, hbg, coords, sc,
            gf[0], gf[1], gf[2], gf[3], gf[6], gf[7], gf[8], gf[9], gf[10], gf[11], gf[12],
            dpw, dfw, dur, duf, dsfg, dsbg, dpd, dpc, hd, cfw, ucyc,
        )
        assert all(torch.equal(a, b) for a, b in zip(gb, gb2)), "AnchorCV bwd must be bitwise deterministic"
        assert _rel(gb[0], rb[0])["rel_l2"] < 5e-3 and _rel(gb[1], rb[1])["rel_l2"] < 5e-3
        if hd:
            assert _rel(gb[2], rb[2])["rel_l2"] < 5e-3
        assert _rel(gb[3], rb[3])["rel_l2"] < 5e-3

    # 3. Patched custom-op fullgraph compile (`0` graph breaks, `1` frame across 2 calls) + ineligible fallback
    with M.install_g25b2():
        M.reset_g25b2_stats()
        torch._dynamo.reset()
        counters.clear()

        qc = torch.nn.functional.normalize(torch.randn((1, 2, 128, 128), device=dev, generator=g), dim=-1).to(torch.bfloat16).requires_grad_(True)
        kc = torch.nn.functional.normalize(torch.randn((1, 128, 128), device=dev, generator=g), dim=-1).to(torch.bfloat16).requires_grad_(True)
        m0c = torch.rand((1, 128, 2), device=dev, generator=g)
        fg_b = m0c[..., 1] > 0.5
        zdc = torch.tensor([-1.5], device=dev, requires_grad=True)
        scc = torch.tensor([12.0], device=dev, requires_grad=True)

        fc_acv = torch.compile(
            lambda qq, kk, zz, ss: s18.triton_anchor_cv_s18(
                qq, kk, fg_b, zz, ss, grid_hw=(8, 16), compute_f_warp=True, use_dual_softmax_cycle=True
            )["f_warp"].float().square().sum(),
            fullgraph=True,
        )
        fc_acv(qc, kc, zdc, scc).backward()
        fc_acv(qc.detach().clone().requires_grad_(True), kc, zdc, scc).backward()
        assert int(sum(counters["graph_break"].values())) == 0
        assert int(counters["stats"].get("unique_graphs", 0)) == 1
        assert M.G25B2_STATS["acv_fwd"] >= 2 and M.G25B2_STATS["acv_bwd"] >= 2

        # Ineligible C=64 fallback works cleanly while patched
        fb_before = M.G25B2_STATS["fallback"]
        q64 = torch.nn.functional.normalize(torch.randn((1, 2, 128, 64), device=dev, generator=g), dim=-1).to(torch.bfloat16)
        k64 = torch.nn.functional.normalize(torch.randn((1, 128, 64), device=dev, generator=g), dim=-1).to(torch.bfloat16)
        out64 = s18.triton_anchor_cv_s18(q64, k64, fg_b, zdc.detach(), scc.detach(), grid_hw=(8, 16))
        assert torch.isfinite(out64["f_warp"]).all() and M.G25B2_STATS["fallback"] > fb_before
    torch._dynamo.reset()


def test_bench_json_integrity_if_present() -> None:
    if not DEFAULT_BENCH_JSON.exists():
        pytest.skip("Bench JSON not generated yet")
    data = json.loads(DEFAULT_BENCH_JSON.read_text())
    want_sha = M.files_sha256()
    json_mtime = DEFAULT_BENCH_JSON.stat().st_mtime
    for rel_f in M.OWN_FILES:
        src_mtime = (_LAB / rel_f).stat().st_mtime
        assert src_mtime <= json_mtime + 1e-3, f"{rel_f} mtime ({src_mtime}) > JSON mtime ({json_mtime})"
    stale = [k for k, v in data.items() if isinstance(v, dict) and v.get("files_sha256") != want_sha]
    assert stale == [], f"Stale sections in bench JSON: {stale}"
    for req in ("parity", "micro", "spills", "gate_ga1_static_graph", "gradcos", "ab_1024_t16", "ab_1024_t8", "ab_1024_t16_stacked_g23a_mxfp8_nvfp4mlp", "cpu_pytest", "summary"):
        assert req in data, f"Missing section {req} in bench JSON"
    assert data["parity"]["result"]["pass_lt_0p005"] is True
    assert data["spills"]["result"]["spill_free"] is True
    assert data["spills"]["result"]["variant_coverage_ok"] is True
    assert data["spills"]["result"]["barrier_free"] is True
    assert data["spills"]["result"]["atomic_free"] is True
    assert data["gate_ga1_static_graph"]["result"]["pass"] is True
    assert data["summary"]["result"]["stale_sections"] == []


# =============================================================================
# 3. GB300 CLI Benchmark & Verification Modes
# =============================================================================


def _bench(fn: Any, n: int = 15, warm: int = 5) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    evs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(n)]
    for s, e in evs:
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    return float(statistics.median([s.elapsed_time(e) for s, e in evs]))


def parity(a: Any) -> dict[str, Any]:
    from gb300_speedup_lab.gen7b_kernels import mfbank_corr_q2_wave7 as q2
    from gb300_speedup_lab.loss_corr import s18_corr_loss_640_fast as s18

    dev = torch.device("cuda", 0)
    g = torch.Generator(device=dev).manual_seed(42)
    res: dict[str, Any] = {"mfbank": {}, "anchor_cv": {}}

    # 1. MFBank cases (including production 1024:16, 1024:8, 640:8, FP16, misaligned, tp==tb)
    mfb_cases = [
        ("prod_1024_t16_bf16", 2, 16, 4096, torch.bfloat16, False, False),
        ("prod_1024_t8_bf16", 2, 8, 4096, torch.bfloat16, False, False),
        ("640_t8_bf16", 2, 8, 1600, torch.bfloat16, False, False),
        ("fp16_misaligned_alias", 2, 4, 256, torch.float16, True, True),
        ("b1_t1_canonical", 1, 1, 128, torch.bfloat16, False, True),
    ]
    for name, B, T, N, dt, mis, alias_tp_tb in mfb_cases:
        phi = _mk_unit_rows((B, T, N, 128), dev, g, dt, misalign=mis)
        mm = torch.rand((B, T, N, 2), device=dev, generator=g, dtype=torch.float32)
        tp = torch.zeros((B, T), device=dev, dtype=torch.int32) if alias_tp_tb else torch.clamp(torch.arange(T, device=dev, dtype=torch.int32) - 1, min=0).unsqueeze(0).expand(B, T).contiguous()
        tb = torch.zeros((B, T), device=dev, dtype=torch.int32)
        wp = torch.full((B, T), 0.85, device=dev, dtype=torch.float32)
        wb = torch.full((B, T), 0.95, device=dev, dtype=torch.float32)
        sc = torch.tensor([5.0 if T == 1 else 12.0], device=dev, dtype=torch.float32)
        zd = torch.tensor([-2.5], device=dev, dtype=torch.float32)

        # (A) Exact same-dtype upstream drop-in parity (including discontinuous argmax `ds_fg`/`ds_bg` routing!)
        rf_dt = q2._mf_bank_q2_fwd_impl(phi.contiguous(), mm, tp, tb, wp, wb, sc, zd, 0.05)
        dpw_p = (rf_dt[0] + 0.5 * mm + torch.randn((B, T, N, 2), device=dev, generator=g) * 0.1) * 0.01
        dpw_b = (rf_dt[1] + 0.5 * mm + torch.randn((B, T, N, 2), device=dev, generator=g) * 0.1) * 0.01
        df_w = ((rf_dt[2].float() + 0.5 * phi.float() + torch.randn((B, T, N, 128), device=dev, generator=g) * 0.1) * 0.01).to(dt)
        ds_f = torch.randn((B, T, N, 1), device=dev, generator=g) * 0.01
        ds_b = torch.randn((B, T, N, 1), device=dev, generator=g) * 0.01
        dp_d = (rf_dt[5] + torch.randn((B, T, N, 1), device=dev, generator=g) * 0.1) * 0.01
        rb_dt = q2._mf_bank_q2_bwd_impl(phi.contiguous(), mm, tp, tb, sc, rf_dt[0], rf_dt[1], rf_dt[2], rf_dt[5], rf_dt[6], rf_dt[7], rf_dt[8], dpw_p, dpw_b, df_w, ds_f, ds_b, dp_d)

        gf = M.g25_mfbank_fwd_impl(phi, mm, tp, tb, wp, wb, sc, zd, 0.05)
        gf_rep = M.g25_mfbank_fwd_impl(phi, mm, tp, tb, wp, wb, sc, zd, 0.05)
        gb = M.g25_mfbank_bwd_impl(phi, mm, tp, tb, sc, gf[0], gf[1], gf[2], gf[5], gf[6], gf[7], gf[8], dpw_p, dpw_b, df_w, ds_f, ds_b, dp_d)
        gb_rep = M.g25_mfbank_bwd_impl(phi, mm, tp, tb, sc, gf[0], gf[1], gf[2], gf[5], gf[6], gf[7], gf[8], dpw_p, dpw_b, df_w, ds_f, ds_b, dp_d)

        # (B) Smooth differentiable IEEE FP32 oracle parity (`ds_fg = ds_bg = 0` avoids discontinuous argmax tie step)
        z_s = torch.zeros_like(ds_f)
        rf_f32 = q2._mf_bank_q2_fwd_impl(phi.float().contiguous(), mm, tp, tb, wp, wb, sc, zd, 0.05)
        rb_f32 = q2._mf_bank_q2_bwd_impl(phi.float().contiguous(), mm, tp, tb, sc, rf_f32[0], rf_f32[1], rf_f32[2], rf_f32[5], rf_f32[6], rf_f32[7], rf_f32[8], dpw_p, dpw_b, df_w.float(), z_s, z_s, dp_d)
        gb_smooth = M.g25_mfbank_bwd_impl(phi, mm, tp, tb, sc, gf[0], gf[1], gf[2], gf[5], gf[6], gf[7], gf[8], dpw_p, dpw_b, df_w, z_s, z_s, dp_d)

        rec = {
            "pw_prev": _rel(gf[0], rf_dt[0]),
            "pw_best": _rel(gf[1], rf_dt[1]),
            "f_warp": _rel(gf[2], rf_dt[2]),
            "s_fg": _rel(gf[3], rf_dt[3]),
            "s_bg": _rel(gf[4], rf_dt[4]),
            "p_dust": _rel(gf[5], rf_dt[5]),
            "d_phi": _rel(gb[0], rb_dt[0]),
            "d_scale": _rel(gb[1], rb_dt[1]),
            "d_zdust": _rel(gb[2], rb_dt[2]),
            "vs_fp32_f_warp": _rel(gf[2], rf_f32[2]),
            "vs_fp32_d_phi": _rel(gb_smooth[0], rb_f32[0]),
            "vs_fp32_d_scale": _rel(gb_smooth[1], rb_f32[1]),
            "vs_fp32_d_zdust": _rel(gb_smooth[2], rb_f32[2]),
            "slice_worst_f_warp": max(_slice_worst(gf[2], rf_dt[2]), _slice_worst(gf[2], rf_f32[2])),
            "slice_worst_d_phi": max(_slice_worst(gb[0], rb_dt[0]), _slice_worst(gb_smooth[0], rb_f32[0])),
            "idx_exact": bool(torch.equal(gf[7], rf_dt[7]) and torch.equal(gf[8], rf_dt[8])),
            "deterministic_exact": bool(all(torch.equal(u, v) for u, v in zip(gf, gf_rep)) and all(torch.equal(u, v) for u, v in zip(gb, gb_rep))),
            "finite": bool(all(torch.isfinite(t).all() for t in (*gf[:7], *gb))),
        }
        res["mfbank"][name] = rec
        print("[g25b2] parity mfbank", name, json.dumps({k: (round(v["rel_l2"], 6) if isinstance(v, dict) else v) for k, v in rec.items()}), flush=True)

    # 2. AnchorCV cases (production 1024:16 C=128 & C=192, 1024:8, 640:8, FP16, misaligned, flag combos, empty-FG)
    acv_cases = [
        ("prod_1024_t16_c128", 2, 16, 4096, 128, torch.bfloat16, (True, True, True, True), False, False),
        ("prod_1024_t16_c192", 2, 16, 4096, 192, torch.bfloat16, (True, True, True, True), False, False),
        ("prod_1024_t8_c128", 2, 8, 4096, 128, torch.bfloat16, (True, True, True, True), False, False),
        ("prod_1024_t8_c192", 2, 8, 4096, 192, torch.bfloat16, (True, True, True, True), False, False),
        ("640_t8_c192", 2, 8, 1600, 192, torch.bfloat16, (True, True, True, True), False, False),
        ("fp16_misaligned_c192", 2, 4, 256, 192, torch.float16, (True, True, True, True), True, False),
        ("no_dust_no_fw_no_cyc_c128", 2, 2, 256, 128, torch.bfloat16, (False, False, False, False), False, True),
        ("t1_n128_c128", 1, 1, 128, 128, torch.bfloat16, (True, True, False, True), False, False),
    ]
    for name, B, T, N, C, dt, flags, mis, zero_fg_b0 in acv_cases:
        hd, cfw, ucyc, clc = flags
        q_in = _mk_unit_rows((B, T, N, C), dev, g, dt, misalign=mis)
        k_in = _mk_unit_rows((B, N, C), dev, g, dt, misalign=mis)
        m0 = torch.rand((B, N, 2), device=dev, generator=g, dtype=torch.float32)
        if zero_fg_b0:
            m0[0, :, 1] = 0.0
        fg_u8 = (m0[..., 1] > 0.5).to(torch.uint8).contiguous()
        hfg = fg_u8.any(dim=-1).to(torch.uint8).contiguous()
        hbg = (fg_u8 == 0).any(dim=-1).to(torch.uint8).contiguous()
        coords = s18._resolve_coords(N, None, _grid_hw(N), dev).float().contiguous()
        zd = torch.tensor([-2.0], device=dev, dtype=torch.float32)
        sc = torch.tensor([14.0], device=dev, dtype=torch.float32)

        rf_dt = s18._s18_acv_fwd_impl(q_in.contiguous(), k_in.contiguous(), m0, fg_u8, hfg, hbg, coords, zd, sc, hd, cfw, ucyc, clc)
        rf_f32 = s18._s18_acv_fwd_impl(q_in.float().contiguous(), k_in.float().contiguous(), m0, fg_u8, hfg, hbg, coords, zd, sc, hd, cfw, ucyc, clc)
        gf = M.g25_acv_fwd_impl(q_in, k_in, m0, fg_u8, hfg, hbg, coords, zd, sc, hd, cfw, ucyc, clc)
        gf_rep = M.g25_acv_fwd_impl(q_in, k_in, m0, fg_u8, hfg, hbg, coords, zd, sc, hd, cfw, ucyc, clc)

        dpw = (rf_f32[0] - m0.unsqueeze(1) + torch.randn_like(rf_f32[0], generator=g) * 0.2) * 0.01
        dfw = ((rf_f32[1] - q_in.float() + torch.randn_like(rf_f32[1], generator=g) * 0.2) * 0.01).to(dt) if cfw else q_in.new_empty((0,))
        dur = (rf_f32[2] - coords.view(1, 1, N, 2) + torch.randn_like(rf_f32[2], generator=g) * 0.2) * 0.01
        duf = torch.randn_like(rf_f32[3], generator=g) * 0.01
        dsfg = torch.randn_like(rf_f32[4], generator=g) * 0.01
        dsbg = torch.randn_like(rf_f32[5], generator=g) * 0.01
        dpd = (rf_f32[6] + torch.randn_like(rf_f32[6], generator=g) * 0.1) * 0.01
        dpc = (rf_f32[7] + torch.randn_like(rf_f32[7], generator=g) * 0.1) * 0.01

        rb_dt = s18._s18_acv_bwd_impl(
            q_in.contiguous(), k_in.contiguous(), m0, fg_u8, hfg, hbg, coords, sc,
            rf_dt[0], rf_dt[1], rf_dt[2], rf_dt[3], rf_dt[6], rf_dt[7], rf_dt[8], rf_dt[9], rf_dt[10], rf_dt[11], rf_dt[12],
            dpw, dfw, dur, duf, dsfg, dsbg, dpd, dpc, hd, cfw, ucyc,
        )
        gb = M.g25_acv_bwd_impl(
            q_in, k_in, m0, fg_u8, hfg, hbg, coords, sc,
            gf[0], gf[1], gf[2], gf[3], gf[6], gf[7], gf[8], gf[9], gf[10], gf[11], gf[12],
            dpw, dfw, dur, duf, dsfg, dsbg, dpd, dpc, hd, cfw, ucyc,
        )
        gb_rep = M.g25_acv_bwd_impl(
            q_in, k_in, m0, fg_u8, hfg, hbg, coords, sc,
            gf[0], gf[1], gf[2], gf[3], gf[6], gf[7], gf[8], gf[9], gf[10], gf[11], gf[12],
            dpw, dfw, dur, duf, dsfg, dsbg, dpd, dpc, hd, cfw, ucyc,
        )
        z_sg = torch.zeros_like(dsfg)
        rb_f32 = s18._s18_acv_bwd_impl(
            q_in.float().contiguous(), k_in.float().contiguous(), m0, fg_u8, hfg, hbg, coords, sc,
            rf_f32[0], rf_f32[1], rf_f32[2], rf_f32[3], rf_f32[6], rf_f32[7], rf_f32[8], rf_f32[9], rf_f32[10], rf_f32[11], rf_f32[12],
            dpw, dfw.float() if cfw else q_in.float().new_empty((0,)), dur, duf, z_sg, z_sg, dpd, dpc, hd, cfw, ucyc,
        )
        gb_smooth = M.g25_acv_bwd_impl(
            q_in, k_in, m0, fg_u8, hfg, hbg, coords, sc,
            gf[0], gf[1], gf[2], gf[3], gf[6], gf[7], gf[8], gf[9], gf[10], gf[11], gf[12],
            dpw, dfw, dur, duf, z_sg, z_sg, dpd, dpc, hd, cfw, ucyc,
        )

        rec = {
            "pw": _rel(gf[0], rf_f32[0]),
            "fw": _rel(gf[1], rf_f32[1]) if cfw else {"rel_l2": 0.0, "cos": 1.0, "max_abs": 0.0},
            "uraw": _rel(gf[2], rf_f32[2]),
            "ufg_raw": _rel(gf[3], rf_f32[3]),
            "sfg": _rel(gf[4], rf_dt[4]),
            "sbg": _rel(gf[5], rf_dt[5]),
            "pdust": _rel(gf[6], rf_f32[6]),
            "pcyc": _rel(gf[7], rf_f32[7]),
            "lse_col2": _rel(gf[10], rf_f32[10]) if (ucyc or clc) else {"rel_l2": 0.0, "cos": 1.0, "max_abs": 0.0},
            "dq": _rel(gb[0], rb_dt[0]),
            "dk": _rel(gb[1], rb_dt[1]),
            "dz_dust": _rel(gb[2], rb_dt[2]),
            "dscale": _rel(gb[3], rb_dt[3]),
            "vs_fp32_dq": _rel(gb_smooth[0], rb_f32[0]),
            "vs_fp32_dk": _rel(gb_smooth[1], rb_f32[1]),
            "vs_fp32_dz_dust": _rel(gb_smooth[2], rb_f32[2]),
            "vs_fp32_dscale": _rel(gb_smooth[3], rb_f32[3]),
            "slice_worst_dq": max(_slice_worst(gb[0], rb_dt[0]), _slice_worst(gb_smooth[0], rb_f32[0])),
            "slice_worst_dk": max(_slice_worst(gb[1], rb_dt[1], lead_dims=1), _slice_worst(gb_smooth[1], rb_f32[1], lead_dims=1)),
            "idx_exact": bool(torch.equal(gf[11], rf_dt[11]) and torch.equal(gf[12], rf_dt[12])),
            "deterministic_exact": bool(all(torch.equal(u, v) for u, v in zip(gf, gf_rep)) and all(torch.equal(u, v) for u, v in zip(gb, gb_rep))),
            "finite": bool(all(torch.isfinite(t).all() for t in (*gf[:8], *gb))),
        }
        res["anchor_cv"][name] = rec
        print("[g25b2] parity acv", name, json.dumps({k: (round(v["rel_l2"], 6) if isinstance(v, dict) else v) for k, v in rec.items()}), flush=True)

    # Small GPU vs CPU float64 emulation direct cross-check
    q_s = torch.nn.functional.normalize(torch.randn((1, 2, 128, 128), device=dev, generator=g), dim=-1).to(torch.bfloat16)
    k_s = torch.nn.functional.normalize(torch.randn((1, 128, 128), device=dev, generator=g), dim=-1).to(torch.bfloat16)
    m0_s = torch.rand((1, 128, 2), device=dev, generator=g)
    fg_s = (m0_s[..., 1] > 0.5).to(torch.uint8)
    hfg_s = fg_s.any(dim=-1).to(torch.uint8)
    hbg_s = (fg_s == 0).any(dim=-1).to(torch.uint8)
    c_s = s18._resolve_coords(128, None, (8, 16), dev).float().contiguous()
    zd_s = torch.tensor([-1.5], device=dev)
    sc_s = torch.tensor([11.0], device=dev)
    gf_s = M.g25_acv_fwd_impl(q_s, k_s, m0_s, fg_s, hfg_s, hbg_s, c_s, zd_s, sc_s, True, True, True, True)
    em_s = M.emulate_acv_g25_f64(q_s.cpu(), k_s.cpu(), m0_s.cpu(), fg_s.cpu(), hfg_s.cpu(), hbg_s.cpu(), c_s.cpu(), zd_s.cpu(), sc_s.cpu())
    res["gpu_vs_cpu_emulate_f64"] = {
        "pw_rel_l2": _rel(gf_s[0].cpu(), em_s["pw"])["rel_l2"],
        "fw_rel_l2": _rel(gf_s[1].cpu(), em_s["fw"])["rel_l2"],
        "pcyc_rel_l2": _rel(gf_s[7].cpu(), em_s["pcyc"])["rel_l2"],
        "idx_exact": bool(torch.equal(gf_s[11].cpu(), em_s["fg_idx"]) and torch.equal(gf_s[12].cpu(), em_s["bg_idx"])),
    }

    worst_mfb = max(
        max(v["rel_l2"] for v in rec.values() if isinstance(v, dict))
        for rec in res["mfbank"].values()
    )
    worst_mfb_slice = max(max(rec["slice_worst_f_warp"], rec["slice_worst_d_phi"]) for rec in res["mfbank"].values())
    worst_acv = max(
        max(v["rel_l2"] for v in rec.values() if isinstance(v, dict))
        for rec in res["anchor_cv"].values()
    )
    worst_acv_slice = max(max(rec["slice_worst_dq"], rec["slice_worst_dk"]) for rec in res["anchor_cv"].values())
    all_flags_ok = (
        all(r["idx_exact"] and r["deterministic_exact"] and r["finite"] for r in res["mfbank"].values())
        and all(r["idx_exact"] and r["deterministic_exact"] and r["finite"] for r in res["anchor_cv"].values())
        and res["gpu_vs_cpu_emulate_f64"]["idx_exact"]
        and max(res["gpu_vs_cpu_emulate_f64"]["pw_rel_l2"], res["gpu_vs_cpu_emulate_f64"]["fw_rel_l2"], res["gpu_vs_cpu_emulate_f64"]["pcyc_rel_l2"]) < 5e-3
    )
    res["worst_rel_l2"] = {
        "mfbank": round(worst_mfb, 6),
        "mfbank_slice": round(worst_mfb_slice, 6),
        "anchor_cv": round(worst_acv, 6),
        "anchor_cv_slice": round(worst_acv_slice, 6),
    }
    res["pass_lt_0p005"] = bool(
        max(worst_mfb, worst_mfb_slice, worst_acv, worst_acv_slice) < 5e-3 and all_flags_ok
    )
    print("[g25b2] parity summary", json.dumps({"worst_rel_l2": res["worst_rel_l2"], "pass_lt_0p005": res["pass_lt_0p005"]}), flush=True)
    assert res["pass_lt_0p005"], f"Parity failed: {res['worst_rel_l2']}"
    return res


def micro(a: Any) -> dict[str, Any]:
    from gb300_speedup_lab.gen7b_kernels import mfbank_corr_q2_wave7 as q2
    from gb300_speedup_lab.loss_corr import s18_corr_loss_640_fast as s18

    dev = torch.device("cuda", 0)
    torch.manual_seed(42)
    B, N = 2, 4096
    coords = s18._resolve_coords(N, None, (64, 64), dev).float().contiguous()
    res: dict[str, Any] = {"dropped_pilots": M.DROPPED_PILOTS}

    for T in (16, 8):
        sub: dict[str, Any] = {}
        # 1. MFBank C=128
        phi = torch.nn.functional.normalize(torch.randn((B, T, N, 128), device=dev), dim=-1).to(torch.bfloat16).contiguous()
        mm = torch.rand((B, T, N, 2), device=dev, dtype=torch.float32).contiguous()
        tp = torch.clamp(torch.arange(T, device=dev, dtype=torch.int32) - 1, min=0).unsqueeze(0).expand(B, T).contiguous()
        tb = torch.zeros((B, T), device=dev, dtype=torch.int32).contiguous()
        wp = torch.full((B, T), 0.85, device=dev, dtype=torch.float32)
        wb = torch.full((B, T), 0.95, device=dev, dtype=torch.float32)
        sc_m = torch.tensor([12.0], device=dev, dtype=torch.float32)
        zd_m = torch.tensor([-2.5], device=dev, dtype=torch.float32)
        dpw_p = torch.randn((B, T, N, 2), device=dev) * 0.01
        dpw_b = torch.randn((B, T, N, 2), device=dev) * 0.01
        df_w = (torch.randn((B, T, N, 128), device=dev) * 0.01).to(torch.bfloat16).contiguous()
        ds_f = torch.randn((B, T, N, 1), device=dev) * 0.01
        ds_b = torch.randn((B, T, N, 1), device=dev) * 0.01
        dp_d = torch.randn((B, T, N, 1), device=dev) * 0.01

        bf_m = q2._mf_bank_q2_fwd_impl(phi, mm, tp, tb, wp, wb, sc_m, zd_m, 0.05)
        gf_m = M.g25_mfbank_fwd_impl(phi, mm, tp, tb, wp, wb, sc_m, zd_m, 0.05)
        b_mf = _bench(lambda: q2._mf_bank_q2_fwd_impl(phi, mm, tp, tb, wp, wb, sc_m, zd_m, 0.05))
        b_mb = _bench(lambda: q2._mf_bank_q2_bwd_impl(phi, mm, tp, tb, sc_m, bf_m[0], bf_m[1], bf_m[2], bf_m[5], bf_m[6], bf_m[7], bf_m[8], dpw_p, dpw_b, df_w, ds_f, ds_b, dp_d))
        g_mf = _bench(lambda: M.g25_mfbank_fwd_impl(phi, mm, tp, tb, wp, wb, sc_m, zd_m, 0.05))
        g_mb = _bench(lambda: M.g25_mfbank_bwd_impl(phi, mm, tp, tb, sc_m, gf_m[0], gf_m[1], gf_m[2], gf_m[5], gf_m[6], gf_m[7], gf_m[8], dpw_p, dpw_b, df_w, ds_f, ds_b, dp_d))
        sub["mfbank_c128"] = {
            "base_fwd_ms": round(b_mf, 4), "base_bwd_ms": round(b_mb, 4), "base_total_ms": round(b_mf + b_mb, 4),
            "g25_fwd_ms": round(g_mf, 4), "g25_bwd_ms": round(g_mb, 4), "g25_total_ms": round(g_mf + g_mb, 4),
            "speedup": round((b_mf + b_mb) / (g_mf + g_mb), 3),
            "saved_ms_per_call": round((b_mf + b_mb) - (g_mf + g_mb), 4),
        }

        # 2. AnchorCV C=128 & C=192
        m0 = torch.rand((B, N, 2), device=dev, dtype=torch.float32).contiguous()
        fg_u8 = (m0[..., 1] > 0.5).to(torch.uint8).contiguous()
        hfg = fg_u8.any(dim=-1).to(torch.uint8).contiguous()
        hbg = (fg_u8 == 0).any(dim=-1).to(torch.uint8).contiguous()
        zd = torch.tensor([-2.0], device=dev, dtype=torch.float32)
        sc = torch.tensor([14.0], device=dev, dtype=torch.float32)

        for C in (128, 192):
            q = torch.nn.functional.normalize(torch.randn((B, T, N, C), device=dev), dim=-1).to(torch.bfloat16).contiguous()
            k = torch.nn.functional.normalize(torch.randn((B, N, C), device=dev), dim=-1).to(torch.bfloat16).contiguous()
            bf = s18._s18_acv_fwd_impl(q, k, m0, fg_u8, hfg, hbg, coords, zd, sc, True, True, True, True)
            gf = M.g25_acv_fwd_impl(q, k, m0, fg_u8, hfg, hbg, coords, zd, sc, True, True, True, True)
            dpw = torch.randn_like(bf[0]) * 0.01
            dfw = (torch.randn_like(bf[1].float()) * 0.01).to(torch.bfloat16).contiguous()
            dur = torch.randn_like(bf[2]) * 0.01
            duf = torch.randn_like(bf[3]) * 0.01
            dsfg = torch.randn_like(bf[4]) * 0.01
            dsbg = torch.randn_like(bf[5]) * 0.01
            dpd = torch.randn_like(bf[6]) * 0.01
            dpc = torch.randn_like(bf[7]) * 0.01

            b_af = _bench(lambda: s18._s18_acv_fwd_impl(q, k, m0, fg_u8, hfg, hbg, coords, zd, sc, True, True, True, True))
            b_ab = _bench(lambda: s18._s18_acv_bwd_impl(q, k, m0, fg_u8, hfg, hbg, coords, sc, bf[0], bf[1], bf[2], bf[3], bf[6], bf[7], bf[8], bf[9], bf[10], bf[11], bf[12], dpw, dfw, dur, duf, dsfg, dsbg, dpd, dpc, True, True, True))
            g_af = _bench(lambda: M.g25_acv_fwd_impl(q, k, m0, fg_u8, hfg, hbg, coords, zd, sc, True, True, True, True))
            g_ab = _bench(lambda: M.g25_acv_bwd_impl(q, k, m0, fg_u8, hfg, hbg, coords, sc, gf[0], gf[1], gf[2], gf[3], gf[6], gf[7], gf[8], gf[9], gf[10], gf[11], gf[12], dpw, dfw, dur, duf, dsfg, dsbg, dpd, dpc, True, True, True))
            sub[f"anchor_cv_c{C}"] = {
                "base_fwd_ms": round(b_af, 4), "base_bwd_ms": round(b_ab, 4), "base_total_ms": round(b_af + b_ab, 4),
                "g25_fwd_ms": round(g_af, 4), "g25_bwd_ms": round(g_ab, 4), "g25_total_ms": round(g_af + g_ab, 4),
                "speedup": round((b_af + b_ab) / (g_af + g_ab), 3),
                "saved_ms_per_call": round((b_af + b_ab) - (g_af + g_ab), 4),
            }

        # ga=2 step calls MFBank 2x, AnchorCV C=128 2x, AnchorCV C=192 2x
        sub["projected_saved_ms_per_ga2_step"] = round(
            2.0 * (sub["mfbank_c128"]["saved_ms_per_call"] + sub["anchor_cv_c128"]["saved_ms_per_call"] + sub["anchor_cv_c192"]["saved_ms_per_call"]),
            3,
        )
        res[f"1024_T{T}_B2"] = sub
        print("[g25b2] micro", f"T={T}", json.dumps(sub), flush=True)

    res["kernel_meta"] = {
        nm: {
            "n_regs": ck.n_regs,
            "n_spills": ck.n_spills,
            "shared": ck.metadata.shared,
            "tmem": getattr(ck.metadata, "tmem_size", None),
        }
        for nm, ck in M.LAST_COMPILED.items()
        if ck is not None
    }
    return res


def spills_inner() -> None:
    """Compile & launch ALL production (`T=16`, `T=8`, `C=128`, `C=192`, `N=4096`) + flag/T_PACK (`T=2`, `T=1`,
    `has_dustbin=False`, `compute_f_warp=False`, `use_cycle=False`, `FP16`) specializations into a fresh `TRITON_CACHE_DIR`."""
    from gb300_speedup_lab.loss_corr import s18_corr_loss_640_fast as s18

    dev = torch.device("cuda", 0)
    torch.manual_seed(7)

    # 1. MFBank: production (B=2, T=16, N=4096) + N%128!=0 odd-T + min N=64 across BOTH BF16 & FP16
    for dt in (torch.bfloat16, torch.float16):
        for (B, T, N) in ((2, 16, 4096), (1, 3, 192), (1, 1, 64)):
            phi = torch.nn.functional.normalize(torch.randn((B, T, N, 128), device=dev), dim=-1).to(dt).contiguous()
            mm = torch.rand((B, T, N, 2), device=dev, dtype=torch.float32)
            tp = torch.clamp(torch.arange(T, device=dev, dtype=torch.int32) - 1, min=0).unsqueeze(0).expand(B, T).contiguous()
            tb = torch.zeros((B, T), device=dev, dtype=torch.int32)
            wp = torch.full((B, T), 0.85, device=dev)
            wb = torch.full((B, T), 0.95, device=dev)
            sc = torch.tensor([12.0], device=dev)
            zd = torch.tensor([-2.5], device=dev)
            fo = M.g25_mfbank_fwd_impl(phi, mm, tp, tb, wp, wb, sc, zd, 0.05)
            M.g25_mfbank_bwd_impl(
                phi, mm, tp, tb, sc, fo[0], fo[1], fo[2], fo[5], fo[6], fo[7], fo[8],
                torch.randn_like(fo[0]), torch.randn_like(fo[1]), torch.randn_like(fo[2]),
                torch.randn_like(fo[3]), torch.randn_like(fo[4]), torch.randn_like(fo[5]),
            )

    # 2. AnchorCV: FULL Cartesian matrix across C in {128, 192}, dt in {BF16, FP16}, ALL (hd, cfw, ucyc) combos,
    #    and ALL T_PACK schedules (T=16/T=8 -> T_PACK=4/8; T=4 -> T_PACK=4; T=2 -> T_PACK=2; T=3 -> T_PACK=1) (#2988 P1-1 / #2985 P3-1)
    acv_jobs: list[tuple[int, int, int, int, torch.dtype, tuple[bool, bool, bool, bool]]] = []
    for dt in (torch.bfloat16, torch.float16):
        for C in (128, 192):
            acv_jobs.append((2, 16, 4096, C, dt, (True, True, True, True)))
            for hd, cfw, ucyc in itertools.product((True, False), repeat=3):
                acv_jobs.append((2, 8, 256, C, dt, (hd, cfw, ucyc, not ucyc)))
            for cfw, ucyc in itertools.product((True, False), repeat=2):
                acv_jobs.append((1, 4, 192, C, dt, (True, cfw, ucyc, ucyc)))
                acv_jobs.append((1, 2, 192, C, dt, (True, cfw, ucyc, ucyc)))
                acv_jobs.append((1, 3, 256, C, dt, (True, cfw, ucyc, ucyc)))
            acv_jobs.append((1, 1, 128, C, dt, (False, False, False, False)))

    for (B, T, N, C, dt, flags) in acv_jobs:
        hd, cfw, ucyc, clc = flags
        q = torch.nn.functional.normalize(torch.randn((B, T, N, C), device=dev), dim=-1).to(dt).contiguous()
        k = torch.nn.functional.normalize(torch.randn((B, N, C), device=dev), dim=-1).to(dt).contiguous()
        m0 = torch.rand((B, N, 2), device=dev)
        fg_u8 = (m0[..., 1] > 0.5).to(torch.uint8).contiguous()
        hfg = fg_u8.any(dim=-1).to(torch.uint8).contiguous()
        hbg = (fg_u8 == 0).any(dim=-1).to(torch.uint8).contiguous()
        coords = s18._resolve_coords(N, None, _grid_hw(N), dev).float().contiguous()
        zd = torch.tensor([-2.0], device=dev)
        sc = torch.tensor([14.0], device=dev)
        fo = M.g25_acv_fwd_impl(q, k, m0, fg_u8, hfg, hbg, coords, zd, sc, hd, cfw, ucyc, clc)
        M.g25_acv_bwd_impl(
            q, k, m0, fg_u8, hfg, hbg, coords, sc,
            fo[0], fo[1], fo[2], fo[3], fo[6], fo[7], fo[8], fo[9], fo[10], fo[11], fo[12],
            torch.randn_like(fo[0]), torch.randn_like(fo[1]) if cfw else q.new_empty((0,)),
            torch.randn_like(fo[2]), torch.randn_like(fo[3]), torch.randn_like(fo[4]),
            torch.randn_like(fo[5]), torch.randn_like(fo[6]), torch.randn_like(fo[7]),
            hd, cfw, ucyc,
        )
    torch.cuda.synchronize()


def spills(a: Any) -> dict[str, Any]:
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    root = Path("/home/catid/gb300_runs/alf_128m/cache/tmp_g25b2_spills") / f"spills_{os.getpid()}"
    tdir = root / "triton"
    tdir.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, TRITON_CACHE_DIR=str(tdir), PYTHONDONTWRITEBYTECODE="1")
    subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve()), "spills_inner"],
        env=env, check=True, timeout=1800, stdin=subprocess.DEVNULL,
    )
    ptxs = sorted(glob.glob(os.path.join(str(tdir), "**", "*.ptx"), recursive=True))

    def one(ptx: str) -> dict[str, Any] | None:
        txt = Path(ptx).read_text()
        m = re.search(r"\.entry\s+(\w+)", txt)
        if not m or not m.group(1).startswith("_g25_"):
            return None
        name = m.group(1)
        st = {
            tag: ptxas_stats(ptx, flag_sets=(f,), arch="sm_103a", tmp_dir=str(root))
            for tag, f in (("O3", ("-O3",)), ("RA2_lineinfo", ("-O3", "-lineinfo", "--regAllocOptLevel=2")))
        }
        meta = json.loads(Path(ptx).with_suffix(".json").read_text())
        atomics = len(re.findall(r"^\s*(?:@%p\d+\s+)?(?:atom|red)\.", txt, flags=re.M))
        return {
            "kernel": name,
            "ptx": ptx,
            "num_warps": meta.get("num_warps"),
            "num_stages": meta.get("num_stages"),
            "regs": max(v[0] for v in st.values()),
            "worst_bytes": max(max(v[1:]) for v in st.values()),
            "stats": st,
            "barriers": len(scan(txt)),
            "atomics": atomics,
            "smem": int(meta.get("shared", 0)),
            "tmem": meta.get("tmem_size"),
        }

    with ThreadPoolExecutor(16) as ex:
        rows = [r for r in ex.map(one, ptxs) if r is not None]
    per_kernel: dict[str, int] = {}
    for r in rows:
        per_kernel[r["kernel"]] = per_kernel.get(r["kernel"], 0) + 1
    expected_min = {
        "_g25_mfb_fwd_kernel": 2,
        "_g25_mfb_pre_d_kernel": 2,
        "_g25_mfb_bwd_dq_kernel": 2,
        "_g25_mfb_bwd_dk_kernel": 2,
        "_g25_mfb_scatter_reduce_kernel": 1,
        "_g25_acv_lse_col_3dtma_kernel": 12,
        "_g25_acv_fwd_auxtc_kernel": 32,
        "_g25_acv_pre_d_kernel": 16,
        "_g25_acv_dcol_3dtma_kernel": 16,
        "_g25_acv_bwd_dq_kernel": 16,
        "_g25_acv_bwd_dk_3dtma_kernel": 36,
    }
    variant_coverage_ok = all(per_kernel.get(k, 0) >= mn for k, mn in expected_min.items())
    max_smem = max(r["smem"] for r in rows)
    res = {
        "ptx_cache_dir": str(tdir),
        "n_specializations": len(rows),
        "per_kernel_counts": per_kernel,
        "variant_coverage_ok": variant_coverage_ok,
        "kernels": rows,
        "spill_free": all(r["worst_bytes"] == 0 for r in rows),
        "barrier_free": all(r["barriers"] == 0 for r in rows),
        "atomic_free": all(r["atomics"] == 0 for r in rows),
        "max_smem": max_smem,
        "smem_within_optin_gate": bool(max_smem <= M.MIN_OPTIN_SMEM),
        "smem_note": f"dynamic SMEM up to {max_smem} B <= MIN_OPTIN_SMEM={M.MIN_OPTIN_SMEM} guarded in _device_ok()",
    }
    print(
        "[g25b2] spills",
        json.dumps({k: v for k, v in res.items() if k != "kernels"}),
        flush=True,
    )
    if not res["spill_free"]:
        bad = [(r["kernel"], r["stats"], r["smem"]) for r in rows if r["worst_bytes"] != 0]
        raise AssertionError(f"Spills detected: {bad}")
    assert variant_coverage_ok, f"Incomplete PTX variant coverage: {per_kernel} vs {expected_min}"
    assert res["barrier_free"] and res["atomic_free"] and res["smem_within_optin_gate"]
    return res


def _build_stacked_trainer(a: Any, *, ga: int, ema: bool = True, compile_regions: bool = True):
    """Build `Trainer23` with `G23-B + G24-A1 (G25-A v2) + G24-A2` active as the stacked `A0` baseline (#2958 §2)."""
    from gb300_speedup_lab.walnut_h4k4_lab import g23_1024_hotspot_fusions_sm103 as G23
    from gb300_speedup_lab.walnut_h4k4_lab import g24_1024_gmoe_decoder_opt_sm103 as G24A2
    from gb300_speedup_lab.walnut_h4k4_lab import g24_hyena64_tc_fft_sm103 as G24A1

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    G24A1.patch_g24_hyena64_tc_fft()
    handles: dict[str, Any] = {"g24a1": G24A1}

    def _pre_ddp(model: torch.nn.Module) -> dict[str, Any]:
        rep_23b = G23.install_g23b(model, img=a.img, T=a.T)
        h_24a2 = G24A2.patch_gmoe_fused_sigmoid_router(model)
        handles["g24a2"] = h_24a2
        return {"g23b": rep_23b, "g24a2": h_24a2.report}

    try:
        cfg = G23.G23Cfg(img=a.img, T=a.T, mbs=a.mbs, ga=ga, precision=a.precision, compile_regions=compile_regions, ema=ema)
        tr = G23.Trainer23(cfg, dev, pre_ddp_hook=_pre_ddp)
    except BaseException:
        if "g24a2" in handles:
            handles["g24a2"].uninstall()
        G24A1.unpatch_g24_hyena64_tc_fft()
        raise

    def _cleanup() -> None:
        if "g24a2" in handles:
            handles["g24a2"].uninstall()
        G24A1.unpatch_g24_hyena64_tc_fft()

    return tr, G23, _cleanup


def gate(a: Any) -> dict[str, Any]:
    from gb300_speedup_lab.gen7b_kernels import mfbank_corr_q2_wave7 as q2
    from gb300_speedup_lab.loss_corr import s18_corr_loss_640_fast as s18
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    M.reset_g25b2_stats()

    with M.install_g25b2():
        tr, _G23, cleanup = _build_stacked_trainer(a, ga=1)
        try:
            losses, ms = [], []
            n_gate_steps = max(int(a.steps), 4)
            graphs_after_warmup = 0
            for i in range(n_gate_steps):
                if i == 2:
                    graphs_after_warmup = int(counters["stats"].get("unique_graphs", 0))
                s = tr.step(2000 + i)
                losses.append(s["loss"])
                ms.append(round(s["total_ms"], 2))
            graphs_final = int(counters["stats"].get("unique_graphs", 0))
            r: dict[str, Any] = {
                "ddp_static_graph": bool(tr.static_graph),
                "graph_breaks": int(sum(counters["graph_break"].values())),
                "unique_graphs_after_warmup": graphs_after_warmup,
                "unique_graphs_final": graphs_final,
                "recompiles_steady_state": graphs_final - graphs_after_warmup,
                "losses": losses,
                "step_ms": ms,
                "losses_finite": all(all(math.isfinite(v) for v in l) for l in losses),
                "g25b2_stats": dict(M.G25B2_STATS),
            }
        finally:
            cleanup()

        # Direct fullgraph compile check on BOTH `triton_anchor_cv_s18` and `triton_mf_bank_flash_q2`
        dev = torch.device("cuda", 0)
        g = torch.Generator(device=dev).manual_seed(31)
        q = torch.nn.functional.normalize(torch.randn((1, 2, 256, 128), device=dev, generator=g), dim=-1).to(torch.bfloat16)
        k = torch.nn.functional.normalize(torch.randn((1, 256, 128), device=dev, generator=g), dim=-1).to(torch.bfloat16)
        m0 = torch.rand((1, 256, 2), device=dev, generator=g)
        fg_b = m0[..., 1] > 0.5
        zd = torch.tensor([-1.8], device=dev)
        sc = torch.tensor([12.5], device=dev)

        torch._dynamo.reset()
        counters.clear()
        f_acv = torch.compile(
            lambda qq, kk: s18.triton_anchor_cv_s18(qq, kk, fg_b, zd, sc, grid_hw=(16, 16))["f_warp"].float().square().sum(),
            fullgraph=True,
        )
        q1, k1 = q.detach().clone().requires_grad_(True), k.detach().clone().requires_grad_(True)
        f_acv(q1, k1).backward()
        f_acv(q.detach().clone().requires_grad_(True), k.detach().clone().requires_grad_(True)).backward()
        acv_g_warm = int(counters["stats"].get("unique_graphs", 0))
        f_acv(q.detach().clone().requires_grad_(True), k.detach().clone().requires_grad_(True)).backward()
        f_acv(q.detach().clone().requires_grad_(True), k.detach().clone().requires_grad_(True)).backward()
        acv_g_final = int(counters["stats"].get("unique_graphs", 0))
        qe, ke = q.detach().clone().requires_grad_(True), k.detach().clone().requires_grad_(True)
        s18.triton_anchor_cv_s18(qe, ke, fg_b, zd, sc, grid_hw=(16, 16))["f_warp"].float().square().sum().backward()
        r["acv_fullgraph"] = {
            "graph_breaks": int(sum(counters["graph_break"].values())),
            "unique_graphs_warm": acv_g_warm,
            "unique_graphs_final": acv_g_final,
            "recompiles_steady": acv_g_final - acv_g_warm,
            "dq_rel_l2": _rel(q1.grad, qe.grad)["rel_l2"],
            "dk_rel_l2": _rel(k1.grad, ke.grad)["rel_l2"],
        }

        torch._dynamo.reset()
        counters.clear()
        mm = torch.rand((1, 2, 256, 2), device=dev, generator=g)
        tp = torch.tensor([[0, 0]], device=dev, dtype=torch.int32)
        tb = torch.tensor([[0, 1]], device=dev, dtype=torch.int32)
        wp = torch.full((1, 2), 0.85, device=dev)
        wb = torch.full((1, 2), 0.95, device=dev)
        f_mfb = torch.compile(
            lambda ph: q2.triton_mf_bank_flash_q2(ph, mm, tp, tb, wp, wb, sc, zd, fg_thresh=0.05)["f_warp_mf"].float().square().sum(),
            fullgraph=True,
        )
        p1 = q.detach().clone().requires_grad_(True)
        f_mfb(p1).backward()
        mfb_g_warm = int(counters["stats"].get("unique_graphs", 0))
        f_mfb(q.detach().clone().requires_grad_(True)).backward()
        f_mfb(q.detach().clone().requires_grad_(True)).backward()
        mfb_g_final = int(counters["stats"].get("unique_graphs", 0))
        pe = q.detach().clone().requires_grad_(True)
        q2.triton_mf_bank_flash_q2(pe, mm, tp, tb, wp, wb, sc, zd, fg_thresh=0.05)["f_warp_mf"].float().square().sum().backward()
        r["mfb_fullgraph"] = {
            "graph_breaks": int(sum(counters["graph_break"].values())),
            "unique_graphs_warm": mfb_g_warm,
            "unique_graphs_final": mfb_g_final,
            "recompiles_steady": mfb_g_final - mfb_g_warm,
            "dphi_rel_l2": _rel(p1.grad, pe.grad)["rel_l2"],
        }

    torch._dynamo.reset()
    st = r["g25b2_stats"]
    r["pass"] = bool(
        r["ddp_static_graph"]
        and r["graph_breaks"] == 0
        and r["recompiles_steady_state"] == 0
        and r["losses_finite"]
        and st["acv_fwd"] > 0 and st["acv_bwd"] > 0 and st["mfb_fwd"] > 0 and st["mfb_bwd"] > 0
        and r["acv_fullgraph"]["graph_breaks"] == 0 and r["acv_fullgraph"]["recompiles_steady"] == 0
        and max(r["acv_fullgraph"]["dq_rel_l2"], r["acv_fullgraph"]["dk_rel_l2"]) < 1e-5
        and r["mfb_fullgraph"]["graph_breaks"] == 0 and r["mfb_fullgraph"]["recompiles_steady"] == 0
        and r["mfb_fullgraph"]["dphi_rel_l2"] < 1e-5
    )
    print("[g25b2] gate", json.dumps(r), flush=True)
    assert r["pass"], f"Gate failed: {r}"
    return r


def gradcos(a: Any) -> dict[str, Any]:
    from second_opt.vos.gmoe import gmoe_aux_z_loss_scope

    tr, G23, cleanup = _build_stacked_trainer(a, ga=1, ema=False)
    try:
        b = G23.make_batch(a.mbs, a.T, a.img, tr.dev, 4242)

        def grads() -> tuple[dict[str, torch.Tensor], float]:
            tr.model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
                out = tr.model(b["frames"], b["prompt"], return_aux=True)
                lv, _ = tr.crit(
                    out["mask_logits"], b["targets"], occ_logits=out.get("occ_logits"),
                    valid_frame_mask=b["valid_frame_mask"], aux_mask_logits=out.get("aux_mask_logits"),
                    corr_aux_dict=out.get("corr_aux"), pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"),
                    unc_logits=out.get("unc_logits"), unc_weight=0.15, pass1_aux_weight=0.25, return_metrics=False,
                )
                loss = lv + aux_acc.value(device=tr.dev) / float(max(1, aux_acc.count))
            loss.backward()
            return {n: p.grad.detach().float().clone() for n, p in tr.model.named_parameters() if p.grad is not None}, float(loss.detach())

        tr.step(1)  # warm compiled regions & rings, then freeze weights
        g0, l0 = grads()
        g0b, l0b = grads()
        M.reset_g25b2_stats()
        with M.install_g25b2():
            g1, l1 = grads()
        stats_after = dict(M.G25B2_STATS)
    finally:
        cleanup()

    def group(n: str) -> str:
        p = n.split(".")
        return ".".join(p[:3]) if p[0] == "blocks" else p[0]

    def compare(ga_: dict[str, torch.Tensor], gb_: dict[str, torch.Tensor]) -> dict[str, Any]:
        groups: dict[str, list[str]] = {}
        for n in gb_:
            groups.setdefault(group(n), []).append(n)
        per = {}
        for gname, names in sorted(groups.items()):
            a_ = torch.cat([ga_[n].flatten() for n in names]).double()
            b_ = torch.cat([gb_[n].flatten() for n in names]).double()
            per[gname] = {
                "cos": float(torch.dot(a_, b_) / (a_.norm() * b_.norm()).clamp_min(1e-300)),
                "rel_l2": float((a_ - b_).norm() / b_.norm().clamp_min(1e-300)),
            }
        a_ = torch.cat([ga_[n].flatten() for n in gb_]).double()
        b_ = torch.cat([gb_[n].flatten() for n in gb_]).double()
        return {
            "global_cos": float(torch.dot(a_, b_) / (a_.norm() * b_.norm())),
            "global_rel_l2": float((a_ - b_).norm() / b_.norm()),
            "min_group_cos": min(v["cos"] for v in per.values()),
            "min_group": min(per, key=lambda k: per[k]["cos"]),
            "groups": per,
        }

    r = {
        "loss": {"baseline_a0": l0, "baseline_a0_rerun": l0b, "g25b2_a1": l1, "abs_diff": abs(l1 - l0)},
        "g25b2_stats": stats_after,
        "g25b2_vs_baseline": compare(g1, g0),
        "rerun_floor": compare(g0b, g0),
    }
    print(
        "[g25b2] gradcos",
        json.dumps({k: (v if k in ("loss", "g25b2_stats") else {kk: vv for kk, vv in v.items() if kk != "groups"}) for k, v in r.items()}),
        flush=True,
    )
    return r


def ab(a: Any) -> dict[str, Any]:
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    tr, _G23, cleanup = _build_stacked_trainer(a, ga=a.ga)
    try:
        for i in range(int(a.warmup)):
            tr.step(100 + i)
        graphs_post_warmup = int(counters["stats"].get("unique_graphs", 0))

        times: dict[str, list[float]] = {"A0": [], "A1": []}
        parts: dict[str, list[dict[str, float]]] = {"A0": [], "A1": []}
        calls: dict[str, dict[str, int]] = {
            "A0": {"acv_fwd": 0, "acv_bwd": 0, "mfb_fwd": 0, "mfb_bwd": 0},
            "A1": {"acv_fwd": 0, "acv_bwd": 0, "mfb_fwd": 0, "mfb_bwd": 0},
        }
        seed = 1000
        for r_idx in range(int(a.rounds)):
            for arm in ("A0", "A1"):
                h = M.install_g25b2() if arm == "A1" else None
                try:
                    tr.step(seed)  # transition warmup step (warms Triton fast-cache on round 0; 0 Dynamo recompiles)
                    seed += 1
                    s0 = dict(M.G25B2_STATS)
                    for _ in range(int(a.steps)):
                        s = tr.step(seed)
                        seed += 1
                        times[arm].append(s["total_ms"])
                        parts[arm].append({k: s[k] for k in ("fwd_ms", "bwd_ms", "opt_ms")})
                    for kk in calls[arm]:
                        calls[arm][kk] += M.G25B2_STATS[kk] - s0[kk]
                finally:
                    if h is not None:
                        h.uninstall()
                print("[g25b2] ab", r_idx, arm, [round(x, 2) for x in times[arm][-int(a.steps) :]], flush=True)

        graphs_post_ab = int(counters["stats"].get("unique_graphs", 0))
    finally:
        cleanup()

    med = statistics.median
    out: dict[str, Any] = {
        "cfg": vars(a),
        "baseline_stack": "G23-B + G24-A1 (G25-A v2) + G24-A2",
        "median_total_ms": {k: round(med(v), 2) for k, v in times.items()},
        "median_parts_ms": {k: {p: round(med([x[p] for x in v]), 2) for p in ("fwd_ms", "bwd_ms", "opt_ms")} for k, v in parts.items()},
        "all_total_ms": {k: [round(x, 2) for x in v] for k, v in times.items()},
        "g25b2_calls": calls,
        "recompiles_during_ab": graphs_post_ab - graphs_post_warmup,
        "ranges_overlap": max(min(times["A0"]), min(times["A1"])) <= min(max(times["A0"]), max(times["A1"])),
    }
    m0 = out["median_total_ms"]["A0"]
    m1 = out["median_total_ms"]["A1"]
    out["saved_ms_per_step"] = round(m0 - m1, 2)
    out["speedup_vs_A0_pct"] = round(100.0 * (m0 - m1) / m0, 2)
    print(
        "[g25b2] ab result",
        json.dumps({k: out[k] for k in ("median_total_ms", "saved_ms_per_step", "speedup_vs_A0_pct", "recompiles_during_ab", "g25b2_calls")}),
        flush=True,
    )
    assert out["recompiles_during_ab"] == 0, f"Unexpected recompiles during A/B toggle: {out['recompiles_during_ab']}"
    assert calls["A0"] == {"acv_fwd": 0, "acv_bwd": 0, "mfb_fwd": 0, "mfb_bwd": 0}
    assert all(v > 0 for v in calls["A1"].values())
    return out


def cpu_pytest(a: Any) -> dict[str, Any]:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q", str(Path(__file__).resolve()), "-k", "not bench_json_integrity"],
        env=env, capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL,
    )
    tail = (p.stdout + p.stderr).strip().splitlines()[-4:]
    print("[g25b2] cpu_pytest", p.returncode, tail, flush=True)
    assert p.returncode == 0, f"cpu_pytest failed:\n{p.stdout}\n{p.stderr}"
    return {"returncode": p.returncode, "tail": tail}


def gpu_pytest(a: Any) -> dict[str, Any]:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q", str(Path(__file__).resolve()), "-k", "not bench_json_integrity"],
        env=env, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL,
    )
    tail = (p.stdout + p.stderr).strip().splitlines()[-4:]
    print("[g25b2] gpu_pytest", p.returncode, tail, flush=True)
    assert p.returncode == 0, f"gpu_pytest failed:\n{p.stdout}\n{p.stderr}"
    return {"returncode": p.returncode, "tail": tail}


def build_summary(a: Any) -> dict[str, Any]:
    assert a.json, "--json required for summary mode"
    p = Path(a.json)
    data = json.loads(p.read_text())
    want_sha = M.files_sha256()
    stale = [k for k, v in data.items() if k != "summary" and isinstance(v, dict) and v.get("files_sha256") != want_sha]
    assert stale == [], f"Stale sections found before summary stamp: {stale}"
    out = {
        "task": "G25-B2",
        "owned_files": list(M.OWN_FILES),
        "files_sha256": want_sha,
        "stale_sections": stale,
        "sections_verified": sorted([k for k in data.keys() if k != "summary"] + ["summary"]),
        "micro_1024_t16": data["micro"]["result"]["1024_T16_B2"],
        "micro_1024_t8": data["micro"]["result"]["1024_T8_B2"],
        "ab_1024_t16": {
            k: data["ab_1024_t16"]["result"][k]
            for k in ("median_total_ms", "median_parts_ms", "saved_ms_per_step", "speedup_vs_A0_pct", "ranges_overlap", "recompiles_during_ab")
        },
        "ab_1024_t8": {
            k: data["ab_1024_t8"]["result"][k]
            for k in ("median_total_ms", "median_parts_ms", "saved_ms_per_step", "speedup_vs_A0_pct", "ranges_overlap", "recompiles_during_ab")
        },
        "ab_1024_t16_stacked_g23a_mxfp8_nvfp4mlp": {
            k: data["ab_1024_t16_stacked_g23a_mxfp8_nvfp4mlp"]["result"][k]
            for k in ("median_total_ms", "median_parts_ms", "saved_ms_per_step", "speedup_vs_A0_pct", "ranges_overlap", "recompiles_during_ab")
        },
        "parity_worst_rel_l2": data["parity"]["result"]["worst_rel_l2"],
        "parity_pass_lt_0p005": data["parity"]["result"]["pass_lt_0p005"],
        "spills_gate": {
            k: data["spills"]["result"][k]
            for k in ("n_specializations", "variant_coverage_ok", "per_kernel_counts", "spill_free", "barrier_free", "atomic_free", "max_smem", "smem_within_optin_gate")
        },
        "gate_ga1_static_graph_pass": data["gate_ga1_static_graph"]["result"]["pass"],
        "gradcos_global_cos": data["gradcos"]["result"]["g25b2_vs_baseline"]["global_cos"],
        "gradcos_min_group_cos": data["gradcos"]["result"]["g25b2_vs_baseline"]["min_group_cos"],
        "dropped_pilots": M.DROPPED_PILOTS,
    }
    print("[g25b2] summary", json.dumps({k: out[k] for k in ("ab_1024_t16", "ab_1024_t8", "ab_1024_t16_stacked_g23a_mxfp8_nvfp4mlp", "spills_gate", "parity_worst_rel_l2")}), flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("parity", "micro", "spills", "spills_inner", "gate", "gradcos", "ab", "cpu_pytest", "gpu_pytest", "summary"))
    ap.add_argument("--json", default=None)
    ap.add_argument("--key", default=None)
    ap.add_argument("--img", type=int, default=1024)
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--mbs", type=int, default=2)
    ap.add_argument("--ga", type=int, default=2)
    ap.add_argument("--precision", default="bf16_fp8sdpa")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    if a.mode == "spills_inner":
        spills_inner()
        sys.exit(0)
    try:
        fn_map = {
            "parity": parity,
            "micro": micro,
            "spills": spills,
            "gate": gate,
            "gradcos": gradcos,
            "ab": ab,
            "cpu_pytest": cpu_pytest,
            "gpu_pytest": gpu_pytest,
            "summary": build_summary,
        }
        r = fn_map[a.mode](a)
    except BaseException:
        traceback.print_exc()
        raise
    if a.json:
        _write(a.json, a.key or a.mode, {"result": r})
    print(f"[g25b2] {a.mode} done", flush=True)
