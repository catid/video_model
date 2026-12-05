#!/usr/bin/env python3
"""Tests for G18-A `g18_decoupled_zclip_sm103.py` (+ the opt-in branch in `g14_det_ddp_cpp_and_okls_sm103.py`).

Modes:
  python test_g18_decoupled_zclip_sm103.py cpu     chunk-table builder (vs a Python reference, fuzz + adversarial spans),
                                                   classification / validation, torch clamp semantics, G14 default
                                                   source untouched (src hash), registrar opt-in guards, hygiene
  python test_g18_decoupled_zclip_sm103.py gpu     kernels vs FP64 (special values, NaN/Inf class isolation, determinism),
                                                   pack / unpack bitwise vs G14, 1-rank NCCL DDP: default path bitwise
                                                   vs HEAD G14 (step 0..3), decoupled grads / norms / fold (14 + 96
                                                   buckets) / replicas, 1000x scalar-spike hijack (decoupled 0.00e+00
                                                   vs coupled >99% crush), non-finite scalar -> step skipped, hook vs
                                                   fallback path, unbound-zclip fallback, hook overhead vs G14
  python test_g18_decoupled_zclip_sm103.py ptxas   0/0/0 B spills (-O3 & RA2), 0 divergent barriers, 0 atomics, SMEM
                                                   (G18 kernels + G14 KERNELS_SRC), built-.so SASS stack 0
JSON: --json OUT (one section per mode).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import socket
import subprocess
import sys
import time
import traceback
import types
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src"), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab import g13_det_muon_zclip_sm103 as G13  # noqa: E402
from gb300_speedup_lab.walnut_h4k4_lab import g14_det_ddp_cpp_and_okls_sm103 as D  # noqa: E402
from gb300_speedup_lab.walnut_h4k4_lab import g18_decoupled_zclip_sm103 as G  # noqa: E402

try:
    import pytest
except ImportError:  # pragma: no cover
    pytest = None

HAS_CUDA = torch.cuda.is_available()
RESULTS: dict[str, Any] = {}
SCRATCH = Path(os.environ.get("G18_SCRATCH", "/home/catid/gb300_runs/alf_128m/cache/tmp_fp8k/g18"))
G14_SRC_HASH_HEAD = "7882254a98330777"      # G14-A KERNELS_SRC + HOST_SRC at 3ce9136 / 0241b3d (must never change)
G14_REL = "gb300_speedup_lab/walnut_h4k4_lab/g14_det_ddp_cpp_and_okls_sm103.py"
CLIP32 = float(torch.tensor(0.05, dtype=torch.float32))   # the toy scalar_clip as the kernel / torch see it (fp32)


class _Skip(Exception):
    pass


def _need_cuda() -> None:
    if not HAS_CUDA:
        if pytest is not None:
            pytest.skip("CUDA not available")
        raise _Skip("CUDA not available")


def bitwise_equal(x: torch.Tensor, y: torch.Tensor) -> bool:
    if x.shape != y.shape or x.dtype != y.dtype:
        return False
    if x.is_floating_point():
        iv = {8: torch.int64, 4: torch.int32, 2: torch.int16, 1: torch.int8}[x.element_size()]
        return torch.equal(x.contiguous().view(iv), y.contiguous().view(iv))
    return torch.equal(x, y)


def _ext() -> Any:
    return G.load_g18_ext()


# ---------------------------------------------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------------------------------------------


def _ref_table(n: int, spans: list[tuple[int, int, int]]) -> list[tuple[int, int, int]] | None:
    """Python reference of the C++ chunk-table builder (None == invalid)."""
    sp = sorted(s for s in spans if s[1] != 0)
    if n <= 0 or not sp:
        return None
    segs: list[list[int]] = []
    pos = 0
    for o, ln, c in sp:
        if ln < 0 or not 0 <= c <= 2 or o != pos:
            return None
        if segs and segs[-1][2] == c:
            segs[-1][1] = o + ln
        else:
            segs.append([o, o + ln, c])
        pos = o + ln
    if pos != n:
        return None
    per = -(-n // 1184)
    per = -(-per // 256) * 256
    ch = max(per, 2048)
    out = []
    for lo, hi, c in segs:
        a = lo
        while a < hi:
            out.append((a, min(hi, a + ch), c))
            a += ch
    return out


def _random_spans(rng: random.Random, n_params: int) -> tuple[int, list[tuple[int, int, int]]]:
    lens = [rng.choice([1, 2, 7, 16, 17, 64, 1000, 5000, 70000, rng.randint(1, 300000)]) for _ in range(n_params)]
    off, spans = 0, []
    for ln in lens:
        c = 2 if ln <= 16 else rng.choice([0, 1])
        spans.append((off, ln, c))
        off += ln
    rng.shuffle(spans)
    return off, spans


def test_cpu_table_builder_vs_reference():
    ext = _ext()
    rng = random.Random(1234)
    checked = 0
    for it in range(300):
        n, spans = _random_spans(rng, rng.randint(1, 40))
        ref = _ref_table(n, spans)
        tab = ext.t_make_table(n, [s[0] for s in spans], [s[1] for s in spans], [s[2] for s in spans])
        got = [tuple(int(x) for x in r[:3]) for r in tab.tolist()]
        assert got == ref, it
        assert all(int(r[3]) == 0 for r in tab.tolist())
        # rows tile [0, n) in order, each row single-class and <= chunk_len
        assert got[0][0] == 0 and got[-1][1] == n and all(a[1] == b[0] for a, b in zip(got, got[1:]))
        ch = ext.t_chunk_len(n)
        assert all(0 < hi - lo <= ch for lo, hi, _c in got)
        assert len(got) <= 1184 + len(spans)
        checked += 1
    # adversarial: gap, overlap, out of range, bad class, negative length, empty, zero-length spans skipped
    bad = {"gap": (100, [(0, 50, 0), (51, 49, 1)]), "overlap": (100, [(0, 60, 0), (50, 50, 1)]),
           "short": (100, [(0, 99, 1)]), "long": (100, [(0, 101, 1)]), "cls": (100, [(0, 100, 3)]),
           "neg": (100, [(0, -1, 0), (0, 100, 1)]), "empty": (0, [(0, 0, 0)])}
    for tag, (n, sp) in bad.items():
        try:
            ext.t_make_table(n, [s[0] for s in sp], [s[1] for s in sp], [s[2] for s in sp])
        except RuntimeError as e:
            assert "invalid spans" in str(e), (tag, str(e))
        else:
            raise AssertionError(f"{tag}: invalid spans accepted")
    t = ext.t_make_table(10, [0, 4, 4], [4, 0, 6], [1, 0, 2])          # zero-length span skipped
    assert [tuple(r[:3]) for r in t.tolist()] == [(0, 4, 1), (4, 10, 2)]
    t = ext.t_make_table(40, [0, 16, 32], [16, 16, 8], [2, 2, 2])       # adjacent scalars merge
    assert [tuple(r[:3]) for r in t.tolist()] == [(0, 40, 2)]
    assert ext.t_chunk_len(1) == 2048 and ext.t_chunk_len(10 ** 8) % 256 == 0 and ext.t_chunk_len(10 ** 9) >= 10 ** 9 // 1184
    RESULTS["table_builder"] = {"fuzz_cases": checked, "adversarial_rejected": len(bad)}


def _fake_leaf(cls: type, params: list) -> Any:
    leaf = object.__new__(type(f"Fake{cls.__name__}", (cls,), {}))
    leaf.__dict__["param_groups"] = [{"params": params}]
    return leaf


def test_cpu_classification_and_validation():
    from second_opt.optimizers.common import CautiousAdamW
    from second_opt.optimizers.muon import NorMuonOptimizer
    from second_opt.optimizers.okls import OKLSOptimizer

    ps = {k: nn.Parameter(torch.zeros(s)) for k, s in {"w_attn": (32, 32), "w_mlp": (64, 32), "conv": (8, 4, 3, 3),
                                                        "bias": (32,), "emb": (100, 8), "gate": (), "vres": (16,),
                                                        "b17": (17,), "frozen": (40,)}.items()}
    ps["frozen"].requires_grad_(False)
    tree = types.SimpleNamespace(
        matrix_opt=types.SimpleNamespace(attn_opt=_fake_leaf(OKLSOptimizer, [ps["w_attn"]]),
                                         mlp_opt=_fake_leaf(NorMuonOptimizer, [ps["w_mlp"]])),
        aux_opt=types.SimpleNamespace(aux_conv_opt=_fake_leaf(NorMuonOptimizer, [ps["conv"]]),
                                      aux_adam_opt=_fake_leaf(CautiousAdamW, [ps[k] for k in ("bias", "emb", "gate",
                                                                                               "vres", "b17", "frozen")])))
    leaves = G.optimizer_leaves(tree)
    assert [p for p, _ in leaves] == ["opt.matrix_opt.attn_opt", "opt.matrix_opt.mlp_opt", "opt.aux_opt.aux_conv_opt",
                                      "opt.aux_opt.aux_adam_opt"]
    b0, b1, b2 = G.classify_params(tree, list(ps.values()))
    nm = {id(v): k for k, v in ps.items()}
    assert [nm[id(p)] for p in b0] == ["w_attn", "w_mlp", "conv"]
    assert [nm[id(p)] for p in b1] == ["bias", "emb", "b17"]
    assert [nm[id(p)] for p in b2] == ["gate", "vres"]                 # numel 1 and 16 (17 is not a scalar)
    z = G.G18DecoupledZClip("cpu", muon_params=b0, adamw_params=b1, scalar_params=b2, scalar_clip=0.5)
    assert z.is_g18_decoupled and z.scalar_clip == 0.5
    for kw, msg in ((dict(muon_params=b0, adamw_params=b1 + b0[:1], scalar_params=b2), "more than one bucket"),
                    (dict(muon_params=b0 + b2[:1], adamw_params=b1, scalar_params=b2[1:]), "numel"),
                    (dict(muon_params=b0, adamw_params=b1[:-1], scalar_params=b2 + b1[-1:]), "numel")):
        try:
            G.G18DecoupledZClip("cpu", **kw)
        except ValueError as e:
            assert msg in str(e), (msg, str(e))
        else:
            raise AssertionError(f"accepted invalid buckets ({msg})")
    for bad_clip in (0.0, -1.0, float("nan"), float("inf")):
        try:
            G.G18DecoupledZClip("cpu", muon_params=b0, adamw_params=b1, scalar_params=b2, scalar_clip=bad_clip)
        except ValueError:
            pass
        else:
            raise AssertionError(f"scalar_clip={bad_clip} accepted")
    try:
        z.clip(hook_state=types.SimpleNamespace(decoupled_buckets=False))
    except TypeError:
        pass
    else:
        raise AssertionError("coupled hook state accepted by the decoupled ZClip")
    RESULTS["classification"] = {"b0": len(b0), "b1": len(b1), "b2": len(b2)}


def test_cpu_torch_clamp_semantics():
    p1, p2 = nn.Parameter(torch.zeros(4)), nn.Parameter(torch.zeros(()))
    w = nn.Parameter(torch.zeros(20))
    z = G.G18DecoupledZClip("cpu", muon_params=[], adamw_params=[w], scalar_params=[p1, p2], scalar_clip=0.25)
    p1.grad = torch.tensor([0.1, -3.0, 7.0, -0.0])
    p2.grad = torch.tensor(-0.2)
    pz = z.clamp_scalars_()
    assert torch.equal(p1.grad, torch.tensor([0.1, -0.25, 0.25, -0.0])) and torch.signbit(p1.grad[3])
    assert float(p2.grad) == float(torch.tensor(-0.2)) and pz.dtype == torch.float64 and float(pz) == 0.0
    p1.grad = torch.tensor([float("nan"), float("inf"), -float("inf"), 9.0])
    pz = z.clamp_scalars_()
    g = p1.grad
    assert math.isnan(float(g[0])) and float(g[1]) == float("inf") and float(g[2]) == -float("inf") and float(g[3]) == 0.25
    assert math.isnan(float(pz))
    p1.grad = torch.tensor([float("inf"), 0.0, 0.0, 0.0])
    assert float(z.clamp_scalars_()) == float("inf")
    # CPU fallback ZClip path: deterministic subset norm, poison -> scale 0
    w.grad = torch.full((20,), 0.5)
    p1.grad, p2.grad = torch.tensor([0.0, 9.0, 0.0, 0.0]), torch.tensor(0.0)
    z.clip()
    assert z.last_path == "fallback" and abs(float(z.adamw.last_total_norm) - math.sqrt(20 * 0.25)) < 1e-6
    assert float(p1.grad[1]) == 0.25
    p1.grad = torch.tensor([float("nan"), 0.0, 0.0, 0.0])
    z.clip()
    assert float(z.adamw.clip_scale) == 0.0
    # whole-step parity on the fallback: a NaN in the adamw bucket also zeroes the muon scale
    m = nn.Parameter(torch.zeros(5, 5))
    z2 = G.G18DecoupledZClip("cpu", muon_params=[m], adamw_params=[w], scalar_params=[p1, p2], scalar_clip=0.25)
    m.grad, w.grad, p1.grad, p2.grad = torch.full((5, 5), 0.1), torch.full((20,), 0.5), torch.zeros(4), torch.tensor(0.0)
    z2.clip()
    assert float(z2.muon.clip_scale) > 0.0 and float(z2.adamw.clip_scale) > 0.0
    fs = z2.fork_state()
    w.grad[3] = float("nan")
    z2.clip()
    assert float(z2.muon.clip_scale) == 0.0 and float(z2.adamw.clip_scale) == 0.0
    for side in ("muon", "adamw"):                      # guard_nonfinite: EMA state kept on the skipped step
        assert torch.equal(fs[side]["_mu"], getattr(z2, side)._mu) and torch.equal(fs[side]["_var"], getattr(z2, side)._var)
    # fork / rollback round trip
    w.grad = torch.full((20,), 3.0)
    z2.clip()
    assert not torch.equal(fs["adamw"]["_mu"], z2.adamw._mu)
    z2.load_fork_state(fs)
    for side in ("muon", "adamw"):
        for k in ("_mu", "_var", "_step_buf"):
            assert torch.equal(fs[side][k], getattr(z2, side).__dict__[k])
        assert getattr(z2, side)._step == fs[side]["_step"]
    assert not hasattr(z2, "clip_scale")                 # one scale for every leaf would be wrong: attach() only
    # plan-validation failures are fail-loud by default
    hs = types.SimpleNamespace(decoupled_buckets=True, fallback_required=True, buckets_accumulated=0, accum_numel=0,
                               expected_trainable_numel=1, _dirty_gpu_accum=False,
                               _cpp_state=types.SimpleNamespace(plan_failures=1))
    try:
        z2.clip(hook_state=hs)
    except RuntimeError as e:
        assert "failed validation" in str(e)
    else:
        raise AssertionError("a plan failure was accepted silently")
    z3 = G.G18DecoupledZClip("cpu", muon_params=[m], adamw_params=[w], scalar_params=[p1, p2], allow_plan_fallback=True)
    z3.clip(hook_state=hs)
    assert z3.last_path == "fallback"
    RESULTS["torch_clamp"] = {"ok": True}


def test_cpu_g14_default_source_untouched_and_optin_guards():
    assert D.g14_src_hash() == G14_SRC_HASH_HEAD, D.g14_src_hash()
    import inspect
    sig = inspect.signature(D.register_g14_det_cpp_bf16_zclip_comm_hook)
    assert sig.parameters["decoupled_buckets"].default is False
    sig2 = inspect.signature(D.G14DetBF16ZClipCppHookState.__init__)
    assert sig2.parameters["decoupled_buckets"].default is False
    assert not D.g14_status()["active"]
    try:
        D.register_g14_det_cpp_bf16_zclip_comm_hook(types.SimpleNamespace(), expected_trainable_numel=1,
                                                    decoupled_buckets=True)
    except RuntimeError as e:
        assert "requires install_g14" in str(e)
    else:
        raise AssertionError("decoupled_buckets=True accepted while G14 is inactive")
    # HEAD's G14 module source: KERNELS_SRC / HOST_SRC byte-identical (the default path's .so is the same build)
    try:
        head = subprocess.run(["git", "-C", str(_REPO), "show", f"HEAD:{G14_REL}"], capture_output=True, text=True,
                              timeout=60, check=True).stdout
    except Exception as e:  # noqa: BLE001
        raise _Skip(f"git unavailable: {e}")
    hm = types.ModuleType("g14_head_src")
    exec(compile(head, "g14_head_src", "exec"), hm.__dict__)
    assert hm.KERNELS_SRC == D.KERNELS_SRC and hm.HOST_SRC == D.HOST_SRC
    RESULTS["g14_default_src"] = {"src_hash": D.g14_src_hash(), "kernels_host_identical_to_HEAD": True}


# ---------------------------------------------------------------------------------------------------------------
# G21-A2: ZeRO-1 cross-rank Muon union, stateful parents, reset_stats
# ---------------------------------------------------------------------------------------------------------------


def _zero1_model(seed: int = 0) -> list[nn.Parameter]:
    g = torch.Generator().manual_seed(seed)
    shapes = [(8, 8), (16, 8), (8, 4, 3, 3), (12, 12), (6, 10), (20, 4), (32,), (24,), (16,), (), (4,)]
    return [nn.Parameter(torch.randn(s, generator=g)) for s in shapes]


def _zero1_tree(params: list[nn.Parameter], owned: list[int]) -> Any:
    from second_opt.optimizers.common import CautiousAdamW
    from second_opt.optimizers.muon import NorMuonOptimizer
    from second_opt.optimizers.okls import OKLSOptimizer
    mats = [params[i] for i in owned]
    attn = [p for p in mats if p.dim() == 2 and p.shape[0] == p.shape[1]]
    mlp = [p for p in mats if all(p is not q for q in attn)]
    return types.SimpleNamespace(
        matrix_opt=types.SimpleNamespace(attn_opt=_fake_leaf(OKLSOptimizer, attn), mlp_opt=_fake_leaf(NorMuonOptimizer, mlp)),
        aux_opt=types.SimpleNamespace(aux_adam_opt=_fake_leaf(CautiousAdamW, params[6:])))


def _zero1_worker(rank: int, ws: int, port: int, path: str) -> None:
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=ws)
    params = _zero1_model()
    owned = [0, 1, 2, 3] if rank == 0 else [4, 5]                  # asymmetric ZeRO-1 shards (rank 0: 4, rank 1: 2)
    tree = _zero1_tree(params, owned)
    idx = lambda ps: [next(i for i, q in enumerate(params) if q is p) for p in ps]  # noqa: E731
    out: dict[str, Any] = {}
    b0u, b1u, b2u = G.classify_params(tree, params, sync_ranks=False)            # pre-G21 behaviour (local only)
    out["unsynced"] = (idx(b0u), idx(b1u), idx(b2u))
    b0, b1, b2 = G.classify_params(tree, params)                                  # auto: world_size 2 -> global union
    out["synced"] = (idx(b0), idx(b1), idx(b2))
    pg = dist.new_group([0, 1])
    out["synced_group"] = tuple(map(idx, G.classify_params(tree, params, process_group=pg)))
    z = G.G18DecoupledZClip.from_optimizer(tree, params, "cpu")
    out["zclip_b0"] = idx(z.muon_params)
    bad = params if rank == 0 else params + [nn.Parameter(torch.zeros(5))]    # param lists differ -> fail loud
    try:
        G.classify_params(tree, bad)
        out["mismatch_raised"] = False
    except RuntimeError as e:
        out["mismatch_raised"] = "differ" in str(e)
    torch.save(out, path + f".rank{rank}")
    dist.destroy_process_group()


def test_cpu_zero1_global_muon_union_gloo():
    """(a) asymmetric ZeRO-1 shards: the local classification diverges across ranks; the all_reduce(MAX) union gives
    bit-identical buckets on every rank (default group and an explicit process group); mismatched param lists raise
    on every rank; world_size 1 keeps the local classification."""
    import tempfile

    import torch.multiprocessing as mp

    SCRATCH.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(SCRATCH)) as td:
        path = os.path.join(td, "z1")
        s_ = socket.socket()
        s_.bind(("127.0.0.1", 0))
        port = s_.getsockname()[1]
        s_.close()
        mp.start_processes(_zero1_worker, args=(2, port, path), nprocs=2, join=True, start_method="spawn")
        outs = [torch.load(path + f".rank{r}", weights_only=False) for r in range(2)]
    assert outs[0]["unsynced"][0] == [0, 1, 2, 3] and outs[1]["unsynced"][0] == [4, 5], [o["unsynced"] for o in outs]
    assert outs[0]["unsynced"] != outs[1]["unsynced"]                       # the pre-G21 divergence, reproduced
    for o in outs:
        assert o["synced"] == ([0, 1, 2, 3, 4, 5], [6, 7], [8, 9, 10]), o["synced"]   # (16,) is a numel-16 scalar
        assert o["synced_group"] == o["synced"] and o["zclip_b0"] == [0, 1, 2, 3, 4, 5] and o["mismatch_raised"]
    params = _zero1_model()
    loc = G.classify_params(_zero1_tree(params, [0, 1, 2, 3]), params)        # no process group: local, unchanged
    assert [next(i for i, q in enumerate(params) if q is p) for p in loc[0]] == [0, 1, 2, 3]
    try:
        G.classify_params(_zero1_tree(params, [0]), params, sync_ranks=True)
    except RuntimeError as e:
        assert "process group" in str(e)
    else:
        raise AssertionError("sync_ranks=True without a process group accepted")
    RESULTS["zero1_union"] = {"unsynced_rank0": outs[0]["unsynced"][0], "unsynced_rank1": outs[1]["unsynced"][0],
                              "synced_bucket0": outs[0]["synced"][0], "mismatch_raises_on_all_ranks": True}


def test_cpu_stateful_parent_with_children():
    """(b) a stateful parent optimizer that also holds child optimizers keeps ITS OWN params (bucket 0 + attach), the
    children are kept too, pure re-exporting containers own nothing; the pre-G21 leaf-only walk dropped the parent."""
    from second_opt.optimizers.common import CautiousAdamW
    from second_opt.optimizers.muon import NorMuonOptimizer

    params = _zero1_model(1)
    child = _fake_leaf(CautiousAdamW, params[6:])
    parent = _fake_leaf(NorMuonOptimizer, params[:3])
    parent.__dict__["aux_opt"] = child                                     # e.g. a Muon with an internal AdamW child
    other = _fake_leaf(NorMuonOptimizer, params[3:6])

    class _Container:                                                      # HybridOptimizer-style re-export
        def __init__(self, m: Any, a: Any) -> None:
            self.matrix_opt, self.aux_opt = m, a

        @property
        def param_groups(self) -> list:
            return list(self.matrix_opt.param_groups) + list(self.aux_opt.param_groups)

    tree = _Container(types.SimpleNamespace(attn_opt=parent, mlp_opt=other), child)
    got = G.optimizer_leaves_with_params(tree)
    kinds = {path: (type(o).__name__, [next(i for i, q in enumerate(params) if q is p) for p in own]) for path, o, own in got}
    assert any(v[1] == [0, 1, 2] and "NorMuon" in v[0] for v in kinds.values()), kinds          # the stateful parent
    assert any(v[1] == [6, 7, 8, 9, 10] for v in kinds.values()) and any(v[1] == [3, 4, 5] for v in kinds.values()), kinds
    assert not any(isinstance(o, _Container) for _p, o, _own in got) and len(got) == 3, kinds
    b0, b1, b2 = G.classify_params(tree, params)
    assert [next(i for i, q in enumerate(params) if q is p) for p in b0] == [0, 1, 2, 3, 4, 5]

    def old_leaves(o: Any, seen: set[int] | None = None) -> list[Any]:                       # pre-G21 walker
        seen = set() if seen is None else seen
        if o is None or id(o) in seen:
            return []
        seen.add(id(o))
        kids = [getattr(o, a, None) for a in G._CHILD_ATTRS]
        kids = [k for k in kids if k is not None and k is not o]
        return [x for k in kids for x in old_leaves(k, seen)] if kids else [o]
    old_ids = {id(p) for lf in old_leaves(tree) if G.is_muon_leaf(lf) for g in lf.param_groups for p in g["params"]}
    assert not any(id(p) in old_ids for p in params[:3])                  # the parent's matrices were lost
    bound: dict[str, Any] = {}
    for path, o, _own in got:
        o.__dict__["set_fused_clip_scale"] = (lambda path_: lambda sc: bound.__setitem__(path_, sc))(path)
    z = G.G18DecoupledZClip("cpu", muon_params=b0, adamw_params=b1, scalar_params=b2)
    rep = z.attach(tree)
    assert len(rep) == 3 and len(bound) == 3
    for path, o, _own in got:
        want = z.muon.clip_scale if G.is_muon_leaf(o) else z.adamw.clip_scale
        assert bound[path] is want, path
    # G21-A2 audit P3: a stateful AdamW parent whose `set_fused_clip_scale` RECURSES into a Muon child (upstream
    # composite style) must not overwrite the child's Muon scale -> attach binds parents before their children
    mchild = _fake_leaf(NorMuonOptimizer, params[:3])
    apar = _fake_leaf(CautiousAdamW, params[6:])
    apar.__dict__["aux_opt"] = mchild
    slot: dict[str, Any] = {}
    mchild.__dict__["set_fused_clip_scale"] = lambda sc: slot.__setitem__("child", sc)

    def par_set(sc: Any) -> None:
        slot["parent"] = sc
        mchild.set_fused_clip_scale(sc)

    apar.__dict__["set_fused_clip_scale"] = par_set
    sub = params[:3] + params[6:]
    c0, c1, c2 = G.classify_params(apar, sub)
    z2 = G.G18DecoupledZClip("cpu", muon_params=c0, adamw_params=c1, scalar_params=c2)
    z2.attach(apar)
    assert slot["child"] is z2.muon.clip_scale and slot["parent"] is z2.adamw.clip_scale, slot
    RESULTS["stateful_parent"] = {"yielded": sorted(kinds), "old_walker_dropped_parent": True}


def test_cpu_reset_stats_and_fork_parity():
    """(c) reset_stats() == a fresh ZClip pair bitwise (in place: the clip_scale buffers keep their identity);
    fork_state() / load_fork_state() round trip after a reset resumes bit-identically to an uninterrupted run."""
    def mk(seed: int) -> tuple[Any, list]:
        torch.manual_seed(seed)
        m, w, s_ = nn.Parameter(torch.zeros(6, 6)), nn.Parameter(torch.zeros(20)), nn.Parameter(torch.zeros(()))
        return G.G18DecoupledZClip("cpu", muon_params=[m], adamw_params=[w], scalar_params=[s_], scalar_clip=0.5), [m, w, s_]

    def feed(ps: list, k: int) -> None:
        g = torch.Generator().manual_seed(1000 + k)
        for p in ps:
            p.grad = torch.randn(p.shape, generator=g) * (3.0 if k % 7 == 3 else 0.3)

    za, pa = mk(0)
    zb, pb = mk(0)
    for k in range(25):
        for z, ps in ((za, pa), (zb, pb)):
            feed(ps, k)
            z.clip()
    ids = [id(za.muon.clip_scale), id(za.adamw.clip_scale), id(za.muon._mu), id(za.adamw._var)]
    snap = za.fork_state()
    za.reset_stats()
    fresh, _ = mk(1)
    fs_ = fresh.fork_state()
    rs = za.fork_state()
    for side in ("muon", "adamw"):
        for k_ in G.G18DecoupledZClip._FORK_ATTRS:
            a_, b_ = rs[side][k_], fs_[side][k_]
            assert (bitwise_equal(a_, b_) if isinstance(a_, torch.Tensor) else a_ == b_), (side, k_)
        assert float(getattr(za, side)._bucket_sq_buf.abs().sum()) == 0.0
    assert ids == [id(za.muon.clip_scale), id(za.adamw.clip_scale), id(za.muon._mu), id(za.adamw._var)]
    za.load_fork_state(snap)                                               # roll back to the pre-reset state
    for k in range(25, 32):
        for z, ps in ((za, pa), (zb, pb)):
            feed(ps, k)
            z.clip()
        for side in ("muon", "adamw"):
            for k_ in G.G18DecoupledZClip._FORK_ATTRS:
                a_, b_ = getattr(getattr(za, side), k_), getattr(getattr(zb, side), k_)
                assert (bitwise_equal(a_, b_) if isinstance(a_, torch.Tensor) else a_ == b_), (k, side, k_)
    old = {side: {k_: v for k_, v in snap[side].items() if k_ in ("_step", "_step_buf", "_mu", "_var")} for side in snap}
    za.load_fork_state(old)                                                # pre-G21 fork payloads still load
    try:
        za.reset_stats(hook_state=types.SimpleNamespace(decoupled_buckets=False))
    except TypeError:
        pass
    else:
        raise AssertionError("a coupled hook state was accepted by reset_stats")
    RESULTS["reset_stats_fork"] = {"fresh_equal_bitwise": True, "buffer_identity_kept": True, "resume_bitwise": True}


def test_cpu_hygiene():
    # tokens assembled at runtime so this test never matches its own source
    bad = ["subquadratic" + "_ops_torch", "tvm" + "_ffi", "import " + "warp", "qu" + "ack", "nvSub" + "quadratic",
           "." + "gemini", "w" + "y4", "alf" + "_slim", "ve" + "da"]
    for f in (Path(G.__file__), Path(__file__)):
        s = f.read_text().lower()
        hits = [b for b in bad if b.lower() in s]
        assert not hits, (f.name, hits)


# ---------------------------------------------------------------------------------------------------------------
# GPU: kernels
# ---------------------------------------------------------------------------------------------------------------


def _special(n: int, dev: Any, seed: int) -> torch.Tensor:
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(n, device=dev, generator=g) * torch.exp(torch.randn(n, device=dev, generator=g) * 3)
    k = min(n, 64)
    x[:k] = torch.tensor([0.0, -0.0, 1e-40, -1e-40, 3e38, -3e38, 1.0, -1.0] * 8, device=dev)[:k]
    return x


def _bucket_case(n_params: int, seed: int, dev: Any, huge: bool = True) -> tuple[int, list[tuple[int, int, int]], torch.Tensor]:
    """`huge=False` caps |x| at 1e15 (x^2 <= 1e30: no FP32 overflow anywhere), so the FP64 comparison is exercised."""
    rng = random.Random(seed)
    n, spans = _random_spans(rng, n_params)
    x = _special(n, dev, seed)
    if not huge:
        x = x.clamp(-1e15, 1e15)
    return n, spans, x.to(torch.bfloat16)


def _ref_out(vals: torch.Tensor, spans: list, clip: float) -> tuple[torch.Tensor, float, float]:
    x = vals.float()
    out = x.clone()
    m = a = 0.0
    xd = x.double()
    for o, ln, c in spans:
        seg = xd[o:o + ln]
        if c == 2:
            fin = torch.isfinite(x[o:o + ln])
            out[o:o + ln] = torch.where(fin, x[o:o + ln].clamp(-clip, clip), x[o:o + ln])
            pz = float(torch.where(fin, torch.zeros_like(seg), seg * seg).sum())
            m += pz
            a += pz
        elif c == 0:
            m += float((seg * seg).sum())
        else:
            a += float((seg * seg).sum())
    return out, m, a


def test_gpu_kernels_vs_fp64_and_class_isolation():
    _need_cuda()
    dev = torch.device("cuda", torch.cuda.current_device())
    ext, e14 = _ext(), D.load_g14_ext()
    rows, worst = [], 0.0
    cases = [(s, p, True) for s, p in ((1, 3), (2, 12), (3, 40), (4, 1), (5, 200))]
    cases += [(s, p, False) for s, p in ((6, 3), (7, 12), (8, 40), (9, 1), (10, 200))]
    for seed, npar, huge in cases:
        n, spans, vals = _bucket_case(npar, seed, dev, huge)
        tab = ext.t_make_table(n, [s[0] for s in spans], [s[1] for s in spans], [s[2] for s in spans]).to(dev)
        ref, rm, ra = _ref_out(vals, spans, 0.5)
        outs = []
        for rep in range(3):
            buf = torch.full((n,), 777.0, device=dev)
            part = torch.empty(tab.shape[0], device=dev, dtype=torch.float64)
            bm, ba = torch.zeros(4096, device=dev), torch.zeros(4096, device=dev)
            sm, sa = torch.zeros(32, device=dev), torch.zeros(32, device=dev)
            ext.t_unpack_seg_finish(vals, buf, tab, part, 0.5, bm, ba, 5, sm[0:1], sa[0:1])
            torch.cuda.synchronize()
            outs.append((buf, bm[5].clone(), ba[5].clone(), sm[0].clone(), sa[0].clone()))
            assert float(bm[:5].abs().sum() + bm[6:].abs().sum()) == 0.0
        for o in outs[1:]:
            assert all(bitwise_equal(x, y) for x, y in zip(o, outs[0])), "non-deterministic"
        buf, m, a, s_m, s_a = outs[0]
        assert bitwise_equal(buf, ref), "unpack / clamp != reference"
        assert bitwise_equal(m, s_m) and bitwise_equal(a, s_a)
        fmax = 3.4028234663852886e38
        if not (math.isfinite(rm) and math.isfinite(ra) and rm <= fmax and ra <= fmax):
            # whole-step parity: a non-finite (or FP32-overflowing) side poisons BOTH sides with NaN
            assert math.isnan(float(m)) and math.isnan(float(a)), (seed, float(m), float(a), rm, ra)
            rows.append({"seed": seed, "n": n, "params": npar, "ctas": int(tab.shape[0]), "cross_poisoned": True})
            continue
        for got, want in ((float(m), rm), (float(a), ra)):
            if want == 0.0:
                assert got == 0.0
            else:
                rel = abs(got - want) / want
                worst = max(worst, rel)
                assert rel < 2e-6, (seed, got, want, rel)
        rows.append({"seed": seed, "n": n, "params": npar, "ctas": int(tab.shape[0]), "cross_poisoned": False})
    assert sum(not r["cross_poisoned"] for r in rows) >= 5 and sum(r["cross_poisoned"] for r in rows) >= 1, rows
    # NaN / Inf class isolation: cls2 NaN -> both NaN; cls0 Inf -> muon only; cls1 NaN -> adamw only
    n = 3 * 4096
    spans = [(0, 4096, 0), (4096, 4096, 1), (8192, 16, 2), (8208, n - 8208, 1)]
    tab = ext.t_make_table(n, [s[0] for s in spans], [s[1] for s in spans], [s[2] for s in spans]).to(dev)
    iso = {}
    for tag, pos, val in (("scalar_nan", 8195, float("nan")), ("scalar_inf", 8195, float("inf")),
                          ("muon_inf", 10, float("inf")), ("adamw_nan", 5000, float("nan"))):
        vals = torch.randn(n, device=dev).to(torch.bfloat16)
        vals[pos] = val
        buf = torch.empty(n, device=dev)
        bm, ba = torch.zeros(4096, device=dev), torch.zeros(4096, device=dev)
        ext.t_unpack_seg_finish(vals, buf, tab, torch.empty(tab.shape[0], device=dev, dtype=torch.float64), 0.5, bm, ba,
                                0, None, None)
        torch.cuda.synchronize()
        fm, fa = math.isfinite(float(bm[0])), math.isfinite(float(ba[0]))
        iso[tag] = (fm, fa)
        assert bitwise_equal(buf[pos:pos + 1], vals[pos:pos + 1].float()), "non-finite payload must pass through"
    # whole-step parity: any non-finite element (any class) poisons BOTH sides of its bucket
    assert all(v == (False, False) for v in iso.values()) and len(iso) == 4, iso
    # pack bitwise vs G14; unpack of cls 0/1 bitwise vs G14
    x = _special(1 << 20, dev, 9)
    p18, p14 = torch.empty(x.numel(), device=dev, dtype=torch.bfloat16), torch.empty(x.numel(), device=dev, dtype=torch.bfloat16)
    ext.t_pack(x, p18, 0.5)
    e14.t_pack(x, p14, 0.5)
    assert bitwise_equal(p18, p14)
    tab = ext.t_make_table(x.numel(), [0, 1000], [1000, x.numel() - 1000], [0, 1]).to(dev)
    b18, b14 = torch.empty_like(x), torch.empty_like(x)
    ext.t_unpack_seg_finish(p18, b18, tab, torch.empty(tab.shape[0], device=dev, dtype=torch.float64), 1.0,
                            torch.zeros(4096, device=dev), torch.zeros(4096, device=dev), 0, None, None)
    e14.t_unpack_finish(p14, b14, torch.empty(e14.t_grid_ctas(x.numel()), device=dev), torch.zeros(4096, device=dev), 0, None)
    assert bitwise_equal(b18, b14)
    RESULTS["kernels"] = {"cases": rows, "max_rel_vs_fp64": worst, "nonfinite_cross_poison": iso,
                          "pack_bitwise_vs_g14": True, "unpack_bitwise_vs_g14": True}


# ---------------------------------------------------------------------------------------------------------------
# GPU: 1-rank NCCL DDP
# ---------------------------------------------------------------------------------------------------------------


class _PG:
    def __init__(self) -> None:
        self.own = False

    def __enter__(self) -> "_PG":
        import torch.distributed as dist
        if not dist.is_initialized():
            s_ = socket.socket()
            s_.bind(("127.0.0.1", 0))
            port = s_.getsockname()[1]
            s_.close()
            dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
            self.own = True
        return self

    def __exit__(self, *exc: Any) -> None:
        import torch.distributed as dist
        if self.own:
            dist.destroy_process_group()


class _Toy(nn.Module):
    """Linear stack (bucket 0) + LayerNorm / biases (bucket 1) + scalar gates (bucket 2), interleaved in the buckets."""

    def __init__(self, n_layers: int, width: int) -> None:
        super().__init__()
        self.lins = nn.ModuleList([nn.Linear(width, width, bias=True) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(n_layers)])
        self.gates = nn.ParameterList([nn.Parameter(torch.full((), 0.5 + 0.01 * i)) for i in range(n_layers)])
        self.vres = nn.Parameter(torch.linspace(0.5, 1.5, 16))
        with torch.no_grad():
            for m in self.lins:
                nn.init.orthogonal_(m.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for lin, nm, g in zip(self.lins, self.norms, self.gates):
            x = x + g * lin(nm(x))
        return x * self.vres.mean()

    def buckets(self) -> tuple[list, list, list]:
        b0 = [m.weight for m in self.lins]
        b1 = [m.bias for m in self.lins] + [p for m in self.norms for p in m.parameters()]
        b2 = list(self.gates) + [self.vres]
        return b0, b1, b2


def _toy_arm(arm: str, nl: int, w: int, cap: float, dev: Any, *, clip: float = 0.05, head_mod: Any = None) -> dict:
    from second_opt.vos import ema_clip as ec
    torch.manual_seed(0)
    model = _Toy(nl, w).to(dev)
    ddp = nn.parallel.DistributedDataParallel(model, device_ids=[dev.index or 0], bucket_cap_mb=cap,
                                              gradient_as_bucket_view=True)
    params = list(model.parameters())
    n_train = sum(p.numel() for p in params)
    b0, b1, b2 = model.buckets()
    if arm in ("dec", "decr"):
        zc: Any = G.G18DecoupledZClip(dev, muon_params=b0, adamw_params=b1, scalar_params=b2, scalar_clip=clip)
        with D.g14_det_ddp_cpp_and_okls():
            st = D.register_g14_det_cpp_bf16_zclip_comm_hook(ddp, expected_trainable_numel=n_train, decoupled_buckets=True)
        st.zclip = zc
    elif arm == "head":                               # HEAD (pre-G18) G14 facade on the same extension build
        zc = ec.FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
        ext = D.load_g14_ext()
        st = head_mod.G14DetBF16ZClipCppHookState(ext, ddp.process_group, expected_trainable_numel=n_train, zclip=zc)
        ext.register_hook(ddp.reducer, st._cpp_state)
    else:                                             # current G14 default path (decoupled_buckets=False)
        zc = ec.FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
        with D.g14_det_ddp_cpp_and_okls():
            st = ec.register_bf16_zclip_comm_hook(ddp, expected_trainable_numel=n_train, prefer_cpp=True)
        st.zclip = zc
    return {"ddp": ddp, "model": model, "zc": zc, "st": st, "params": params, "b": (b0, b1, b2)}


def _head_module() -> Any:
    head = subprocess.run(["git", "-C", str(_REPO), "show", f"HEAD:{G14_REL}"], capture_output=True, text=True,
                          timeout=60, check=True).stdout
    if "decoupled_buckets" in head:
        # HEAD already carries G18 (post-commit): pin the pre-G18 facade from 3ce9136 instead
        head = subprocess.run(["git", "-C", str(_REPO), "show", f"3ce9136:{G14_REL}"], capture_output=True, text=True,
                              timeout=60, check=True).stdout
    hm = types.ModuleType("g14_head_facade")
    exec(compile(head, "g14_head_facade", "exec"), hm.__dict__)
    return hm


def _step(arm: dict, x: torch.Tensor, hook: Any = None) -> torch.Tensor:
    arm["st"].reset_step()
    h = None
    if hook is not None:
        h = hook[0].register_hook(hook[1])
    arm["ddp"](x).float().square().mean().backward()
    if h is not None:
        h.remove()
    return arm["zc"].clip(arm["params"], hook_state=arm["st"]).clone()


def _zero_grads(arm: dict) -> None:
    for p in arm["params"]:
        p.grad = None


def test_gpu_default_path_bitwise_vs_head_g14():
    """`decoupled_buckets=False` (current file) vs HEAD's pre-G18 G14 facade, same extension build, identical replicas:
    grads, ZClip norm / scale / mu / var bitwise equal (0.00e+00) at steps 0..3 (14 and 96 buckets)."""
    _need_cuda()
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.backends.cuda.matmul.allow_tf32 = True
    hm = _head_module()
    out = {}
    with _PG():
        for tag, (nl, w, cap) in {"b14": (12, 1024, 4), "b96": (96, 256, 0.25)}.items():
            arms = {k: _toy_arm(k, nl, w, cap, dev, head_mod=hm) for k in ("head", "cur")}
            assert type(arms["cur"]["st"]).__name__ == "G14DetBF16ZClipCppHookState"
            assert not arms["cur"]["st"].decoupled_buckets
            g = torch.Generator(device=dev).manual_seed(5)
            maxd = 0.0
            for step in range(4):
                x = torch.randn(256, w, device=dev, generator=g)
                n = {k: _step(a, x) for k, a in arms.items()}
                torch.cuda.synchronize()
                assert bitwise_equal(n["head"], n["cur"]), (tag, step)
                for k in ("_mu", "_var", "_clip_scale_buf", "_total_norm_buf", "_step_buf"):
                    assert bitwise_equal(getattr(arms["head"]["zc"], k), getattr(arms["cur"]["zc"], k)), (tag, step, k)
                for p, q in zip(arms["head"]["params"], arms["cur"]["params"]):
                    assert bitwise_equal(p.grad, q.grad), (tag, step)
                    maxd = max(maxd, float((p.grad.double() - q.grad.double()).abs().max()))
                for a in arms.values():
                    _zero_grads(a)
            out[tag] = {"steps": 4, "max_abs_diff": maxd, "buckets": int(arms["cur"]["st"].buckets_accumulated),
                        "max_bucket_idx": int(arms["cur"]["st"].max_bucket_idx)}
            if tag == "b96":
                assert arms["cur"]["st"].max_bucket_idx >= 63
            del arms
            torch.cuda.empty_cache()
    RESULTS["default_path_vs_head"] = out
    print("default path vs HEAD", out)


def test_gpu_single_rank_ddp_decoupled():
    """Decoupled hook vs the G14 default path on identical replicas: bucket-0/1 grads bitwise equal, bucket-2 grads ==
    clamp(G14 grad); per-bucket norms vs FP64; replica norms bitwise; plans valid with class totals == Python
    classification; overflow fold with 96 buckets; slots zero after finalize; verify gate accepts."""
    _need_cuda()
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.backends.cuda.matmul.allow_tf32 = True
    out = {}
    with _PG():
        for tag, (nl, w, cap) in {"b14": (12, 1024, 4), "b96": (96, 256, 0.25)}.items():
            arms = {k: _toy_arm(k, nl, w, cap, dev, clip=0.05) for k in ("cur", "dec", "decr")}
            assert arms["dec"]["st"].decoupled_buckets and G13.g13_verify_ddp_deterministic(arms["dec"]["ddp"])["g13_hook"]
            g = torch.Generator(device=dev).manual_seed(7)
            rows = []
            for step in range(4):
                x = torch.randn(256, w, device=dev, generator=g)
                norms = {k: _step(a, x) for k, a in arms.items()}
                torch.cuda.synchronize()
                st, zc = arms["dec"]["st"], arms["dec"]["zc"]
                assert zc.last_path == "hook" and not st.fallback_required and st.accum_numel == st.expected_trainable_numel
                assert float(zc.muon._bucket_sq_buf.abs().sum() + zc.adamw._bucket_sq_buf.abs().sum()) == 0.0
                b0, b1, b2 = arms["dec"]["b"]
                c0, c1, c2 = arms["cur"]["b"]
                for p, q in zip(b0 + b1, c0 + c1):
                    assert bitwise_equal(p.grad, q.grad), (tag, step, "bucket 0/1 grads must equal G14's")
                n_clamped = 0
                for p, q in zip(b2, c2):
                    want = torch.where(torch.isfinite(q.grad), q.grad.clamp(-0.05, 0.05), q.grad)
                    assert bitwise_equal(p.grad, want), (tag, step, "scalar clamp")
                    n_clamped += int((q.grad.abs() > 0.05).sum())
                for zz, ps in ((zc.muon, b0), (zc.adamw, b1)):
                    ref = math.sqrt(sum(float((pp.grad.double() ** 2).sum()) for pp in ps))
                    rel = abs(float(zz.last_total_norm) - ref) / ref
                    assert rel < 1e-5, (tag, step, rel)
                assert bitwise_equal(norms["dec"], norms["decr"])
                for k in ("_mu", "_var", "_clip_scale_buf", "_total_norm_buf"):
                    assert bitwise_equal(getattr(zc.muon, k), getattr(arms["decr"]["zc"].muon, k))
                    assert bitwise_equal(getattr(zc.adamw, k), getattr(arms["decr"]["zc"].adamw, k))
                rows.append({"step": step, "scalars_clamped": n_clamped, "muon_norm": float(zc.muon.last_total_norm),
                             "adamw_norm": float(zc.adamw.last_total_norm)})
                for a in arms.values():
                    _zero_grads(a)
            cs = arms["dec"]["st"]._cpp_state
            infos = [cs.plan_info(k) for k in cs.plan_keys()]
            tot = [sum(int(i["numel_cls"][c]) for i in infos) for c in range(3)]
            b0, b1, b2 = arms["dec"]["b"]
            assert all(i["ok"] for i in infos) and tot == [sum(p.numel() for p in b) for b in (b0, b1, b2)], (infos[:2], tot)
            assert sum(r["scalars_clamped"] for r in rows) > 0, "the clamp was never exercised"
            out[tag] = {"buckets": int(cs.buckets_accumulated), "max_bucket_idx": int(cs.max_bucket_idx),
                        "plans": len(infos), "plan_builds": int(cs.plan_builds), "plan_failures": int(cs.plan_failures),
                        "numel_cls_total": tot, "rows": rows}
            if tag == "b96":
                assert cs.max_bucket_idx >= 63
            del arms
            torch.cuda.empty_cache()
    RESULTS["single_rank_decoupled"] = out
    print("single-rank decoupled", json.dumps(out)[:600])


def test_gpu_hijack_1000x_scalar_spike():
    """25 identical warm steps, then a 1000x spike on one scalar's gradient. Decoupled: bucket-0 / bucket-1 effective
    grads (g x clip_scale) and both ZClip states bitwise equal to the no-spike replica (0.00e+00), the scalar is
    clamped. Coupled G14 ZClip: the same spike crushes every effective grad by > 99%."""
    _need_cuda()
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.backends.cuda.matmul.allow_tf32 = True
    with _PG():
        arms = {k: _toy_arm(k.split("_")[0], 12, 1024, 4, dev, clip=0.05)
                for k in ("dec_ref", "dec_spk", "cur_ref", "cur_spk")}
        g = torch.Generator(device=dev).manual_seed(3)
        xs = [torch.randn(256, 1024, device=dev, generator=g) for _ in range(26)]
        res: dict[str, Any] = {}
        for step, x in enumerate(xs):
            spike = step == 25
            for k, a in arms.items():
                hk = None
                if spike and k.endswith("_spk"):
                    gate = a["b"][2][3]
                    hk = (gate, lambda gr: gr * 1000.0)
                _step(a, x, hk)
            torch.cuda.synchronize()
            if not spike:
                for a in arms.values():
                    _zero_grads(a)
        dr, ds = arms["dec_ref"], arms["dec_spk"]
        maxd = 0.0
        for side, (zr, zs) in enumerate(((dr["zc"].muon, ds["zc"].muon), (dr["zc"].adamw, ds["zc"].adamw))):
            for k in ("_mu", "_var", "_clip_scale_buf", "_total_norm_buf", "_step_buf"):
                assert bitwise_equal(getattr(zr, k), getattr(zs, k)), (side, k)
            ps_r, ps_s = dr["b"][side], ds["b"][side]
            for p, q in zip(ps_r, ps_s):
                er, es = p.grad * zr.clip_scale, q.grad * zs.clip_scale
                assert bitwise_equal(er, es)
                maxd = max(maxd, float((er.double() - es.double()).abs().max()))
        gs = ds["b"][2][3].grad
        raw = arms["cur_spk"]["b"][2][3].grad
        assert float(raw.abs()) > CLIP32 and float(gs.abs()) == CLIP32, (float(raw), float(gs))
        cr, cs_ = float(arms["cur_ref"]["zc"].clip_scale), float(arms["cur_spk"]["zc"].clip_scale)
        crush = 1.0 - cs_ / cr
        res = {"decoupled_max_abs_diff_effective_grads_b01": maxd, "decoupled_scales":
               [float(dr["zc"].muon.clip_scale), float(dr["zc"].adamw.clip_scale)],
               "scalar_grad_raw_spiked": float(raw), "scalar_grad_after_clamp": float(gs),
               "coupled_scale_ref": cr, "coupled_scale_spiked": cs_, "coupled_crush_pct": 100.0 * crush}
        assert maxd == 0.0
        assert crush > 0.99, res
        del arms
        torch.cuda.empty_cache()
    RESULTS["hijack_1000x"] = res
    print("hijack", res)


def test_gpu_nonfinite_scalar_skips_step_and_fallback_paths():
    """(a) a NaN scalar gradient poisons both decoupled norms: both scales 0, mu / var kept (== coupled guard);
    (b) the torch fallback path (hook_state=None) gives the same clamped grads bitwise and norms within 1e-6;
    (c) a hook with no ZClip bound still unpacks + clamps, flags fallback, and the ZClip takes the fallback path."""
    _need_cuda()
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.backends.cuda.matmul.allow_tf32 = True
    out: dict[str, Any] = {}
    with _PG():
        a = _toy_arm("dec", 12, 1024, 4, dev, clip=0.05)
        g = torch.Generator(device=dev).manual_seed(4)
        for _ in range(3):
            _step(a, torch.randn(256, 1024, device=dev, generator=g))
            _zero_grads(a)
        mu0 = (a["zc"].muon._mu.clone(), a["zc"].muon._var.clone(), a["zc"].adamw._mu.clone(), a["zc"].adamw._var.clone())
        _step(a, torch.randn(256, 1024, device=dev, generator=g), (a["b"][2][0], lambda gr: gr * float("nan")))
        torch.cuda.synchronize()
        assert float(a["zc"].muon.clip_scale) == 0.0 and float(a["zc"].adamw.clip_scale) == 0.0
        mu1 = (a["zc"].muon._mu, a["zc"].muon._var, a["zc"].adamw._mu, a["zc"].adamw._var)
        assert all(bitwise_equal(x, y) for x, y in zip(mu0, mu1))
        out["nan_scalar"] = {"scales": [0.0, 0.0], "mu_var_kept": True}
        _zero_grads(a)
        # whole-step parity: a NaN in ONE bucket-0 weight / ONE bucket-1 bias skips BOTH ZClips (hook and fallback)
        for tag, tgt in (("nan_muon_weight", a["b"][0][2]), ("nan_adamw_bias", a["b"][1][4])):
            st0 = [a["zc"].muon._mu.clone(), a["zc"].muon._var.clone(), a["zc"].adamw._mu.clone(), a["zc"].adamw._var.clone()]

            def poison(gr: torch.Tensor) -> torch.Tensor:
                gr = gr.clone()
                gr.view(-1)[7] = float("nan")
                return gr

            _step(a, torch.randn(256, 1024, device=dev, generator=g), (tgt, poison))
            torch.cuda.synchronize()
            assert a["zc"].last_path == "hook"
            assert float(a["zc"].muon.clip_scale) == 0.0 and float(a["zc"].adamw.clip_scale) == 0.0, tag
            now = [a["zc"].muon._mu, a["zc"].muon._var, a["zc"].adamw._mu, a["zc"].adamw._var]
            assert all(bitwise_equal(x, y) for x, y in zip(st0, now)), tag
            zf = G.G18DecoupledZClip(dev, muon_params=a["b"][0], adamw_params=a["b"][1], scalar_params=a["b"][2],
                                     scalar_clip=0.05)
            zf.clip(hook_state=None)
            assert float(zf.muon.clip_scale) == 0.0 and float(zf.adamw.clip_scale) == 0.0, (tag, "fallback")
            out[tag] = {"hook_scales": [0.0, 0.0], "fallback_scales": [0.0, 0.0], "mu_var_kept": True}
            _zero_grads(a)
        # (b) hook path vs fallback path on the same grads
        x = torch.randn(256, 1024, device=dev, generator=g)
        _step(a, x)
        hook_g = [p.grad.clone() for p in a["params"]]
        hn = (float(a["zc"].muon.last_total_norm), float(a["zc"].adamw.last_total_norm))
        z2 = G.G18DecoupledZClip(dev, muon_params=a["b"][0], adamw_params=a["b"][1], scalar_params=a["b"][2],
                                 scalar_clip=0.05)
        z2.clip(hook_state=None)
        assert z2.last_path == "fallback"
        fn = (float(z2.muon.last_total_norm), float(z2.adamw.last_total_norm))
        for x_, y_ in zip(hn, fn):
            assert abs(x_ - y_) / y_ < 1e-6, (hn, fn)
        for p, h in zip(a["params"], hook_g):
            assert bitwise_equal(p.grad, h)          # torch clamp is idempotent on the kernel-clamped grads
        out["fallback_vs_hook_rel"] = max(abs(x_ - y_) / y_ for x_, y_ in zip(hn, fn))
        _zero_grads(a)
        # (c) unbound zclip
        a["st"].zclip = None
        a["st"].reset_step()
        a["ddp"](x).float().square().mean().backward()
        torch.cuda.synchronize()
        assert a["st"].fallback_required and a["st"].buckets_accumulated == 0
        assert all(float(p.grad.abs().max()) <= CLIP32 for p in a["b"][2])
        a["st"].zclip = a["zc"]
        a["zc"].clip(hook_state=a["st"])
        assert a["zc"].last_path == "fallback"
        out["unbound_zclip"] = {"fallback_required": True, "scalars_clamped_in_hook": True}
        try:
            a["st"].zclip = __import__("second_opt.vos.ema_clip", fromlist=["x"]).FusedGPUZClip(dev)
        except TypeError:
            out["coupled_zclip_rejected"] = True
        else:
            raise AssertionError("a coupled ZClip was bound to a decoupled hook")
        del a
        torch.cuda.empty_cache()
    RESULTS["nonfinite_and_fallback"] = out
    print("nonfinite / fallback", out)


def test_gpu_reset_stats_with_decoupled_hook():
    """G21-A2: after `reset_stats(hook_state=st)` the decoupled ZClip pair (hook path) evolves bit-identically to a
    FRESH pair registered on a lock-step replica (same grads), for several steps across the warm-up."""
    _need_cuda()
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.backends.cuda.matmul.allow_tf32 = True
    with _PG():
        A = _toy_arm("dec", 12, 1024, 4, dev, clip=0.05)
        C = _toy_arm("dec", 12, 1024, 4, dev, clip=0.05)
        g = torch.Generator(device=dev).manual_seed(21)
        xs = [torch.randn(256, 1024, device=dev, generator=g) for _ in range(30)]
        for step in range(24):
            _step(A, xs[step])
            _zero_grads(A)
        A["zc"].reset_stats(hook_state=A["st"])
        torch.cuda.synchronize()
        assert A["st"].buckets_accumulated == 0 and not A["st"]._dirty_gpu_accum
        rows = []
        for step in range(24, 30):
            for arm in (A, C):
                _step(arm, xs[step])
            torch.cuda.synchronize()
            assert A["zc"].last_path == "hook" and C["zc"].last_path == "hook"
            for side in ("muon", "adamw"):
                for k in ("_mu", "_var", "_clip_scale_buf", "_total_norm_buf", "_step_buf"):
                    assert bitwise_equal(getattr(getattr(A["zc"], side), k), getattr(getattr(C["zc"], side), k)), (step, side, k)
                assert getattr(A["zc"], side)._step == getattr(C["zc"], side)._step
            rows.append({"step": step, "muon_scale": float(A["zc"].muon.clip_scale), "adamw_scale": float(A["zc"].adamw.clip_scale)})
            for arm in (A, C):
                _zero_grads(arm)
        del A, C
        torch.cuda.empty_cache()
    RESULTS["reset_stats_hook"] = {"steps_compared": len(rows), "bitwise_vs_fresh": True, "rows": rows}


def test_gpu_hook_overhead_vs_g14():
    """backward + hook + ZClip finalize, G14 default vs G18 decoupled (1-rank NCCL, 28 Linear(2048) + norms +
    scalars, 25 MB buckets), interleaved medians; gate decoupled - G14 <= +0.25 ms (light and heavy load)."""
    _need_cuda()
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.backends.cuda.matmul.allow_tf32 = True
    with _PG():
        arms = {k: _toy_arm(k, 28, 2048, 25, dev) for k in ("cur", "dec")}
        out: dict[str, Any] = {}
        for load, rows in (("light", 4096), ("heavy", 65536)):
            x = torch.randn(rows, 2048, device=dev)

            def one(k: str) -> float:
                a = arms[k]
                torch.cuda.synchronize()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                _step(a, x)
                e1.record()
                e1.synchronize()
                _zero_grads(a)
                return e0.elapsed_time(e1)

            for _ in range(3):
                for k in arms:
                    one(k)
            times: dict[str, list] = {k: [] for k in arms}
            order = list(arms)
            for r in range(30):
                for k in (order if r % 2 == 0 else order[::-1]):
                    times[k].append(one(k))
            med = {k: sorted(v)[len(v) // 2] for k, v in times.items()}
            out[load] = {"rows": rows, "g14_median": round(med["cur"], 4), "g18_median": round(med["dec"], 4),
                         "g18_minus_g14": round(med["dec"] - med["cur"], 4)}
        out["buckets"] = int(arms["dec"]["st"].buckets_accumulated)
        assert arms["dec"]["zc"].last_path == "hook"
        del arms
        torch.cuda.empty_cache()
    RESULTS["hook_overhead_ms"] = out
    print("hook overhead", out)
    assert out["light"]["g18_minus_g14"] <= 0.25 and out["heavy"]["g18_minus_g14"] <= 0.25, out


# ---------------------------------------------------------------------------------------------------------------
# ptxas / barriers / atomics (CPU only)
# ---------------------------------------------------------------------------------------------------------------


def _cuda_bin(tool: str) -> str:
    from torch.utils.cpp_extension import CUDA_HOME
    return str(Path(CUDA_HOME or "/usr/local/cuda") / "bin" / tool)


def _audit_src(tag: str, src: str, expect: list[str], so_glob: str) -> dict[str, Any]:
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan
    d = SCRATCH / "ptx_audit"
    d.mkdir(parents=True, exist_ok=True)
    cu, ptx = d / f"{tag}.cu", d / f"{tag}.ptx"
    cu.write_text(src)
    subprocess.run([_cuda_bin("nvcc"), "-ptx", "-arch=sm_103a", "-O3", "-std=c++17", str(cu), "-o", str(ptx)], check=True,
                   timeout=300)
    txt = ptx.read_text()
    entries = sorted(re.findall(r"\.entry\s+(\w+)", txt))
    assert entries == sorted(expect), entries
    st = {k: ptxas_stats(str(ptx), flag_sets=(f,), arch="sm_103a", tmp_dir=str(d))
          for k, f in (("O3", ("-O3",)), ("RA2_lineinfo", ("-O3", "-lineinfo", "--regAllocOptLevel=2")))}
    starts = [m.start() for m in re.finditer(r"\.visible\s+\.entry\s+\w+", txt)] + [len(txt)]
    bars = [f for a_, b_ in zip(starts[:-1], starts[1:]) for f in scan(txt[a_:b_])]
    atom = re.findall(r"\batom\.|\bred\.", txt)
    smem = [int(x) for x in re.findall(r"\.shared\s+\.align\s+\d+\s+\.b8\s+\w+\[(\d+)\]", txt)]
    so = sorted(Path(so_glob).parent.glob(Path(so_glob).name))
    sass = {}
    if so:
        r = subprocess.run([_cuda_bin("cuobjdump"), "-res-usage", str(so[0])], capture_output=True, text=True, timeout=120)
        for m in re.finditer(r"Function (\w+):\s*\n\s*REG:(\d+) STACK:(\d+) SHARED:(\d+)", r.stdout):
            sass[m.group(1)] = {"regs": int(m.group(2)), "stack": int(m.group(3)), "shared": int(m.group(4))}
    res = {"kernels": entries, "ptxas": {k: {"regs": v[0], "stack": v[1], "spill_st": v[2], "spill_ld": v[3]}
                                         for k, v in st.items()},
           "divergent_barriers": len(bars), "barrier_findings": [str(b)[:200] for b in bars[:4]], "atomics": len(atom),
           "smem_bytes": smem, "so_sass": sass}
    assert all(v[1] == 0 and v[2] == 0 and v[3] == 0 for v in st.values()), (tag, st)
    assert not bars and not atom and max(smem or [0]) <= 99 * 1024, (tag, res)
    assert so and sass and all(v["stack"] == 0 and v["shared"] <= 99 * 1024 for v in sass.values()), (tag, sass)
    return res


def test_ptxas_spills_barriers_atomics():
    G.load_g18_ext()
    D.load_g14_ext()
    r18 = _audit_src("g18_kernels", G.G18_KERNELS_SRC, ["g18_pack_kernel", "g18_unpack_seg_partial_kernel",
                                                        "g18_seg_finish_kernel", "g18_fixed_sum_kernel"],
                     str(G.G18_EXT_DIR / f"g18_dec_zclip_{G.g18_src_hash()}" / "*.so"))
    r14 = _audit_src("g14_kernels", D.KERNELS_SRC, ["g14_fixed_sum_kernel", "g14_pack_kernel", "g14_unpack_partial_kernel"],
                     str(D.G14_EXT_DIR / f"g14_det_ddp_{D.g14_src_hash()}" / "*.so"))
    RESULTS["ptx_audit"] = {"g18": r18, "g14_unchanged": r14}
    print("ptx audit", json.dumps(RESULTS["ptx_audit"])[:800])


# ---------------------------------------------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------------------------------------------

if pytest is not None:
    for _n, _f in list(globals().items()):
        if _n.startswith("test_gpu_") and callable(_f):
            globals()[_n] = pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")(_f)


def _run(mode: str, out_json: str | None) -> int:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    names = [n for n in globals() if n.startswith(f"test_{mode}_") and callable(globals()[n])]
    results, fails = {}, 0
    for n in names:
        t0 = time.perf_counter()
        try:
            globals()[n]()
            st = "pass"
        except _Skip as e:
            st = f"skip: {e}"
        except BaseException as e:  # noqa: BLE001
            if pytest is not None and type(e).__name__ == "Skipped":
                st = f"skip: {e}"
            else:
                st = "FAIL"
                fails += 1
                traceback.print_exc()
        results[n] = {"status": st, "sec": round(time.perf_counter() - t0, 3)}
        print(f"{st:6s} {results[n]['sec']:8.2f}s {n}", flush=True)
    print(f"{len(names) - fails}/{len(names)} ok")
    if out_json:
        G.write_json(f"tests_{mode}", {"mode": mode, "results": results, "fails": fails, "metrics": RESULTS,
                                       "device": torch.cuda.get_device_name(0) if HAS_CUDA else "cpu"}, out_json)
    return 1 if fails else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("cpu", "gpu", "ptxas"))
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    raise SystemExit(_run(a.mode, a.json))
