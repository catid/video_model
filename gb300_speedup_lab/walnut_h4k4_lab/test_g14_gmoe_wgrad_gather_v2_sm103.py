"""Tests for G14-B GO #2 v2 `g14_gmoe_wgrad_gather_v2_sm103` (gather-fused, bit-exact Gluon GMoE dW1 / dW2)."""
from __future__ import annotations

import ast
import os
import re
from pathlib import Path

import pytest
import torch

from gb300_speedup_lab.walnut_h4k4_lab import g14_gmoe_wgrad_gather_v2_sm103 as g14w

CUDA = torch.cuda.is_available()
SM10X = CUDA and torch.cuda.get_device_capability()[0] == 10
CACHE_TMP = Path(os.environ.get("TMPDIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_g14_wgrad"))


def _eq(u: torch.Tensor, v: torch.Tensor) -> bool:
    return u.shape == v.shape and u.dtype == v.dtype and torch.equal(u.view(torch.int32), v.view(torch.int32))


def _reference(dout, x, dh, aw, src, gate_r, offs, e):
    """Exactly the production `_bwd_v2_impl` fast-path dW computation (gather2 -> zero_gate_rows x2 -> _wgrad x2)."""
    from gb300_speedup_lab.walnut_h4k4_lab import g8_gmoe_gather_opt as g8
    from gb300_speedup_lab.walnut_h4k4_lab import gmoe_bf16_align128_bwd_dw as g4

    dog, xs = g4._gather2(dout, x, src)
    g4._zero_gate_rows_(dog, gate_r)
    g4._zero_gate_rows_(xs, gate_r)
    dw2 = g8._wgrad(dog, aw, offs, e, True)
    dw1 = g8._wgrad(dh, xs, offs, e, True)
    return dw1, dw2


def _bwd_inputs(s, seed, e=256, k=4, d=512, f=384, dout_dim=512, gate_zero=0.02, poison=True, scale=1.0, **kw):
    """G13 test routing generator (`test_g13_gmoe_fc1_gluon_sm103._inputs`: lognormal popularity, forced-empty experts,
    zero-expert sentinels, production `_route_full`) + backward operands. Rows with gate == 0 carry NaN / Inf in dout and
    x (must be zeroed, NaN-safe); sentinel rows >= offs[-1] of dh / aw are NaN (garbage in production)."""
    from gb300_speedup_lab.walnut_h4k4_lab.test_g13_gmoe_fc1_gluon_sm103 import _inputs

    x, _w1, src, offs = _inputs(s, seed, e=e, k=k, d=d, f=f, x_scale=scale, **kw)
    del _w1
    dev = x.device
    g = torch.Generator(device=dev).manual_seed(seed + 1000)
    r = int(src.numel())
    dout = (torch.randn(s, dout_dim, device=dev, generator=g) * scale).to(torch.bfloat16)
    dh = (torch.randn(r, 2 * f, device=dev, generator=g) * scale).to(torch.bfloat16)
    aw = (torch.randn(r, f, device=dev, generator=g) * scale).to(torch.bfloat16)
    gate_r = torch.rand(r, device=dev, generator=g)
    zero = torch.rand(r, device=dev, generator=g) < gate_zero
    gate_r[zero] = 0.0
    if poison:
        nz = zero.nonzero().flatten()
        gate_r[nz[::7]] = -0.0                       # -0.0 == 0 -> dropped as well
        bad = src[nz[::3]].long()                    # these source rows are ONLY guaranteed poisoned where dropped
        keep = torch.ones(s, dtype=torch.bool, device=dev)
        keep[src[~zero].long()] = False               # never poison a row that some live route still reads
        bad = bad[keep[bad]]
        dout[bad] = float("nan")
        x[bad[::2]] = float("inf")
        nr = int(offs[-1])
        dh[nr:] = float("nan")
        aw[nr:] = float("nan")
    return dout, x, dh, aw, src, gate_r, offs


CASES = [  # (name, kwargs)
    ("prod_skew_8x16", dict(s=524288, seed=0)),
    ("prod_xpad", dict(s=524544, seed=1)),
    ("prod_8x8", dict(s=262144, seed=12)),
    ("extreme_skew", dict(s=262144, seed=2, sigma=3.0, n_empty=40)),
    ("uniform", dict(s=131072, seed=3, sigma=0.0, n_empty=0, sentinel_frac=0.0)),
    ("many_sentinels", dict(s=65536, seed=4, sentinel_frac=0.25)),
    ("tiny", dict(s=1000, seed=5, n_empty=200)),
    ("odd_s", dict(s=77777, seed=6, sigma=2.0, n_empty=17)),
    ("large_vals", dict(s=65536, seed=7, scale=64.0)),
    ("tiny_vals", dict(s=65536, seed=8, scale=2.0 ** -60)),
    ("all_gates_zero", dict(s=4096, seed=9, gate_zero=1.0)),
]


@pytest.mark.skipif(not SM10X, reason="sm_100 / sm_103 GPU required")
@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_bit_identical_to_production(case) -> None:
    dout, x, dh, aw, src, gate_r, offs = _bwd_inputs(**case[1])
    e = int(offs.numel())
    ref1, ref2 = _reference(dout, x, dh, aw, src, gate_r, offs, e)
    g14w.G14W_STATS.clear()
    order = g14w._lpt_order(offs)
    dw2 = g14w.g14_wgrad_dw2_gather(dout, src, gate_r, aw, offs, e, order=order)
    dw1 = g14w.g14_wgrad_dw1_gather(dh, x, src, gate_r, offs, e)
    assert g14w.G14W_STATS == {"dw1": 1, "dw2": 1}, g14w.G14W_STATS
    assert _eq(dw1, ref1) and _eq(dw2, ref2)
    cnt = torch.diff(offs, prepend=offs.new_zeros(1))
    if bool((cnt == 0).any()):  # empty experts: exact +0 (bitwise)
        assert int(dw1[cnt == 0].view(torch.int32).abs().sum()) == 0
        assert int(dw2[cnt == 0].view(torch.int32).abs().sum()) == 0
    if case[0] != "all_gates_zero":
        assert bool(torch.isfinite(dw1).all()) and bool(torch.isfinite(dw2).all())  # poisoned rows never leak


@pytest.mark.skipif(not SM10X, reason="sm_100 / sm_103 GPU required")
def test_ragged_boundaries_and_other_shapes() -> None:
    """Every row count mod 64 (incl. exact multiples -> all-zero tail chunk), single-row experts, empty experts, and
    non-production widths (odd tile counts per expert, D/F/Dout = 128 / 256 / 384)."""
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(77)
    for (e, d, f, dout_dim) in ((131, 512, 384, 512), (5, 128, 64, 384), (7, 384, 192, 128), (3, 256, 128, 256)):
        cnt = torch.tensor([(i * 37) % 200 if i % 9 else 0 for i in range(e)], dtype=torch.int64)
        cnt[1 % e] = 1
        cnt[2 % e] = 64
        cnt[3 % e] = 128 * 3
        r_routed = int(cnt.sum())
        r = r_routed + 97                             # zero-expert sentinel rows after offs[-1]
        s = 3001
        offs = torch.cumsum(cnt, 0).to(torch.int32).to(dev)
        src = torch.randint(0, s, (r,), device=dev, generator=g, dtype=torch.int32)
        dout = torch.randn(s, dout_dim, device=dev, generator=g).to(torch.bfloat16)
        x = torch.randn(s, d, device=dev, generator=g).to(torch.bfloat16)
        dh = torch.randn(r, 2 * f, device=dev, generator=g).to(torch.bfloat16)
        aw = torch.randn(r, f, device=dev, generator=g).to(torch.bfloat16)
        dh[r_routed:] = float("nan")
        aw[r_routed:] = float("nan")
        gate_r = torch.rand(r, device=dev, generator=g)
        gate_r[torch.rand(r, device=dev, generator=g) < 0.1] = 0
        ref1, ref2 = _reference(dout, x, dh, aw, src, gate_r, offs, e)
        # default hybrid (KS S-tile experts + L tiles), all-L, all-S, and explicit NM choices
        for cfg in ({}, dict(KS=0), dict(KS=100000), dict(NM=1), dict(NM=2, KS=1), dict(NM=3, KS=2)):
            sup1 = g14w.supported_dw1(dh, x, src, gate_r, offs, e, cfg)
            sup2 = g14w.supported_dw2(dout, src, gate_r, aw, offs, e, cfg)
            nm = cfg.get("NM", 0)
            ks_ok = cfg.get("KS", 4) >= 1                 # G17 Fix #4b: KS >= 1 enforced (KS = 0 -> fallback)
            ok1 = 2 * f % 128 == 0 and d % 128 == 0 and (nm == 0 or (2 * f // 128) % nm == 0) and ks_ok
            ok2 = dout_dim % 128 == 0 and f % 128 == 0 and (nm == 0 or (f // 128) % nm == 0) and ks_ok
            assert sup1 == ok1 and sup2 == ok2, (e, d, f, dout_dim, cfg)
            g14w.G14W_STATS.clear()
            dw1 = g14w.g14_wgrad_dw1_gather(dh, x, src, gate_r, offs, e, cfg=cfg)
            dw2 = g14w.g14_wgrad_dw2_gather(dout, src, gate_r, aw, offs, e, cfg=cfg)
            assert g14w.G14W_STATS == {("dw1" if sup1 else "dw1_fallback"): 1, ("dw2" if sup2 else "dw2_fallback"): 1}
            assert _eq(dw1, ref1) and _eq(dw2, ref2), (e, d, f, dout_dim, cfg)


@pytest.mark.skipif(not SM10X, reason="sm_100 / sm_103 GPU required")
def test_fallbacks() -> None:
    dout, x, dh, aw, src, gate_r, offs = _bwd_inputs(s=8192, seed=21)
    e = int(offs.numel())
    ref1, ref2 = _reference(dout, x, dh, aw, src, gate_r, offs, e)
    variants = [
        dict(src=src.long()),                                   # int64 indices
        dict(gate_r=gate_r.double()),                           # fp64 gate
        dict(offs=offs.long()),                                 # int64 offs
        dict(dh=dh.t().contiguous().t(), aw=aw.t().contiguous().t()),  # column-major direct operands
    ]
    for v in variants:
        a = dict(dout=dout, x=x, dh=dh, aw=aw, src=src, gate_r=gate_r, offs=offs)
        a.update(v)
        g14w.G14W_STATS.clear()
        dw2 = g14w.g14_wgrad_dw2_gather(a["dout"], a["src"], a["gate_r"], a["aw"], a["offs"], e)
        dw1 = g14w.g14_wgrad_dw1_gather(a["dh"], a["x"], a["src"], a["gate_r"], a["offs"], e)
        assert g14w.G14W_STATS == {"dw1_fallback": 1, "dw2_fallback": 1}, (list(v), g14w.G14W_STATS)
        assert _eq(dw1, ref1) and _eq(dw2, ref2), list(v)
    # fp16 operands -> fallback (the reference path itself)
    assert not g14w.supported_dw1(dh.half(), x.half(), src, gate_r, offs, e)
    assert not g14w.supported_dw2(dout.half(), src, gate_r, aw.half(), offs, e)
    assert g14w.supported_dw1(dh, x, src, gate_r, offs, e) and g14w.supported_dw2(dout, src, gate_r, aw, offs, e)


@pytest.mark.skipif(not SM10X, reason="sm_100 / sm_103 GPU required")
def test_deterministic_and_cuda_graph_capture() -> None:
    dout, x, dh, aw, src, gate_r, offs = _bwd_inputs(s=65536, seed=31)
    e = int(offs.numel())
    a1 = g14w.g14_wgrad_dw1_gather(dh, x, src, gate_r, offs, e)
    a2 = g14w.g14_wgrad_dw2_gather(dout, src, gate_r, aw, offs, e)
    for _ in range(3):
        assert _eq(g14w.g14_wgrad_dw1_gather(dh, x, src, gate_r, offs, e), a1)
        assert _eq(g14w.g14_wgrad_dw2_gather(dout, src, gate_r, aw, offs, e), a2)
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):  # warm-up on the capture stream
        g14w.g14_wgrad_dw1_gather(dh, x, src, gate_r, offs, e)
    torch.cuda.current_stream().wait_stream(st)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):  # no host sync anywhere (LPT order is a device-side sort)
        g1 = g14w.g14_wgrad_dw1_gather(dh, x, src, gate_r, offs, e)
        g2 = g14w.g14_wgrad_dw2_gather(dout, src, gate_r, aw, offs, e)
    graph.replay()
    torch.cuda.synchronize()
    assert _eq(g1, a1) and _eq(g2, a2)


def test_source_hygiene() -> None:
    src = Path(g14w.__file__).read_text(encoding="utf-8")
    for bad in ("subquadratic_ops_torch", "tvm_ffi", "import warp", "from warp", "quack", "b300_400m_scratch/",
                ".gemini", "atomic_add", ".item()", ".tolist()", ".cpu()"):
        assert bad not in src, bad
    for fn in ast.walk(ast.parse(src)):
        if isinstance(fn, ast.FunctionDef) and any("jit" in ast.unparse(d) for d in fn.decorator_list):
            assert "atomic" not in ast.unparse(fn), fn.name
    assert g14w.smem_bytes() <= g14w.SMEM_LIMIT


@pytest.mark.skipif(not SM10X, reason="sm_100 / sm_103 GPU required")
def test_ptxas_sm103a_zero_spills_scan_smem_no_atomics() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    dout, x, dh, aw, src, gate_r, offs = _bwd_inputs(s=16384, seed=41)
    e = int(offs.numel())
    g14w.g14_wgrad_dw1_gather(dh, x, src, gate_r, offs, e)
    g14w.g14_wgrad_dw2_gather(dout, src, gate_r, aw, offs, e)
    torch.cuda.synchronize()
    ks = g14w.get_g14w_compiled_kernels()
    assert {(k[0], k[1]) for k in ks} >= {("dw1", 3), ("dw2", 3)}  # production NM
    out_dir = CACHE_TMP / "ptxas_audit_g14w"
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, ck in ks.items():
        assert int(ck.metadata.shared) <= 227 * 1024, key  # persistent-style 1-CTA/SM tcgen05 rule (#2392)
        ptx = ck.asm["ptx"]
        assert not re.search(r"^\s*(@!?%p\d+\s+)?(atom|red)\.", ptx, re.M), key  # no atomic / reduction instrs
        # S loop: one 128x128x64 MMA per chunk (4 x K=16); L loop: NM of them (production NM = 3 for dW1 and dW2);
        # a loop specialization is dropped when KS makes it unreachable (KS = 0: no S loop; NM = 1: S only)
        n_mma = ptx.count("tcgen05.mma.cta_group::1.kind::f16")
        assert n_mma in {4 * (1 + key[1]), 4 * key[1], 4}, (key, n_mma)
        _assert_scan_only_dispatch_barrier(ptx, scan(ptx), key)
        assert tuple(ptxas_stats(ptx, tmp_dir=str(out_dir))[1:]) == (0, 0, 0), key  # -O3 AND -lineinfo RA2


def _assert_scan_only_dispatch_barrier(ptx: str, found, key) -> None:
    """Waiver (the warp_specialize barrier-1 class, #2426): every ptx_barrier_scan finding may only skip
    `barrier.sync 1` -- the named barrier warp_specialize uses at partition dispatch / exit; the multi-warp epilogue
    partition's own barriers (`bar.sync 0, 128`) and the CTA barrier 0 must never be skipped. Findings are
      * the dispatch itself: the worker warps' `ld.shared.b8` partition-state switch (one per kernel, as in G13), and
      * 1-warp worker K loops (direct loader / MMA / gather, S- and L-tile specializations) whose latch depends on
        the expert's offs words: the fall-through after the loop reaches the partition-exit `barrier.sync 1`. Their
        predicates must be thread-invariant (uniform global loads of offs / order + loop counters;
        `_thread_variant_regs` from the G9-A waiver proof)."""
    from gb300_speedup_lab.walnut_h4k4_lab.test_gmoe_bf16_align128_bwd_dw import _thread_variant_regs

    var = _thread_variant_regs(ptx)
    lines = [ln.split("//")[0].strip() for ln in ptx.splitlines()]
    n_dispatch = 0
    for i, br, bars in found:
        assert all(re.fullmatch(r"barrier\.sync\s+1;", b.strip()) for b in bars), (key, br, bars)
        pred = re.match(r"^@!?(%p\d+)", br).group(1)
        if pred in var:  # only allowed for the dispatch switch: setp on an ld.shared.b8 state byte, then brx.idx
            setp = next(ln for ln in reversed(lines[:i]) if re.match(r"setp\.\S+\s+" + re.escape(pred) + r",", ln))
            src = setp.split(",")[1].strip()
            ld = next(ln for ln in reversed(lines[:i]) if re.match(r"ld\.shared\.b8\s+" + re.escape(src) + r",", ln))
            assert ld and any(ln.startswith("brx.idx") for ln in lines[i + 1:i + 6]), (key, br)
            n_dispatch += 1
    # production (NM = 3): dispatch + direct/MMA loops of both specializations; any cfg: + the gather loops' exits
    assert n_dispatch <= 1 and len(found) <= (5 if key[1] == 3 else 7), (key, found)


@pytest.mark.skipif(not SM10X, reason="sm_100 / sm_103 GPU required")
def test_mma_instruction_descriptor_matches_reference() -> None:
    """Same tcgen05 instruction descriptor (M=128, N=128, bf16 x bf16 -> f32, A and B MN-major) as the reference."""
    from gb300_speedup_lab.walnut_h4k4_lab import gmoe_bf16_align128_bwd_dw as g4

    dout, x, dh, aw, src, gate_r, offs = _bwd_inputs(s=16384, seed=42)
    e = int(offs.numel())
    xs = x.index_select(0, src.long())
    g4.g4_wgrad_fp32(dh, xs, offs, e)
    g14w.g14_wgrad_dw1_gather(dh, x, src, gate_r, offs, e)
    torch.cuda.synchronize()

    def idescs(ptx: str) -> set[int]:
        regs = set(re.findall(r"tcgen05\.mma\.cta_group::1\.kind::f16 \[[^\]]*\], %rd\d+, %rd\d+, (%r\d+)", ptx))
        vals = set()
        for rg in regs:
            m = re.search(r"mov\.b32\s+" + re.escape(rg) + r",\s*(-?\d+);", ptx)
            assert m, rg
            vals.add(int(m.group(1)))
        return vals

    ref = [ck for k, ck in g4.get_g4_compiled_kernels().items() if k[0] == "g4_wgrad_fp32"]
    new = [ck for k, ck in g14w.get_g14w_compiled_kernels().items() if k[0] == "dw1"]
    assert ref and new
    assert idescs(ref[0].asm["ptx"]) == idescs(new[0].asm["ptx"]) == {136414352}


# ----------------------------------------------------------------------------- G17 Fix #4b config guards


INVALID_CFGS = [dict(NGW=1), dict(NGW=3), dict(NGW=8), dict(LA=0), dict(LA=8), dict(LA=9), dict(LA=-1),
                dict(KS=0), dict(KS=-2), dict(BK=32), dict(BK=16, NGW=2), dict(IDXST=6, LA=6), dict(NGW=None)]
VALID_ALT_CFGS = [dict(NGW=2), dict(LA=7), dict(LA=1), dict(KS=1), dict(IDXST=4, LA=3)]


def test_cfg_guards_cpu() -> None:
    assert g14w.cfg_valid() and g14w.cfg_valid(g14w.DEFAULT_CFG)
    for c in VALID_ALT_CFGS:
        assert g14w.cfg_valid(c), c
    for c in INVALID_CFGS:
        assert not g14w.cfg_valid(c), c
    # RW = BK // (NGW // 2): >= 32 and a multiple of 32
    assert g14w.cfg_valid(dict(BK=128, NGW=4)) and g14w.cfg_valid(dict(BK=32, NGW=2))
    assert not g14w.cfg_valid(dict(BK=48, NGW=2))
    with pytest.raises(ValueError):
        g14w._launch(None, None, True, None, None, None, None, torch.empty(1, 1, 1), dict(g14w.DEFAULT_CFG, NGW=3))


@pytest.mark.skipif(not SM10X, reason="sm_100 / sm_103 GPU required")
def test_invalid_cfgs_fall_back_and_valid_alternates_bit_exact() -> None:
    dout, x, dh, aw, src, gate_r, offs = _bwd_inputs(s=16384, seed=51)
    e = int(offs.numel())
    ref1, ref2 = _reference(dout, x, dh, aw, src, gate_r, offs, e)
    for cfg in INVALID_CFGS:
        if cfg.get("NGW", 4) is None:
            continue
        assert not g14w.supported_dw1(dh, x, src, gate_r, offs, e, cfg), cfg
        assert not g14w.supported_dw2(dout, src, gate_r, aw, offs, e, cfg), cfg
        g14w.G14W_STATS.clear()
        dw1 = g14w.g14_wgrad_dw1_gather(dh, x, src, gate_r, offs, e, cfg=cfg)
        dw2 = g14w.g14_wgrad_dw2_gather(dout, src, gate_r, aw, offs, e, cfg=cfg)
        assert g14w.G14W_STATS == {"dw1_fallback": 1, "dw2_fallback": 1}, cfg
        assert _eq(dw1, ref1) and _eq(dw2, ref2), cfg
    for cfg in VALID_ALT_CFGS:
        assert g14w.supported_dw1(dh, x, src, gate_r, offs, e, cfg), cfg
        g14w.G14W_STATS.clear()
        dw1 = g14w.g14_wgrad_dw1_gather(dh, x, src, gate_r, offs, e, cfg=cfg)
        dw2 = g14w.g14_wgrad_dw2_gather(dout, src, gate_r, aw, offs, e, cfg=cfg)
        assert g14w.G14W_STATS == {"dw1": 1, "dw2": 1}, cfg
        assert _eq(dw1, ref1) and _eq(dw2, ref2), cfg


@pytest.mark.skipif(not SM10X, reason="sm_100 / sm_103 GPU required")
def test_ptxas_valid_alternate_cfgs_zero_spills_scan_smem() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    dout, x, dh, aw, src, gate_r, offs = _bwd_inputs(s=16384, seed=52)
    e = int(offs.numel())
    for cfg in VALID_ALT_CFGS:
        g14w.g14_wgrad_dw1_gather(dh, x, src, gate_r, offs, e, cfg=cfg)
        g14w.g14_wgrad_dw2_gather(dout, src, gate_r, aw, offs, e, cfg=cfg)
    torch.cuda.synchronize()
    out_dir = CACHE_TMP / "ptxas_audit_g14w_alt"
    out_dir.mkdir(parents=True, exist_ok=True)
    allk = g14w.get_g14w_compiled_kernels()          # registry: every compiled specialization in this process
    hashes = {k[2] for k in allk}
    assert len(hashes) >= 2 + len(VALID_ALT_CFGS), len(hashes)   # alternates compile distinct kernels
    for key, ck in allk.items():
        assert int(ck.metadata.shared) <= 227 * 1024, key
        ptx = ck.asm["ptx"]
        assert not re.search(r"^\s*(@!?%p\d+\s+)?(atom|red)\.", ptx, re.M), key
        _assert_scan_only_dispatch_barrier(ptx, scan(ptx), key)
        assert tuple(ptxas_stats(ptx, tmp_dir=str(out_dir))[1:]) == (0, 0, 0), key
