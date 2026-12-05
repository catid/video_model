"""Tests for G14-B lever 1 `g14_opt_step_sm103` (bit-exact Gluon NS SYRK / poly + fused route-bias update)."""
from __future__ import annotations

import ast
import importlib
import inspect
import os
import re
from pathlib import Path

import pytest
import torch

from gb300_speedup_lab.walnut_h4k4_lab import g14_opt_step_sm103 as g14o

CUDA = torch.cuda.is_available()
CACHE_TMP = Path(os.environ.get("TMPDIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_fp8k"))
_W3 = "gb300_speedup_lab.opt_ema.opt_wave3_syrk_ns"
_MU = "second_opt.optimizers.muon"
PROD_SYRK = [(8, 2048, 7680), (4, 2048, 4352), (4, 2048, 2176)]
COEFFS = [(3.4445, -4.7750, 2.0315), (2.8366, -3.0525, 1.2012), (1.875, -1.25, 0.375)]


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t.view(torch.int32)


def _ndiff(a: torch.Tensor, b: torch.Tensor) -> int:
    return int((_bits(a) != _bits(b)).sum())


def test_source_hygiene() -> None:
    src = Path(g14o.__file__).read_text(encoding="utf-8")
    for bad in ("subquadratic_ops_torch", "tvm_ffi", "import warp", "from warp", "quack", "b300_400m_scratch/",
                ".gemini"):
        assert bad not in src, bad
    for fn in ast.walk(ast.parse(src)):
        if isinstance(fn, ast.FunctionDef) and any("jit" in ast.unparse(d) for d in fn.decorator_list):
            assert "atomic" not in ast.unparse(fn), fn.name


def test_signatures_and_slots_cpu() -> None:
    for name, slot in g14o._SLOTS.items():
        slot.build()
        orig = getattr(importlib.import_module(slot.module), slot.attr)
        if orig is slot.dropin:  # pragma: no cover - installed by another test in-process
            orig = slot.orig
        assert inspect.signature(slot.dropin) == inspect.signature(orig), name


def test_decode_tile_map_cpu() -> None:
    """Python mirror of `_decode`: every strictly-upper / diagonal 128-block is covered exactly once."""
    for nc in (1, 2, 4, 8, 16):
        T = nc * (nc + 1)
        seen = {}
        for q in range(T):
            i = 0
            cum = 0
            for ii in range(1, nc):
                c_ii = 2 * ii * nc - ii * (ii - 1)
                if q >= c_ii:
                    i, cum = ii, c_ii
            r = q - cum
            n_i = nc - i
            tm, j = 2 * i + r // n_i, i + r % n_i
            assert 0 <= tm < 2 * nc and i <= j < nc
            for h in range(2):
                tn = 2 * j + h
                if tn >= tm:
                    assert (tm, tn) not in seen
                    seen[(tm, tn)] = q
        nt = 2 * nc
        assert set(seen) == {(m, n) for m in range(nt) for n in range(m, nt)}


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("modname", [_W3, _MU])
def test_syrk_bit_exact_production_shapes(modname) -> None:
    mod = importlib.import_module(modname)
    orig = g14o._SLOTS["w3_syrk" if modname == _W3 else "mu_syrk"].original()
    torch.manual_seed(1)
    for (K, R, C) in PROD_SYRK:
        for scale in (1.0, 1e-3, 37.0):
            X = (torch.randn(K, R, C, device="cuda") * scale / (R * C) ** 0.25).to(torch.bfloat16)
            X[0, :3] = 0
            ref = orig(X, use_tma=True)
            out = torch.full_like(ref, float("nan"))
            g14o.g14_batched_syrk_bf16(X, out=out)
            new = g14o.g14_batched_syrk_bf16(X)  # allocating path
            torch.cuda.synchronize()
            assert _ndiff(ref, out) == 0 and _ndiff(ref, new) == 0, (modname, K, R, C, scale)
    assert mod is not None


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("modname", [_W3, _MU])
def test_poly_bit_exact_symmetric_and_aol_scaled(modname) -> None:
    orig = g14o._SLOTS["w3_poly" if modname == _W3 else "mu_poly"].original()
    torch.manual_seed(2)
    for K in (8, 4, 3):
        X = (torch.randn(K, 2048, 4096, device="cuda") / (2048 * 4096) ** 0.25).to(torch.bfloat16)
        A = g14o._SLOTS["w3_syrk"].original()(X, use_tma=True)
        d = torch.rand(K, 2048, device="cuda") + 0.5
        A_aol = (A.float() * d[:, :, None] * d[:, None, :]).to(torch.bfloat16)  # not bitwise symmetric
        for AA in (A, A_aol):
            for (a, b, c) in COEFFS:
                ref = orig(AA, a, b, c, use_tma=True)
                out = torch.full_like(ref, float("nan"))
                g14o.g14_batched_ns_poly_from_A(AA, a, b, c, out=out)
                torch.cuda.synchronize()
                assert _ndiff(ref, out) == 0, (modname, K, a, b, c)


_FUSION_OFF_SCRIPT = """
import torch
from gb300_speedup_lab.walnut_h4k4_lab import g14_opt_step_sm103 as g14o
assert not g14o.triton_fp_fusion_enabled()
torch.manual_seed(3)
X = (torch.randn(4, 2048, 2048, device="cuda") / 2048 ** 0.5).to(torch.bfloat16)
A = g14o._SLOTS["w3_syrk"].original()(X, use_tma=True)
for (a, b, c) in [(3.4445, -4.7750, 2.0315), (1.875, -1.25, 0.375)]:
    ref = g14o._SLOTS["w3_poly"].original()(A, a, b, c, use_tma=True)
    out = g14o.g14_batched_ns_poly_from_A(A, a, b, c)
    torch.cuda.synchronize()
    assert int((ref.view(torch.int16) != out.view(torch.int16)).sum()) == 0
print("FUSION_OFF_OK")
"""


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_poly_fp_fusion_disabled_matches() -> None:
    """In a process whose Triton FP fusion is off (TRITON_DEFAULT_FP_FUSION=0) the original is not contracted and
    the drop-in follows the knob (fresh process: Triton's in-memory kernel cache is per process)."""
    import subprocess
    import sys

    env = dict(os.environ, TRITON_DEFAULT_FP_FUSION="0",
               TRITON_CACHE_DIR=str(CACHE_TMP / "triton_g14o_fusion_off"))
    r = subprocess.run([sys.executable, "-c", _FUSION_OFF_SCRIPT], env=env, capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 0 and "FUSION_OFF_OK" in r.stdout, (r.stdout[-2000:], r.stderr[-4000:])


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_cuda_graph_capture_and_replay() -> None:
    torch.manual_seed(4)
    X = (torch.randn(8, 2048, 7680, device="cuda") / (2048 * 7680) ** 0.25).to(torch.bfloat16)
    A = torch.empty(8, 2048, 2048, device="cuda", dtype=torch.bfloat16)
    B = torch.empty_like(A)
    a, b, c = COEFFS[0]
    g14o.g14_batched_syrk_bf16(X, out=A)
    g14o.g14_batched_ns_poly_from_A(A, a, b, c, out=B)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        g14o.g14_batched_syrk_bf16(X, out=A)
        g14o.g14_batched_ns_poly_from_A(A, a, b, c, out=B)
    torch.cuda.current_stream().wait_stream(s)
    X.copy_((torch.randn_like(X, dtype=torch.float32) / (2048 * 7680) ** 0.25).to(torch.bfloat16))
    g.replay()
    torch.cuda.synchronize()
    refA = g14o._SLOTS["w3_syrk"].original()(X, use_tma=True)
    refB = g14o._SLOTS["w3_poly"].original()(refA, a, b, c, use_tma=True)
    assert _ndiff(refA, A) == 0 and _ndiff(refB, B) == 0


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_fallbacks_and_patcher() -> None:
    w3 = importlib.import_module(_W3)
    mu = importlib.import_module(_MU)
    from second_opt.vos.gmoe import layers as gl_layers
    from second_opt.vos.gmoe import routing as gl_routing

    o_w3s, o_w3p, o_mus, o_bias = (w3.triton_batched_syrk_bf16, w3.triton_batched_ns_poly_from_A,
                                   mu.triton_batched_syrk_bf16, gl_layers.update_lossfree_bias_prop)
    r1 = g14o.install_g14_opt_step()
    r2 = g14o.install_g14_opt_step()
    assert r1["refs"] == {"syrk": 1, "route_bias": 1} and r2["refs"] == {"syrk": 2, "route_bias": 2}
    assert all(v == "patched" for v in r1["syrk"].values()) and all(v == "patched" for v in r1["route_bias"].values())
    assert w3.triton_batched_syrk_bf16 is g14o._SLOTS["w3_syrk"].dropin
    assert gl_layers.update_lossfree_bias_prop is g14o._SLOTS["layers_bias_prop"].dropin
    assert gl_routing.update_lossfree_bias_prop is g14o._SLOTS["routing_bias_prop"].dropin
    try:
        torch.manual_seed(5)
        g14o.G14O_STATS.clear()
        cases = [
            (torch.randn(1, 1024, 2304, device="cuda"), {}),           # grid not full -> Triton
            (torch.randn(3, 608, 640, device="cuda"), {}),             # R % 256 != 0
            (torch.randn(80, 256, 512, device="cuda"), {}),            # NC = 1 (R < 512) spills (#2486)
            (torch.randn(8, 2048, 64, device="cuda"), {}),             # C = 64: single k-step spills (#2486)
            (torch.randn(8, 2048, 2048, device="cuda"), {"use_tma": False}),
            (torch.randn(8, 2048, 2048, device="cuda"), {"block_size": 128}),
            (torch.randn(8, 2048, 2112, device="cuda").to(torch.bfloat16)[:, :, :2048], {}),  # non-contiguous X
        ]
        for X, kw in cases:
            X = X.to(torch.bfloat16)
            assert X.is_contiguous() == (X.shape[-1] != 2048 or X.stride(1) == 2048)
            ref = o_w3s(X, **kw)
            got = w3.triton_batched_syrk_bf16(X, **kw)
            assert _ndiff(ref, got) == 0
        assert g14o.G14O_STATS.get("syrk_fallback") == len(cases) and "syrk" not in g14o.G14O_STATS
        A = o_w3s(torch.randn(4, 2048, 2048, device="cuda").to(torch.bfloat16))
        assert _ndiff(o_w3p(A, *COEFFS[0]), mu.triton_batched_ns_poly_from_A(A, *COEFFS[0])) == 0
        assert g14o.G14O_STATS.get("poly") == 1
        A2 = o_w3s(torch.randn(4, 1024, 1024, device="cuda").to(torch.bfloat16))
        assert _ndiff(o_w3p(A2, *COEFFS[1]), w3.triton_batched_ns_poly_from_A(A2, *COEFFS[1])) == 0
        assert g14o.G14O_STATS.get("poly_fallback") == 1
        # buried under a later wrapper: uninstall leaves it in place but inactive (pass-through), reinstall
        # re-activates in place without re-wrapping
        assert g14o.uninstall_g14_opt_step()["refs"] == {"syrk": 1, "route_bias": 1}
        ours = w3.triton_batched_syrk_bf16
        wrap = lambda *a, **k: ours(*a, **k)  # noqa: E731
        w3.triton_batched_syrk_bf16 = wrap
        rep = g14o.uninstall_g14_opt_step()
        assert rep["syrk"]["w3_syrk"] == "buried" and rep["syrk"]["mu_syrk"] == "restored"
        assert mu.triton_batched_syrk_bf16 is o_mus and gl_layers.update_lossfree_bias_prop is o_bias
        X = torch.randn(8, 2048, 2048, device="cuda").to(torch.bfloat16)
        g14o.G14O_STATS.clear()
        assert _ndiff(o_w3s(X), wrap(X)) == 0 and g14o.G14O_STATS == {"w3_syrk_passthrough": 1}
        rep = g14o.install_g14_opt_step(syrk=True, route_bias=False)
        assert rep["syrk"]["w3_syrk"] == "buried" and w3.triton_batched_syrk_bf16 is wrap
        assert _ndiff(o_w3s(X), wrap(X)) == 0 and g14o.G14O_STATS.get("syrk") == 1
        g14o.uninstall_g14_opt_step(syrk=True, route_bias=False)
    finally:
        while g14o._STATE["syrk"] > 0:
            g14o.uninstall_g14_opt_step(route_bias=False)
        while g14o._STATE["route_bias"] > 0:
            g14o.uninstall_g14_opt_step(syrk=False)
        w3.triton_batched_syrk_bf16 = o_w3s
        g14o._SLOTS["w3_syrk"].orig = None
    assert (w3.triton_batched_syrk_bf16, w3.triton_batched_ns_poly_from_A, mu.triton_batched_syrk_bf16,
            gl_layers.update_lossfree_bias_prop) == (o_w3s, o_w3p, o_mus, o_bias)
    assert not any(s.active for s in g14o._SLOTS.values())


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_bias_prop_bit_exact() -> None:
    orig = g14o._SLOTS["layers_bias_prop"].original()
    torch.manual_seed(6)
    for (G, N) in [(4, 64), (8, 72), (1, 1), (3, 300), (16, 4096)]:
        for dt in (torch.int64, torch.int32, torch.float32):
            for clip in (0.0, 0.02):
                for rate in (0.01, 0.0123, 1.0):
                    b0 = torch.randn(G, N, device="cuda") * 0.05
                    cnt = torch.randint(0, 131136, (G, N), device="cuda").to(dt)  # totals up to 2.7e8 (> 2**24)
                    cnt[0] = 0  # skipped group -> exact uniform delta (zero)
                    if G > 1:
                        cnt[1, :] = 0
                        cnt[1, 0] = 7
                    b1, b2 = b0.clone(), b0.clone()
                    orig(b1, cnt, rate=rate, clip=clip)
                    g14o.g14_update_lossfree_bias_prop(b2, cnt, rate=rate, clip=clip)
                    assert _ndiff(b1, b2) == 0, (G, N, dt, clip, rate)
    # huge (DDP all-reduced) totals far beyond 2**24: still exact (same aten cast + sum as production)
    for hi in (2 ** 24, 2 ** 28, 2 ** 31 - 1):
        cnt = torch.randint(0, hi, (4, 72), device="cuda", dtype=torch.int64)
        b1 = torch.randn(4, 72, device="cuda") * 0.01
        b2 = b1.clone()
        v0 = b2._version
        orig(b1, cnt, rate=0.01)
        g14o.g14_update_lossfree_bias_prop(b2, cnt, rate=0.01)
        assert _ndiff(b1, b2) == 0 and b2._version > v0
    # rate == 0 is a no-op; unsupported layouts fall back
    b3 = torch.randn(4, 64, device="cuda")
    b4 = b3.clone()
    g14o.g14_update_lossfree_bias_prop(b3, torch.ones(4, 64, device="cuda", dtype=torch.int64), rate=0.0)
    assert torch.equal(b3, b4)
    g14o.G14O_STATS.clear()
    bt = torch.randn(64, 4, device="cuda").t()
    ct = torch.randint(0, 100, (4, 64), device="cuda")
    bt_ref = bt.clone()
    orig(bt_ref, ct, rate=0.01)
    g14o.g14_update_lossfree_bias_prop(bt, ct, rate=0.01)
    assert torch.equal(bt, bt_ref) and g14o.G14O_STATS.get("bias_prop_fallback") == 1


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_gmoe_layer_update_route_biases_end_to_end() -> None:
    """Real VideoGroupedMoE.update_route_biases through the installed drop-in == production."""
    from second_opt.vos.gmoe import layers as gl_layers

    mods = [m for m in vars(gl_layers).values() if isinstance(m, type) and m.__name__ == "VideoGroupedMoE"]
    assert mods
    torch.manual_seed(7)

    class _L:
        bias_rate = 0.01
        bias_mode = "prop"
        bias_clip = 0.0

        def __init__(self) -> None:
            self.route_bias = torch.randn(4, 64, device="cuda") * 0.01
            self.last_counts = torch.randint(0, 50000, (4, 64), device="cuda")

    ref, new = _L(), _L()
    new.route_bias.copy_(ref.route_bias)
    new.last_counts.copy_(ref.last_counts)
    gl_layers.VideoGroupedMoE.update_route_biases(ref, bias_rate=0.0071)
    g14o.install_g14_opt_step(syrk=False, route_bias=True)
    try:
        g14o.G14O_STATS.clear()
        gl_layers.VideoGroupedMoE.update_route_biases(new, bias_rate=0.0071)
        assert g14o.G14O_STATS.get("bias_prop") == 1
    finally:
        g14o.uninstall_g14_opt_step(syrk=False, route_bias=True)
    assert _ndiff(ref.route_bias, new.route_bias) == 0


@pytest.mark.skipif(not CUDA, reason="CUDA driver required for Triton compile targets")
@pytest.mark.parametrize("poly", [False, True])
def test_ptxas_sm103a_zero_spills_and_scan(poly) -> None:
    """Compile-only (no launch) of the production configs: 0/0/0 B spills under both repo flag sets, no atomics, only the
    warp_specialize named-barrier-1 dispatch finding (waived, #2426), SMEM <= 227 KiB (1 CTA/SM, #2392)."""
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    out_dir = CACHE_TMP / "ptxas_audit_g14o"
    out_dir.mkdir(parents=True, exist_ok=True)
    # production specs + the gate's smallest admitted specs (NC = 2, two k-steps)
    shapes = [(8, 2048, 2048), (4, 1024, 1024), (64, 512, 512)] if poly else [
        (8, 2048, 7680), (4, 2048, 2176), (4, 1024, 512), (64, 512, 128), (8, 2048, 128)]
    for (K, R, C) in shapes:
        ck = g14o.compile_only(poly=poly, K=K, R=R, C=C)
        assert int(ck.metadata.shared) <= 227 * 1024, (K, R, C)
        ptx = ck.asm["ptx"]
        assert not re.search(r"^\s*(@!?%p\d+\s+)?(atom|red)\.", ptx, re.M)
        found = scan(ptx)
        assert len(found) <= 1 and all(all(b.split()[-1].rstrip(";") == "1" for b in f[2]) for f in found), found
        assert tuple(ptxas_stats(ptx, tmp_dir=str(out_dir))[1:]) == (0, 0, 0), (K, R, C)


def test_uninstall_without_optimizer_invalidates_remembered_cpu(monkeypatch) -> None:
    """#2485 P3-b: optimizers seen at install are invalidated again on the 1->0 edge even if uninstall gets none."""
    calls = []
    monkeypatch.setattr(g14o, "invalidate_optimizer_graphs", lambda o: calls.append(o) or 0)
    for slot in g14o._SLOTS.values():  # keep this CPU test free of real module swaps
        monkeypatch.setattr(slot, "install", lambda: "patched")
        monkeypatch.setattr(slot, "uninstall", lambda: "restored")

    class _Opt:
        pass

    o1, o2 = _Opt(), _Opt()
    g14o.install_g14_opt_step(optimizer=o1, route_bias=False)
    g14o.install_g14_opt_step(optimizer=o2, route_bias=False)   # refs 2: remembered, no invalidation yet
    assert calls == [o1]
    g14o.uninstall_g14_opt_step(route_bias=False)
    g14o.uninstall_g14_opt_step(route_bias=False)                 # 1 -> 0 without optimizer
    assert set(map(id, calls[1:])) == {id(o1), id(o2)} and g14o._STATE["syrk"] == 0
    g14o._SEEN_OPTS.clear()


# ----------------------------------------------------------------------------- G17 Fix #4a regression tests


def test_tensors_overlap_cpu() -> None:
    base = torch.zeros(4, 64, 64)
    assert g14o._tensors_overlap(base, base)
    assert g14o._tensors_overlap(base[1:3], base[2:4])                      # partial overlap
    assert not g14o._tensors_overlap(base[0:2], base[2:4])                  # disjoint halves of one storage
    assert g14o._tensors_overlap(base[:, :, :32], base[:, :, 32:])          # interleaved strided views (conservative)
    assert g14o._tensors_overlap(base.transpose(1, 2), base)                # same bytes, other strides
    assert not g14o._tensors_overlap(base, torch.zeros(4, 64, 64))         # different storages
    assert not g14o._tensors_overlap(base[0:0], base)                       # empty never overlaps
    assert not g14o._tensors_overlap(base, None)
    flat = torch.zeros(1000)
    assert g14o._tensors_overlap(flat[10:20], flat[19:30]) and not g14o._tensors_overlap(flat[10:20], flat[20:30])
    # two distinct storage objects aliasing one allocation (DLPack round trip): still detected by byte spans
    alias = torch.utils.dlpack.from_dlpack(torch.utils.dlpack.to_dlpack(flat[100:200]))
    assert g14o._tensors_overlap(alias, flat[150:160])
    assert g14o._alias_out_ok(base, base) and not g14o._alias_out_ok(base, base.float()[:, :, :32])
    assert not g14o._alias_out_ok(base, base.view(torch.int32))


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_bf16_2pow127_diagonal_no_overflow() -> None:
    """Diagonal values near the FP32 / BF16 max (2.25e38 = 1.32 * 2^127): halve-before-sum keeps them finite where
    `0.5 * (acc + acc^T)` overflows (2 * 2.25e38 > FP32 max); off-diagonal / non-overflow entries unchanged."""
    s_big = torch.tensor(1.5e19, dtype=torch.bfloat16)
    sq = (s_big.double() ** 2).float()                       # exact single-product FP32 accumulator value
    assert torch.isfinite(sq) and not torch.isfinite(sq * 2)
    exp = sq.to(torch.bfloat16).cuda()
    # syrk: X = s in column 0 of every row -> X X^T = s^2 everywhere (diagonal tiles symmetrized)
    K, R, C = 3, 2048, 128
    X = torch.zeros(K, R, C, dtype=torch.bfloat16, device="cuda")
    X[:, :, 0] = s_big
    assert g14o.syrk_supported(X, None, square=False)
    out = g14o.g14_batched_syrk_bf16(X)
    torch.cuda.synchronize()
    assert bool(torch.isfinite(out.float()).all()) and bool((out == exp).all())
    old = g14o._SLOTS["w3_syrk"].original()(X, use_tma=True)                # unfixed upstream reference
    assert not bool(torch.isfinite(old.float().diagonal(dim1=1, dim2=2)).all())   # the bug the fix removes
    # poly: A with symmetric off-diagonal pairs (i, i^1) = s -> A^2 = s^2 I (diag acc ~ 1.32 * 2^127)
    A = torch.zeros(K, R, R, dtype=torch.bfloat16, device="cuda")
    idx = torch.arange(R, device="cuda")
    A[:, idx, idx ^ 1] = s_big
    outp = g14o.g14_batched_ns_poly_from_A(A, 1.0, 1.0, 1.0)
    torch.cuda.synchronize()
    d = outp.diagonal(dim1=1, dim2=2)
    assert bool(torch.isfinite(outp.float()).all()) and bool((d == exp).all())
    assert bool((outp[:, idx, idx ^ 1] == s_big.cuda()).all())


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_poly_diagonal_order_is_bA_plus_cA2_then_aI() -> None:
    """A = 2^15 I, (a, b, c) = (1, 2^15, -1): exact (b A + c A^2) + a = (2^30 - 2^30) + 1 = 1, whereas the wrong order
    (a + b A) + c A^2 = (1 + 2^30) - 2^30 = 0 in FP32 (BF16-visible difference)."""
    K, R = 3, 2048
    A = torch.zeros(K, R, R, dtype=torch.bfloat16, device="cuda")
    A.diagonal(dim1=1, dim2=2).fill_(2.0 ** 15)
    out = g14o.g14_batched_ns_poly_from_A(A, 1.0, 2.0 ** 15, -1.0)
    ref = g14o._SLOTS["w3_poly"].original()(A, 1.0, 2.0 ** 15, -1.0, use_tma=True)
    torch.cuda.synchronize()
    assert bool((out.diagonal(dim1=1, dim2=2) == 1.0).all())
    off = out.clone()
    off.diagonal(dim1=1, dim2=2).zero_()
    assert int(off.float().abs().sum()) == 0 and _ndiff(out, ref) == 0
    wrong = (torch.tensor(1.0) + torch.tensor(2.0 ** 30)) + torch.tensor(-(2.0 ** 30))
    assert float(wrong) == 0.0                                              # the order matters for this input


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_aliased_out_never_corrupts_input() -> None:
    torch.manual_seed(11)
    a, b, c = COEFFS[0]
    X = (torch.randn(8, 2048, 2048, device="cuda") / 2048 ** 0.5).to(torch.bfloat16)
    A = g14o._SLOTS["w3_syrk"].original()(X, use_tma=True)
    ref_s = g14o.g14_batched_syrk_bf16(X)
    ref_p = g14o.g14_batched_ns_poly_from_A(A, a, b, c)
    Xa, Aa = X.clone(), A.clone()
    r = g14o.g14_batched_syrk_bf16(Xa, out=Xa)                             # out IS the input
    assert r is Xa and _ndiff(Xa, ref_s) == 0
    r = g14o.g14_batched_ns_poly_from_A(Aa, a, b, c, out=Aa)
    assert r is Aa and _ndiff(Aa, ref_p) == 0
    big = torch.zeros(9, 2048, 2048, device="cuda", dtype=torch.bfloat16)  # partial overlap (shifted by 1 matrix)
    big[:8].copy_(A)
    r = g14o.g14_batched_ns_poly_from_A(big[:8], a, b, c, out=big[1:])
    assert _ndiff(big[1:], ref_p) == 0
    # a mis-typed / mis-shaped aliasing out is rejected (no silent cast through copy_)
    with pytest.raises(ValueError):
        g14o.g14_batched_ns_poly_from_A(A, a, b, c, out=A.view(torch.int16))
    with pytest.raises(ValueError):
        g14o.g14_batched_syrk_bf16(X, out=X[:4])
    w3 = importlib.import_module(_W3)
    g14o.install_g14_opt_step(syrk=True, route_bias=False)
    try:
        g14o.G14O_STATS.clear()
        Aa = A.clone()
        w3.triton_batched_ns_poly_from_A(Aa, a, b, c, out=Aa)               # through the installed drop-in
        Xa = X.clone()
        w3.triton_batched_syrk_bf16(Xa, out=Xa)
        assert _ndiff(Aa, ref_p) == 0 and _ndiff(Xa, ref_s) == 0
        assert g14o.G14O_STATS.get("poly_alias_copy") == 1 and g14o.G14O_STATS.get("syrk_alias_copy") == 1
    finally:
        g14o.uninstall_g14_opt_step(syrk=True, route_bias=False)
    torch.cuda.synchronize()


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_bias_prop_under_inference_mode() -> None:
    orig = g14o._SLOTS["layers_bias_prop"].original()
    torch.manual_seed(12)
    cnt = torch.randint(0, 50000, (4, 64), device="cuda")
    with torch.inference_mode():
        b1 = torch.randn(4, 64, device="cuda") * 0.01                       # inference tensors (no version counter)
        b2 = b1.clone()
        assert b2.is_inference()
        orig(b1, cnt, rate=0.01)
        g14o.g14_update_lossfree_bias_prop(b2, cnt, rate=0.01)              # must not raise
    assert _ndiff(b1, b2) == 0
    b3 = torch.randn(4, 64, device="cuda")                                   # normal tensor still bumps _version
    v0 = b3._version
    g14o.g14_update_lossfree_bias_prop(b3, cnt, rate=0.01)
    assert b3._version > v0
