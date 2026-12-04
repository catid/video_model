"""Tests for G14-B GO #1/#2 integration `g14_gmoe_bwd_sm103` (bit-exact GMoE routed-expert backward drop-in)."""
from __future__ import annotations

import ast
import inspect
import os
import re
from pathlib import Path

import pytest
import torch

from gb300_speedup_lab.walnut_h4k4_lab import g14_gmoe_bwd_sm103 as gb

CUDA = torch.cuda.is_available()
CACHE_TMP = Path(os.environ.get("TMPDIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_fp8k"))


def _g8():
    from gb300_speedup_lab.walnut_h4k4_lab import g8_gmoe_gather_opt as g8

    return g8


def test_source_hygiene() -> None:
    src = Path(gb.__file__).read_text(encoding="utf-8")
    for bad in ("subquadratic_ops_torch", "tvm_ffi", "import warp", "from warp", "quack", ".gemini"):
        assert bad not in src, bad
    for fn in ast.walk(ast.parse(src)):
        if isinstance(fn, ast.FunctionDef) and any("jit" in ast.unparse(d) for d in fn.decorator_list):
            assert "atomic" not in ast.unparse(fn), fn.name


def test_signature_cpu() -> None:
    g8 = _g8()
    orig = gb._STATE["orig"] or g8._bwd_v2_impl
    assert inspect.signature(gb._dropin) == inspect.signature(orig)
    assert inspect.signature(gb.g14_bwd_v2_impl).parameters.keys() == inspect.signature(orig).parameters.keys()


def _route(S, seed, sigma=1.2, E=256, k=4, n_empty=8):
    g8 = _g8()
    from second_opt.vos.gmoe import triton_grouped as tg

    g = torch.Generator(device="cuda").manual_seed(seed)
    logp = torch.randn(E, device="cuda", generator=g) * sigma
    logp[torch.randperm(E, device="cuda", generator=g)[:n_empty]] = -float("inf")
    idx = torch.empty(S, k, device="cuda", dtype=torch.int64)
    for i in range(0, S, 65536):
        u = torch.rand(min(65536, S - i), E, device="cuda", generator=g).clamp_min(1e-20)
        idx[i:i + 65536] = torch.topk(logp[None, :] - torch.log(-torch.log(u)), k, dim=1).indices
    src, slot, inv, offs = g8._route_full(idx, E, k)
    te, ts = tg.build_tile_map(offs, src.numel(), 128)
    return g, src, slot, inv, offs, te, ts


def _args(S, seed, sigma=1.2, E=256, k=4, D=512, F=384, zero_gate=0.02, poison=False):
    g8 = _g8()
    g, src, slot, inv, offs, te, ts = _route(S, seed, sigma, E, k)
    R = src.numel()
    dout = torch.randn(S, D, device="cuda", generator=g).to(torch.bfloat16)
    x = torch.randn(S, D, device="cuda", generator=g).to(torch.bfloat16)
    gate = torch.rand(S, k, device="cuda", generator=g)
    gate[torch.rand(S, k, device="cuda", generator=g) < zero_gate] = 0
    if poison:  # NaN/Inf in rows only reached through gate == 0 routes must never leak into dW
        dead_tok = (gate == 0).any(1).nonzero().flatten()[:16]
        dout[dead_tok[:8]] = float("nan")
        x[dead_tok[8:]] = float("inf")
        gate[dead_tok] = 0
    w1 = (torch.randn(E, 2 * F, D, device="cuda", generator=g) * D ** -0.5).to(torch.bfloat16)
    w2 = (torch.randn(E, D, F, device="cuda", generator=g) * F ** -0.5).to(torch.bfloat16)
    h = (torch.randn(R, 2 * F, device="cuda", generator=g) * 2).to(torch.bfloat16)
    h[:64, :9] = 0  # exact zeros exercise the a == 0 / silu == 0 guards
    return (dout, x, gate, w1, w2, h, src, slot, inv, offs, te, ts, k, 0, g8.DAU_G8, True, True)


def _ndiff(a, b):
    ai = a.view(torch.int16) if a.dtype == torch.bfloat16 else a.view(torch.int32)
    bi = b.view(torch.int16) if b.dtype == torch.bfloat16 else b.view(torch.int32)
    return int((ai != bi).sum())


def _orig():
    return gb._original()


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("case", [(4096, 1, 1.2, False), (65536, 2, 0.3, False), (262144, 3, 1.2, False),
                                  (131072, 4, 2.5, True), (12345, 5, 1.2, True)])
def test_bwd_bit_exact_vs_g8(case) -> None:
    S, seed, sigma, poison = case
    args = _args(S, seed, sigma, poison=poison)
    gb.G14B_STATS.clear()
    ref = _orig()(*args)
    new = gb.g14_bwd_v2_impl(*args)
    torch.cuda.synchronize()
    assert gb.G14B_STATS.get("bwd_g14") == 1, gb.G14B_STATS
    for a, b, nm in zip(ref, new, ("dx", "dgate", "dw1", "dw2")):
        assert a.shape == b.shape and a.dtype == b.dtype, nm
        assert _ndiff(a, b) == 0, (nm, case)
    assert torch.isfinite(new[2]).all() and torch.isfinite(new[3]).all()


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_dau32_bit_exact() -> None:
    g8 = _g8()
    from triton.tools.tensor_descriptor import TensorDescriptor as TD

    for S, seed in ((4096, 7), (262144, 8)):
        g, src, slot, inv, offs, te, ts = _route(S, seed)
        R = src.numel()
        E, D, F = 256, 512, 384
        dout = torch.randn(S, D, device="cuda", generator=g).to(torch.bfloat16)
        w2 = (torch.randn(E, D, F, device="cuda", generator=g) * D ** -0.5).to(torch.bfloat16)
        dog = dout.index_select(0, src.long()).contiguous()
        nv = int(offs[-1])
        ref = torch.full((R, F), float("nan"), device="cuda")
        ad = TD.from_tensor(dog, block_shape=[128, 64])
        bd = TD.from_tensor(w2.view(E * D, F), block_shape=[64, 128])
        g8._g8_dau32_kernel[(te.numel() * (F // 128),)](ad, bd, offs, te, ts, ref, D, F, F // 128, BM=128, BN=128,
                                                        BK=64, num_warps=4, num_stages=3)
        out = torch.full((R, F), float("nan"), device="cuda")
        gb.launch_dau32(dout, w2, offs, (te, ts), out, src)
        torch.cuda.synchronize()
        assert _ndiff(ref[:nv], out[:nv]) == 0, S


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_fallbacks_and_patcher() -> None:
    g8 = _g8()
    args = list(_args(8192, 11))
    orig = g8._bwd_v2_impl
    assert gb.install_g14_gmoe_bwd()["refs"] == 1 and gb.install_g14_gmoe_bwd()["refs"] == 2
    assert g8._bwd_v2_impl is gb._dropin
    try:
        gb.G14B_STATS.clear()
        for mod in ({14: g8.DAU_PROD_FUSED}, {15: False}, {16: False}):  # dau_impl / non-FP32 dW -> original
            a2 = list(args)
            for i, v in mod.items():
                a2[i] = v
            ref = orig(*a2)
            got = g8._bwd_v2_impl(*a2)
            for a, b in zip(ref, got):
                assert a.dtype == b.dtype and _ndiff(a, b) == 0
        assert gb.G14B_STATS == {"bwd_fallback": 3}, gb.G14B_STATS
        got = g8._bwd_v2_impl(*args)
        assert gb.G14B_STATS.get("bwd_g14") == 1
    finally:
        assert gb.uninstall_g14_gmoe_bwd()["refs"] == 1
        assert gb.uninstall_g14_gmoe_bwd() == {"refs": 0, "restored": 1, "buried": 0}
    assert g8._bwd_v2_impl is orig
    # buried under a later wrapper: inactive pass-through to the recorded original, re-activated in place
    gb.install_g14_gmoe_bwd()
    ours = g8._bwd_v2_impl
    wrap = lambda *a: ours(*a)  # noqa: E731
    g8._bwd_v2_impl = wrap
    try:
        assert gb.uninstall_g14_gmoe_bwd() == {"refs": 0, "restored": 0, "buried": 1}
        gb.G14B_STATS.clear()
        wrap(*args)
        assert gb.G14B_STATS == {"bwd_passthrough": 1}
        gb.install_g14_gmoe_bwd()
        assert g8._bwd_v2_impl is wrap
        wrap(*args)
        assert gb.G14B_STATS.get("bwd_g14") == 1
        gb.uninstall_g14_gmoe_bwd()
    finally:
        while gb._STATE["refs"] > 0:
            gb.uninstall_g14_gmoe_bwd()
        g8._bwd_v2_impl = orig
        gb._STATE["orig"] = None
    assert g8._bwd_v2_impl is orig


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_autograd_custom_op_end_to_end() -> None:
    """Through the real G8 custom op + autograd: grads bit-identical with the drop-in installed."""
    g8 = _g8()
    torch.manual_seed(0)
    S, E, k, D, F = 16384, 256, 4, 512, 384
    x0 = torch.randn(S, D, device="cuda").to(torch.bfloat16)
    logits = torch.randn(S, E, device="cuda")
    idx = logits.topk(k, dim=1).indices
    gate0 = torch.softmax(logits.gather(1, idx), dim=1)
    w1_0 = torch.randn(E, 2 * F, D, device="cuda") * D ** -0.5
    w2_0 = torch.randn(E, D, F, device="cuda") * F ** -0.5
    dy = torch.randn(S, D, device="cuda").to(torch.bfloat16)

    def run():
        x = x0.clone().requires_grad_(True)
        gate = gate0.clone().requires_grad_(True)
        w1 = w1_0.clone().requires_grad_(True)
        w2 = w2_0.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = g8.g8_expert_ffn_v2(x, idx, gate, w1, w2, 0)
        out.backward(dy)
        return [t.grad for t in (x, gate, w1, w2)]

    ref = run()
    gb.install_g14_gmoe_bwd()
    try:
        gb.G14B_STATS.clear()
        new = run()
        assert gb.G14B_STATS.get("bwd_g14", 0) >= 1, gb.G14B_STATS
    finally:
        gb.uninstall_g14_gmoe_bwd()
    for a, b in zip(ref, new):
        assert _ndiff(a, b) == 0


@pytest.mark.skipif(not CUDA, reason="CUDA driver required for Triton compile targets")
def test_ptxas_sm103a_zero_spills_and_scan() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    out_dir = CACHE_TMP / "ptxas_audit_g14b"
    out_dir.mkdir(parents=True, exist_ok=True)
    R, E, D, F = 1 << 21, 256, 512, 384
    a = torch.empty(R // 4, D, dtype=torch.bfloat16, device="cuda")
    w2 = torch.empty(E, D, F, dtype=torch.bfloat16, device="cuda")
    te = torch.empty(R // 128 + E, dtype=torch.int32, device="cuda")
    out = torch.empty(R, F, dtype=torch.float32, device="cuda")
    ck = gb.launch_dau32(a, w2, te, (te, te), out, te, warmup=True)
    assert int(ck.metadata.shared) <= 227 * 1024
    ptx = ck.asm["ptx"]
    assert not re.search(r"^\s*(@!?%p\d+\s+)?(atom|red)\.", ptx, re.M)
    # cp.async (generic proxy) -> tcgen05 (async proxy) operand handoff needs the cross-proxy fence (#2508)
    assert "fence.proxy.async.shared::cta" in ptx
    found = scan(ptx)
    assert len(found) <= 1 and all(all(b.split()[-1].rstrip(";") == "1" for b in f[2]) for f in found), found
    assert tuple(ptxas_stats(ptx, tmp_dir=str(out_dir))[1:]) == (0, 0, 0)
