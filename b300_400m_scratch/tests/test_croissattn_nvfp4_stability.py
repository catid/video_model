"""CroissAttn NVFP4 stability contract for the Triton `nvfp4_mlp` / `nvfp4_qkv` quantizers (#990).

Gap #2: every E4M3 block scale is the bit-exact upward ceiling of `amax_blk / (6 * s_global)`, so the block max
never exceeds `FP4_MAX = 6.0` and is never `satfinite`-clipped (plain RN rounded the scale down on ~half the targets).
Gap #1: forward-saved col operands (consumed only by the backward dW/dX GEMMs) use SR with a fresh seed whenever
`use_bwd_sr`, cutting the Monte-Carlo expected-gradient bias; row operands (forward GEMMs) stay RTN.
"""

from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

import second_opt.vos.nvfp4_mlp as nm  # noqa: E402
import second_opt.vos.nvfp4_qkv as nq  # noqa: E402

_CROISS_DIR = os.path.join(os.path.dirname(__file__), "..", ".cache", "croissattn_repo")


def _e4m3_positive_table(device: torch.device) -> torch.Tensor:
    """All finite positive E4M3 values (subnormals included), ascending."""
    codes = torch.arange(1, 0x7F, dtype=torch.uint8, device=device)
    return codes.view(torch.float8_e4m3fn).float()


def _ceil_reference(t: torch.Tensor) -> torch.Tensor:
    """Independent reference: smallest finite positive E4M3 value >= t (0 -> 0), t in [0, 448]."""
    lv = _e4m3_positive_table(t.device)
    idx = torch.searchsorted(lv, t.contiguous()).clamp_max(lv.numel() - 1)
    return torch.where(t > 0, lv[idx], torch.zeros_like(t))


def _ceil_targets(device: torch.device) -> torch.Tensor:
    lv = _e4m3_positive_table(device)
    mids = 0.5 * (lv[1:] + lv[:-1])
    up = torch.nextafter(lv, torch.full_like(lv, float("inf")))
    dn = torch.nextafter(lv, torch.zeros_like(lv))
    g = torch.Generator(device="cpu").manual_seed(990)
    rnd = torch.exp2(torch.empty(200_000).uniform_(-12.0, 8.807, generator=g)).to(device)
    tiny = torch.tensor([0.0, 1e-30, 2.0**-12, 2.0**-10, 2.0**-9.5, 2.0**-6, 447.9, 448.0], device=device)
    t = torch.cat([lv, mids, up, dn, rnd, tiny]).clamp(0.0, 448.0)
    return t.float()


if nm._HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _ceil_probe_kernel(t_ptr, o_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        t = tl.load(t_ptr + offs, mask=m, other=0.0)
        s = nm._e4m3_ceil(t)
        tl.store(o_ptr + offs, tl.cast(s, tl.uint8, bitcast=True), mask=m)


def test_ceil_e4m3_bit_exact_torch_triton_and_croissattn() -> None:
    dev = torch.device("cuda")
    t = _ceil_targets(dev)
    ref = _ceil_reference(t)
    got_t = nm._ceil_e4m3_torch(t).float()
    assert torch.equal(got_t, ref), f"torch ceil mismatches: {(got_t != ref).sum().item()}"
    assert bool((got_t >= t).all())
    if nm._HAS_TRITON:
        out = torch.empty(t.numel(), dtype=torch.uint8, device=dev)
        _ceil_probe_kernel[(triton.cdiv(t.numel(), 1024),)](t, out, t.numel(), BLOCK=1024)
        got_k = out.view(torch.float8_e4m3fn).float()
        assert torch.equal(got_k, ref), f"triton ceil mismatches: {(got_k != ref).sum().item()}"
    # RN would have rounded a large share of scales DOWN (the bug being fixed).
    rn = t.to(torch.float8_e4m3fn).float()
    assert float((rn < t).float().mean()) > 0.2
    # CroissAttn's table omits E4M3 subnormals; bit-exact for t >= 2^-6 (its smallest level), tighter below.
    croiss_nvfp4 = os.path.join(_CROISS_DIR, "croissattn", "nvfp4.py")
    if not os.path.exists(croiss_nvfp4):
        pytest.skip("CroissAttn reference repo not present")
    sys.path.insert(0, os.path.abspath(_CROISS_DIR))
    try:
        from croissattn.nvfp4 import _ceil_e4m3 as croiss_ceil
    finally:
        sys.path.pop(0)
    pos = t > 0
    c = croiss_ceil(t)
    normal = t >= 2.0**-6
    assert torch.equal(got_t[normal], c[normal])
    sub = pos & ~normal
    assert bool((got_t[sub] >= t[sub]).all()) and bool((got_t[sub] <= c[sub]).all())


def _block_view_max(x: torch.Tensor) -> torch.Tensor:
    """[R, C] -> per-16-block (along C) abs max, [R, C // 16]."""
    R, C = x.shape
    return x.abs().view(R, C // 16, 16).amax(dim=-1)


@pytest.mark.parametrize("backend", ["triton", "pytorch"])
def test_block_max_never_clipped_rows_and_cols(backend: str) -> None:
    """With ceil scales the block-max element decodes to >= its true value (no `satfinite` clip)."""
    dev = torch.device("cuda")
    if backend == "triton" and not nm._HAS_TRITON:
        pytest.skip("Triton required")
    torch.manual_seed(7)
    R, C = 256, 512
    # Wide per-block dynamic range (but normal-range scales) so many targets fall between E4M3 codes.
    blk_scale = torch.exp2(torch.empty(R, C // 16, device=dev).uniform_(-5.0, 0.0))
    x = (torch.randn(R, C, device=dev) * blk_scale.repeat_interleave(16, dim=1)).to(torch.bfloat16)
    empty = x.new_empty((0,))
    if backend == "triton":
        qr, sr, qc, sc, sg = nm._nvfp4_quant_dual_v1(x, empty, 0, False, False, 0, True, True)
    else:
        qr, sr, qc, sc, sg, _ = nm._nvfp4_single_load_pytorch_impl(x, empty, 0, False, False, 0, True, True)
    deq_r = nm.dequantize_nvfp4_reference(qr, sr, sg, use_rht=False)[:R, :C]
    deq_c = nm.dequantize_nvfp4_reference(qc, sc, sg, use_rht=False)[:C, :R]
    xf = x.float()
    for deq, src in ((deq_r, xf), (deq_c, xf.t().contiguous())):
        amax = _block_view_max(src)
        dmax = _block_view_max(deq)
        # Ceil scale s >= amax/6 and at most one normal-range E4M3 ulp (12.5%) above -> RTN(amax/s) == 6.
        assert bool((dmax >= amax * (1.0 - 1e-6)).all()), f"clipped blocks: {(dmax < amax * (1 - 1e-6)).sum().item()}"
        assert bool((dmax <= amax * 1.125 * (1.0 + 1e-6)).all())


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0))


def _mc_stats(run, refs: dict[str, torch.Tensor], n: int) -> dict[str, tuple[float, float, float]]:
    """Return {name: (bias = ||E[g]-ref||/||ref||, mean single-draw cosine, rel variance)} over `n` SR draws."""
    acc = {k: torch.zeros_like(v) for k, v in refs.items()}
    acc2 = {k: 0.0 for k in refs}
    cos = {k: 0.0 for k in refs}
    draws = []
    for _ in range(n):
        g = run()
        draws.append(g)
        for k in refs:
            acc[k] += g[k].float()
            cos[k] += _cos(g[k], refs[k])
    out = {}
    for k, ref in refs.items():
        mean = acc[k] / n
        for g in draws:
            acc2[k] += float((g[k].float() - mean).square().sum())
        var = acc2[k] / max(n - 1, 1) / float(ref.float().square().sum())
        out[k] = (_rel(mean, ref), cos[k] / n, var)
    return out


def _mlp_case(path: str, dev: torch.device):
    torch.manual_seed(990)
    M, K, H = 1024, 512, 1024
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.5
    r = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.5
    nw = 1.0 + 0.1 * torch.randn(K, device=dev)
    w1 = torch.randn(H, K, device=dev) / K**0.5
    w2 = torch.randn(K, H, device=dev) / H**0.5
    gy = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.5
    ring = nm.create_nvfp4_amax_ring(dev) if path != "mlp_exact" else None

    xr, rr, nwr, w1r, w2r = [t.float().detach().requires_grad_(True) for t in (x, r, nw, w1, w2)]
    if path == "fused_rmsnorm":
        xs = xr + rr
        h = xs * torch.rsqrt(xs.square().mean(-1, keepdim=True) + 1e-6) * nwr
    else:
        h = xr
    yr = F.linear(F.relu(F.linear(h, w1r)).square(), w2r)
    (yr * gy.float()).sum().backward()
    refs = {"dx": xr.grad, "dw1": w1r.grad, "dw2": w2r.grad}

    def run():
        xa, ra, w1a, w2a = [t.clone().requires_grad_(True) for t in (x, r, w1, w2)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if path == "fused_rmsnorm":
                _, y = nm.fused_add_rmsnorm_nvfp4_relu2_mlp(
                    xa, ra, nw, w1a, w2a, use_rht=True, use_bwd_sr=True, amax_ring=ring
                )
            else:
                y = nm.nvfp4_relu2_mlp(
                    xa, w1a, w2a, use_rht=True, use_bwd_sr=True, amax_ring=ring,
                    use_gluon_fwd=(path == "mlp_gluon_fwd"),
                )
        (y.float() * gy.float()).sum().backward()
        return {"dx": xa.grad, "dw1": w1a.grad, "dw2": w2a.grad}

    return run, refs, ring


def _linear_case(path: str, dev: torch.device):
    torch.manual_seed(991)
    M, K, N = 1024, 512, 512
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.5
    w = torch.randn(N, K, device=dev) / K**0.5
    gy = torch.randn(M, N, device=dev, dtype=torch.bfloat16) * 0.5
    ring = nq.create_nvfp4_qkv_amax_ring(dev) if path == "linear_q1_ring" else None
    xr, wr = x.float().requires_grad_(True), w.clone().requires_grad_(True)
    (F.linear(xr, wr) * gy.float()).sum().backward()
    refs = {"dx": xr.grad, "dw": wr.grad}

    def run():
        xa, wa = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = nq.nvfp4_linear_q1(xa, wa, amax_ring=ring, use_rht=True, use_bwd_sr=True)
        (y.float() * gy.float()).sum().backward()
        return {"dx": xa.grad, "dw": wa.grad}

    return run, refs, ring


def _qkv_shared_case(dev: torch.device):
    torch.manual_seed(992)
    B, L, D = 2, 512, 512
    x = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16) * 0.5
    r = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16) * 0.5
    nw = 1.0 + 0.1 * torch.randn(D, device=dev)
    wq = torch.randn(D, D, device=dev) / D**0.5
    wk = torch.randn(D, D, device=dev) / D**0.5
    wv = torch.randn(D, D, device=dev) / D**0.5
    gq = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16) * 0.5
    gk = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16) * 0.5
    gv = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16) * 0.5
    ring = nq.create_nvfp4_qkv_amax_ring(dev)
    xr, rr, nwr, wqr, wkr, wvr = [t.float().detach().requires_grad_(True) for t in (x, r, nw, wq, wk, wv)]
    xs = xr + rr
    h = xs * torch.rsqrt(xs.square().mean(-1, keepdim=True) + 1e-6) * nwr
    loss_r = (F.linear(h, wqr) * gq.float() + F.linear(h, wkr) * gk.float() + F.linear(h, wvr) * gv.float()).sum()
    loss_r.backward()
    refs = {"dx": xr.grad, "dwq": wqr.grad, "dwk": wkr.grad, "dwv": wvr.grad}

    def run():
        xa, ra, nwa, wqa, wka, wva = [t.clone().requires_grad_(True) for t in (x, r, nw, wq, wk, wv)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, _, q, k, v = nq.fused_add_rmsnorm_shared_qkv_nvfp4(
                xa, ra, nwa, wqa, wka, wva, amax_ring=ring, use_rht=True, use_bwd_sr=True
            )
        (q.float() * gq.float() + k.float() * gk.float() + v.float() * gv.float()).sum().backward()
        return {"dx": xa.grad, "dwq": wqa.grad, "dwk": wka.grad, "dwv": wva.grad}

    return run, refs, ring


def _bhld_case(dev: torch.device):
    torch.manual_seed(993)
    B, H, L, D = 2, 8, 512, 64
    C = H * D
    a = torch.randn(B, H, L, D, device=dev, dtype=torch.bfloat16) * 0.5
    wo = torch.randn(C, C, device=dev) / C**0.5
    gy = torch.randn(B, L, C, device=dev, dtype=torch.bfloat16) * 0.5
    ring = nq.create_nvfp4_qkv_amax_ring(dev)
    ar, wor = a.float().requires_grad_(True), wo.clone().requires_grad_(True)
    y_r = F.linear(ar.transpose(1, 2).reshape(B, L, C), wor)
    (y_r * gy.float()).sum().backward()
    refs = {"da": ar.grad, "dwo": wor.grad}

    def run():
        aa, woa = a.clone().requires_grad_(True), wo.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = nq.fused_bhld_out_proj_nvfp4(aa, woa, amax_ring=ring, use_rht=True, use_bwd_sr=True)
        (y.float() * gy.float()).sum().backward()
        return {"da": aa.grad, "dwo": woa.grad}

    return run, refs, ring


_MC_PATHS = [
    "mlp_exact",
    "mlp_ring",
    "fused_rmsnorm",
    "mlp_gluon_fwd",
    "linear_q1_exact",
    "linear_q1_ring",
    "shared_qkv_ring",
    "bhld_out_proj",
]
_MC_RESULTS: dict[str, dict] = {}


@pytest.mark.parametrize("path", _MC_PATHS)
def test_fwd_col_sr_cuts_expected_gradient_bias(path: str) -> None:
    """Monte-Carlo E[grad] bias over 64 SR draws: col-SR (new) vs RTN col (pre-CroissAttn), same ceil scales."""
    dev = torch.device("cuda")
    if not nm.is_nvfp4_available(dev):
        pytest.skip("Blackwell NVFP4 required")
    if path == "mlp_gluon_fwd" and nm._get_nvfp4_gluon_sm103() is None:
        pytest.skip("Gluon sm_103 fwd unavailable")
    if path == "shared_qkv_ring":
        run, refs, ring = _qkv_shared_case(dev)
    elif path == "bhld_out_proj":
        run, refs, ring = _bhld_case(dev)
    elif path.startswith("linear"):
        run, refs, ring = _linear_case(path, dev)
    else:
        run, refs, ring = _mlp_case(path, dev)
    prev = nm.set_nvfp4_fwd_col_sr(True)
    try:
        for _ in range(3):  # seed the delayed amax ring
            run()
        res = {}
        for mode in (False, True):
            nm.set_nvfp4_fwd_col_sr(mode)
            nm.seed_nvfp4_sr_rank(0, 1234)
            res[mode] = _mc_stats(run, refs, 64)
    finally:
        nm.set_nvfp4_fwd_col_sr(prev)
    _MC_RESULTS[path] = res
    for k in refs:
        b0, c0, v0 = res[False][k]
        b1, c1, v1 = res[True][k]
        print(f"\n[{path}] {k:4s} bias RTN-col={b0:.4e} SR-col={b1:.4e} ({b0 / max(b1, 1e-30):.2f}x) | "
              f"cos {c0:.5f}->{c1:.5f} | relvar {v0:.3e}->{v1:.3e}")
    for k in refs:
        b0, c0, v0 = res[False][k]
        b1, c1, v1 = res[True][k]
        assert b1 < b0, f"{path}/{k}: col-SR did not reduce E[grad] bias ({b0:.4e} -> {b1:.4e})"
        # Honest variance trade: single-draw cosine may drop slightly (measured <= 0.012), never collapse.
        assert c0 - c1 < 0.02 and c1 > 0.93, f"{path}/{k}: single-draw cosine {c0:.4f} -> {c1:.4f}"
        assert v1 < 2.5 * v0, f"{path}/{k}: SR-col variance blew up ({v0:.3e} -> {v1:.3e})"


def test_fwd_col_sr_row_payload_unchanged_and_deterministic() -> None:
    """Row (forward GEMM) payload is RTN regardless of col-SR; col payload is reproducible per seed."""
    dev = torch.device("cuda")
    if not nm._HAS_TRITON:
        pytest.skip("Triton required")
    torch.manual_seed(5)
    x = torch.randn(512, 512, device=dev, dtype=torch.bfloat16)
    empty = x.new_empty((0,))
    base = nm._nvfp4_quant_dual_v1(x, empty, 0, True, False, 0, True, True)
    a = nm._nvfp4_quant_dual_v1(x, empty, 0, True, False, 4242, True, True, use_sr_col=True)
    b = nm._nvfp4_quant_dual_v1(x, empty, 0, True, False, 4242, True, True, use_sr_col=True)
    c = nm._nvfp4_quant_dual_v1(x, empty, 0, True, False, 4243, True, True, use_sr_col=True)
    u8 = lambda t: t.view(torch.uint8)  # noqa: E731
    assert torch.equal(u8(a[0]), u8(base[0])) and torch.equal(u8(a[1]), u8(base[1]))  # row RTN untouched
    assert torch.equal(u8(a[2]), u8(b[2])) and torch.equal(u8(a[3]), u8(b[3]))  # deterministic per seed
    assert not torch.equal(u8(a[2]), u8(c[2]))  # fresh seed -> fresh draw
    assert not torch.equal(u8(a[2]), u8(base[2]))  # col actually stochastic


def test_rmsnorm_sr_seed_not_specialized_fast_launch() -> None:
    """K2 & K4 must have `do_not_specialize=('sr_seed',)` so seeds {0, 1, 16, 17} share one ABI in fast launch."""
    dev = torch.device("cuda")
    if not nm._HAS_TRITON:
        pytest.skip("Triton required")
    assert "sr_seed" in getattr(nm._rmsnorm_nvfp4_single_load_128x128_kernel, "do_not_specialize", ())
    assert "sr_seed" in getattr(nq._wave7_rmsnorm_nvfp4_128x128_kernel, "do_not_specialize", ())
    torch.manual_seed(11)
    x = torch.randn(256, 512, device=dev, dtype=torch.bfloat16)
    r = torch.randn(256, 512, device=dev, dtype=torch.bfloat16)
    nw = 1.0 + 0.1 * torch.randn(512, device=dev)
    # Drive K2 and K4 across seed values that would otherwise trigger `== 1` (ABI drop) and `% 16 == 0` ('D') specs.
    orig_next = nm._next_sr_seed
    q_orig_next = nq._next_sr_seed
    seeds = iter([1, 16, 17, 32, 1, 16, 17, 32])
    nm._next_sr_seed = lambda: next(seeds)
    nq._next_sr_seed = nm._next_sr_seed
    try:
        cols_k2 = []
        for _ in range(4):
            out = nm._fused_rmsnorm_nvfp4_w6_v1(x, r, nw, 1e-6, True, True, True, True, True, True, True)
            assert torch.isfinite(out[0]).all()
            cols_k2.append(out[4].view(torch.uint8).clone())
        cols_k4 = []
        for _ in range(4):
            out = nq._exec_rmsnorm_nvfp4_quant(x, r, nw, 1e-6, True, False, True, True, True, use_sr_col=True)
            assert torch.isfinite(out[0]).all()
            cols_k4.append(out[5].view(torch.uint8).clone())
    finally:
        nm._next_sr_seed = orig_next
        nq._next_sr_seed = q_orig_next
    torch.cuda.synchronize()
    # Distinct seeds -> distinct stochastic col draws (proves seed=1 wasn't dropped / frozen to 0).
    assert not torch.equal(cols_k2[0], cols_k2[1]) and not torch.equal(cols_k2[1], cols_k2[2])
    assert not torch.equal(cols_k4[0], cols_k4[1]) and not torch.equal(cols_k4[1], cols_k4[2])


def _iter_compiled(fn):
    caches = getattr(fn, "device_caches", None) or {}
    for entry in caches.values():
        cache = entry[0] if isinstance(entry, tuple) else entry
        for ck in getattr(cache, "values", lambda: [])():
            yield ck


def test_modified_kernels_zero_spills() -> None:
    """Every compiled variant of the ceil / col-SR kernels that ran in this session has 0 spills, SMEM <= 48 KiB."""
    if not nm._HAS_TRITON:
        pytest.skip("Triton required")
    dev = torch.device("cuda")
    # Exercise MLP (K1, K2) + QKV shared/linear/BHLD (K4, K5, K6) so all col-SR variants are compiled.
    for path in ("mlp_exact", "mlp_ring", "fused_rmsnorm"):
        run, _, _ = _mlp_case(path, dev)
        run()
        run()
    for path in ("linear_q1_exact", "linear_q1_ring"):
        run, _, _ = _linear_case(path, dev)
        run()
        run()
    for fn_case in (_qkv_shared_case, _bhld_case):
        run, _, _ = fn_case(dev)
        run()
        run()
    import triton

    seen = 0
    for mod in (nm, nq):
        for name in dir(mod):
            fn = getattr(mod, name)
            if not isinstance(fn, triton.runtime.jit.JITFunction):
                continue
            for ck in _iter_compiled(fn):
                if hasattr(ck, "_init_handles"):
                    ck._init_handles()
                spills = int(getattr(ck, "n_spills", 0) or 0)
                smem = int(getattr(getattr(ck, "metadata", None), "shared", 0) or 0)
                assert spills == 0, f"{name} spilled {spills}"
                assert smem <= 48 * 1024, f"{name} SMEM {smem} B"
                seen += 1
    assert seen >= 4, f"expected compiled NVFP4 kernels, saw {seen}"
