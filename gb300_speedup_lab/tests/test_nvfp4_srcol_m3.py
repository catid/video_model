"""Walnut Guardrail #2 / CroissAttn Gap #1 tests for the lab NVFP4 quantizers (`nvfp4_mlp.py`, `nvfp4_fused_rmsnorm.py`).

Covers (CPU + GB300):
  - forward col-SR (`use_sr_col`, `SR_COL` constexpr, col stream `seed ^ 0x5A5A5A5A`) with the row operand kept RTN,
  - `use_sr_col=False` == legacy 8-arg call (bit-identical) and == upstream bb0530a RTN path,
  - Triton col-SR bit-exact vs upstream `second_opt.vos.nvfp4_mlp` Triton (same Murmur3/PTX `cvt.rs` stream),
    PyTorch fallback col-SR bit-exact vs upstream fallback (same `torch.Generator` stream),
  - unbiasedness of col-SR over many seeds (Triton + PyTorch fallback),
  - seeds drawn only when SR is actually on, kill switch (`set_nvfp4_fwd_col_sr` / `SECOND_OPT_NVFP4_FWD_COL_SR=0`),
  - Guardrail #1 `is_weight` (FP32 weights -> BF16 before amax/quant), GPU int32 CUDA-graph-safe SR seed (XOR + LCG),
  - FakeTensor / AutocastCUDA / opcheck schema for the new trailing args.

Run:
    source /home/catid/video_model/gb300_speedup_lab/infra/env.sh
    CUDA_VISIBLE_DEVICES="" $GB300_PYTHON -m pytest -q gb300_speedup_lab/tests/test_nvfp4_srcol_m3.py
    gb300_speedup_lab/infra/gpu_lock.sh -- $GB300_PYTHON -m pytest -q gb300_speedup_lab/tests/test_nvfp4_srcol_m3.py
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from functorch.compile import make_boxed_func
from torch._dynamo.backends.common import aot_autograd
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils.checkpoint import checkpoint

_REPO_ROOT = Path(__file__).resolve().parents[2]
# Only make the lab package importable when it is not already (never shadow a PYTHONPATH-selected upstream overlay;
# `second_opt` itself always comes from PYTHONPATH -- see `test_upstream_import_path_honours_pythonpath`).
if importlib.util.find_spec("gb300_speedup_lab") is None:
    sys.path.append(str(_REPO_ROOT))

import second_opt.vos.nvfp4_mlp as up  # noqa: E402

from gb300_speedup_lab.fp8_trunk import nvfp4_fused_rmsnorm as rn  # noqa: E402
from gb300_speedup_lab.fp8_trunk import nvfp4_mlp as m  # noqa: E402

HAS_CUDA = torch.cuda.is_available()
HAS_BLACKWELL = HAS_CUDA and torch.cuda.get_device_capability(0)[0] >= 10
DEVS = ["cpu"] + (["cuda"] if HAS_CUDA else [])
UP_HAS_IS_WEIGHT = "is_weight" in str(up._nvfp4_quant_dual_v1._opoverload._schema)


def _u8(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().reshape(-1).view(torch.uint8)


def _beq(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(_u8(a), _u8(b))


def _all_beq(xs, ys) -> bool:
    return all(_beq(a, b) for a, b in zip(xs, ys, strict=True))


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    d = bf.norm().item()
    return (af - bf).norm().item() / max(d, 1e-12)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.detach().float().reshape(1, -1), b.detach().float().reshape(1, -1)).item())


def _inputs(dev: str, R: int = 200, C: int = 256, seed: int = 1234):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(R, C, generator=g) * 0.7).to(dev, torch.bfloat16)
    da = (torch.randn(R, C, generator=g) * 0.3).to(dev, torch.bfloat16)
    return x, da


def _col_dequant(qc, sc, sg, R: int, use_rht: bool) -> torch.Tensor:
    return m.dequantize_nvfp4_reference(qc, sc, sg, use_rht=use_rht)[:, :R].t()


@pytest.fixture
def seed_counter(monkeypatch):
    """Count `_next_sr_seed()` draws through both lab modules (rmsnorm imported the name)."""
    calls = {"n": 0}
    base = [0x1234567]

    def fake():
        calls["n"] += 1
        base[0] = (base[0] * 1664525 + 1013904223) & 0x7FFFFFFF
        return base[0]

    monkeypatch.setattr(m, "_next_sr_seed", fake)
    monkeypatch.setattr(rn, "_next_sr_seed", fake)
    return calls


@pytest.fixture
def col_sr_switch():
    prev = up.set_nvfp4_fwd_col_sr(True)
    yield
    up.set_nvfp4_fwd_col_sr(prev)


@pytest.fixture
def zero_gpu_seed():
    """Ensure the GPU SR seed buffer reads 0 during the test (bit-identity with host-seed-only) and restore it."""
    if not HAS_CUDA:
        yield None
        return
    buf = m._lab_gpu_sr_seed_buf(torch.device("cuda", torch.cuda.current_device()))
    saved = buf.clone()
    buf.zero_()
    yield buf
    buf.copy_(saved)


# =============================================================================
# 1. Kill switch / gate wiring (CPU)
# =============================================================================


def test_fwd_col_sr_gate_is_upstreams_single_kill_switch(col_sr_switch):
    assert m._fwd_col_sr is up._fwd_col_sr and m.set_nvfp4_fwd_col_sr is up.set_nvfp4_fwd_col_sr
    assert rn._fwd_col_sr is up._fwd_col_sr
    assert m._fwd_col_sr(True) is True and m._fwd_col_sr(False) is False
    prev = up.set_nvfp4_fwd_col_sr(False)
    try:
        assert prev is True
        assert m._fwd_col_sr(True) is False and rn._fwd_col_sr(True) is False
    finally:
        up.set_nvfp4_fwd_col_sr(True)


def test_fwd_col_sr_env_kill_switch_subprocess():
    code = (
        "import gb300_speedup_lab.fp8_trunk.nvfp4_mlp as m, second_opt.vos.nvfp4_mlp as up;"
        "print(int(m._fwd_col_sr(True)), int(up._fwd_col_sr(True)))"
    )
    for env_val, want in (("0", "0 0"), ("1", "1 1")):
        env = dict(os.environ, SECOND_OPT_NVFP4_FWD_COL_SR=env_val, CUDA_VISIBLE_DEVICES="")
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300,
                             cwd=str(_REPO_ROOT))
        assert out.returncode == 0, out.stderr
        assert out.stdout.strip().splitlines()[-1] == want


def test_next_sr_seed_delegates_to_upstream_stream():
    prev_c, prev_s = up._SR_STEP_COUNTER, up._SR_RANK_SEEDED
    try:
        up._SR_STEP_COUNTER, up._SR_RANK_SEEDED = 777, True
        a = m._next_sr_seed()
        up._SR_STEP_COUNTER = 777
        assert a == up._next_sr_seed() == (777 * 1664525 + 1013904223) & 0x7FFFFFFF
    finally:
        up._SR_STEP_COUNTER, up._SR_RANK_SEEDED = prev_c, prev_s


# =============================================================================
# 2. Quantizer semantics: off == legacy, row stays RTN, col stream, upstream parity
# =============================================================================


@pytest.mark.parametrize("dev", DEVS)
def test_use_sr_col_false_is_bit_identical_to_legacy_call(dev, zero_gpu_seed):
    x, da = _inputs(dev)
    e = x.new_empty((0,))
    for fm in (0, 1, 2):
        for rht in (False, True):
            for sr in (False, True):
                for nr, nc in ((True, True), (True, False), (False, True)):
                    a = m._nvfp4_quant_dual_v1(x, da if fm == 2 else e, fm, rht, sr, 4242, nr, nc)
                    b = m._nvfp4_quant_dual_v1(x, da if fm == 2 else e, fm, rht, sr, 4242, nr, nc, False, False)
                    assert _all_beq(a, b), (fm, rht, sr, nr, nc)
    w = (torch.rand(256) + 0.5).to(dev)
    for rht in (False, True):
        a = rn._fused_rmsnorm_nvfp4_quant_v1(x, da, w, 1e-6, True, True, True, rht, True, True)
        b = rn._fused_rmsnorm_nvfp4_quant_v1(x, da, w, 1e-6, True, True, True, rht, True, True, False)
        assert _all_beq(a, b)


@pytest.mark.parametrize("dev", DEVS)
def test_col_sr_keeps_row_rtn_and_uses_col_seed_stream(dev, zero_gpu_seed):
    x, da = _inputs(dev)
    e = x.new_empty((0,))
    for fm in (0, 1, 2):
        for rht in (False, True):
            aux = da if fm == 2 else e
            rtn = m._nvfp4_quant_dual_v1(x, aux, fm, rht, False, 0, True, True)
            col = m._nvfp4_quant_dual_v1(x, aux, fm, rht, False, 9001, True, True, True)
            full = m._nvfp4_quant_dual_v1(x, aux, fm, rht, True, 9001, True, True)
            # Row operand (forward GEMM) stays RTN, scales (ceil E4M3) are SR-independent
            assert _beq(col[0], rtn[0]) and _beq(col[1], rtn[1]) and _beq(col[3], rtn[3]) and _beq(col[4], rtn[4])
            # Col operand is SR'd with exactly the full-SR col stream (`seed ^ 0x5A5A5A5A`)
            assert _beq(col[2], full[2]) and _beq(col[3], full[3])
            assert not _beq(col[2], rtn[2])
            # need_col=False: use_sr_col is a no-op
            r_only = m._nvfp4_quant_dual_v1(x, aux, fm, rht, False, 9001, True, False, True)
            r_rtn = m._nvfp4_quant_dual_v1(x, aux, fm, rht, False, 0, True, False)
            assert _all_beq(r_only, r_rtn)


def test_cpu_fallback_col_sr_bit_exact_vs_upstream_fallback():
    x, da = _inputs("cpu", R=136, C=192)
    e = x.new_empty((0,))
    for fm in (0, 1, 2):
        for rht in (False, True):
            for sr, src in ((False, False), (False, True), (True, False), (True, True)):
                aux = da if fm == 2 else e
                lab = m._nvfp4_quant_dual_v1(x, aux, fm, rht, sr, 31337, True, True, src)
                ref = up._nvfp4_quant_dual_v1(x, aux, fm, rht, sr, 31337, True, True, src)
                assert _all_beq(lab, ref), (fm, rht, sr, src)


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ PTX cvt.rs.e2m1x4 required")
def test_triton_col_sr_bit_exact_vs_upstream_triton(zero_gpu_seed):
    for R, C in ((200, 256), (384, 512), (64, 128)):
        x, da = _inputs("cuda", R=R, C=C, seed=R + C)
        e = x.new_empty((0,))
        for fm in (0, 1, 2):
            for rht in (False, True):
                for sr, src in ((False, False), (False, True), (True, False), (True, True)):
                    aux = da if fm == 2 else e
                    for nr, nc in ((True, True), (False, True)):
                        lab = m._nvfp4_quant_dual_v1(x, aux, fm, rht, sr, 271828, nr, nc, src)
                        ref = up._nvfp4_quant_dual_v1(x, aux, fm, rht, sr, 271828, nr, nc, src)
                        assert _all_beq(lab, ref), (R, C, fm, rht, sr, src, nr, nc)


# =============================================================================
# 3. Unbiasedness of forward col-SR (Triton + PyTorch fallback)
# =============================================================================


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("rht", [False, True])
def test_col_sr_unbiased_over_seeds(dev, rht, zero_gpu_seed):
    R, C = 128, 128
    g = torch.Generator().manual_seed(404 + int(rht))
    x = (torch.randn(R, C, generator=g) * 0.5).to(dev, torch.bfloat16)
    e = x.new_empty((0,))
    n = 96 if dev == "cuda" else 48
    acc = torch.zeros(R, C, device=dev, dtype=torch.float32)
    for t in range(n):
        q = m._nvfp4_quant_dual_v1(x, e, 0, rht, False, 1000 + 7919 * t, True, True, True)
        acc += _col_dequant(q[2], q[3], q[4], R, rht)
        if t == 0:
            row_rtn = m.dequantize_nvfp4_reference(q[0], q[1], q[4], use_rht=rht)[:R]
    mean = acc / n
    q_rtn = m._nvfp4_quant_dual_v1(x, e, 0, rht, False, 0, True, True)
    col_rtn = _col_dequant(q_rtn[2], q_rtn[3], q_rtn[4], R, rht)
    xf = x.float()
    rtn_err = _rel_l2(col_rtn, xf)
    sr_err = _rel_l2(mean, xf)
    assert sr_err < 0.35 * rtn_err, (sr_err, rtn_err)
    # mean signed error ~ 0 (no clipping bias thanks to ceil E4M3 scales): |E[q] - x| averaged << quant step
    bias = (mean - xf).mean().abs().item()
    assert bias < 2e-3 * xf.abs().mean().item() + 1e-4, bias
    # row stays deterministic RTN across seeds
    assert _beq(row_rtn, m.dequantize_nvfp4_reference(q_rtn[0], q_rtn[1], q_rtn[4], use_rht=rht)[:R])


@pytest.mark.parametrize("dev", DEVS)
def test_rmsnorm_col_sr_row_rtn_and_unbiased(dev, zero_gpu_seed, seed_counter):
    R, D = 192, 256
    g = torch.Generator().manual_seed(77)
    x = (torch.randn(R, D, generator=g)).to(dev, torch.bfloat16)
    res = (torch.randn(R, D, generator=g) * 0.5).to(dev, torch.bfloat16)
    w = (torch.rand(D, generator=g) + 0.5).to(dev)
    for rht in (False, True):
        rtn = rn._fused_rmsnorm_nvfp4_quant_v1(x, res, w, 1e-6, True, True, True, rht, True, True)
        n0 = seed_counter["n"]
        outs = [rn._fused_rmsnorm_nvfp4_quant_v1(x, res, w, 1e-6, True, True, True, rht, True, True, True)
                for _ in range(48 if dev == "cuda" else 24)]
        assert seed_counter["n"] - n0 == len(outs)  # exactly one seed per col-SR call
        for o in outs:
            # x_sum, rstd, q_row, s_row, s_col, s_global_row, s_global_col identical to RTN
            for i in (0, 1, 2, 3, 5, 6, 7):
                assert _beq(o[i], rtn[i]), i
        assert not _beq(outs[0][4], outs[1][4])  # fresh col noise per call
        Rp = rtn[4].shape[1] * 2
        assert Rp >= R
        y = (x.float() + res.float())
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6) * w.float()
        mean = torch.stack([_col_dequant(o[4], o[5], o[7], R, rht) for o in outs]).mean(0)
        col_rtn = _col_dequant(rtn[4], rtn[5], rtn[7], R, rht)
        assert _rel_l2(mean, y) < 0.5 * _rel_l2(col_rtn, y), (rht, _rel_l2(mean, y), _rel_l2(col_rtn, y))
        # need_col=False -> no seed drawn, no-op
        n1 = seed_counter["n"]
        o = rn._fused_rmsnorm_nvfp4_quant_v1(x, res, w, 1e-6, True, True, True, rht, True, False, True)
        assert seed_counter["n"] == n1 and _beq(o[2], rtn[2])


# =============================================================================
# 4. Seed drawing only when SR is on
# =============================================================================


@pytest.mark.parametrize("dev", DEVS)
def test_auto_sr_draws_seed_only_when_sr_on(dev, seed_counter, zero_gpu_seed):
    x, _ = _inputs(dev)
    e = x.new_empty((0,))
    cases = [  # (use_sr, need_col, use_sr_col, draws)
        (False, True, False, 0),
        (False, False, True, 0),
        (False, True, True, 1),
        (True, False, False, 1),
        (True, True, True, 1),
    ]
    for use_sr, nc, src, draws in cases:
        n0 = seed_counter["n"]
        m._nvfp4_quant_dual_auto_sr_v1(x, e, 0, True, use_sr, True, nc, src, False)
        assert seed_counter["n"] - n0 == draws, (use_sr, nc, src)
    n0 = seed_counter["n"]
    rn._fused_rmsnorm_nvfp4_quant_v1(x, x, (torch.rand(256) + 0.5).to(dev), 1e-6, True, True, True, True, True, True)
    assert seed_counter["n"] == n0


# =============================================================================
# 5. Guardrail #1 is_weight
# =============================================================================


@pytest.mark.parametrize("dev", DEVS)
def test_is_weight_rounds_fp32_weights_to_bf16(dev, zero_gpu_seed):
    g = torch.Generator().manual_seed(5)
    w32 = (torch.randn(256, 512, generator=g) * 0.05).to(dev)
    e = w32.new_empty((0,))
    for rht in (False, True):
        a = m._nvfp4_quant_dual_v1(w32, e, 0, rht, False, 0, True, True, False, True)
        b = m._nvfp4_quant_dual_v1(w32.to(torch.bfloat16), e, 0, rht, False, 0, True, True, False, False)
        assert _all_beq(a, b), rht
        c = m._nvfp4_quant_dual_v1(w32.to(torch.bfloat16), e, 0, rht, False, 0, True, True, False, True)
        assert _all_beq(b, c)  # no-op on BF16 inputs
    # activations (is_weight=False) keep FP32 precision: s_global from the unrounded amax
    a = m._nvfp4_quant_dual_v1(w32, e, 0, False, False, 0, True, True)
    assert abs(a[4].item() - w32.abs().max().item() / m.NVFP4_MAX_PRODUCT) <= 1e-6 * a[4].item()
    if UP_HAS_IS_WEIGHT:
        for rht in (False, True):
            lab = m._nvfp4_quant_dual_v1(w32, e, 0, rht, False, 0, True, True, False, True)
            ref = up._nvfp4_quant_dual_v1(w32, e, 0, rht, False, 0, True, True, False, True)
            assert _all_beq(lab, ref), rht


# =============================================================================
# 6. GPU int32 CUDA-graph-safe SR seed
# =============================================================================


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA required")
def test_gpu_seed_eager_ignored_capture_xor_and_lcg(zero_gpu_seed):
    """GPU seed policy (upstream S14 / fp8-kernels wave6+7): eager runs -- explicit or auto seeds -- never read the
    buffer (deterministic); under CUDA-graph capture the kernel seed is `host_seed ^ load(buf)`."""
    buf = zero_gpu_seed
    x, da = _inputs("cuda")
    e = x.new_empty((0,))
    w = (torch.rand(256) + 0.5).cuda()
    host, gv = 0x13579B, 0x2468ACE
    eager0 = m._nvfp4_quant_dual_v1(x, e, 0, True, True, host, True, True, True)
    buf.fill_(gv)
    assert _all_beq(eager0, m._nvfp4_quant_dual_v1(x, e, 0, True, True, host, True, True, True))  # buffer ignored
    xor_ref = m._nvfp4_quant_dual_v1(x, e, 0, True, True, host ^ gv, True, True, True)
    orig = rn._next_sr_seed
    try:
        rn._next_sr_seed = lambda: host
        rms_eager = rn._fused_rmsnorm_nvfp4_quant_v1(x, da, w, 1e-6, True, True, True, True, True, True, True)
        rn._next_sr_seed = lambda: host ^ gv
        rms_xor_ref = rn._fused_rmsnorm_nvfp4_quant_v1(x, da, w, 1e-6, True, True, True, True, True, True, True)
        rn._next_sr_seed = lambda: host
        buf.zero_()
        assert _all_beq(rms_eager, rn._fused_rmsnorm_nvfp4_quant_v1(x, da, w, 1e-6, True, True, True, True, True, True, True))
        # capture both ops with host seed `host`; replay with buf = gv -> identical to eager with `host ^ gv`
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            m._nvfp4_quant_dual_v1(x, e, 0, True, True, host, True, True, True)
            rn._fused_rmsnorm_nvfp4_quant_v1(x, da, w, 1e-6, True, True, True, True, True, True, True)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            q_cap = m._nvfp4_quant_dual_v1(x, e, 0, True, True, host, True, True, True)
            r_cap = rn._fused_rmsnorm_nvfp4_quant_v1(x, da, w, 1e-6, True, True, True, True, True, True, True)
    finally:
        rn._next_sr_seed = orig
    buf.fill_(gv)
    g.replay()
    torch.cuda.synchronize()
    assert _all_beq(q_cap, xor_ref) and _all_beq(r_cap, rms_xor_ref)
    buf.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert _all_beq(q_cap, eager0) and _all_beq(r_cap, rms_eager)
    # LCG advance helper + the runtime-gated op is a no-op in eager
    buf.fill_(12345)
    m._lab_advance_gpu_sr_seed(torch.device("cuda"))
    assert int(buf.item()) == (12345 * 1664525 + 1013904223) & 0x7FFFFFFF
    v = int(buf.item())
    m._lab_advance_gpu_sr_seed_if_capturing(buf)
    m._maybe_advance_gpu_sr_seed_in_capture(x, True)
    assert int(buf.item()) == v
    assert m._lab_gpu_sr_seed_buf("cuda").data_ptr() == buf.data_ptr()


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ NVFP4 F.scaled_mm required")
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("fwd_col_sr", [True, False])
def test_cuda_graph_replay_of_real_mlp_draws_fresh_sr_noise(fused, fwd_col_sr, zero_gpu_seed, col_sr_switch):
    """Capture the REAL lab MLP fwd+bwd (no manual seed bump): the Fn's own in-graph advance must refresh the SR
    noise every replay (both full col+bwd SR and bwd-only SR when `fwd_col_sr=False`), while RTN fwd is invariant."""
    up.set_nvfp4_fwd_col_sr(fwd_col_sr)
    x0, r0, nw0, w10, w20, dy = _mlp_case(wdt=torch.bfloat16)
    ts = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]

    def step():
        if fused:
            xs, y = rn.fused_add_rmsnorm_nvfp4_relu2_mlp(*ts, use_rht=True, use_bwd_sr=True)
            (y.float() * dy.float()).sum().add(xs.float().sum() * 0.01).backward()
        else:
            y = m.nvfp4_relu2_mlp(ts[0], ts[3], ts[4], use_rht=True, use_bwd_sr=True)
            y.backward(dy)
        return y

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            step()
            for t in ts:
                t.grad = None
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = step()
    w2 = ts[4]
    g.replay()
    torch.cuda.synchronize()
    y1, d1 = y.clone(), w2.grad.clone()
    g.replay()
    torch.cuda.synchronize()
    y2, d2 = y.clone(), w2.grad.clone()
    assert _beq(y1, y2)
    assert not _beq(d1, d2), f"SR noise frozen across CUDA-graph replays (fused={fused}, fwd_col_sr={fwd_col_sr})"
    assert torch.isfinite(d1).all() and torch.isfinite(d2).all()


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ NVFP4 F.scaled_mm required")
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("fwd_col_sr", [True, False])
def test_compile_fullgraph_keeps_ringless_gpu_seed_advance(fused, fwd_col_sr, col_sr_switch, zero_gpu_seed):
    """`torch.compile(fullgraph=True)` + AOTAutograd must trace exactly one mutating runtime-gated advance op in the
    forward graph (and zero in backward), including bwd-only SR (`fwd_col_sr=False`)."""
    up.set_nvfp4_fwd_col_sr(fwd_col_sr)
    x0, r0, nw0, w10, w20, dy = _mlp_case(wdt=torch.bfloat16)
    fw_codes, bw_codes = [], []

    def backend(gm, example_inputs):
        return aot_autograd(
            fw_compiler=lambda g, _: (fw_codes.append(g.code), make_boxed_func(g.forward))[1],
            bw_compiler=lambda g, _: (bw_codes.append(g.code), make_boxed_func(g.forward))[1],
        )(gm, example_inputs)

    torch._dynamo.reset()
    if fused:
        fn = torch.compile(
            lambda a, r, nw, b, c: rn.fused_add_rmsnorm_nvfp4_relu2_mlp(a, r, nw, b, c, use_rht=True, use_bwd_sr=True)[1],
            backend=backend,
            fullgraph=True,
        )
        args = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]
        y_e = rn.fused_add_rmsnorm_nvfp4_relu2_mlp(x0, r0, nw0, w10, w20, use_rht=True, use_bwd_sr=True)[1]
    else:
        fn = torch.compile(
            lambda a, b, c: m.nvfp4_relu2_mlp(a, b, c, use_rht=True, use_bwd_sr=True),
            backend=backend,
            fullgraph=True,
        )
        args = [t.clone().requires_grad_(True) for t in (x0, w10, w20)]
        y_e = m.nvfp4_relu2_mlp(x0, w10, w20, use_rht=True, use_bwd_sr=True)
    y = fn(*args)
    y.backward(dy)
    assert _beq(y, y_e) and torch.isfinite(args[-1].grad).all()
    assert len(fw_codes) == 1 and fw_codes[0].count("lab_advance_gpu_sr_seed_if_capturing") == 1, fw_codes
    assert all("lab_advance_gpu_sr_seed_if_capturing" not in c for c in bw_codes), bw_codes
    torch._dynamo.reset()


# =============================================================================
# 7. FakeTensor / AutocastCUDA / opcheck
# =============================================================================


def test_fake_and_schema_with_new_trailing_args():
    with FakeTensorMode() as mode:
        fx = mode.from_tensor(torch.randn(200, 256))
        fe = mode.from_tensor(torch.empty((0,)))
        fw = mode.from_tensor(torch.rand(256))
        q = m._nvfp4_quant_dual_v1(fx, fe, 0, True, False, 0, True, True, True, True)
        assert q[0].shape == (256, 128) and q[2].shape == (256, 128) and q[0].dtype == torch.float4_e2m1fn_x2
        q = m._nvfp4_quant_dual_auto_sr_v1(fx, fe, 0, True, False, True, True, True, True)
        assert q[2].shape == (256, 128) and q[3].dtype == torch.float8_e4m3fn
        o = rn._fused_rmsnorm_nvfp4_quant_v1(fx, fx, fw, 1e-6, True, True, True, True, True, True, True)
        assert o[4].shape == (256, 128) and o[6].shape == (1,)
    for op in (m._nvfp4_quant_dual_v1, m._nvfp4_quant_dual_auto_sr_v1, rn._fused_rmsnorm_nvfp4_quant_v1):
        sch = str(op._opoverload._schema)
        assert "bool use_sr_col=False" in sch, sch
    assert "bool is_weight=False" in str(m._nvfp4_quant_dual_v1._opoverload._schema)
    x = torch.randn(136, 128).to(torch.bfloat16)
    torch.library.opcheck(
        m._nvfp4_quant_dual_v1, (x, x.new_empty((0,)), 0, True, False, 11, True, True, True, False),
        test_utils=("test_schema", "test_faketensor", "test_autograd_registration"),
    )


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA required")
def test_autocast_passes_new_args_through(zero_gpu_seed):
    x = torch.randn(200, 256, device="cuda")
    e = x.new_empty((0,))
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        a = m._nvfp4_quant_dual_v1(x, e, 0, True, False, 99, True, True, True, False)
    b = m._nvfp4_quant_dual_v1(x.to(torch.bfloat16), e, 0, True, False, 99, True, True, True, False)
    assert _all_beq(a, b)


# =============================================================================
# 8. Module-level: NVFP4ReLU2MLP / FusedNorm2 forward wiring (GB300)
# =============================================================================


def _mlp_case(dev="cuda", wdt=torch.float32):
    g = torch.Generator().manual_seed(99)
    M, K, H = 384, 512, 1024
    x = (torch.randn(M, K, generator=g) * 0.5).to(dev, torch.bfloat16)
    r = (torch.randn(M, K, generator=g) * 0.5).to(dev, torch.bfloat16)
    nw = (torch.rand(K, generator=g) + 0.5).to(dev)
    w1 = (torch.randn(H, K, generator=g) * 0.04).to(dev, wdt)
    w2 = (torch.randn(K, H, generator=g) * 0.04).to(dev, wdt)
    dy = torch.randn(M, K, generator=g).to(dev, torch.bfloat16)
    return x, r, nw, w1, w2, dy


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ NVFP4 F.scaled_mm required")
@pytest.mark.parametrize("fused", [False, True])
def test_mlp_forward_col_sr_wiring_kill_switch_and_seed_counts(fused, seed_counter, col_sr_switch, zero_gpu_seed):
    x0, r0, nw0, w10, w20, dy = _mlp_case()

    def run(bsr: bool):
        x, r, nw, w1, w2 = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]
        n0 = seed_counter["n"]
        if fused:
            xs, y = rn.fused_add_rmsnorm_nvfp4_relu2_mlp(x, r, nw, w1, w2, use_rht=True, use_bwd_sr=bsr)
        else:
            xs, y = None, m.nvfp4_relu2_mlp(x, w1, w2, use_rht=True, use_bwd_sr=bsr)
        n_fwd = seed_counter["n"] - n0
        loss = (y.float() * dy.float()).sum() + (xs.float().sum() * 0.01 if fused else 0.0)
        loss.backward()
        n_tot = seed_counter["n"] - n0
        grads = [t.grad.clone() for t in ((x, r, nw, w1, w2) if fused else (x, w1, w2))]
        return y.detach(), grads, n_fwd, n_tot

    y_on, g_on, nf_on, nt_on = run(True)
    assert nf_on == 4  # x/h2, w1, a, w2 col operands -> one fresh seed each
    assert nt_on == 6  # + dY and dH backward SR
    up.set_nvfp4_fwd_col_sr(False)
    y_off, g_off, nf_off, nt_off = run(True)
    assert nf_off == 0 and nt_off == 2
    up.set_nvfp4_fwd_col_sr(True)
    y_nosr, g_nosr, nf_nosr, nt_nosr = run(False)
    assert nf_nosr == 0 and nt_nosr == 0  # no SR anywhere -> zero seeds drawn
    # Row operands stay RTN -> forward output is bit-identical whether col SR is on or killed
    assert _beq(y_on, y_off) and _beq(y_on, y_nosr)
    # dW grads consume the SR'd col operands -> differ from the col-RTN grads, but stay as accurate vs an FP32
    # reference (SR trades a little per-step variance for zero bias; upstream bb0530a makes the same trade).
    assert not _beq(g_on[-1], g_off[-1])
    xr, rr, nwr, w1r, w2r = [t.detach().clone().float().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]
    if fused:
        xs_r = xr + rr
        h2 = xs_r * torch.rsqrt(xs_r.square().mean(-1, keepdim=True) + 1e-6) * nwr
        y_r = F.linear(F.relu(F.linear(h2, w1r)).square(), w2r)
        ((y_r * dy.float()).sum() + xs_r.sum() * 0.01).backward()
        refs = [xr.grad, rr.grad, nwr.grad, w1r.grad, w2r.grad]
    else:
        y_r = F.linear(F.relu(F.linear(xr, w1r)).square(), w2r)
        (y_r * dy.float()).sum().backward()
        refs = [xr.grad, w1r.grad, w2r.grad]
    for i, (a, b, ref) in enumerate(zip(g_on, g_off, refs, strict=True)):
        c_on, c_off = _cos(a, ref), _cos(b, ref)
        assert c_on > 0.85 and c_on >= c_off - 0.05, (i, c_on, c_off)


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ NVFP4 F.scaled_mm required")
def test_mlp_dw_unbiased_with_col_sr_vs_bf16(col_sr_switch, zero_gpu_seed):
    """E[dW2] over SR seeds approaches the BF16 reference dW2 at least as well as the col-RTN estimate."""
    x0, _, _, w10, w20, dy = _mlp_case(wdt=torch.bfloat16)
    xr, w1r, w2r = [t.detach().clone().float().requires_grad_(True) for t in (x0, w10, w20)]
    (F.linear(F.relu(F.linear(xr, w1r)).square(), w2r) * dy.float()).sum().backward()

    def dw2(n: int, on: bool) -> torch.Tensor:
        up.set_nvfp4_fwd_col_sr(on)
        acc = torch.zeros_like(w20, dtype=torch.float32)
        for _ in range(n):
            w2 = w20.clone().requires_grad_(True)
            (m.nvfp4_relu2_mlp(x0, w10, w2, use_rht=True, use_bwd_sr=True).float() * dy.float()).sum().backward()
            acc += w2.grad.float()
        return acc / n

    e_on = _rel_l2(dw2(32, True), w2r.grad)
    e_off = _rel_l2(dw2(32, False), w2r.grad)
    up.set_nvfp4_fwd_col_sr(True)
    assert e_on < e_off * 1.02 + 1e-3, (e_on, e_off)


# =============================================================================
# 9. #1506 regressions: tags, empty inputs, FP16 autocast is_weight, rmsnorm fallback, wide-D CUDA fallback, b6 path
# =============================================================================


def test_seed_drawing_ops_are_tagged_nondeterministic_seeded(col_sr_switch):
    for op in (torch.ops.gb300_lab.nvfp4_quant_dual_auto_sr_v1.default,
               torch.ops.gb300_lab.fused_rmsnorm_nvfp4_quant_v1.default):
        assert torch.Tag.nondeterministic_seeded in op.tags, op
    # Verify AOTAutograd CSE / min-cut does NOT deduplicate back-to-back auto-SR calls on identical inputs.
    g = torch.Generator().manual_seed(17)
    x = torch.randn(128, 128, generator=g, dtype=torch.bfloat16, requires_grad=True)
    e = x.new_empty((0,))
    w = torch.rand(128, generator=g, dtype=torch.float32) + 0.5

    def two_calls(a):
        ad = a.detach()
        q1 = m._nvfp4_quant_dual_auto_sr_v1(ad, e, 0, True, False, True, True, True, False)
        q2 = m._nvfp4_quant_dual_auto_sr_v1(ad, e, 0, True, False, True, True, True, False)
        r1 = rn._fused_rmsnorm_nvfp4_quant_v1(ad, ad, w, 1e-6, True, False, False, True, True, True, True)
        r2 = rn._fused_rmsnorm_nvfp4_quant_v1(ad, ad, w, 1e-6, True, False, False, True, True, True, True)
        return q1[2], q2[2], r1[4], r2[4], a * 2.0

    torch._dynamo.reset()
    qc1, qc2, rc1, rc2, y = torch.compile(two_calls, backend="aot_eager", fullgraph=True)(x)
    y.sum().backward()
    assert not _beq(qc1, qc2) and not _beq(rc1, rc2)
    torch._dynamo.reset()


def test_upstream_import_path_honours_pythonpath():
    """The b6a1e0c overlay run must import upstream from the PYTHONPATH overlay (no sys.path hijack)."""
    for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        cand = Path(entry) / "second_opt" / "vos" / "nvfp4_mlp.py"
        if entry and cand.is_file():
            assert Path(up.__file__).resolve() == cand.resolve(), (up.__file__, cand)
            break
    assert m._up_nv4m is up


@pytest.mark.parametrize("dev", DEVS)
def test_empty_rows_and_shape_guards_quantize_safely(dev):
    for C in (64, 256):
        x = torch.empty((0, C), device=dev, dtype=torch.bfloat16)
        e = x.new_empty((0,))
        w = torch.ones((C,), device=dev, dtype=torch.float32)
        for nr, nc in ((True, True), (True, False), (False, True)):
            q = m._nvfp4_quant_dual_v1(x, e, 0, True, True, 7, nr, nc, True)
            rq = rn._fused_rmsnorm_nvfp4_quant_v1(x, x, w, 1e-6, True, True, True, True, nr, nc, True)
            with FakeTensorMode() as mode:
                fq = m._nvfp4_quant_dual_v1(mode.from_tensor(x), mode.from_tensor(e), 0, True, True, 7, nr, nc, True)
                frq = rn._fused_rmsnorm_nvfp4_quant_v1(
                    mode.from_tensor(x), mode.from_tensor(x), mode.from_tensor(w), 1e-6, True, True, True, True, nr, nc, True
                )
            for a, b in zip(q, fq, strict=True):
                assert tuple(a.shape) == tuple(b.shape) and a.dtype == b.dtype
            for a, b in zip(rq, frq, strict=True):
                assert tuple(a.shape) == tuple(b.shape) and a.dtype == b.dtype
            assert q[4].shape == (1,) and torch.isfinite(q[4]).all()
            assert rq[6].shape == (1,) and torch.isfinite(rq[6]).all()
    # Shape guards on mismatched da / residual / weight
    x1 = torch.ones((64, 64), device=dev, dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        m._nvfp4_quant_dual_v1(x1, x1.new_empty((0,)), 2, True, False, 0, True, True)
    with pytest.raises(ValueError):
        rn._fused_rmsnorm_nvfp4_quant_v1(x1, x1, torch.ones((1,), device=dev), 1e-6, True, True, True, True, True, True)
    with pytest.raises(ValueError):
        rn._fused_rmsnorm_nvfp4_quant_v1(x1, x1.new_empty((0,)), torch.ones((64,), device=dev), 1e-6, True, True, True, True, True, True)


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA required")
def test_fp16_autocast_keeps_is_weight_bf16_rounding_and_misaligned_views(zero_gpu_seed):
    g = torch.Generator().manual_seed(9)
    w32 = (torch.randn(256, 512, generator=g) * 0.05 + 1.003).cuda()
    e = w32.new_empty((0,))
    for rht in (False, True):
        ref = m._nvfp4_quant_dual_v1(w32.to(torch.bfloat16), e, 0, rht, False, 0, True, True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            got = m._nvfp4_quant_dual_v1(w32, e, 0, rht, False, 0, True, True, False, True)
            got2 = m._nvfp4_quant_dual_auto_sr_v1(w32, e, 0, rht, False, True, True, False, True)
        assert _all_beq(got, ref) and _all_beq(got2, ref), rht
    # 8-byte-offset (non-16B-aligned) slice views must match aligned inputs bit-for-bit
    big = torch.randn(130 * 128 + 4, device="cuda", dtype=torch.bfloat16)
    xm = big[4 : 4 + 128 * 128].view(128, 128)
    assert (xm.data_ptr() & 15) != 0
    xa = xm.clone()
    nw = (torch.rand(132, device="cuda") + 0.5)[1:129]
    assert _all_beq(m._nvfp4_quant_dual_v1(xm, xm, 2, True, False, 0, True, True),
                    m._nvfp4_quant_dual_v1(xa, xa, 2, True, False, 0, True, True))
    assert _all_beq(rn._fused_rmsnorm_nvfp4_quant_v1(xm, xm, nw, 1e-6, True, True, True, True, True, True),
                    rn._fused_rmsnorm_nvfp4_quant_v1(xa, xa.clone(), nw.clone(), 1e-6, True, True, True, True, True, True))


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ NVFP4 F.scaled_mm required")
@pytest.mark.parametrize("fused", [False, True])
def test_grad_checkpoint_nonreentrant_replays_sr_seeds_on_shared_weights(fused, seed_counter, col_sr_switch, zero_gpu_seed):
    """Two `checkpoint(use_reentrant=False)` calls sharing `w1, w2, nw` must match eager bit-for-bit and draw no extra seeds."""
    x0, r0, nw0, w10, w20, dy = _mlp_case()

    def run(use_ckpt: bool):
        seed_counter["n"] = 0
        base_saved = [x0.clone().requires_grad_(True), r0.clone().requires_grad_(True),
                      nw0.clone().requires_grad_(True), w10.clone().requires_grad_(True), w20.clone().requires_grad_(True)]
        x, r, nw, w1, w2 = base_saved
        if fused:
            def step_fn(a, res, nwt, p1, p2):
                xs, ym = rn.fused_add_rmsnorm_nvfp4_relu2_mlp(a, res, nwt, p1, p2, use_rht=True, use_bwd_sr=True)
                return xs + ym
            h = checkpoint(step_fn, x, r, nw, w1, w2, use_reentrant=False) if use_ckpt else step_fn(x, r, nw, w1, w2)
            y = checkpoint(step_fn, h, r, nw, w1, w2, use_reentrant=False) if use_ckpt else step_fn(h, r, nw, w1, w2)
            (y.float() * dy.float()).sum().backward()
            return y.detach(), [t.grad.clone() for t in (x, r, nw, w1, w2)], seed_counter["n"]
        else:
            def step_fn(a, p1, p2):
                return m.nvfp4_relu2_mlp(a, p1, p2, use_rht=True, use_bwd_sr=True)
            h = checkpoint(step_fn, x, w1, w2, use_reentrant=False) if use_ckpt else step_fn(x, w1, w2)
            y = checkpoint(step_fn, h, w1, w2, use_reentrant=False) if use_ckpt else step_fn(h, w1, w2)
            (y.float() * dy.float()).sum().backward()
            return y.detach(), [t.grad.clone() for t in (x, w1, w2)], seed_counter["n"]

    state = [0]

    def det_seed():
        state[0] += 1
        return (state[0] * 1664525 + 1013904223) & 0x7FFFFFFF

    m._next_sr_seed = rn._next_sr_seed = det_seed
    state[0] = 0
    y_e, g_e, _ = run(False)
    draws_e = state[0]
    state[0] = 0
    y_c, g_c, _ = run(True)
    draws_c = state[0]
    assert draws_c == draws_e == 12  # 2 layers * (4 fwd col-SR + 2 bwd SR) = 12, zero redraws on recompute!
    assert _beq(y_c, y_e) and _all_beq(g_c, g_e)


@pytest.mark.parametrize("dev", DEVS)
def test_rmsnorm_store_x_sum_does_not_change_codes_and_never_aliases(dev):
    g = torch.Generator().manual_seed(21)
    for xdt in (torch.bfloat16, torch.float32):
        x = (torch.randn(136, 256, generator=g) * 3).to(dev, xdt)
        r = (torch.randn(136, 256, generator=g) * 3).to(dev, xdt)
        w = (torch.rand(256, generator=g) + 0.5).to(dev)
        for has_res in (True, False):
            rr = r if has_res else x.new_empty((0,))
            a = rn._fused_rmsnorm_nvfp4_quant_v1(x, rr, w, 1e-6, has_res, True, True, True, True, True)
            b = rn._fused_rmsnorm_nvfp4_quant_v1(x, rr, w, 1e-6, has_res, False, True, True, True, True)
            for i in range(2, 8):
                assert _beq(a[i], b[i]), (xdt, has_res, i)
            assert a[0].data_ptr() != x.data_ptr()
            if dev == "cpu":
                torch.library.opcheck(
                    rn._fused_rmsnorm_nvfp4_quant_v1, (x, rr, w, 1e-6, has_res, True, True, True, True, True),
                    test_utils=("test_schema",),
                )


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA required")
def test_wide_d_cuda_fallback_keeps_col_rtn_and_draws_no_seed(seed_counter):
    D = 4160
    g = torch.Generator().manual_seed(4)
    x = torch.randn(64, D, generator=g).cuda().to(torch.bfloat16)
    w = (torch.rand(D, generator=g) + 0.5).cuda()
    rtn = rn._fused_rmsnorm_nvfp4_quant_v1(x, x, w, 1e-6, True, True, True, True, True, True)
    n0 = seed_counter["n"]
    sr = rn._fused_rmsnorm_nvfp4_quant_v1(x, x, w, 1e-6, True, True, True, True, True, True, True)
    assert seed_counter["n"] == n0 and _all_beq(rtn, sr)


# =============================================================================
# 10. #1615 M3 v3 regressions: compiled SAC ckpt replay, nested ckpt, cold CG, BF16 FP16-autocast weights, FP32 wgrad
# =============================================================================


def test_m3_v3_compiled_ckpt_replay_nested_ckpt_and_unpatch_cpu(seed_counter, col_sr_switch, monkeypatch):
    """#1615-B1-1 + #1615-B1-2a + #1615-B1-3b + [P2]s on CPU (`aot_eager` fullgraph=True + `mark_dynamic` + 3-level nested ckpt)."""
    from unittest.mock import patch
    from second_opt.vos.models import VOSMLP

    def _cpu_mm(a, sa, sag, bt, sb, sbg, *, output_dtype=torch.bfloat16):
        # Depend on quantized `a` and `bt` values (`bt` is transposed `b_fp4.t()`, so `bt.t()` is contiguous!)
        af = a.view(torch.uint8).float().mean(dim=-1, keepdim=True) * 1e-3
        bf = bt.t().view(torch.uint8).float().mean(dim=-1).unsqueeze(0) * 1e-3
        return (af + bf).expand(a.shape[0], bt.shape[1]).contiguous().to(dtype=output_dtype)

    g = torch.Generator().manual_seed(1615)
    x0 = torch.randn(64, 128, generator=g, dtype=torch.bfloat16)
    r0 = torch.randn(64, 128, generator=g, dtype=torch.bfloat16)
    nw0 = torch.ones(128, dtype=torch.float32)
    w10 = torch.randn(256, 128, generator=g, dtype=torch.float32) * 0.05
    w20 = torch.randn(128, 256, generator=g, dtype=torch.float32) * 0.05

    # 1. `opcheck` on new `draw_eff_sr_seed_v1`, `nvfp4_quant_dual_seeded_v1`, `fused_rmsnorm_nvfp4_quant_seeded_v1`
    sbuf = m._lab_cpu_sr_seed_buf()
    eff_t = m._draw_eff_sr_seed_v1(sbuf, True, False)
    for op, args in (
        (m._draw_eff_sr_seed_v1, (sbuf, True, False)),
        (m._nvfp4_quant_dual_seeded_v1, (x0, x0.new_empty((0,)), eff_t, 0, True, False, True, True, True, False)),
        (rn._fused_rmsnorm_nvfp4_quant_seeded_v1, (x0, r0, nw0, eff_t, 1e-6, True, True, True, True, True, True, True)),
    ):
        torch.library.opcheck(op, args, test_utils=("test_schema", "test_autograd_registration", "test_faketensor"))

    # 2. Compiled `checkpoint(use_reentrant=False)` (`aot_eager, fullgraph=True` + `mark_dynamic`) draws 1 seed per site!
    state = [0]

    def det_seed():
        state[0] += 1
        return (state[0] * 1664525 + 1013904223) & 0x7FFFFFFF

    monkeypatch.setattr(m, "_next_sr_seed", det_seed)
    monkeypatch.setattr(rn, "_next_sr_seed", det_seed)

    with patch.object(m, "_nvfp4_scaled_mm", _cpu_mm), patch.object(rn, "_nvfp4_scaled_mm", _cpu_mm):
        for fused in (False, True):
            def step_fn(xa, ra, nwt, p1, p2, _f=fused):
                if _f:
                    xs, ym = rn.fused_add_rmsnorm_nvfp4_relu2_mlp(xa, ra, nwt, p1, p2, use_rht=True, use_bwd_sr=True)
                    return xs + ym
                return m.nvfp4_relu2_mlp(xa, p1, p2, use_rht=True, use_bwd_sr=True)

            # Eager checkpoint baseline
            state[0] = 0
            ts_e = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]
            ye = checkpoint(step_fn, *ts_e, use_reentrant=False)
            ye.float().sum().backward()
            draws_e = state[0]
            grads_e = [t.grad.clone() if t.grad is not None else None for t in ts_e]

            # Compiled `fullgraph=True` + `mark_dynamic` checkpoint
            torch._dynamo.reset()
            state[0] = 0
            ts_c = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]
            torch._dynamo.mark_dynamic(ts_c[0], 0, min=16, max=512)
            if fused:
                torch._dynamo.mark_dynamic(ts_c[1], 0, min=16, max=512)
            c_ckpt = torch.compile(
                lambda *a: checkpoint(step_fn, *a, use_reentrant=False),
                backend="aot_eager",
                fullgraph=True,
            )
            yc = c_ckpt(*ts_c)
            yc.float().sum().backward()
            draws_c = state[0]
            grads_c = [t.grad.clone() if t.grad is not None else None for t in ts_c]

            assert draws_c == draws_e == 6, f"fused={fused}: compiled ckpt drew {draws_c} vs eager {draws_e}"
            for ge, gc in zip(grads_e, grads_c, strict=True):
                if ge is not None:
                    assert gc is not None and _beq(ge, gc), f"fused={fused}: compiled ckpt grad mismatch"

            # 3-level nested eager `checkpoint(use_reentrant=False)` + shared weights (#1615-B1-2a)
            state[0] = 0
            ts_ne = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]
            h_e = step_fn(*ts_ne)
            z_e = step_fn(h_e, ts_ne[1], ts_ne[2], ts_ne[3], ts_ne[4])
            z_e.float().sum().backward()
            draws_flat = state[0]
            grads_flat = [t.grad.clone() if t.grad is not None else None for t in ts_ne]

            state[0] = 0
            ts_n = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]

            def inner2(xa, ra, nwt, p1, p2):
                h = checkpoint(step_fn, xa, ra, nwt, p1, p2, use_reentrant=False)
                return checkpoint(step_fn, h, ra, nwt, p1, p2, use_reentrant=False)

            def mid(xa, ra, nwt, p1, p2):
                return checkpoint(inner2, xa, ra, nwt, p1, p2, use_reentrant=False)

            z_n = checkpoint(mid, *ts_n, use_reentrant=False)
            z_n.float().sum().backward()
            assert state[0] == draws_flat == 12, f"3-level nested ckpt drew {state[0]} vs {draws_flat}"
            for gf, gn in zip(grads_flat, grads_n := [t.grad for t in ts_n], strict=True):
                if gf is not None:
                    assert gn is not None and _beq(gf, gn)

    # 3. `inference_mode()` does not poison RHT or seed caches
    with torch.inference_mode():
        q16 = m.get_rht16_matrix(torch.device("cpu"))
        q64 = m.get_rht64_block_diag_bf16(torch.device("cpu"))
        sb = m._lab_cpu_sr_seed_buf()
    assert not q16.is_inference() and not q64.is_inference() and not sb.is_inference()

    # 4. `patch_vos_mlp_nvfp4` / `unpatch_vos_mlp_nvfp4` restores exact prior `fp8_active` & skips plain `.module` child
    mlp = VOSMLP(512, 1024, mlp_type="relu2")
    mlp.fp8_active = False
    m.patch_vos_mlp_nvfp4(mlp)
    assert isinstance(mlp, m.NVFP4ReLU2MLP) and mlp.fp8_active is True
    m.unpatch_vos_mlp_nvfp4(mlp)
    assert type(mlp) is VOSMLP and mlp.__dict__.get("fp8_active") is False
    mlp2 = VOSMLP(512, 1024, mlp_type="relu2")
    m.patch_vos_mlp_nvfp4(mlp2)
    m.unpatch_vos_mlp_nvfp4(mlp2)
    assert "fp8_active" not in mlp2.__dict__

    class _Container(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.module = torch.nn.Linear(8, 8)
            self.mlp_main = VOSMLP(512, 1024, mlp_type="relu2")

    cont = _Container()
    res_p = m.patch_vos_mlp_nvfp4(cont)
    assert res_p["patched"] == 1 and isinstance(cont.mlp_main, m.NVFP4ReLU2MLP)
    torch._dynamo.reset()


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ NVFP4 F.scaled_mm required")
def test_m3_v3_cold_cudagraph_bf16_fp16_autocast_and_fp32_wgrad_gpu(col_sr_switch, zero_gpu_seed):
    """#1615-B1-1..4 GPU verification: cold CUDAGraph capture (`0` warmup), `need_bwd=False` non-advance,
    BF16 `65536` weight preservation under FP16 autocast, compiled GPU `checkpoint(use_reentrant=False)`,
    and unrounded FP32 master `dw1`/`dw2` + `grad_x_sum` in `fused_add_rmsnorm_nvfp4_relu2_mlp`."""
    dev = torch.device("cuda", torch.cuda.current_device())

    # 1. BF16 weight (`65536.0` > FP16 max `65504`) under FP16 autocast NEVER narrows to +inf (#1615-B1-4a)
    w_bf16 = torch.full((128, 128), 256.0, device=dev, dtype=torch.bfloat16)
    w_bf16[0, 0] = 65536.0
    e = w_bf16.new_empty((0,))
    ref_bf16 = m._nvfp4_quant_dual_v1(w_bf16, e, 0, True, False, 0, True, True, False, True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        got_v1 = m._nvfp4_quant_dual_v1(w_bf16, e, 0, True, False, 0, True, True, False, True)
        got_auto = m._nvfp4_quant_dual_auto_sr_v1(w_bf16, e, 0, True, False, True, True, False, True)
    assert torch.isfinite(got_v1[4]).all() and _all_beq(got_v1, ref_bf16) and _all_beq(got_auto, ref_bf16)

    # 2. Unindexed `torch.device("cuda")` normalizes cleanly across RHT & capability caches
    assert m.get_rht16_matrix(torch.device("cuda")).data_ptr() == m.get_rht16_matrix(dev).data_ptr()
    assert m.get_rht64_block_diag_bf16(torch.device("cuda")).data_ptr() == m.get_rht64_block_diag_bf16(dev).data_ptr()
    assert m._is_blackwell_cuda(torch.device("cuda")) is True

    # 3. `fused_add_rmsnorm_nvfp4_relu2_mlp` preserves true FP32 `dw1`/`dw2` & FP32 `grad_x_sum` (#1615-B1-4b)
    x0, r0, nw0, w10, w20, dy = _mlp_case()
    xr = x0.clone().requires_grad_(True)
    rr = r0.float().clone().requires_grad_(True)
    nwr = nw0.clone().requires_grad_(True)
    w1r = w10.float().clone().requires_grad_(True)
    w2r = w20.float().clone().requires_grad_(True)
    xs, ym = rn.fused_add_rmsnorm_nvfp4_relu2_mlp(xr, rr, nwr, w1r, w2r, use_rht=True, use_bwd_sr=False)
    gx_fp32 = torch.full_like(xs, 1.001953125, dtype=torch.float32)
    torch.autograd.backward((xs, ym), (gx_fp32, dy))
    assert w1r.grad.dtype == torch.float32 and w2r.grad.dtype == torch.float32
    assert not torch.equal(w1r.grad, w1r.grad.bfloat16().float()), "dw1 was rounded to BF16!"
    assert not torch.equal(w2r.grad, w2r.grad.bfloat16().float()), "dw2 was rounded to BF16!"
    # Pure residual check on zeroed dy confirms sub-BF16 residual grad bit survives into FP32 `rr.grad`
    xr2 = x0.clone().requires_grad_(True)
    rr2 = r0.float().clone().requires_grad_(True)
    xs2, ym2 = rn.fused_add_rmsnorm_nvfp4_relu2_mlp(
        xr2, rr2, nw0.detach(), w10.detach(), w20.detach(), use_rht=True, use_bwd_sr=False
    )
    torch.autograd.backward((xs2, ym2), (gx_fp32, torch.zeros_like(ym2)))
    assert torch.allclose(rr2.grad, gx_fp32, atol=1e-6) and not torch.equal(rr2.grad, gx_fp32.bfloat16().float())

    # 4. Cold CUDAGraph capture (`0` seed buffers in dict upon entering `torch.cuda.graph`!) + `need_bwd=False` non-advance (#1615-B1-3a)
    up_dict = getattr(up, "_GPU_SR_SEED_BUFS", None)
    saved_up = dict(up_dict) if isinstance(up_dict, dict) else None
    saved_lab = dict(m._LAB_GPU_SR_SEED_BUFS)
    try:
        xc = x0.clone().requires_grad_(True)
        w1c = w10.clone().requires_grad_(True)
        w2c = w20.clone().requires_grad_(True)
        # Ensure cuBLAS & Triton cubins (including `USE_GPU_SEED=True` & advance kernel) are loaded in CUDA driver,
        # THEN wipe persistent GPU seed dicts right before `with torch.cuda.graph(...)` so capture hits cold side-stream init!
        _ = m._lab_advance_gpu_sr_seed(dev)
        s_warm = torch.cuda.Stream(device=dev)
        s_warm.wait_stream(torch.cuda.current_stream(dev))
        cg_warm = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg_warm, stream=s_warm):
            y_w = m.nvfp4_relu2_mlp(xc, w1c, w2c, use_rht=True, use_bwd_sr=True)
            y_w.backward(dy)
        torch.cuda.current_stream(dev).wait_stream(s_warm)
        torch.cuda.synchronize()
        del cg_warm
        if isinstance(up_dict, dict):
            up_dict.clear()
        m._LAB_GPU_SR_SEED_BUFS.clear()
        assert (not isinstance(up_dict, dict) or len(up_dict) == 0) and len(m._LAB_GPU_SR_SEED_BUFS) == 0

        s_cap = torch.cuda.Stream(device=dev)
        s_cap.wait_stream(torch.cuda.current_stream(dev))
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg, stream=s_cap):
            xc.grad = w1c.grad = w2c.grad = None
            y_cg = m.nvfp4_relu2_mlp(xc, w1c, w2c, use_rht=True, use_bwd_sr=True)
            y_cg.backward(dy)
        torch.cuda.current_stream(dev).wait_stream(s_cap)
        torch.cuda.synchronize()

        sbuf_live = m._lab_gpu_sr_seed_buf(dev)
        v_cap = int(sbuf_live.item())
        cg.replay()
        torch.cuda.synchronize()
        v_r1 = int(sbuf_live.item())
        g1 = xc.grad.clone()
        cg.replay()
        torch.cuda.synchronize()
        v_r2 = int(sbuf_live.item())
        g2 = xc.grad.clone()
        assert len({v_cap, v_r1, v_r2}) == 3, f"Cold capture froze GPU SR seed: {(v_cap, v_r1, v_r2)}"
        assert not _beq(g1, g2), "Cold capture SR noise frozen across replays!"

        # `need_bwd=False` (`torch.no_grad()`) must NOT advance GPU SR seed under capture
        cg_inf = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg_inf, stream=s_cap), torch.no_grad():
            _ = m.nvfp4_relu2_mlp(xc.detach(), w1c.detach(), w2c.detach(), use_rht=True, use_bwd_sr=True)
        torch.cuda.current_stream(dev).wait_stream(s_cap)
        torch.cuda.synchronize()
        v_before = int(sbuf_live.item())
        cg_inf.replay()
        torch.cuda.synchronize()
        assert int(sbuf_live.item()) == v_before
    finally:
        if isinstance(up_dict, dict) and saved_up is not None:
            up_dict.clear()
            up_dict.update(saved_up)
        m._LAB_GPU_SR_SEED_BUFS.clear()
        m._LAB_GPU_SR_SEED_BUFS.update(saved_lab)

    # 5. Compiled GPU `checkpoint(use_reentrant=False)` (`inductor`, `fullgraph=True`) matches eager & draws 1 seed/site!
    state = [0]

    def det_seed_gpu():
        state[0] += 1
        return (state[0] * 1664525 + 1013904223) & 0x7FFFFFFF

    orig_m_s, orig_rn_s = m._next_sr_seed, rn._next_sr_seed
    m._next_sr_seed = rn._next_sr_seed = det_seed_gpu
    try:
        sbuf_now = m._lab_gpu_sr_seed_buf(dev)
        sbuf_now.zero_()
        state[0] = 0
        ts_e = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]
        ye = checkpoint(
            lambda *a: sum(rn.fused_add_rmsnorm_nvfp4_relu2_mlp(*a, use_rht=True, use_bwd_sr=True)),
            *ts_e, use_reentrant=False,
        )
        (ye.float() * dy.float()).sum().backward()
        draws_e = state[0]
        ge = [t.grad.clone() for t in ts_e]

        torch._dynamo.reset()
        sbuf_now.zero_()
        state[0] = 0
        ts_c = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]
        cfn = torch.compile(
            lambda *a: checkpoint(
                lambda *b: sum(rn.fused_add_rmsnorm_nvfp4_relu2_mlp(*b, use_rht=True, use_bwd_sr=True)),
                *a, use_reentrant=False,
            ),
            fullgraph=True,
        )
        yc = cfn(*ts_c)
        (yc.float() * dy.float()).sum().backward()
        assert state[0] == draws_e == 6, f"Inductor compiled ckpt drew {state[0]} vs eager {draws_e}"
        assert _beq(yc, ye) and _all_beq([t.grad for t in ts_c], ge)
    finally:
        m._next_sr_seed, rn._next_sr_seed = orig_m_s, orig_rn_s
        torch._dynamo.reset()


# =============================================================================
# 11. M3 v4 Audit Closures (#1672, #1675, #1680, #1697, #1704, #1712-4, #1733, #1736)
# =============================================================================


def test_m3_v4_audit_1672_1675_1680_1704_cpu(col_sr_switch, monkeypatch):
    """Comprehensive CPU regression suite for M3 v4:
    opcheck (incl. transposed FakeTensor stride parity), reentrant & 2-layer compiled checkpoint SR replay,
    mixed-precision (bf16/fp32/fp64) residual & near-cancellation backward, CPU FP16 autocast RHT safety,
    cooldown local/global hooks & custom forward overrides, wrapper dedup/unhashable/ownership unpatch,
    empty-row zero-sync, tied operands, rounded x_sum rstd parity, and _neg_view materialization."""
    from unittest.mock import patch
    from second_opt.vos.models import VOSHybridBlock, VOSMLP

    def _cpu_mm(a, sa, sag, bt, sb, sbg, *, output_dtype=torch.bfloat16):
        af = a.view(torch.uint8).float().mean(dim=-1, keepdim=True) * 1e-3
        bf = bt.t().view(torch.uint8).float().mean(dim=-1).unsqueeze(0) * 1e-3
        return (af + bf).expand(a.shape[0], bt.shape[1]).contiguous().to(dtype=output_dtype)

    g = torch.Generator().manual_seed(1680)
    x0 = torch.randn(64, 128, generator=g, dtype=torch.bfloat16)
    r0 = torch.randn(64, 128, generator=g, dtype=torch.bfloat16)
    nw0 = torch.ones(128, dtype=torch.float32)
    w10 = torch.randn(256, 128, generator=g, dtype=torch.float32) * 0.05
    w20 = torch.randn(128, 256, generator=g, dtype=torch.float32) * 0.05

    # 1. `opcheck` across all custom ops including `lab_advance_gpu_sr_seed_if_capturing` and `nvfp4_rmsnorm_bwd_v1`
    #    (both contiguous and transposed inputs for #1733-3 FakeTensor contiguous stride parity!)
    sbuf = m._lab_cpu_sr_seed_buf()
    rstd0 = torch.ones(64, dtype=torch.float32)
    x_tr = torch.randn(128, 64, generator=g, dtype=torch.bfloat16).t()
    assert not x_tr.is_contiguous()
    for op, args in (
        (m._lab_advance_gpu_sr_seed_if_capturing, (sbuf,)),
        (rn._nvfp4_rmsnorm_bwd_v1, (x0, nw0, r0, r0.float(), rstd0, True, True)),
        (rn._nvfp4_rmsnorm_bwd_v1, (x_tr, nw0, x_tr, x_tr, rstd0, False, False)),
    ):
        torch.library.opcheck(op, args, test_utils=("test_schema", "test_autograd_registration", "test_faketensor"))

    # 2. Reentrant `checkpoint(..., use_reentrant=True)` (#1680-2 + #1736-3) AND 2-layer compiled `use_reentrant=False` (#1672-2a)
    state = [0]

    def det_seed():
        state[0] += 1
        return (state[0] * 1664525 + 1013904223) & 0x7FFFFFFF

    monkeypatch.setattr(m, "_next_sr_seed", det_seed)
    monkeypatch.setattr(rn, "_next_sr_seed", det_seed)

    with patch.object(m, "_nvfp4_scaled_mm", _cpu_mm), patch.object(rn, "_nvfp4_scaled_mm", _cpu_mm):
        for fused in (False, True):
            def step_fn(xa, ra, nwt, p1, p2, _f=fused):
                if _f:
                    xs, ym = rn.fused_add_rmsnorm_nvfp4_relu2_mlp(xa, ra, nwt, p1, p2, use_rht=True, use_bwd_sr=True)
                    return xs + ym
                return m.nvfp4_relu2_mlp(xa, p1, p2, use_rht=True, use_bwd_sr=True)

            # Eager 2-layer baseline
            state[0] = 0
            ts_e = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]
            h_e = step_fn(*ts_e)
            y_e = step_fn(h_e, ts_e[1], ts_e[2], ts_e[3], ts_e[4])
            y_e.float().sum().backward()
            draws_e = state[0]
            grads_e = [t.grad.clone() if t.grad is not None else None for t in ts_e]
            assert draws_e == 12

            # Reentrant 2-layer checkpoint (#1680-2)
            state[0] = 0
            ts_re = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]
            h_re = checkpoint(step_fn, *ts_re, use_reentrant=True)
            y_re = checkpoint(step_fn, h_re, ts_re[1], ts_re[2], ts_re[3], ts_re[4], use_reentrant=True)
            y_re.float().sum().backward()
            assert state[0] == draws_e == 12, f"reentrant ckpt drew {state[0]} vs {draws_e}"
            assert _beq(y_re, y_e)
            for ge, gre in zip(grads_e, [t.grad for t in ts_re], strict=True):
                if ge is not None:
                    assert gre is not None and _beq(ge, gre)

            # #1736-3: Two MLPs inside ONE reentrant checkpoint where only MLP-1 enters loss -> backward MUST draw
            # fresh SR seeds for MLP-1 instead of replaying MLP-2's forward seeds!
            def two_mlp_first_only(xa, ra, nwt, p1, p2, _f=fused):
                o1 = step_fn(xa, ra, nwt, p1, p2)
                _o2 = step_fn(xa, ra, nwt, p1, p2)
                return o1

            state[0] = 0
            ts_p1 = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]
            y_p1 = two_mlp_first_only(*ts_p1)
            y_p1.float().sum().backward()
            draws_p1 = state[0]  # 8 fwd + 2 bwd = 10

            state[0] = 0
            ts_p2 = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]
            y_p2 = checkpoint(two_mlp_first_only, *ts_p2, use_reentrant=True)
            y_p2.float().sum().backward()
            assert state[0] == draws_p1 == 10, f"#1736-3 reentrant partial-loss drew {state[0]} vs {draws_p1}"
            for g1, g2 in zip([t.grad for t in ts_p1], [t.grad for t in ts_p2], strict=True):
                if g1 is not None:
                    assert g2 is not None and _beq(g1, g2)

            # 2-layer compiled `checkpoint(..., use_reentrant=False)` sharing `w1, w2, nw` (#1672-2a: 0 VC errors!)
            torch._dynamo.reset()
            state[0] = 0
            ts_cc = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]

            def two_ckpt(xa, ra, nwt, p1, p2, _s=step_fn):
                h = checkpoint(_s, xa, ra, nwt, p1, p2, use_reentrant=False)
                return checkpoint(_s, h, ra, nwt, p1, p2, use_reentrant=False)

            yc2 = torch.compile(two_ckpt, backend="aot_eager", fullgraph=True)(*ts_cc)
            yc2.float().sum().backward()
            assert state[0] == draws_e == 12
            for ge, gcc in zip(grads_e, [t.grad for t in ts_cc], strict=True):
                if ge is not None:
                    assert gcc is not None and _beq(ge, gcc)
            torch._dynamo.reset()

    # 3. Mixed `(bf16, fp32)` & `(fp64, fp32)` residual precision + near-cancellation backward (#1672-5a, 5b, #1736-2)
    x_bf = torch.ones((4, 64), dtype=torch.bfloat16)
    r_f32 = torch.full((4, 64), 2.0**-10, dtype=torch.float32)
    w64 = torch.ones((64,), dtype=torch.float32)
    xs_mix = rn.fused_add_rmsnorm_nvfp4_quant(x_bf, r_f32, w64)[0]
    assert xs_mix.dtype == torch.float32 and torch.all(xs_mix == 1.0 + 2.0**-10)

    x_f64 = torch.ones((4, 64), dtype=torch.float64)
    xs_64 = rn.fused_add_rmsnorm_nvfp4_quant(x_f64, r_f32, w64)[0]
    assert xs_64.dtype == torch.float64 and torch.all(xs_64 == 1.0 + 2.0**-10)

    # Exact near-cancellation: for x=[1, 1], w=[1, 1], rstd=[1], dy=[-2, 0]:
    # c = mean([-2, 0] * [1, 1]) = -1 -> dx_norm = ([-2, 0] - [1, 1]*(-1)) * 1 = [-1, +1]!
    x_nc = torch.ones((1, 2), dtype=torch.bfloat16)
    w_nc = torch.ones((2,), dtype=torch.float32)
    dy_nc = torch.tensor([[-2.0, 0.0]], dtype=torch.bfloat16)
    rstd_nc = torch.ones((1,), dtype=torch.float32)
    eps_sub = 2.0**-10
    dsum_nc = torch.tensor([[1.0 + eps_sub, -1.0 - eps_sub]], dtype=torch.float32)
    dx_nc, _ = rn._nvfp4_rmsnorm_bwd_v1(x_nc, w_nc, dy_nc, dsum_nc, rstd_nc, True, True)
    assert dx_nc.dtype == torch.float32
    assert torch.equal(dx_nc, torch.tensor([[eps_sub, -eps_sub]], dtype=torch.float32))

    # 4. CPU `autocast("cpu", dtype=torch.float16)` never overflows BF16 `65536.0` weights with RHT (#1672-5c)
    w_big = torch.full((64, 64), 256.0, dtype=torch.bfloat16)
    w_big[0, 0] = 65536.0
    ref_big = m._nvfp4_quant_dual_v1(w_big, w_big.new_empty((0,)), 0, True, False, 0, True, True, False, True)
    with torch.amp.autocast("cpu", dtype=torch.float16):
        got_big = m._nvfp4_quant_dual_v1(w_big, w_big.new_empty((0,)), 0, True, False, 0, True, True, False, True)
    assert torch.isfinite(got_big[4]).all() and got_big[0].view(torch.uint8).any() and _all_beq(got_big, ref_big)

    # 5. Cooldown hooks (local & global) + custom `forward` + `norm2` hooks + wrapper dedup / ownership (#1672-6a,b,c, #1733-6)
    mlp_cd = m.NVFP4ReLU2MLP(128, 256, mlp_type="relu2")
    mlp_cd.nvfp4_active = False
    order: list[str] = []
    h_pre = mlp_cd.register_forward_pre_hook(lambda _m, _i: order.append("mlp_pre"))
    h_w1 = mlp_cd.w1.register_forward_hook(lambda _m, _i, _o: order.append("w1"))
    h_w2 = mlp_cd.w2.register_forward_hook(lambda _m, _i, _o: order.append("w2"))
    h_post = mlp_cd.register_forward_hook(lambda _m, _i, _o: order.append("mlp_post"))
    try:
        _ = mlp_cd(torch.randn(4, 128))
        assert order == ["mlp_pre", "w1", "w2", "mlp_post"], order
    finally:
        h_pre.remove()
        h_w1.remove()
        h_w2.remove()
        h_post.remove()

    # Global forward hook on cooldown NVFP4ReLU2MLP also fires w1 & w2
    seen_global: list[str] = []
    gh = torch.nn.modules.module.register_module_forward_hook(
        lambda mod, _i, _o: seen_global.append("w1" if mod is mlp_cd.w1 else ("w2" if mod is mlp_cd.w2 else "other"))
    )
    try:
        _ = mlp_cd(torch.randn(4, 128))
        assert "w1" in seen_global and "w2" in seen_global
    finally:
        gh.remove()

    # Standalone `NVFP4ReLU2MLP` is NOT downgraded by `unpatch_vos_mlp_nvfp4` (#1672-P2)
    assert m.unpatch_vos_mlp_nvfp4(mlp_cd) == 0 and isinstance(mlp_cd, m.NVFP4ReLU2MLP)

    # `DataParallel._replicate_for_data_parallel()` uses replica's own weights (#1733-6 / #1740-1)
    mlp_dp = VOSMLP(128, 256, mlp_type="relu2")
    m.patch_vos_mlp_nvfp4(mlp_dp)
    mlp_dp.nvfp4_active = False
    rep_dp = mlp_dp._replicate_for_data_parallel()
    rep_dp.w1 = type(mlp_dp.w1)(128, 256, bias=False)
    rep_dp.w2 = type(mlp_dp.w2)(256, 128, bias=False)
    with torch.no_grad():
        rep_dp.w1.weight.copy_(mlp_dp.w1.weight * 2.0)
        rep_dp.w2.weight.copy_(mlp_dp.w2.weight * 3.0)
    x_dp = torch.randn(4, 128)
    assert torch.allclose(rep_dp(x_dp), mlp_dp(x_dp) * 12.0, atol=1e-4, rtol=1e-4)

    # `FusedNorm2NVFP4HybridBlock._run_norm2_mlp` fires hooks on `norm2`
    blk = VOSHybridBlock(128, 256, "A", (2, 4, 4), mlp_type="relu2", head_dim=64)
    m.patch_vos_mlp_nvfp4(blk, skip_last_n_blocks=0)
    rn.patch_trunk_fused_nvfp4_rmsnorm(blk)
    assert isinstance(blk, rn.FusedNorm2NVFP4HybridBlock)
    n2_fired = []
    hn2 = blk.norm2.register_forward_hook(lambda _m, _i, _o: n2_fired.append(1))
    try:
        _ = blk._run_norm2_mlp(torch.randn(2, 8, 128), torch.randn(2, 8, 128))
        assert len(n2_fired) == 1
    finally:
        hn2.remove()
    assert rn.unpatch_trunk_fused_nvfp4_rmsnorm(blk) == 1 and not isinstance(blk, rn.FusedNorm2NVFP4HybridBlock)

    # Unhashable container (`__hash__ = None`) + sibling `.module = nn.Identity()` + user `._orig_mod` safety (#1672-6a, 6b)
    class _UnhashableWrap(torch.nn.Module):
        __hash__ = None  # type: ignore[assignment]

        def __init__(self):
            super().__init__()
            self.module = torch.nn.Identity()
            self._orig_mod = torch.nn.Linear(8, 8)
            self.blocks = torch.nn.ModuleList(
                [VOSHybridBlock(128, 256, "A", (2, 4, 4), mlp_type="relu2", head_dim=64) for _ in range(2)]
            )

    uw = _UnhashableWrap()
    rp = m.patch_vos_mlp_nvfp4(uw, skip_last_n_blocks=1)
    assert rp == {"patched": 1, "skipped": 1}
    assert isinstance(uw.blocks[0].mlp, m.NVFP4ReLU2MLP) and type(uw.blocks[1].mlp) is VOSMLP

    # Compiled block (`torch.compile`) dedup (#1672-6a)
    class _CompiledTrunk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            raw_blks = [VOSHybridBlock(128, 256, "A", (2, 4, 4), mlp_type="relu2", head_dim=64) for _ in range(3)]
            self.blocks = torch.nn.ModuleList([torch.compile(b, backend="aot_eager") for b in raw_blks])

    ct = _CompiledTrunk()
    rc = m.patch_vos_mlp_nvfp4(ct, skip_last_n_blocks=1)
    assert rc == {"patched": 2, "skipped": 1}
    assert m.set_nvfp4_enabled(ct, False) == 2
    assert m.unpatch_vos_mlp_nvfp4(ct) == 2
    torch._dynamo.reset()

    # 6. Edge-case guards: tied `residual is x` & `w2 is w1`, shape validation, `STORE_X_SUM` rounded parity, `_neg_view`
    with pytest.raises(ValueError):
        rn.fused_add_rmsnorm_nvfp4_quant(torch.ones(2, 64), torch.ones(64, 2), torch.ones(64))
    with pytest.raises(ValueError):
        rn.fused_add_rmsnorm_nvfp4_quant(torch.ones(2, 0), None, torch.ones(0))
    with pytest.raises(ValueError):
        m.nvfp4_relu2_mlp(torch.ones(2, 0), torch.ones(64, 0), torch.ones(0, 64))

    # Rounded `x_sum` rstd parity (`STORE_X_SUM=True` vs `False`) on BF16 boundary `1.0 + 0.003`
    xb_sum = torch.ones((16, 64), dtype=torch.bfloat16)
    rb_sum = torch.full((16, 64), 0.003, dtype=torch.bfloat16)
    o_s1 = rn.fused_add_rmsnorm_nvfp4_quant(xb_sum, rb_sum, w64, store_x_sum=True, use_sr_col=False)
    o_s0 = rn.fused_add_rmsnorm_nvfp4_quant(xb_sum, rb_sum, w64, store_x_sum=False, use_sr_col=False)
    for idx in (1, 2, 3, 4, 5, 6, 7):
        assert _beq(o_s1[idx], o_s0[idx])

    # `_neg_view()` sign materialization (#1712-4)
    pos_t = torch.full((16, 64), 256.0, dtype=torch.bfloat16)
    neg_view = pos_t._neg_view()
    neg_real = (-pos_t).clone()
    assert _all_beq(
        m._nvfp4_quant_dual_v1(neg_view, neg_view.new_empty((0,)), 0, False, False, 0, True, True),
        m._nvfp4_quant_dual_v1(neg_real, neg_real.new_empty((0,)), 0, False, False, 0, True, True),
    )

    # Tied `residual is x` and `w2 is w1` gradients accumulate cleanly
    with patch.object(m, "_nvfp4_scaled_mm", _cpu_mm), patch.object(rn, "_nvfp4_scaled_mm", _cpu_mm):
        xt = torch.randn(16, 64, dtype=torch.bfloat16, requires_grad=True)
        wt = (torch.randn(64, 64, dtype=torch.float32) * 0.05).detach().requires_grad_(True)
        nwt = torch.ones(64, dtype=torch.float32, requires_grad=True)
        xs_t, ym_t = rn.fused_add_rmsnorm_nvfp4_relu2_mlp(xt, xt, nwt, wt, wt, use_rht=True, use_bwd_sr=False)
        (xs_t.float().sum() + ym_t.float().sum()).backward()
        assert xt.grad is not None and wt.grad is not None and torch.isfinite(wt.grad).all()


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ NVFP4 F.scaled_mm required")
def test_m3_v4_audit_1672_1675_1680_1704_gpu(col_sr_switch, zero_gpu_seed):
    """Comprehensive GB300 GPU regression suite for M3 v4:
    #1680-1 (FP16 D=128 fused_add_rmsnorm_nvfp4_quant + D=4096/8192 _nvfp4_rmsnorm_bwd_v1),
    #1672-2a/2b/2c & #1675 (2-MLP CUDAGraph VC safety, cold torch.compile seed alloc, inference_mode sanitization,
    standalone fused_add_rmsnorm_nvfp4_quant capture advance), #1680-2 & #1736-3 GPU reentrant/compiled ckpt,
    #1672-5a/5b & #1704-2 & #1733-4 (CUDA autocast mixed-dtype add, near-cancellation bwd, fp64 & fuse_mode=2
    non-downcast), and #1712-4 GPU `_neg_view()`."""
    dev = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator().manual_seed(2026)

    # 1. #1680-1: FP16 D=128 `fused_add_rmsnorm_nvfp4_quant` (`w=fp32`, `need_col=False`) + `D=4096/8192` RMSNorm bwd
    x_fp16 = torch.randn(192, 128, generator=g).to(dev, torch.float16)
    r_fp16 = torch.randn(192, 128, generator=g).to(dev, torch.float16)
    w_128 = (torch.rand(128, generator=g) + 0.5).to(dev, torch.float32)
    out_16 = rn.fused_add_rmsnorm_nvfp4_quant(
        x_fp16, r_fp16, w_128, store_x_sum=True, store_rstd=True, use_rht=True, need_row=True, need_col=False
    )
    assert out_16[0].dtype == torch.float16 and out_16[2].shape == (192, 64) and torch.isfinite(out_16[6]).all()
    dq_16 = m.dequantize_nvfp4_reference(out_16[2], out_16[3], out_16[6], use_rht=True)[:192]
    xs_ref = (x_fp16.float() + r_fp16.float()).to(torch.float16).float()
    y_ref = xs_ref * torch.rsqrt(xs_ref.square().mean(-1, keepdim=True) + 1e-6) * w_128
    assert _cos(dq_16, y_ref) > 0.985

    for D_wide in (4096, 8192):
        for xdt in (torch.float16, torch.bfloat16, torch.float32):
            xw = torch.randn(32, D_wide, generator=g).to(dev, xdt)
            ww = (torch.rand(D_wide, generator=g) + 0.5).to(dev, torch.float32)
            dyw = torch.randn(32, D_wide, generator=g).to(dev, torch.bfloat16)
            dsw = torch.randn(32, D_wide, generator=g).to(dev, torch.float32)
            rstdw = torch.rsqrt(xw.float().square().mean(-1) + 1e-6)
            dxw, dww = rn._nvfp4_rmsnorm_bwd_v1(xw, ww, dyw, dsw, rstdw, True, True)
            assert dxw.dtype == torch.float32 and torch.isfinite(dxw).all() and torch.isfinite(dww).all()
            x64 = xw.double()
            r64 = rstdw.double().unsqueeze(-1)
            xh64 = x64 * r64
            wdy64 = dyw.double() * ww.double().unsqueeze(0)
            dx_ref64 = (wdy64 - xh64 * (wdy64 * xh64).mean(-1, keepdim=True)) * r64 + dsw.double()
            assert _rel_l2(dxw, dx_ref64.float()) < 1e-4

    # 2. #1672-5a, 5b + #1704-2 + #1733-4: CUDA autocast mixed-dtype add, near-cancellation bwd, fp64 & fuse_mode=2
    x_bf = torch.ones((64, 128), device=dev, dtype=torch.bfloat16)
    r_f32 = torch.full((64, 128), 2.0**-10, device=dev, dtype=torch.float32)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        xs_ac = rn.fused_add_rmsnorm_nvfp4_quant(x_bf, r_f32, w_128)[0]
        assert xs_ac.dtype == torch.float32 and torch.all(xs_ac == 1.0 + 2.0**-10)
        # float64 preserved under CUDA autocast (#1704-2 & #1736-2)
        x_d64 = torch.ones((16, 128), device=dev, dtype=torch.float64)
        q64_ac = m._nvfp4_quant_dual_v1(x_d64, x_d64.new_empty((0,)), 0, False, False, 0, True, True)
        xs_d64 = rn.fused_add_rmsnorm_nvfp4_quant(x_d64, r_f32[:16], w_128)[0]
        assert xs_d64.dtype == torch.float64 and torch.isfinite(q64_ac[4]).all()

    # Backward `fuse_mode=2` (`relu2_bwd`) & `_nvfp4_rmsnorm_bwd_v1` NEVER downcast saved FP32 tensors under autocast
    hp_f32 = torch.full((64, 128), 1.0 + 2.0**-10, device=dev, dtype=torch.float32)
    da_f32 = torch.full((64, 128), 1.0 + 2.0**-10, device=dev, dtype=torch.float32)
    ref_fm2 = m._nvfp4_quant_dual_v1(hp_f32, da_f32, 2, False, False, 0, True, True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        got_fm2 = m._nvfp4_quant_dual_v1(hp_f32, da_f32, 2, False, False, 0, True, True)
    assert _all_beq(got_fm2, ref_fm2)

    # GPU exact near-cancellation in `_nvfp4_rmsnorm_bwd_v1`: D=64, x=1, w=1, rstd=1, dy=[-64, 0, ..., 0] -> c = -1 -> dx_norm = [-63, 1, ..., 1]
    x_nc = torch.ones((4, 64), device=dev, dtype=torch.bfloat16)
    w_nc = torch.ones((64,), device=dev, dtype=torch.float32)
    dy_nc = torch.zeros((4, 64), device=dev, dtype=torch.bfloat16)
    dy_nc[:, 0] = -64.0
    rstd_nc = torch.ones((4,), device=dev, dtype=torch.float32)
    eps_sub = 2.0**-10
    dsum_nc = torch.full((4, 64), -1.0 - eps_sub, device=dev, dtype=torch.float32)
    dsum_nc[:, 0] = 63.0 + eps_sub
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        dx_nc, _ = rn._nvfp4_rmsnorm_bwd_v1(x_nc, w_nc, dy_nc, dsum_nc, rstd_nc, True, True)
    want_nc = torch.full((4, 64), -eps_sub, device=dev, dtype=torch.float32)
    want_nc[:, 0] = eps_sub
    assert dx_nc.dtype == torch.float32 and torch.equal(dx_nc, want_nc)

    # GPU `_neg_view()` materialization (#1712-4)
    p_gpu = torch.full((64, 128), 256.0, device=dev, dtype=torch.bfloat16)
    assert _all_beq(
        m._nvfp4_quant_dual_v1(p_gpu._neg_view(), p_gpu.new_empty((0,)), 0, True, False, 0, True, True),
        m._nvfp4_quant_dual_v1((-p_gpu).clone(), p_gpu.new_empty((0,)), 0, True, False, 0, True, True),
    )

    # 3. #1672-2a & #1672-2c: Two SR-enabled MLPs in 1 CUDAGraph step (0 `sbuf._version` errors) + standalone `fused_add_rmsnorm_nvfp4_quant` advance
    x0, r0, nw0, w10, w20, dy = _mlp_case()
    ts2 = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]

    def two_mlp_step():
        xs1, h1 = rn.fused_add_rmsnorm_nvfp4_relu2_mlp(ts2[0], ts2[1], ts2[2], ts2[3], ts2[4], use_rht=True, use_bwd_sr=True)
        y2 = m.nvfp4_relu2_mlp(h1 + xs1, ts2[3], ts2[4], use_rht=True, use_bwd_sr=True)
        y2.backward(dy)
        return y2

    s_cap = torch.cuda.Stream(device=dev)
    s_cap.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s_cap):
        for _ in range(2):
            _ = two_mlp_step()
            for t in ts2:
                t.grad = None
    torch.cuda.current_stream(dev).wait_stream(s_cap)
    cg2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg2, stream=s_cap):
        _ = two_mlp_step()
    torch.cuda.current_stream(dev).wait_stream(s_cap)
    torch.cuda.synchronize()
    cg2.replay()
    torch.cuda.synchronize()
    g_r1 = ts2[4].grad.clone()
    cg2.replay()
    torch.cuda.synchronize()
    g_r2 = ts2[4].grad.clone()
    assert not _beq(g_r1, g_r2), "2-MLP CUDAGraph SR noise did not advance!"

    # #1672-2c: Standalone `fused_add_rmsnorm_nvfp4_quant(..., use_sr_col=True)` under CUDAGraph advances `q_col_t`!
    with torch.cuda.stream(s_cap):
        _ = rn.fused_add_rmsnorm_nvfp4_quant(x0, r0, nw0, use_rht=True, use_sr_col=True)
    torch.cuda.current_stream(dev).wait_stream(s_cap)
    cg_q = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg_q, stream=s_cap):
        oq_cap = rn.fused_add_rmsnorm_nvfp4_quant(x0, r0, nw0, use_rht=True, use_sr_col=True)
    torch.cuda.current_stream(dev).wait_stream(s_cap)
    torch.cuda.synchronize()
    cg_q.replay()
    torch.cuda.synchronize()
    qc_1 = oq_cap[4].clone()
    cg_q.replay()
    torch.cuda.synchronize()
    qc_2 = oq_cap[4].clone()
    assert not _beq(qc_1, qc_2), "Standalone fused_add_rmsnorm_nvfp4_quant col-SR frozen across replays!"

    # 4. #1672-2b & #1675: `inference_mode()` contamination + cold `torch.compile` (`_GPU_SR_SEED_BUFS` cleared before trace!)
    up_dict = getattr(up, "_GPU_SR_SEED_BUFS", None)
    saved_up = dict(up_dict) if isinstance(up_dict, dict) else None
    saved_lab = dict(m._LAB_GPU_SR_SEED_BUFS)
    try:
        # Contaminate with `inference_mode` tensor first (#1675)
        if isinstance(up_dict, dict):
            up_dict.clear()
        m._LAB_GPU_SR_SEED_BUFS.clear()
        with torch.inference_mode():
            _ = m._lab_gpu_sr_seed_buf(dev)
            _ = m.get_rht16_matrix(dev)
            _ = m.get_rht64_block_diag_bf16(dev)
        assert not m._lab_gpu_sr_seed_buf(dev).is_inference()
        assert not m.get_rht64_block_diag_bf16(dev).is_inference()

        # Wipe dicts completely BEFORE cold `torch.compile` trace (#1672-2b) -> must populate persistent dict, not ephemeral zeros!
        if isinstance(up_dict, dict):
            up_dict.clear()
        m._LAB_GPU_SR_SEED_BUFS.clear()
        torch._dynamo.reset()
        xc = x0.clone().requires_grad_(True)
        w1c = w10.clone().requires_grad_(True)
        w2c = w20.clone().requires_grad_(True)
        c_mlp = torch.compile(lambda a, b, c: m.nvfp4_relu2_mlp(a, b, c, use_rht=True, use_bwd_sr=True), fullgraph=True)
        with torch.cuda.stream(s_cap):
            yw = c_mlp(xc, w1c, w2c)
            yw.backward(dy)
            xc.grad = w1c.grad = w2c.grad = None
            del yw
        torch.cuda.current_stream(dev).wait_stream(s_cap)
        torch.cuda.synchronize()
        has_pers = (isinstance(up_dict, dict) and len(up_dict) > 0) or len(m._LAB_GPU_SR_SEED_BUFS) > 0
        assert has_pers, "Cold torch.compile failed to populate persistent GPU SR seed dict!"

        cg_cold = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg_cold, stream=s_cap):
            yc_g = c_mlp(xc, w1c, w2c)
            yc_g.backward(dy)
        torch.cuda.current_stream(dev).wait_stream(s_cap)
        torch.cuda.synchronize()
        cg_cold.replay()
        torch.cuda.synchronize()
        gc1 = w2c.grad.clone()
        cg_cold.replay()
        torch.cuda.synchronize()
        gc2 = w2c.grad.clone()
        assert not _beq(gc1, gc2), "Cold torch.compile CUDAGraph froze SR seed!"
    finally:
        if isinstance(up_dict, dict) and saved_up is not None:
            up_dict.clear()
            up_dict.update(saved_up)
        m._LAB_GPU_SR_SEED_BUFS.clear()
        m._LAB_GPU_SR_SEED_BUFS.update(saved_lab)
        torch._dynamo.reset()

    # 5. #1680-2 & #1736-3 on GPU: Reentrant `checkpoint(..., use_reentrant=True)` matches eager bit-for-bit!
    state = [0]

    def det_seed_g():
        state[0] += 1
        return (state[0] * 1664525 + 1013904223) & 0x7FFFFFFF

    orig_m_s, orig_rn_s = m._next_sr_seed, rn._next_sr_seed
    m._next_sr_seed = rn._next_sr_seed = det_seed_g
    try:
        m._lab_gpu_sr_seed_buf(dev).zero_()
        state[0] = 0
        ts_e = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]
        ye = sum(rn.fused_add_rmsnorm_nvfp4_relu2_mlp(*ts_e, use_rht=True, use_bwd_sr=True))
        (ye.float() * dy.float()).sum().backward()
        draws_e = state[0]
        ge = [t.grad.clone() for t in ts_e]

        m._lab_gpu_sr_seed_buf(dev).zero_()
        state[0] = 0
        ts_r = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]
        yr = checkpoint(
            lambda *a: sum(rn.fused_add_rmsnorm_nvfp4_relu2_mlp(*a, use_rht=True, use_bwd_sr=True)),
            *ts_r,
            use_reentrant=True,
        )
        (yr.float() * dy.float()).sum().backward()
        assert state[0] == draws_e == 6
        assert _beq(yr, ye) and _all_beq([t.grad for t in ts_r], ge)
    finally:
        m._next_sr_seed, rn._next_sr_seed = orig_m_s, orig_rn_s


# =============================================================================
# 12. M3 / MXFP8 v5 Audit Closures (#1787, #1790, #1792, #1794)
# =============================================================================


def test_m3_v5_audit_1787_1790_1792_1794_cpu(col_sr_switch, monkeypatch):
    """Comprehensive CPU regression suite for M3/MXFP8 v5 (#1787, #1790, #1792, #1794):
    - #1787-4, #1787-5, #1790-5c, #1794-3: unhashable `nn.Module` (`__hash__ = None`), out-of-order `unpatch_*`,
      custom `VOSHybridBlock` / `VOSMLP` / `RMSNorm` / `FP8Linear` subclasses & instance `forward` overrides,
      and global hook gating across `nvfp4_mlp`, `nvfp4_fused_rmsnorm`, and `fused_rmsnorm_qkv_mxfp8`.
    - #1790-2b, 2c: SAC mixed `MUST_SAVE` + `MUST_RECOMPUTE` SR replay (`0` cursor desync), `enable_grad()` inside
      reentrant checkpoint, and non-contiguous trainable `nn.Parameter` weights inside reentrant checkpoint.
    - #1790-3a, 3b, 3c & #1792-2b, 2c: exact `float64` `(1 + 2^-30) + (-1)`, `_rmsnorm_bwd_multi_v1` near-cancellation
      & `float64` `1e12 + 1.0` `dsum`, and `NVFP4ReLU2MLP` `fp16` + `65536.0` cooldown overflow safety.
    - #1790-6a, 6c, 6d & #1792-1: non-mult-64 `w2=(16, 64)` fwd+bwd, `CUDA_VISIBLE_DEVICES=""` `FakeTensor("cuda:0")`
      zero-CUDA-init subprocess, MXFP8 op shape validation, and `set_materialize_grads(False)` partial grads."""
    from unittest.mock import patch
    from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts
    from gb300_speedup_lab.fp8_trunk import fused_relu2_mxfp8 as fr2
    from gb300_speedup_lab.fp8_trunk import fused_rmsnorm_qkv_mxfp8 as mx
    from second_opt.vos.fp8_linear import FP8Config, FP8Linear, replace_linear_with_fp8
    from second_opt.vos.models import RMSNorm, VOSHybridBlock, VOSMLP

    def _cpu_mm(a, sa, sag, bt, sb, sbg, *, output_dtype=torch.bfloat16):
        af = a.view(torch.uint8).float().mean(dim=-1, keepdim=True) * 1e-3
        bf = bt.t().view(torch.uint8).float().mean(dim=-1).unsqueeze(0) * 1e-3
        return (af + bf).expand(a.shape[0], bt.shape[1]).contiguous().to(dtype=output_dtype)

    g = torch.Generator().manual_seed(1790)

    # 1. #1787-4, #1787-5, #1790-5c, #1794-3: Unhashable container + out-of-order unpatch + subclass/hook guards
    class _UnhashableTrunk(torch.nn.Module):
        __hash__ = None  # type: ignore[assignment]

        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList(
                [VOSHybridBlock(128, 256, "A", (2, 4, 4), mlp_type="relu2", head_dim=64) for _ in range(2)]
            )

    ut = _UnhashableTrunk()
    assert m.patch_vos_mlp_nvfp4(ut, skip_last_n_blocks=0)["patched"] == 2
    assert mx.patch_trunk_fused_rmsnorm_mxfp8(ut)["patched"] == 2
    assert rn.patch_trunk_fused_nvfp4_rmsnorm(ut)["upgraded"] == 2
    ut.blocks[0].fp8_active = False
    ut.blocks[0].fp8_active = True
    # Out-of-order unpatch (#1787-4): `unpatch_trunk_fused_rmsnorm_mxfp8` MUST NOT clobber `FusedNorm2NVFP4HybridBlock`!
    assert mx.unpatch_trunk_fused_rmsnorm_mxfp8(ut) == 0
    assert type(ut.blocks[0]) is rn.FusedNorm2NVFP4HybridBlock
    assert rn.unpatch_trunk_fused_nvfp4_rmsnorm(ut) == 2
    assert type(ut.blocks[0]) is mx.FusedRMSNormMXFP8HybridBlock
    assert mx.unpatch_trunk_fused_rmsnorm_mxfp8(ut) == 2
    assert type(ut.blocks[0]) is VOSHybridBlock
    assert m.unpatch_vos_mlp_nvfp4(ut) == 2

    # Subclass clobber protection across all 3 `unpatch_*` + standalone `FusedRMSNormMXFP8HybridBlock` ownership
    class _SubNVFP4MLP(m.NVFP4ReLU2MLP):
        pass

    class _SubNorm2Blk(rn.FusedNorm2NVFP4HybridBlock):
        pass

    class _SubMXBlk(mx.FusedRMSNormMXFP8HybridBlock):
        pass

    sub_mlp = _SubNVFP4MLP(128, 256, mlp_type="relu2")
    sub_mlp._patched_from_vos_mlp = True  # even if inherited/set, exact type guard protects subclass!
    assert m.unpatch_vos_mlp_nvfp4(sub_mlp) == 0 and type(sub_mlp) is _SubNVFP4MLP

    sub_n2 = _SubNorm2Blk(128, 256, "A", (2, 4, 4), mlp_type="relu2", head_dim=64)
    sub_n2._patched_by_nvfp4_rmsnorm = True
    assert rn.unpatch_trunk_fused_nvfp4_rmsnorm(sub_n2) == 0 and type(sub_n2) is _SubNorm2Blk

    sub_mx = _SubMXBlk(128, 256, "A", (2, 4, 4), mlp_type="relu2", head_dim=64)
    sub_mx._patched_by_rmsnorm_mxfp8 = True
    assert mx.unpatch_trunk_fused_rmsnorm_mxfp8(sub_mx) == 0 and type(sub_mx) is _SubMXBlk

    standalone_mx = mx.FusedRMSNormMXFP8HybridBlock(128, 256, "A", (2, 4, 4), mlp_type="relu2", head_dim=64)
    assert mx.unpatch_trunk_fused_rmsnorm_mxfp8(standalone_mx) == 0
    assert type(standalone_mx) is mx.FusedRMSNormMXFP8HybridBlock

    # Custom `VOSHybridBlock` subclass & instance `forward` skipped by `patch_trunk_fused_rmsnorm_mxfp8` (#1794-3)
    class _CustomHybridSub(VOSHybridBlock):
        def forward(self, x, **kw):  # type: ignore[override]
            return super().forward(x, **kw) * 2.0

    ch_sub = _CustomHybridSub(128, 256, "A", (2, 4, 4), mlp_type="relu2", head_dim=64)
    assert mx.patch_trunk_fused_rmsnorm_mxfp8(ch_sub)["patched"] == 0 and type(ch_sub) is _CustomHybridSub
    ch_inst = VOSHybridBlock(128, 256, "A", (2, 4, 4), mlp_type="relu2", head_dim=64)
    ch_inst.forward = lambda x, **kw: x  # type: ignore[method-assign]
    assert mx.patch_trunk_fused_rmsnorm_mxfp8(ch_inst)["patched"] == 0 and type(ch_inst) is VOSHybridBlock

    # Custom `VOSMLP` subclass & instance `forward` skipped by `patch_vos_mlp_nvfp4`, while `FusedReLU2MXFP8MLP` stacks!
    class _CustomVOSMLPSub(VOSMLP):
        def forward(self, x):  # type: ignore[override]
            return super().forward(x) * 3.0

    cm_sub = _CustomVOSMLPSub(128, 256, mlp_type="relu2")
    assert m.patch_vos_mlp_nvfp4(cm_sub) == {"patched": 0, "skipped": 1} and type(cm_sub) is _CustomVOSMLPSub
    cm_inst = VOSMLP(128, 256, mlp_type="relu2")
    cm_inst.forward = lambda x: x  # type: ignore[method-assign]
    assert m.patch_vos_mlp_nvfp4(cm_inst) == {"patched": 0, "skipped": 1} and type(cm_inst) is VOSMLP

    cm_stack = VOSMLP(128, 256, mlp_type="relu2")
    fr2.patch_vos_mlp_fused_relu2(cm_stack)
    assert type(cm_stack) is fr2.FusedReLU2MXFP8MLP
    assert m.patch_vos_mlp_nvfp4(cm_stack)["patched"] == 1 and type(cm_stack) is m.NVFP4ReLU2MLP

    # Custom `RMSNorm` / `FP8Linear` subclasses & global hooks gate fused predicates (#1790-5c)
    class _ScaledFP8Linear(FP8Linear):
        def forward(self, x):  # type: ignore[override]
            return super().forward(x) * 2.0

    class _ScaledRMSNorm(RMSNorm):
        def forward(self, x):  # type: ignore[override]
            return super().forward(x) * 2.0

    mlp_custom_w = m.NVFP4ReLU2MLP(128, 256, mlp_type="relu2")
    replace_linear_with_fp8(mlp_custom_w, FP8Config(enabled=True, recipe="mxfp8"))
    mlp_custom_w.w1 = _ScaledFP8Linear(128, 256, bias=False, fp8_cfg=FP8Config(enabled=True, recipe="mxfp8"))
    assert m._has_custom_linear(mlp_custom_w.w1) is True

    blk_custom = VOSHybridBlock(128, 256, "A", (2, 4, 4), mlp_type="relu2", head_dim=64)
    replace_linear_with_fp8(blk_custom, FP8Config(enabled=True, recipe="mxfp8"))
    m.patch_vos_mlp_nvfp4(blk_custom, skip_last_n_blocks=0)
    rn.patch_trunk_fused_nvfp4_rmsnorm(blk_custom)
    blk_custom.norm2 = _ScaledRMSNorm(128)
    assert blk_custom._has_custom_norm2_or_mlp() is True
    xr_c = torch.randn(2, 8, 128)
    mr_c = torch.randn(2, 8, 128)
    y_custom = blk_custom._run_norm2_mlp(xr_c, mr_c)
    y_want = (xr_c + mr_c) + blk_custom.mlp(blk_custom.norm2(xr_c + mr_c))
    assert torch.allclose(y_custom, y_want, atol=1e-5)

    gh_bwd = torch.nn.modules.module.register_module_full_backward_pre_hook(lambda _m, _gi: None)
    try:
        assert mx._has_module_hooks(standalone_mx.norm1) is True
    finally:
        gh_bwd.remove()

    # 2. #1790-2b & #1790-2c: SAC mixed `MUST_SAVE` (#1) + `MUST_RECOMPUTE` (#2), reentrant `enable_grad`, non-contig params
    state = [0]

    def det_seed():
        state[0] += 1
        return (state[0] * 1664525 + 1013904223) & 0x7FFFFFFF

    monkeypatch.setattr(m, "_next_sr_seed", det_seed)
    monkeypatch.setattr(rn, "_next_sr_seed", det_seed)

    x0 = torch.randn(64, 128, generator=g, dtype=torch.bfloat16)
    r0 = torch.randn(64, 128, generator=g, dtype=torch.bfloat16)
    nw0 = torch.ones(128, dtype=torch.float32)
    w10 = torch.randn(256, 128, generator=g, dtype=torch.float32) * 0.05
    w20 = torch.randn(128, 256, generator=g, dtype=torch.float32) * 0.05

    with patch.object(m, "_nvfp4_scaled_mm", _cpu_mm), patch.object(rn, "_nvfp4_scaled_mm", _cpu_mm):
        for fused in (False, True):
            def two_step(xa, ra, nwt, p1, p2, _f=fused):
                if _f:
                    xs1, ym1 = rn.fused_add_rmsnorm_nvfp4_relu2_mlp(xa, ra, nwt, p1, p2, use_rht=True, use_bwd_sr=True)
                    xs2, ym2 = rn.fused_add_rmsnorm_nvfp4_relu2_mlp(
                        xs1 + ym1, ra, nwt, p1, p2, use_rht=True, use_bwd_sr=True
                    )
                    return xs2 + ym2
                h1 = m.nvfp4_relu2_mlp(xa, p1, p2, use_rht=True, use_bwd_sr=True)
                return m.nvfp4_relu2_mlp(h1, p1, p2, use_rht=True, use_bwd_sr=True)

            state[0] = 0
            ts_e = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]
            ye = two_step(*ts_e)
            ye.float().sum().backward()
            draws_e = state[0]
            grads_e = [t.grad.clone() if t.grad is not None else None for t in ts_e]
            assert draws_e == 12

            # SAC policy: cache first 4 `draw_eff_sr_seed_v1` calls (MLP #1), recompute next 4 calls (MLP #2)!
            draw_op = torch.ops.gb300_lab.draw_eff_sr_seed_v1.default

            def _sac_ctx():
                seen = [0]

                def _pol(_ctx, op, *_a, **_kw):
                    if op is draw_op:
                        seen[0] += 1
                        return CheckpointPolicy.MUST_SAVE if seen[0] <= 4 else CheckpointPolicy.MUST_RECOMPUTE
                    return CheckpointPolicy.PREFER_RECOMPUTE

                return create_selective_checkpoint_contexts(_pol)

            state[0] = 0
            ts_sac = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]
            ys = checkpoint(two_step, *ts_sac, use_reentrant=False, context_fn=_sac_ctx)
            ys.float().sum().backward()
            assert state[0] == draws_e == 12, f"SAC mixed policy drew {state[0]} vs {draws_e}"
            assert _beq(ys, ye)
            for ge, gs in zip(grads_e, [t.grad for t in ts_sac], strict=True):
                if ge is not None:
                    assert gs is not None and _beq(ge, gs), f"SAC mixed policy grad mismatch (fused={fused})"

            # `with torch.enable_grad():` inside `checkpoint(..., use_reentrant=True)` (#1790-2c)
            def reentrant_with_enable_grad(xa, ra, nwt, p1, p2, _ts=two_step):
                with torch.enable_grad():
                    return _ts(xa, ra, nwt, p1, p2)

            state[0] = 0
            ts_reg = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]
            yrg = checkpoint(reentrant_with_enable_grad, *ts_reg, use_reentrant=True)
            yrg.float().sum().backward()
            assert state[0] == draws_e == 12
            assert _beq(yrg, ye)
            for ge, gr in zip(grads_e, [t.grad for t in ts_reg], strict=True):
                if ge is not None:
                    assert gr is not None and _beq(ge, gr)

            # Non-contiguous trainable `nn.Parameter` weights inside `checkpoint(..., use_reentrant=True)` (#1790-2c)
            w1_nc = torch.nn.Parameter((torch.randn(128, 256, generator=g, dtype=torch.float32) * 0.05).t())
            w2_nc = torch.nn.Parameter((torch.randn(256, 128, generator=g, dtype=torch.float32) * 0.05).t())
            nw_nc = torch.nn.Parameter(torch.ones(256, dtype=torch.float32)[::2])
            assert not w1_nc.is_contiguous() and not w2_nc.is_contiguous() and not nw_nc.is_contiguous()
            x_re = x0.float().clone().requires_grad_(True)
            r_re = r0.clone().requires_grad_(True)

            def _nc_fn(xa, ra, _f=fused):
                if _f:
                    xs, ym = rn.fused_add_rmsnorm_nvfp4_relu2_mlp(
                        xa, ra, nw_nc, w1_nc, w2_nc, use_rht=True, use_bwd_sr=False
                    )
                    return xs + ym
                return m.nvfp4_relu2_mlp(xa, w1_nc, w2_nc, use_rht=True, use_bwd_sr=False)

            y_nc = checkpoint(_nc_fn, x_re, r_re, use_reentrant=True)
            y_nc.float().sum().backward()
            assert x_re.grad is not None and w1_nc.grad is not None and w2_nc.grad is not None
            if fused:
                assert nw_nc.grad is not None and r_re.grad is not None

        # 3. #1790-6a: Non-mult-64 `w2 = (16, 64)` (`M=3` & `M=64`) training fwd+bwd!
        for M_sm in (3, 64):
            xs_sm = torch.randn(M_sm, 64, generator=g, dtype=torch.bfloat16, requires_grad=True)
            rs_sm = torch.randn(M_sm, 64, generator=g, dtype=torch.bfloat16, requires_grad=True)
            nw_sm = torch.ones(64, dtype=torch.float32, requires_grad=True)
            w1_sm = (torch.randn(64, 64, generator=g, dtype=torch.float32) * 0.05).detach().requires_grad_(True)
            w2_sm = (torch.randn(16, 64, generator=g, dtype=torch.float32) * 0.05).detach().requires_grad_(True)
            y_sm = m.nvfp4_relu2_mlp(xs_sm, w1_sm, w2_sm, use_rht=True, use_bwd_sr=False)
            assert y_sm.shape == (M_sm, 16)
            y_sm.float().sum().backward()
            assert w2_sm.grad is not None and w2_sm.grad.shape == (16, 64)

            xs_sm.grad = rs_sm.grad = nw_sm.grad = w1_sm.grad = w2_sm.grad = None
            xsum_sm, y2_sm = rn.fused_add_rmsnorm_nvfp4_relu2_mlp(
                xs_sm, rs_sm, nw_sm, w1_sm, w2_sm, use_rht=True, use_bwd_sr=False
            )
            assert xsum_sm.shape == (M_sm, 64) and y2_sm.shape == (M_sm, 16)
            # #1790-6d: `set_materialize_grads(False)` -> backward ONLY through `xsum_sm` (`grad_mlp_out is None`)
            xsum_sm.float().sum().backward(retain_graph=True)
            assert xs_sm.grad is not None and rs_sm.grad is not None
            assert w1_sm.grad is None and w2_sm.grad is None
            (xsum_sm.float().sum() + y2_sm.float().sum()).backward()
            assert w2_sm.grad is not None and w2_sm.grad.shape == (16, 64)

    # 4. #1790-3a, 3b, 3c & #1792-2b, 2c: `float64` exact add, `bwd_multi` near-cancellation + `float64`, cooldown `65536`
    x64_hi = torch.full((2, 64), 1.0 + 2.0**-30, dtype=torch.float64)
    r64_lo = torch.full((2, 64), -1.0, dtype=torch.float64)
    w64_f = torch.ones((64,), dtype=torch.float32)
    xs_nv64 = rn.fused_add_rmsnorm_nvfp4_quant(x64_hi, r64_lo, w64_f)[0]
    assert xs_nv64.dtype == torch.float64 and torch.all(xs_nv64 == 2.0**-30)
    xs_mx64 = mx.fused_add_rmsnorm_mxfp8_quant(x64_hi, r64_lo, w64_f, write_y=True)[0]
    assert xs_mx64.dtype == torch.float64 and torch.all(xs_mx64 == 2.0**-30)

    # `_rmsnorm_bwd_multi_v1` near-cancellation (`bf16` x + `fp32` dsum -> exact `2^-10`) & `float64` `1e12 + 1.0`
    x_nc = torch.ones((1, 64), dtype=torch.bfloat16)
    dy_nc = torch.zeros((1, 64), dtype=torch.bfloat16)
    dy_nc[:, 0] = -64.0
    rstd_nc = torch.ones((1,), dtype=torch.float32)
    eps_sub = 2.0**-10
    dsum_nc = torch.full((1, 64), -1.0 - eps_sub, dtype=torch.float32)
    dsum_nc[:, 0] = 63.0 + eps_sub
    e_nc = x_nc.new_empty((0, 0))
    dx_mx_nc, _ = mx._rmsnorm_bwd_multi_v1(
        x_nc, w64_f, dy_nc, e_nc, e_nc, e_nc, dsum_nc, rstd_nc, False, False, False, True
    )
    want_nc = torch.full((1, 64), -eps_sub, dtype=torch.float32)
    want_nc[:, 0] = eps_sub
    assert dx_mx_nc.dtype == torch.float32 and torch.equal(dx_mx_nc, want_nc)

    dsum_64 = torch.full((1, 64), 1e12 + 1.0, dtype=torch.float64)
    dx_mx_64, _ = mx._rmsnorm_bwd_multi_v1(
        x_nc, w64_f, torch.zeros_like(dy_nc), e_nc, e_nc, e_nc, dsum_64, rstd_nc, False, False, False, True
    )
    assert dx_mx_64.dtype == torch.float64 and torch.all((dx_mx_64 - 1e12) == 1.0)

    # `NVFP4ReLU2MLP` cooldown (`nvfp4_active=False`) with `x=fp16`, `w1.weight=fp32(65536)` (#1790-3c)
    mlp_big = m.NVFP4ReLU2MLP(64, 64, mlp_type="relu2")
    mlp_big.nvfp4_active = False
    with torch.no_grad():
        mlp_big.w1.weight.zero_()
        mlp_big.w1.weight[0, 0] = 65536.0
        mlp_big.w2.weight.fill_(1.0 / 65536.0)
    x_h16 = torch.zeros((2, 64), dtype=torch.float16)
    x_h16[:, 0] = 1.0
    y_cd_e = mlp_big(x_h16)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        y_cd_ac = mlp_big(x_h16)
    assert torch.isfinite(y_cd_e).all() and torch.isfinite(y_cd_ac).all()

    # 5. #1792-1: MXFP8 custom-op shape/device validation (eager + `FakeTensorMode`)
    x_bad = torch.randn(2, 32, dtype=torch.bfloat16)
    w_bad = torch.ones(1, dtype=torch.float32)
    with pytest.raises(ValueError):
        mx._fused_rmsnorm_mxfp8_quant_v1(x_bad, x_bad.new_empty((0, 0)), w_bad, 1e-6, False, False, True)
    with pytest.raises(ValueError):
        mx._rmsnorm_bwd_multi_v1(
            x_bad, w_bad, x_bad, x_bad, x_bad, x_bad, x_bad, torch.ones(2), False, False, False, False
        )
    with FakeTensorMode():
        xf_bad = torch.randn(2, 32, dtype=torch.bfloat16)
        wf_bad = torch.ones(1, dtype=torch.float32)
        with pytest.raises(ValueError):
            mx._fused_rmsnorm_mxfp8_quant_v1(xf_bad, xf_bad.new_empty((0, 0)), wf_bad, 1e-6, False, False, True)
        with pytest.raises(ValueError):
            mx._rmsnorm_bwd_multi_v1(
                xf_bad, wf_bad, xf_bad, xf_bad, xf_bad, xf_bad, xf_bad, torch.ones(2), False, False, False, False
            )

    # 6. #1790-6c: Subprocess `CUDA_VISIBLE_DEVICES=""` + `FakeTensorMode()` on `device="cuda:0"` (`use_bwd_sr=True`!)
    sub_code = "\n".join(
        [
            "import torch",
            "from torch._subclasses.fake_tensor import FakeTensorMode",
            "import gb300_speedup_lab.fp8_trunk.nvfp4_mlp as m",
            "import gb300_speedup_lab.fp8_trunk.nvfp4_fused_rmsnorm as rn",
            "import gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 as mx",
            "from second_opt.vos.models import VOSHybridBlock",
            "with FakeTensorMode():",
            "    for dev_s in ('cuda:0', 'cuda:3'):",
            "        x = torch.randn(64, 128, device=dev_s, dtype=torch.bfloat16)",
            "        r = torch.randn(64, 128, device=dev_s, dtype=torch.bfloat16)",
            "        nw = torch.ones(128, device=dev_s, dtype=torch.float32)",
            "        w1 = torch.randn(256, 128, device=dev_s, dtype=torch.bfloat16)",
            "        w2 = torch.randn(128, 256, device=dev_s, dtype=torch.bfloat16)",
            "        y1 = m.nvfp4_relu2_mlp(x, w1, w2, use_rht=True, use_bwd_sr=True)",
            "        xs, y2 = rn.fused_add_rmsnorm_nvfp4_relu2_mlp(y1, r, nw, w1, w2, use_rht=True, use_bwd_sr=True)",
            "        _ = rn.fused_add_rmsnorm_nvfp4_quant(x, r, nw, use_rht=True, use_sr_col=True)",
            "        _ = rn._nvfp4_rmsnorm_bwd_v1(x, nw, r, r.float(), torch.ones(64, device=dev_s), True, False)",
            "        _ = mx.fused_rmsnorm_shared_qkv_mxfp8(x.view(2, 32, 128), nw, w1[:128], w1[:128], w1[:128], return_y=True)",
            "        with torch.device(dev_s):",
            "            blk = VOSHybridBlock(128, 256, 'A', (2, 4, 4), mlp_type='relu2', head_dim=64)",
            "        m.patch_vos_mlp_nvfp4(blk, skip_last_n_blocks=0)",
            "        rn.patch_trunk_fused_nvfp4_rmsnorm(blk)",
            "assert not torch.cuda.is_initialized()",
            "print('FAKE_CUDA_OK')",
        ]
    )
    env_sub = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    out_sub = subprocess.run(
        [sys.executable, "-c", sub_code], env=env_sub, capture_output=True, text=True, timeout=180, cwd=str(_REPO_ROOT)
    )
    assert out_sub.returncode == 0, out_sub.stderr
    assert "FAKE_CUDA_OK" in out_sub.stdout


def test_m3_v5_offline_sm103a_ptxas_zero_spills():
    """#1794-1: Offline `sm_103a` `ptxas-blackwell` (`--regAllocOptLevel=2` & `-O3`) zero-spill verification across
    `_rmsnorm_bwd_multi_kernel` (`D in 64..8192`, `rpp in 1..32`, `bf16`+`fp32` `dsum`), `_fused_rmsnorm_mxfp8_quant_kernel`,
    `_fused_rmsnorm_nvfp4_dual_kernel`, and `_nvfp4_quant_dual_kernel`."""
    import math
    import re
    import tempfile
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from gb300_speedup_lab.fp8_trunk import fused_rmsnorm_qkv_mxfp8 as mx

    ptxas_bin = Path(triton.__file__).parent / "backends/nvidia/bin/ptxas-blackwell"
    assert ptxas_bin.exists(), f"Missing ptxas-blackwell at {ptxas_bin}"
    tgt = GPUTarget("cuda", 103, 32)
    spill_re = re.compile(r"(\d+)\s+bytes\s+stack\s+frame,\s*(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads")
    scratch_base = Path.home() / ".cache" / "m3_v5_ptxas_check"
    scratch_base.mkdir(parents=True, exist_ok=True)

    def _check(label: str, fn, sig: dict[str, str], cexprs: dict[str, object], nw: int, maxnreg: int | None = None):
        # `_align16_cuda`/`_contig16` enforces 16B pointer alignment on every `*` arg, and `_validate_*`/`_pad_up`
        # strictly enforces `R_pad % 32 == 0`, `D % 32 == 0`, `C % 64 == 0` so Triton JIT always supplies divisibility=16!
        attrs = {
            (i,): [["tt.divisibility", 16]]
            for i, k in enumerate(sig)
            if sig[k].startswith("*") or k in ("R_pad", "D", "C")
        }
        opts: dict[str, object] = {"num_warps": nw, "num_stages": 2}
        if maxnreg is not None:
            opts["maxnreg"] = maxnreg
        cc = triton.compile(ASTSource(fn=fn, signature=sig, constexprs=cexprs, attrs=attrs), target=tgt, options=opts)
        assert int(getattr(cc, "n_spills", 0)) == 0, f"{label}: cc.n_spills={cc.n_spills}"
        assert int(getattr(cc.metadata, "shared", 0)) <= 99 * 1024, f"{label}: SMEM={cc.metadata.shared}"
        with tempfile.TemporaryDirectory(dir=str(scratch_base)) as td:
            ptx_p = os.path.join(td, "k.ptx")
            Path(ptx_p).write_text(cc.asm["ptx"], encoding="utf-8")
            for flag in ("--regAllocOptLevel=2", "-O3"):
                cmd = [str(ptxas_bin), "-v", "-lineinfo", flag, "--gpu-name=sm_103a"]
                if maxnreg is not None:
                    cmd.append(f"--maxrregcount={maxnreg}")
                cmd.extend([ptx_p, "-o", os.devnull])
                res = subprocess.run(cmd, capture_output=True, text=True, check=True)
                mm = spill_re.search(res.stderr)
                assert mm is not None, res.stderr
                sb, st, ld = int(mm.group(1)), int(mm.group(2)), int(mm.group(3))
                assert (sb, st, ld) == (0, 0, 0), f"{label} ({flag}) spilled on sm_103a: {(sb, st, ld)}\n{res.stderr}"

    # 1. `_rmsnorm_bwd_multi_kernel` across #1794-1 `D in (64, 512, 1024, 1536, 2048, 4096, 8192)` & `rpp in (1, 16, 32)`
    for D_val in (64, 512, 1024, 1536, 2048, 4096, 8192):
        bd = triton.next_power_of_2(D_val)
        for rpp in (1, 16, 32):
            for xdt, dsdt, odt, hd, h3 in (
                ("*bf16", "*fp32", "*fp32", True, False),
                ("*fp32", "*fp32", "*fp32", True, False),
                ("*bf16", "*bf16", "*bf16", False, True),
            ):
                nw = 4 if bd < 1024 else 8
                sig = {
                    "x_ptr": xdt, "w_ptr": "*fp32", "dy1_ptr": "*bf16", "dy2_ptr": "*bf16",
                    "dy3_ptr": "*bf16", "dy4_ptr": "*bf16", "dsum_ptr": dsdt, "rstd_ptr": "*fp32",
                    "dx_ptr": odt, "dw_part_ptr": "*fp32", "N": "i32",
                }
                cex = {
                    "D": D_val, "ROWS_PER_PROG": rpp, "BLOCK_D": bd,
                    "HAS_DY2": h3, "HAS_DY3": h3, "HAS_DY4": False, "HAS_DSUM": hd,
                }
                _check(f"bwd_D{D_val}_rpp{rpp}_{xdt}_{odt}", mx._rmsnorm_bwd_multi_kernel, sig, cex, nw=nw, maxnreg=255)

    # 2. Forward quant kernels (`_fused_rmsnorm_mxfp8_quant_kernel`, `_fused_rmsnorm_nvfp4_dual_kernel`, `_nvfp4_quant_dual_kernel`)
    _check(
        "mxfp8_rmsnorm_fwd_dual",
        mx._fused_rmsnorm_mxfp8_quant_kernel,
        {
            "x_ptr": "*fp32", "res_ptr": "*fp32", "w_ptr": "*fp32", "x_sum_ptr": "*fp32",
            "y_ptr": "*fp32", "rstd_ptr": "*fp32", "q_row_ptr": "*fp8e4nv", "s_row_u8_ptr": "*u8",
            "q_col_t_ptr": "*fp8e4nv", "s_col_u8_ptr": "*u8",
            "R": "i32", "R_pad": "i32", "D": "i32", "num_r_tiles": "i32", "num_c_tiles": "i32",
        },
        {"eps": 1e-6, "FP8_MAX": 448.0, "ADD_RESIDUAL": True, "WRITE_Y": True, "DUAL_AXIS": True},
        nw=4,
        maxnreg=255,
    )
    _check(
        "nvfp4_rmsnorm_fwd_dual_D2048",
        rn._fused_rmsnorm_nvfp4_dual_kernel,
        {
            "x_ptr": "*fp32", "res_ptr": "*fp32", "w_ptr": "*fp32", "q64_ptr": "*bf16",
            "x_sum_out_ptr": "*fp32", "rstd_out_ptr": "*fp32", "s_global_row_ptr": "*fp32", "s_global_col_ptr": "*fp32",
            "q_row_ptr": "*u16", "s_row_u8_ptr": "*u8", "q_col_t_ptr": "*u16", "s_col_u8_ptr": "*u8",
            "sr_seed_ptr": "*i32", "R": "i32", "R_pad": "i32", "num_c_atoms": "i32", "num_r_atoms": "i32", "sr_seed": "i32",
        },
        {
            "eps": 1e-6, "D": 2048, "SQRT_D_OVER_MAX": math.sqrt(2048.0) / 2688.0,
            "HAS_RESIDUAL": True, "STORE_X_SUM": True, "STORE_RSTD": True,
            "USE_RHT": True, "USE_PTX": True, "NEED_ROW": True, "NEED_COL": True, "SR_COL": True, "USE_GPU_SEED": True,
        },
        nw=4,
    )
    _check(
        "nvfp4_quant_dual_fm1",
        m._nvfp4_quant_dual_kernel,
        {
            "x_ptr": "*bf16", "da_ptr": "*bf16", "q64_ptr": "*bf16", "amax_i32_ptr": "*i32",
            "s_global_ptr": "*fp32", "q_row_ptr": "*u16", "s_row_u8_ptr": "*u8",
            "q_col_t_ptr": "*u16", "s_col_u8_ptr": "*u8", "sr_seed_ptr": "*i32",
            "R": "i32", "R_pad": "i32", "C": "i32", "num_c_atoms": "i32", "num_r_atoms": "i32", "sr_seed": "i32",
        },
        {
            "FUSE_MODE": 1, "USE_RHT": True, "USE_SR": False, "USE_PTX": True,
            "NEED_ROW": True, "NEED_COL": True, "SR_COL": True, "IS_WEIGHT": False, "USE_GPU_SEED": True,
        },
        nw=4,
    )


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ NVFP4/MXFP8 F.scaled_mm required")
def test_m3_v5_audit_1787_1790_1792_1794_gpu(col_sr_switch, zero_gpu_seed):
    """Comprehensive GB300 GPU regression suite for M3/MXFP8 v5 (#1787, #1790, #1792, #1794):
    - #1790-2b, 2c: GPU SAC mixed `MUST_SAVE` + `MUST_RECOMPUTE` SR replay (`0` desync) + GPU reentrant checkpoint
      with non-contiguous trainable `nn.Parameter` weights & FP32 `x` under BF16 autocast across M1/M3 ops.
    - #1790-3a, 3b, 3c & #1792-2b, 2c: CUDA autocast FP32/FP16+BF16/FP64 preservation in `fused_add_rmsnorm_*`,
      `_rmsnorm_bwd_multi_v1` & `_nvfp4_rmsnorm_bwd_v1` FP32/FP64 & `bf16+fp32` near-cancellation (`D=64..8192`),
      `NVFP4ReLU2MLP` `fp16 + 65536` cooldown, and `FusedRMSNormMXFP8HybridBlock._run_norm2_mlp` mixed/tied inputs.
    - #1790-6a, 6d & #1792-1, 3: GB300 non-mult-64 `w2=(16, 64)` (`M=3, 64`) fwd+bwd, contiguous `._neg_view()` across
      NVFP4 & MXFP8 ops, `set_materialize_grads(False)` partial grads, and stacked `FusedPrepFlashAttention3D` +
      `FusedRMSNormMXFP8HybridBlock` with `salience_map` (`registers=None` & `registers!=None`)."""
    from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts
    from gb300_speedup_lab.fp8_trunk import fa3d_fused_prep as fprep
    from gb300_speedup_lab.fp8_trunk import fused_relu2_mxfp8 as fr2
    from gb300_speedup_lab.fp8_trunk import fused_rmsnorm_qkv_mxfp8 as mx
    from second_opt.vos.fp8_linear import FP8Config, replace_linear_with_fp8
    from second_opt.vos.models import VOSHybridBlock

    dev = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=dev).manual_seed(1794)

    # 1. #1790-6a: Real GB300 NVFP4 tensor-core fwd+bwd with non-mult-64 `w2 = (16, 64)` (`M=3` & `M=64`)!
    for M_sm in (3, 64):
        xs_sm = (torch.randn(M_sm, 64, generator=g, device=dev) * 0.7).to(torch.bfloat16).requires_grad_(True)
        rs_sm = (torch.randn(M_sm, 64, generator=g, device=dev) * 0.7).to(torch.bfloat16).requires_grad_(True)
        nw_sm = (torch.rand(64, generator=g, device=dev) + 0.5).to(torch.float32).requires_grad_(True)
        w1_sm = (torch.randn(128, 64, generator=g, device=dev) * 0.1).to(torch.float32).requires_grad_(True)
        w2_sm = (torch.randn(16, 128, generator=g, device=dev) * 0.1).to(torch.float32).requires_grad_(True)
        dy_sm = (torch.randn(M_sm, 16, generator=g, device=dev) * 0.5).to(torch.bfloat16)

        y_nv = m.nvfp4_relu2_mlp(xs_sm, w1_sm, w2_sm, use_rht=True, use_bwd_sr=False)
        assert y_nv.shape == (M_sm, 16)
        y_nv.backward(dy_sm)
        assert w2_sm.grad is not None and w2_sm.grad.shape == (16, 128)
        # Reference check
        xr_ref = xs_sm.detach().float().requires_grad_(True)
        w1_ref = w1_sm.detach().bfloat16().float().requires_grad_(True)
        w2_ref = w2_sm.detach().bfloat16().float().requires_grad_(True)
        y_ref = F.linear(F.relu(F.linear(xr_ref, w1_ref)).square(), w2_ref)
        y_ref.backward(dy_sm.float())
        assert _cos(y_nv, y_ref) > 0.95 and _cos(xs_sm.grad, xr_ref.grad) > 0.90 and _cos(w2_sm.grad, w2_ref.grad) > 0.90

        xs_sm.grad = rs_sm.grad = nw_sm.grad = w1_sm.grad = w2_sm.grad = None
        xsum_f, ym_f = rn.fused_add_rmsnorm_nvfp4_relu2_mlp(
            xs_sm, rs_sm, nw_sm, w1_sm, w2_sm, use_rht=True, use_bwd_sr=False
        )
        assert xsum_f.shape == (M_sm, 64) and ym_f.shape == (M_sm, 16)
        ym_f.backward(dy_sm)
        assert w2_sm.grad is not None and w2_sm.grad.shape == (16, 128) and torch.isfinite(w2_sm.grad).all()

    # 2. #1790-2b: GPU SAC mixed `MUST_SAVE` (#1) + `MUST_RECOMPUTE` (#2) matches eager bit-for-bit (`0` seed desync!)
    x0, r0, nw0, w10, w20, dy = _mlp_case()
    state = [0]

    def det_seed_g():
        state[0] += 1
        return (state[0] * 1664525 + 1013904223) & 0x7FFFFFFF

    orig_m_s, orig_rn_s = m._next_sr_seed, rn._next_sr_seed
    m._next_sr_seed = rn._next_sr_seed = det_seed_g
    try:
        draw_op = torch.ops.gb300_lab.draw_eff_sr_seed_v1.default

        def _sac_ctx_gpu():
            seen = [0]

            def _pol(_ctx, op, *_a, **_kw):
                if op is draw_op:
                    seen[0] += 1
                    return CheckpointPolicy.MUST_SAVE if seen[0] <= 4 else CheckpointPolicy.MUST_RECOMPUTE
                return CheckpointPolicy.PREFER_RECOMPUTE

            return create_selective_checkpoint_contexts(_pol)

        def two_fused_gpu(xa, ra, nwt, p1, p2):
            xs1, ym1 = rn.fused_add_rmsnorm_nvfp4_relu2_mlp(xa, ra, nwt, p1, p2, use_rht=True, use_bwd_sr=True)
            xs2, ym2 = rn.fused_add_rmsnorm_nvfp4_relu2_mlp(xs1 + ym1, ra, nwt, p1, p2, use_rht=True, use_bwd_sr=True)
            return xs2 + ym2

        m._lab_gpu_sr_seed_buf(dev).zero_()
        state[0] = 0
        ts_e = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]
        ye = two_fused_gpu(*ts_e)
        (ye.float() * dy.float()).sum().backward()
        draws_e = state[0]
        ge = [t.grad.clone() for t in ts_e]

        m._lab_gpu_sr_seed_buf(dev).zero_()
        state[0] = 0
        ts_s = [t.clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]
        ys = checkpoint(two_fused_gpu, *ts_s, use_reentrant=False, context_fn=_sac_ctx_gpu)
        (ys.float() * dy.float()).sum().backward()
        assert state[0] == draws_e == 12
        assert _beq(ys, ye) and _all_beq([t.grad for t in ts_s], ge)
    finally:
        m._next_sr_seed, rn._next_sr_seed = orig_m_s, orig_rn_s

    # 3. #1790-2c: GPU reentrant `checkpoint(use_reentrant=True)` with non-contiguous trainable `nn.Parameter` & FP32 `x`
    wq_nc = torch.nn.Parameter((torch.randn(128, 128, generator=g, device=dev) * 0.05).t())
    wk_nc = torch.nn.Parameter((torch.randn(128, 128, generator=g, device=dev) * 0.05).t())
    wv_nc = torch.nn.Parameter((torch.randn(128, 128, generator=g, device=dev) * 0.05).t())
    nw_nc = torch.nn.Parameter(torch.ones(256, device=dev, dtype=torch.float32)[::2])
    assert not wq_nc.is_contiguous() and not nw_nc.is_contiguous()
    x_qkv = torch.randn(4, 32, 128, generator=g, device=dev, dtype=torch.float32, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_q, q_o, k_o, v_o = checkpoint(
            lambda z: mx.fused_rmsnorm_shared_qkv_mxfp8(z, nw_nc, wq_nc, wk_nc, wv_nc, return_y=True),
            x_qkv,
            use_reentrant=True,
        )
    (y_q.float().sum() + q_o.float().sum() + k_o.float().sum() + v_o.float().sum()).backward()
    assert x_qkv.grad is not None and x_qkv.grad.dtype == torch.float32
    assert nw_nc.grad is not None and wq_nc.grad is not None and wk_nc.grad is not None and wv_nc.grad is not None

    # `FusedRMSNormMXFP8HybridBlock` (`can_full=True` & `False`) + `NVFP4ReLU2MLP` non-contig params in reentrant ckpt
    for use_nvfp4 in (False, True):
        blk_re = VOSHybridBlock(128, 256, "A", (2, 4, 4), mlp_type="relu2", head_dim=64)
        replace_linear_with_fp8(blk_re, FP8Config(enabled=True, recipe="mxfp8"))
        blk_re = blk_re.to(dev)
        blk_re.train()
        if use_nvfp4:
            m.patch_vos_mlp_nvfp4(blk_re, skip_last_n_blocks=0)
            rn.patch_trunk_fused_nvfp4_rmsnorm(blk_re)
        else:
            fr2.patch_vos_mlp_fused_relu2(blk_re)
            mx.patch_trunk_fused_rmsnorm_mxfp8(blk_re)
        blk_re.mlp.w1.weight = torch.nn.Parameter(blk_re.mlp.w1.weight.detach().t().contiguous().t())
        blk_re.mlp.w2.weight = torch.nn.Parameter(blk_re.mlp.w2.weight.detach().t().contiguous().t())
        assert not blk_re.mlp.w1.weight.is_contiguous() and not blk_re.mlp.w2.weight.is_contiguous()
        x5d = torch.randn(1, 2, 4, 4, 128, generator=g, device=dev, dtype=torch.float32, requires_grad=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o5d = checkpoint(lambda z, _b=blk_re: _b(z), x5d, use_reentrant=True)
        o5d.float().sum().backward()
        assert x5d.grad is not None and x5d.grad.dtype == torch.float32
        assert blk_re.mlp.w1.weight.grad is not None and blk_re.mlp.w2.weight.grad is not None

    # 4. #1790-3a, 3b, 3c & #1792-2b, 2c: CUDA precision preservation (FP32, FP16+BF16, FP64, near-cancellation, cooldown)
    x_f32 = torch.ones((64, 128), device=dev, dtype=torch.float32)
    r_f32 = torch.full((64, 128), 2.0**-10, device=dev, dtype=torch.float32)
    w_128 = torch.ones((128,), device=dev, dtype=torch.float32)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        xs_nv = rn.fused_add_rmsnorm_nvfp4_quant(x_f32, r_f32, w_128)[0]
        xs_mx, y_mx, *_ = mx.fused_add_rmsnorm_mxfp8_quant(x_f32, r_f32, w_128, write_y=True)
        assert xs_nv.dtype == torch.float32 and torch.all(xs_nv == 1.0 + 2.0**-10)
        assert xs_mx.dtype == torch.float32 and torch.all(xs_mx == 1.0 + 2.0**-10)
        assert y_mx.dtype == torch.bfloat16
        # Mixed FP16 + BF16 promotes to FP32 without overflow (#1790-3c)
        x_h16 = torch.full((16, 128), 65504.0, device=dev, dtype=torch.float16)
        r_b16 = torch.full((16, 128), 64.0, device=dev, dtype=torch.bfloat16)
        xs_hb_nv = rn.fused_add_rmsnorm_nvfp4_quant(x_h16, r_b16, w_128)[0]
        xs_hb_mx = mx.fused_add_rmsnorm_mxfp8_quant(x_h16, r_b16, w_128)[0]
        assert xs_hb_nv.dtype == torch.float32 and torch.all(xs_hb_nv == 65568.0)
        assert xs_hb_mx.dtype == torch.float32 and torch.all(xs_hb_mx == 65568.0)

    # CUDA `float64` `(1 + 2^-30) + (-1) == 2^-30` (#1790-3a)
    x64_g = torch.full((16, 128), 1.0 + 2.0**-30, device=dev, dtype=torch.float64)
    r64_g = torch.full((16, 128), -1.0, device=dev, dtype=torch.float64)
    assert torch.all(rn.fused_add_rmsnorm_nvfp4_quant(x64_g, r64_g, w_128)[0] == 2.0**-30)
    assert torch.all(mx.fused_add_rmsnorm_mxfp8_quant(x64_g, r64_g, w_128)[0] == 2.0**-30)

    # `_rmsnorm_bwd_multi_v1` under FP16/BF16 autocast: FP32 `80000.0` safe + `bf16`+`fp32` near-cancellation + `float64` `1e12 + 1`
    x_80k = torch.full((16, 128), 80000.0, device=dev, dtype=torch.float32)
    dy_16 = torch.ones((16, 128), device=dev, dtype=torch.float16)
    rstd_80k = torch.rsqrt(x_80k.square().mean(-1) + 1e-6)
    e2d = x_80k.new_empty((0, 0))
    with torch.amp.autocast("cuda", dtype=torch.float16):
        dx_80k, dw_80k = mx._rmsnorm_bwd_multi_v1(
            x_80k, w_128, dy_16, e2d, e2d, e2d, e2d, rstd_80k, False, False, False, False
        )
    assert dx_80k.dtype == torch.float32 and torch.isfinite(dx_80k).all() and torch.isfinite(dw_80k).all()

    x_nc = torch.ones((4, 64), device=dev, dtype=torch.bfloat16)
    w_nc = torch.ones((64,), device=dev, dtype=torch.float32)
    dy_nc = torch.zeros((4, 64), device=dev, dtype=torch.bfloat16)
    dy_nc[:, 0] = -64.0
    rstd_nc = torch.ones((4,), device=dev, dtype=torch.float32)
    eps_sub = 2.0**-10
    dsum_nc = torch.full((4, 64), -1.0 - eps_sub, device=dev, dtype=torch.float32)
    dsum_nc[:, 0] = 63.0 + eps_sub
    e_nc = x_nc.new_empty((0, 0))
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        dx_mx_nc, _ = mx._rmsnorm_bwd_multi_v1(
            x_nc, w_nc, dy_nc, e_nc, e_nc, e_nc, dsum_nc, rstd_nc, False, False, False, True
        )
        # Note `out_fp32=False` (#1792-2b): `promote_types(bf16, fp32) -> fp32` automatically!
        dx_nv_nc, _ = rn._nvfp4_rmsnorm_bwd_v1(x_nc, w_nc, dy_nc, dsum_nc, rstd_nc, True, False)
    want_nc = torch.full((4, 64), -eps_sub, device=dev, dtype=torch.float32)
    want_nc[:, 0] = eps_sub
    assert dx_mx_nc.dtype == torch.float32 and torch.equal(dx_mx_nc, want_nc)
    assert dx_nv_nc.dtype == torch.float32 and torch.equal(dx_nv_nc, want_nc)

    dsum_64_g = torch.full((4, 64), 1e12 + 1.0, device=dev, dtype=torch.float64)
    dx_mx_64g, _ = mx._rmsnorm_bwd_multi_v1(
        x_nc, w_nc, torch.zeros_like(dy_nc), e_nc, e_nc, e_nc, dsum_64_g, rstd_nc, False, False, False, True
    )
    assert dx_mx_64g.dtype == torch.float64 and torch.all((dx_mx_64g - 1e12) == 1.0)

    # `#1794-1` live GB300 execution at `D = 1536, 2048, 4096, 8192` with `bf16` x + `fp32` dsum (`0` spills!)
    for D_chk in (1536, 2048, 4096, 8192):
        xd_c = torch.randn(64, D_chk, generator=g, device=dev, dtype=torch.bfloat16)
        wd_c = torch.ones(D_chk, device=dev, dtype=torch.float32)
        dyd_c = torch.randn(64, D_chk, generator=g, device=dev, dtype=torch.bfloat16)
        dsd_c = torch.randn(64, D_chk, generator=g, device=dev, dtype=torch.float32)
        rst_c = torch.rsqrt(xd_c.float().square().mean(-1) + 1e-6)
        dxe_nv, _ = rn._nvfp4_rmsnorm_bwd_v1(xd_c, wd_c, dyd_c, dsd_c, rst_c, True, False)
        dxe_mx, _ = mx._rmsnorm_bwd_multi_v1(
            xd_c, wd_c, dyd_c, e_nc, e_nc, e_nc, dsd_c, rst_c, False, False, False, True
        )
        assert dxe_nv.dtype == torch.float32 and torch.allclose(dxe_nv, dxe_mx, atol=1e-5, rtol=1e-5)

    # `NVFP4ReLU2MLP` GPU cooldown (`nvfp4_active=False`) with `x=fp16`, `w1.weight=fp32(65536)` (#1790-3c)
    mlp_cd_g = m.NVFP4ReLU2MLP(64, 64, mlp_type="relu2").to(dev)
    mlp_cd_g.nvfp4_active = False
    with torch.no_grad():
        mlp_cd_g.w1.weight.zero_()
        mlp_cd_g.w1.weight[0, 0] = 65536.0
        mlp_cd_g.w2.weight.fill_(1.0 / 65536.0)
    xh_g = torch.zeros((4, 64), device=dev, dtype=torch.float16)
    xh_g[:, 0] = 1.0
    assert torch.isfinite(mlp_cd_g(xh_g)).all()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        assert torch.isfinite(mlp_cd_g(xh_g)).all()

    # 5. #1790-6d: Contiguous `._neg_view()` across NVFP4 & MXFP8 + `set_materialize_grads(False)` on MXFP8 QKV!
    x_mx_p = torch.randn(4, 32, 128, generator=g, device=dev, dtype=torch.bfloat16)
    wq_mx_p = (torch.randn(128, 128, generator=g, device=dev, dtype=torch.bfloat16) * 0.1)
    dy_mx_p = torch.randn(4, 32, 128, generator=g, device=dev, dtype=torch.bfloat16)
    xmx1 = x_mx_p._neg_view().requires_grad_(True)
    _, q_mx1, k_mx1, v_mx1 = mx.fused_rmsnorm_shared_qkv_mxfp8(
        xmx1, w_128._neg_view(), wq_mx_p._neg_view(), wq_mx_p._neg_view(), wq_mx_p._neg_view(), return_y=False
    )
    (q_mx1 + k_mx1 + v_mx1).backward(dy_mx_p._neg_view())
    xmx2 = (-x_mx_p).clone().requires_grad_(True)
    _, q_mx2, k_mx2, v_mx2 = mx.fused_rmsnorm_shared_qkv_mxfp8(
        xmx2, (-w_128).clone(), (-wq_mx_p).clone(), (-wq_mx_p).clone(), (-wq_mx_p).clone(), return_y=False
    )
    (q_mx2 + k_mx2 + v_mx2).backward((-dy_mx_p).clone())
    assert _beq(q_mx1, q_mx2) and _beq(xmx1.grad, xmx2.grad)

    w1_pos = (torch.randn(256, 128, generator=g, device=dev, dtype=torch.bfloat16) * 0.1)
    w2_pos = (torch.randn(128, 256, generator=g, device=dev, dtype=torch.bfloat16) * 0.1)
    x_pos = torch.randn(64, 128, generator=g, device=dev, dtype=torch.bfloat16)
    dy_pos = torch.randn(64, 128, generator=g, device=dev, dtype=torch.bfloat16)
    xn1 = x_pos._neg_view().requires_grad_(True)
    y_neg1 = m.nvfp4_relu2_mlp(xn1, w1_pos._neg_view(), w2_pos._neg_view(), use_rht=True, use_bwd_sr=False)
    y_neg1.backward(dy_pos._neg_view())
    xn2 = (-x_pos).clone().requires_grad_(True)
    y_neg2 = m.nvfp4_relu2_mlp(xn2, (-w1_pos).clone(), (-w2_pos).clone(), use_rht=True, use_bwd_sr=False)
    y_neg2.backward((-dy_pos).clone())
    assert _beq(y_neg1, y_neg2) and _beq(xn1.grad, xn2.grad)

    # `set_materialize_grads(False)` on `fused_rmsnorm_shared_qkv_mxfp8` (backward through `q` ONLY -> `wk.grad`/`wv.grad` stay `None`!)
    xq_p = torch.randn(4, 32, 128, generator=g, device=dev, dtype=torch.bfloat16, requires_grad=True)
    nw_p = torch.ones(128, device=dev, dtype=torch.float32, requires_grad=True)
    wq_p = (torch.randn(128, 128, generator=g, device=dev, dtype=torch.bfloat16) * 0.05).detach().requires_grad_(True)
    wk_p = (torch.randn(128, 128, generator=g, device=dev, dtype=torch.bfloat16) * 0.05).detach().requires_grad_(True)
    wv_p = (torch.randn(128, 128, generator=g, device=dev, dtype=torch.bfloat16) * 0.05).detach().requires_grad_(True)
    _yp, qp_o, _kp_o, _vp_o = mx.fused_rmsnorm_shared_qkv_mxfp8(xq_p, nw_p, wq_p, wk_p, wv_p, return_y=True)
    qp_o.float().sum().backward()
    assert xq_p.grad is not None and nw_p.grad is not None and wq_p.grad is not None
    assert wk_p.grad is None and wv_p.grad is None

    # 6. #1792-3: Stacked `FusedPrepFlashAttention3D` + `FusedRMSNormMXFP8HybridBlock` with `salience_map` (`k=0` & `k>0`, `registers`)!
    blk_s0 = VOSHybridBlock(128, 256, "A", (2, 4, 4), mlp_type="relu2", head_dim=64, asym_kv_topk_k=0)
    replace_linear_with_fp8(blk_s0, FP8Config(enabled=True, recipe="mxfp8"))
    blk_s0 = blk_s0.to(dev, dtype=torch.bfloat16)
    fprep.patch_fa3d_fused_prep(blk_s0)
    mx.patch_trunk_fused_rmsnorm_mxfp8(blk_s0)
    x_s0 = torch.randn(1, 2, 4, 4, 128, generator=g, device=dev, dtype=torch.bfloat16)
    regs_s0 = torch.randn(1, 4, 128, generator=g, device=dev, dtype=torch.bfloat16)
    smap = torch.rand(1, 2, 4, 4, generator=g, device=dev, dtype=torch.bfloat16)
    o_s0 = blk_s0(x_s0, salience_map=smap)
    o_s0_r, ro_s0 = blk_s0(x_s0, registers=regs_s0, salience_map=smap)
    assert o_s0.shape == x_s0.shape and o_s0_r.shape == x_s0.shape and ro_s0.shape == regs_s0.shape

    if hasattr(VOSHybridBlock(128, 256, "A", (2, 4, 4), head_dim=64).mixer, "asym_kv_topk_k"):
        blk_sk = VOSHybridBlock(
            128, 256, "A", (2, 4, 4), mlp_type="relu2", head_dim=64,
            asym_kv_pool=True, asym_kv_min_hw=2, asym_kv_topk_k=4,
        )
        replace_linear_with_fp8(blk_sk, FP8Config(enabled=True, recipe="mxfp8"))
        blk_sk = blk_sk.to(dev, dtype=torch.bfloat16)
        mx.patch_trunk_fused_rmsnorm_mxfp8(blk_sk)
        # First verify unhooked `_forward_fa_asym_topk` executes cleanly with `registers=regs_s0` & `salience_map=smap`
        o_sk_1, ro_sk_1 = blk_sk(x_s0, registers=regs_s0, salience_map=smap)
        assert o_sk_1.shape == x_s0.shape and ro_sk_1.shape == regs_s0.shape
        # Second verify custom `mixer.forward` override is honored (never bypassed by `_forward_fa_asym_topk`!)
        seen_smap: list[torch.Tensor] = []
        orig_fwd = blk_sk.mixer.forward
        blk_sk.mixer.forward = lambda h, **kw: (  # type: ignore[method-assign]
            seen_smap.append(kw["salience_map"]) if kw.get("salience_map") is not None else None,
            orig_fwd(h, **kw),
        )[1]
        _ = blk_sk(x_s0, registers=regs_s0, salience_map=smap)
        assert len(seen_smap) == 1 and seen_smap[0] is smap

    # 7. FakeTensor (`cuda:0` fwd+bwd + out-of-range `cuda:3` fwd & patchers outside FakeTensorMode) after `torch.cuda.init()`!
    assert torch.cuda.is_initialized()
    with FakeTensorMode():
        fx0 = torch.randn(64, 128, device="cuda:0", dtype=torch.bfloat16, requires_grad=True)
        fr0 = torch.randn(64, 128, device="cuda:0", dtype=torch.bfloat16, requires_grad=True)
        fnw0 = torch.ones(128, device="cuda:0", dtype=torch.float32, requires_grad=True)
        fw1_0 = torch.randn(256, 128, device="cuda:0", dtype=torch.bfloat16, requires_grad=True)
        fw2_0 = torch.randn(128, 256, device="cuda:0", dtype=torch.bfloat16, requires_grad=True)
        fy0 = m.nvfp4_relu2_mlp(fx0, fw1_0, fw2_0, use_rht=True, use_bwd_sr=True)
        fxs0, fym0 = rn.fused_add_rmsnorm_nvfp4_relu2_mlp(fy0, fr0, fnw0, fw1_0, fw2_0, use_rht=True, use_bwd_sr=True)
        (fxs0.float().sum() + fym0.float().sum()).backward()
        assert fx0.grad is not None and fw1_0.grad is not None and fw2_0.grad is not None

        fx3 = torch.randn(64, 128, device="cuda:3", dtype=torch.bfloat16)
        fr3 = torch.randn(64, 128, device="cuda:3", dtype=torch.bfloat16)
        fnw3 = torch.ones(128, device="cuda:3", dtype=torch.float32)
        fw1_3 = torch.randn(256, 128, device="cuda:3", dtype=torch.bfloat16)
        fw2_3 = torch.randn(128, 256, device="cuda:3", dtype=torch.bfloat16)
        fy3 = m.nvfp4_relu2_mlp(fx3, fw1_3, fw2_3, use_rht=True, use_bwd_sr=True)
        fxs3, fym3 = rn.fused_add_rmsnorm_nvfp4_relu2_mlp(fy3, fr3, fnw3, fw1_3, fw2_3, use_rht=True, use_bwd_sr=True)
        _ = rn.fused_add_rmsnorm_nvfp4_quant(fx3, fr3, fnw3, use_rht=True, use_sr_col=True)
        with torch.device("cuda:0"):
            fblk0 = VOSHybridBlock(128, 256, "A", (2, 4, 4), mlp_type="relu2", head_dim=64)
    m.patch_vos_mlp_nvfp4(fblk0, skip_last_n_blocks=0)
    rn.patch_trunk_fused_nvfp4_rmsnorm(fblk0)
    assert fy3.device == torch.device("cuda", 3) and fxs3.device == torch.device("cuda", 3) and fym3.device == torch.device("cuda", 3)




