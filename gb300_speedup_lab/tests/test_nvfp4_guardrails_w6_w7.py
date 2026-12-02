"""Walnut Guardrails #1/#2 for lab NVFP4 paths (`nvfp4_fused_relu2` Wave 6 + `nvfp4_shared_qkv_crossblock` Wave 7).

Mirrors upstream bb0530a / b6a1e0c NVFP4 numerics (board #1388/#1389/#1402):
  - `_e4m3_ceil` block scales (no RTN scale round-down -> no E2M1 clipping).
  - forward col-operand SR (`SR_COL`, CroissAttn Gap #1) gated by upstream `_fwd_col_sr(use_bwd_sr)` + kill switch.
  - `IS_WEIGHT` FP32 -> BF16 in-register rounding of FP32 master weights (ZeRO-1 owner == BF16 all-gather peers).
  - per-device GPU int32 SR seed (advanced inside the ring rotation) so CUDA-Graph replays never freeze SR noise.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[2]
# #1506: never shadow a caller-supplied upstream overlay on PYTHONPATH -- only add
# the in-repo `b300_400m_scratch/src` when `second_opt` is not importable at all.
import importlib.util as _ilu  # noqa: E402

if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if _ilu.find_spec("second_opt") is None:
    sys.path.append(str(_ROOT / "b300_400m_scratch" / "src"))

import second_opt.vos.nvfp4_mlp as up_nv4  # noqa: E402

import gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2 as w6  # noqa: E402
import gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock as w7  # noqa: E402
from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import _ceil_e4m3_torch, _lab_gpu_sr_seed_buf  # noqa: E402

HAS_CUDA = torch.cuda.is_available()
HAS_BLACKWELL = HAS_CUDA and torch.cuda.get_device_capability(0)[0] >= 10


def _u8(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.uint8) if t.numel() else t


# =============================================================================
# CPU (reference-path) invariants
# =============================================================================


def test_ceil_e4m3_is_upstream_and_never_rounds_down() -> None:
    assert _ceil_e4m3_torch is getattr(up_nv4, "_ceil_e4m3_torch", _ceil_e4m3_torch)
    t = torch.rand(100000) * 448.0
    c = _ceil_e4m3_torch(t).float()
    assert bool((c >= t).all())
    rn = t.to(torch.float8_e4m3fn).float()
    assert bool(((c == rn) | (rn < t)).all())  # only bumps when RN rounded down


def test_fwd_col_sr_gate_and_kill_switch() -> None:
    if not hasattr(up_nv4, "set_nvfp4_fwd_col_sr"):
        pytest.skip("pre-bb0530a upstream")
    prev = up_nv4.set_nvfp4_fwd_col_sr(True)
    try:
        assert w6._w6_fwd_col_sr(True) is True
        assert w6._w6_fwd_col_sr(False) is False
        up_nv4.set_nvfp4_fwd_col_sr(False)
        assert w6._w6_fwd_col_sr(True) is False
    finally:
        up_nv4.set_nvfp4_fwd_col_sr(prev)


@pytest.mark.parametrize("use_rht", [True, False])
def test_reference_is_weight_rounds_fp32_to_bf16(use_rht: bool) -> None:
    torch.manual_seed(1)
    x = torch.randn(128, 256, dtype=torch.float32) * 3.0
    a = w6._nvfp4_single_load_pytorch_impl(x, x, 0, use_rht, False, 0, True, True, is_weight=True)
    b = w6._nvfp4_single_load_pytorch_impl(x.bfloat16(), x.bfloat16(), 0, use_rht, False, 0, True, True)
    for ta, tb in zip(a[:5], b[:5]):
        assert torch.equal(_u8(ta), _u8(tb))
    c = w6._nvfp4_single_load_pytorch_impl(x, x, 0, use_rht, False, 0, True, True, is_weight=False)
    assert not torch.equal(_u8(a[0]), _u8(c[0])) or not torch.equal(a[4], c[4])  # FP32 activations stay unrounded


def test_reference_sr_col_only_touches_col_operand() -> None:
    torch.manual_seed(2)
    x = torch.randn(128, 256, dtype=torch.float32)
    rtn = w6._nvfp4_single_load_pytorch_impl(x, x, 0, True, False, 77, True, True)
    src = w6._nvfp4_single_load_pytorch_impl(x, x, 0, True, False, 77, True, True, use_sr_col=True)
    assert torch.equal(_u8(rtn[0]), _u8(src[0])) and torch.equal(_u8(rtn[1]), _u8(src[1]))  # row RTN
    assert torch.equal(_u8(rtn[3]), _u8(src[3]))  # col scales identical
    assert not torch.equal(_u8(rtn[2]), _u8(src[2]))  # col codes stochastic


# =============================================================================
# GPU (Triton) invariants
# =============================================================================


def _dequant_rows(q: torch.Tensor, s_blk: torch.Tensor, s_glob: torch.Tensor, R: int, C: int) -> torch.Tensor:
    from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import dequantize_nvfp4_reference

    out = dequantize_nvfp4_reference(q, s_blk, s_glob)  # stays in the (RHT-rotated) quantization domain
    return out[:R, :C].float()


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
@pytest.mark.parametrize("use_rht", [True, False])
def test_gpu_is_weight_bit_exact_vs_bf16_input_wave6_and_wave7(use_rht: bool) -> None:
    torch.manual_seed(3)
    dev = torch.device("cuda")
    w = torch.randn(512, 1024, device=dev, dtype=torch.float32) * 0.05
    a = w6._nvfp4_single_load_dual_v1(w, w.new_empty((0,)), 0, use_rht, False, 0, True, True, False, False, True)
    b = w6._nvfp4_single_load_dual_v1(w.bfloat16(), w.new_empty((0,)), 0, use_rht, False, 0, True, True)
    for ta, tb in zip(a, b):
        assert torch.equal(_u8(ta), _u8(tb)) if ta.dtype != torch.float32 else torch.equal(ta, tb)
    # Wave-7 eager exec path (crossblock wq/wk/wv/wo) and the CPU reference agree too.
    c = w7._exec_nvfp4_single_load_dual(w, w.new_empty((0,)), use_rht, False, 0, True, True, is_weight=True)
    for ta, tc in zip(a, c):
        assert torch.equal(_u8(ta), _u8(tc)) if ta.dtype != torch.float32 else torch.equal(ta, tc)
    # The PyTorch reference rounds the same way (bit-exact vs its own BF16-input run is covered on CPU above).
    ref_a = w6._nvfp4_single_load_pytorch_impl(w, w, 0, use_rht, False, 0, True, True, is_weight=True)
    ref_b = w6._nvfp4_single_load_pytorch_impl(w.bfloat16(), w.bfloat16(), 0, use_rht, False, 0, True, True)
    assert torch.equal(_u8(ref_a[0]), _u8(ref_b[0])) and torch.equal(_u8(ref_a[2]), _u8(ref_b[2]))


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_gpu_batched3_weights_fp32_rounded_nort() -> None:
    """Astra #1385 :832 -- packed FP32 QKV weights (`PACK_MODE=0`, `use_rht=False`) round to BF16 in-register."""
    torch.manual_seed(4)
    dev = torch.device("cuda")
    ws = [torch.randn(256, 512, device=dev, dtype=torch.float32) * 0.05 for _ in range(3)]
    outs = []
    for wl in (ws, [t.bfloat16() for t in ws]):
        ring = w7.create_nvfp4_qkv_amax_ring(dev)
        ring[w7.QKV_SITE_WQKV, :5] = torch.tensor(0.3, dtype=torch.float32).view(torch.int32).item()
        w6._mark_ring_site_seeded(ring, w7.QKV_SITE_WQKV)
        outs.append(w7._impl_wave7_nvfp4_batched3_delayed(
            wl[0], wl[1], wl[2], ring, w7.QKV_SITE_WQKV, 1.25, 0, False, False, False, 0, True, True,
        ))
    for ta, tb in zip(outs[0], outs[1]):
        assert torch.equal(_u8(ta), _u8(tb)) if ta.dtype != torch.float32 else torch.equal(ta, tb)


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
@pytest.mark.parametrize("use_rht", [True, False])
def test_gpu_sr_col_row_rtn_col_unbiased(use_rht: bool) -> None:
    torch.manual_seed(5)
    dev = torch.device("cuda")
    R, C = 256, 512
    x = torch.randn(R, C, device=dev, dtype=torch.bfloat16)
    e = x.new_empty((0,))
    rtn = w6._nvfp4_single_load_dual_v1(x, e, 0, use_rht, False, 0, True, True)
    rtn_col = _dequant_rows(rtn[2], rtn[3], rtn[4], C, R)
    acc = torch.zeros_like(rtn_col)
    n = 48
    for i in range(n):
        o = w6._nvfp4_single_load_dual_v1(x, e, 0, use_rht, False, 1000 + 7919 * i, True, True, True, False)
        assert torch.equal(_u8(o[0]), _u8(rtn[0])) and torch.equal(_u8(o[1]), _u8(rtn[1]))  # row operand RTN
        assert torch.equal(_u8(o[3]), _u8(rtn[3]))  # identical ceil scales
        acc += _dequant_rows(o[2], o[3], o[4], C, R)
    mean = acc / n
    # Compare in the (RHT-rotated if enabled) domain: the RTN dequant is the deterministic reference point; the SR
    # mean must sit much closer to the exact pre-quant values than RTN's bias does (SR is unbiased).
    xt = x.float().t().contiguous()
    if use_rht:
        from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import get_rht16_matrix

        xt = (xt.view(C, R // 16, 16) @ get_rht16_matrix(dev)).view(C, R)
    bias_rtn = (rtn_col - xt).mean().abs().item() + (rtn_col - xt).abs().mean().item()
    bias_sr = (mean - xt).abs().mean().item()
    assert bias_sr < 0.6 * bias_rtn, (bias_sr, bias_rtn)


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_gpu_wave6_mlp_forward_uses_sr_col_and_kill_switch() -> None:
    """End-to-end: the Wave-6 delayed MLP forward consumes fresh col-SR seeds iff `_fwd_col_sr(use_bwd_sr)`."""
    if not hasattr(up_nv4, "set_nvfp4_fwd_col_sr"):
        pytest.skip("pre-bb0530a upstream")
    dev = torch.device("cuda")
    torch.manual_seed(6)
    M, K, H = 512, 256, 512
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16, requires_grad=True)
    w1 = (torch.randn(H, K, device=dev) * 0.05).requires_grad_(True)
    w2 = (torch.randn(K, H, device=dev) * 0.05).requires_grad_(True)

    def _draws(use_bwd_sr: bool, col_sr: bool) -> int:
        prev = up_nv4.set_nvfp4_fwd_col_sr(col_sr)
        c0 = int(getattr(up_nv4, "_SR_STEP_COUNTER", 0))
        n = 0
        orig = w6._next_wave6_sr_seed

        def _count() -> int:
            nonlocal n
            n += 1
            return orig()

        w6._next_wave6_sr_seed = _count
        try:
            ring = w6.create_nvfp4_amax_ring(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(2):
                    y = w6.nvfp4_relu2_mlp_wave6(x, w1, w2, amax_ring=ring, use_rht=True, use_bwd_sr=use_bwd_sr)
            y.float().sum().backward()
        finally:
            w6._next_wave6_sr_seed = orig
            up_nv4.set_nvfp4_fwd_col_sr(prev)
        del c0
        return n

    n_on = _draws(True, True)
    n_off = _draws(True, False)
    n_nosr = _draws(False, True)
    assert n_on > n_off > 0, (n_on, n_off)  # fwd col operands (x, w1, a, w2) draw extra seeds
    assert n_nosr == 0, n_nosr  # use_bwd_sr=False => no SR anywhere


# =============================================================================
# #1505 regressions: grad-checkpoint replay, non-delayed CG seed, production spill specs, CPU guards
# =============================================================================


def _set_sr_counter(v: int) -> None:
    w6.seed_nvfp4_sr_rank(0, int(v))
    if hasattr(up_nv4, "_SR_STEP_COUNTER"):
        up_nv4._SR_STEP_COUNTER = int(v)
        up_nv4._SR_RANK_SEEDED = True
    w6._WAVE6_SR_STEP_COUNTER = int(v)
    w6._WAVE6_SR_RANK_SEEDED = True


def _qkv_step(dev, ring, xs, ws, gs, use_ckpt: bool):
    from torch.utils.checkpoint import checkpoint

    x, r = (t.clone().requires_grad_(True) for t in xs)
    nw, wq, wk, wv = (t.clone().requires_grad_(True) for t in ws)

    def _fn(x_, r_, nw_, wq_, wk_, wv_):
        xs_, _, q_, k_, v_ = w7.fused_add_rmsnorm_shared_qkv_nvfp4(
            x_, r_, nw_, wq_, wk_, wv_, amax_ring=ring, use_rht=True, use_bwd_sr=True, use_delayed_amax=True,
        )
        return xs_, q_, k_, v_

    outs = checkpoint(_fn, x, r, nw, wq, wk, wv, use_reentrant=False) if use_ckpt else _fn(x, r, nw, wq, wk, wv)
    torch.autograd.backward(outs, gs)
    return [o.detach() for o in outs], [t.grad for t in (x, r, nw, wq, wk, wv)]


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_gpu_shared_qkv_grad_checkpoint_bit_exact_replay() -> None:
    """#1505-2: `checkpoint(use_reentrant=False)` around the Wave-7 shared-QKV NVFP4 Fn: no CheckpointError at Step 0
    (WQKV packed seeding deferred to backward), and outputs / grads / ring are bit-identical to the eager run (the
    recompute replays exact-vs-delayed mode and every fwd col-SR seed, and never mutates the ring)."""
    dev = torch.device("cuda")
    torch.manual_seed(1505)
    M, D = 512, 256
    ws = (torch.ones(D, device=dev) + 0.1 * torch.randn(D, device=dev),
          *(torch.randn(D, D, device=dev) * 0.04 for _ in range(3)))
    steps = [((torch.randn(M, D, device=dev, dtype=torch.bfloat16), torch.randn(M, D, device=dev, dtype=torch.bfloat16)),
              tuple(torch.randn(M, D, device=dev, dtype=torch.bfloat16) * 0.05 for _ in range(4))) for _ in range(3)]
    results = []
    for use_ckpt in (False, True):
        _set_sr_counter(4242)
        ring = w7.create_nvfp4_qkv_amax_ring(dev)
        per_step = []
        for xs, gs in steps:
            outs, grads = _qkv_step(dev, ring, xs, ws, gs, use_ckpt)
            per_step.append((outs, grads, ring.clone()))
        results.append(per_step)
    for (o0, g0, r0), (o1, g1, r1) in zip(*results):
        for a, b in zip(o0, o1):
            assert torch.equal(a, b)
        for a, b in zip(g0, g1):
            assert torch.equal(a, b)
        assert torch.equal(r0, r1)


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_gpu_wave6_mlp_grad_checkpoint_bit_exact_replay() -> None:
    from torch.utils.checkpoint import checkpoint

    dev = torch.device("cuda")
    torch.manual_seed(1506)
    M, K, H = 512, 256, 512
    w1_0 = torch.randn(H, K, device=dev) * 0.05
    w2_0 = torch.randn(K, H, device=dev) * 0.05
    xs = [torch.randn(M, K, device=dev, dtype=torch.bfloat16) for _ in range(3)]
    res = []
    for use_ckpt in (False, True):
        _set_sr_counter(777)
        ring = w6.create_nvfp4_amax_ring(dev)
        per = []
        for x0 in xs:
            x = x0.clone().requires_grad_(True)
            w1 = w1_0.clone().requires_grad_(True)
            w2 = w2_0.clone().requires_grad_(True)

            def _f(x_, w1_, w2_):
                return w6.nvfp4_relu2_mlp_wave6(x_, w1_, w2_, amax_ring=ring, use_rht=True, use_bwd_sr=True)

            y = checkpoint(_f, x, w1, w2, use_reentrant=False) if use_ckpt else _f(x, w1, w2)
            y.float().square().mean().backward()
            per.append((y.detach(), x.grad, w1.grad, w2.grad, ring.clone()))
        res.append(per)
    for a, b in zip(*res):
        for ta, tb in zip(a, b):
            assert torch.equal(ta, tb)


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("use_rht", [True, False])
def test_gpu_production_launch_specs_zero_spills(dtype: torch.dtype, use_rht: bool) -> None:
    """#1505-1: drive the real host launchers (production nw / maxnreg) and assert 0 spills on every kernel compiled."""
    import triton

    dev = torch.device("cuda")
    torch.manual_seed(9)
    compiled: list = []
    orig_run = triton.runtime.jit.JITFunction.run

    def _spy(self, *a, **kw):
        k = orig_run(self, *a, **kw)
        if k is not None and hasattr(k, "n_spills"):
            compiled.append((self.fn.__name__, k))
        return k

    triton.runtime.jit.JITFunction.run = _spy
    prev_fast = w7._ENABLE_FAST_TRITON_LAUNCH
    w7._ENABLE_FAST_TRITON_LAUNCH = False
    try:
        R, C = 256, 512
        ws = [torch.randn(R, C, device=dev, dtype=dtype) * 0.05 for _ in range(3)]
        x = torch.randn(R, C, device=dev, dtype=dtype)
        nw = torch.ones(C, device=dev)
        for use_sr, sr_col in ((False, False), (False, True), (True, False)):
            for pm, ins in ((0, ws), (1, [torch.randn(R, R, device=dev, dtype=dtype) for _ in range(3)])):
                ring = w7.create_nvfp4_qkv_amax_ring(dev)
                ring[w7.QKV_SITE_WQKV, :5] = torch.tensor(0.5, dtype=torch.float32).view(torch.int32).item()
                w6._mark_ring_site_seeded(ring, w7.QKV_SITE_WQKV)
                w7._impl_wave7_nvfp4_batched3_delayed(
                    ins[0], ins[1], ins[2], ring, w7.QKV_SITE_WQKV, 1.25, pm, use_rht, use_sr, True, 0, True, True,
                    use_sr_col=sr_col,
                )
            for rr in (False, True):
                w7._impl_wave7_fused_rmsnorm_nvfp4_quant(x, x, nw, 1e-6, rr, False, use_rht, True, True, sr_col)
                w6._wave6_fused_rmsnorm_nvfp4_quant_v1(x, x, nw, 1e-6, rr, True, True, use_rht, True, True, sr_col)
            w6._nvfp4_single_load_dual_v1(x, x.new_empty((0,)), 0, use_rht, use_sr, 7, True, True, sr_col, False, True)
    finally:
        triton.runtime.jit.JITFunction.run = orig_run
        w7._ENABLE_FAST_TRITON_LAUNCH = prev_fast
    assert compiled, "no kernels compiled"
    bad = [(n, k.n_spills) for n, k in compiled if k.n_spills != 0 or k.metadata.shared > 99 * 1024]
    assert not bad, bad


def test_cpu_capture_probes_never_touch_cuda() -> None:
    """#1505-4: capture / GPU-seed probes are CPU-safe (no CUDA context needed for CPU tensors)."""
    t = torch.zeros(4)
    if not HAS_CUDA:
        assert w6._w6_use_gpu_seed(True) is False
    w7._w7_maybe_advance_gpu_seed(t, True, True)  # CPU tensor -> no-op, must not raise
    # need_col=False never draws a col-SR seed (and keeps RTN occupancy).
    n = 0
    orig = w6._next_wave6_sr_seed

    def _count() -> int:
        nonlocal n
        n += 1
        return orig()

    w6._next_wave6_sr_seed = _count
    try:
        x = torch.randn(64, 128)
        w6._nvfp4_single_load_dual_v1(x, x.new_empty((0,)), 0, True, False, 0, True, False, True, True)
    finally:
        w6._next_wave6_sr_seed = orig
    assert n == 0, n


def test_upstream_import_path_honours_pythonpath() -> None:
    """#1506: the test modules must import the upstream the caller selected (b6a1e0c overlay vs live bb0530a)."""
    import os

    pp = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    overlay = [p for p in pp if Path(p, "second_opt", "vos", "nvfp4_mlp.py").exists()]
    if overlay:
        assert Path(up_nv4.__file__).resolve() == Path(overlay[0], "second_opt", "vos", "nvfp4_mlp.py").resolve()


def _graph_step_grad_deltas(step_fn, params, n: int = 3):
    """Capture ONE full training step (fwd + bwd, production code path, no manual seed bumps) in a CUDA graph and
    return the per-replay gradient increments (grads accumulate in place across replays)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(6):  # >= 5 steps flushes cold Step-0/1 amax out of the 4-slot delayed ring before capture
            step_fn()
            for p in params:
                p.grad = None
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        step_fn()
    snaps = []
    for _ in range(n):
        g.replay()
        torch.cuda.synchronize()
        snaps.append([p.grad.detach().clone() for p in params])
    return snaps


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
@pytest.mark.parametrize("delayed", [True, False])
@pytest.mark.parametrize("use_bwd_sr", [True, False])
def test_gpu_cuda_graph_whole_step_sr_noise_refreshes_wave6_mlp(delayed: bool, use_bwd_sr: bool) -> None:
    """#1505-3 / #1506-5: replaying a captured Wave-6 MLP training step must draw fresh SR noise every replay
    (in-ring or explicit GPU-seed advance), while an SR-off step is bit-identical replay-to-replay."""
    dev = torch.device("cuda")
    torch.manual_seed(1507)
    M, K, H = 512, 256, 512
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    w1 = (torch.randn(H, K, device=dev) * 0.05).requires_grad_(True)
    w2 = (torch.randn(K, H, device=dev) * 0.05).requires_grad_(True)
    ring = w6.create_nvfp4_amax_ring(dev) if delayed else None

    def _step() -> None:
        y = w6.nvfp4_relu2_mlp_wave6(x, w1, w2, amax_ring=ring, use_rht=True, use_bwd_sr=use_bwd_sr,
                                     use_delayed_amax=delayed)
        y.float().square().mean().backward()

    d = _graph_step_grad_deltas(_step, [w1, w2])
    same01 = all(torch.equal(a, b) for a, b in zip(d[0], d[1]))
    same12 = all(torch.equal(a, b) for a, b in zip(d[1], d[2]))
    if use_bwd_sr:
        assert not same01 and not same12, "SR noise frozen across CUDA-Graph replays"
    else:
        assert same01 and same12, "SR-off replay must be deterministic"


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
@pytest.mark.parametrize("delayed", [True, False])
def test_gpu_cuda_graph_whole_step_sr_noise_refreshes_wave7_qkv(delayed: bool) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(1508)
    M, D = 512, 256
    x = torch.randn(M, D, device=dev, dtype=torch.bfloat16)
    nw = (torch.ones(D, device=dev) + 0.1 * torch.randn(D, device=dev)).requires_grad_(True)
    wq, wk, wv = ((torch.randn(D, D, device=dev) * 0.04).requires_grad_(True) for _ in range(3))
    g = [torch.randn(M, D, device=dev, dtype=torch.bfloat16) * 0.05 for _ in range(3)]
    ring = w7.create_nvfp4_qkv_amax_ring(dev) if delayed else None

    def _step() -> None:
        _, _, q, k, v = w7.fused_add_rmsnorm_shared_qkv_nvfp4(
            x, None, nw, wq, wk, wv, amax_ring=ring, use_rht=True, use_bwd_sr=True, use_delayed_amax=delayed,
        )
        torch.autograd.backward((q, k, v), g)

    d = _graph_step_grad_deltas(_step, [wq, wk, wv])
    assert not all(torch.equal(a, b) for a, b in zip(d[0], d[1]))
    assert not all(torch.equal(a, b) for a, b in zip(d[1], d[2]))


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_gpu_fp16_autocast_keeps_is_weight_bf16_rounding() -> None:
    """#1506-P0-2: under FP16 autocast an FP32 master weight is still quantized from its BF16 rounding."""
    dev = torch.device("cuda")
    torch.manual_seed(1509)
    w = torch.randn(256, 512, device=dev) * 0.05 + 1.003
    e = w.new_empty((0,))
    ref = w6._nvfp4_single_load_dual_v1(w.bfloat16(), e, 0, True, False, 0, True, True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        got = w6._nvfp4_single_load_dual_v1(w, e, 0, True, False, 0, True, True, False, False, True)
    for a, b in zip(ref, got):
        assert torch.equal(_u8(a), _u8(b)) if a.dtype != torch.float32 else torch.equal(a, b)
    ws = [w[:, :256].contiguous() for _ in range(3)]
    ring = w7.create_nvfp4_qkv_amax_ring(dev)
    ring[w7.QKV_SITE_WQKV, :5] = torch.tensor(1.2, dtype=torch.float32).view(torch.int32).item()
    w6._mark_ring_site_seeded(ring, w7.QKV_SITE_WQKV)
    ring2 = ring.clone()
    w6._mark_ring_site_seeded(ring2, w7.QKV_SITE_WQKV)
    r_ref = w7._wave7_nvfp4_batched3_delayed_v1(*[t.bfloat16() for t in ws], ring, w7.QKV_SITE_WQKV, 1.25, 0, True, False, False, 0, True, True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        r_got = w7._wave7_nvfp4_batched3_delayed_v1(*ws, ring2, w7.QKV_SITE_WQKV, 1.25, 0, True, False, False, 0, True, True)
    for a, b in zip(r_ref, r_got):
        assert torch.equal(_u8(a), _u8(b)) if a.dtype != torch.float32 else torch.equal(a, b)


# =============================================================================
# 7. Additional #1506 / #1524 / #1535 / #1541 CPU & GPU Guardrail Regressions
# =============================================================================


def test_cpu_input_and_ring_validation_guards() -> None:
    """#1524-7: undersized rings, negative/OOB site_idx, and mismatched weight/da/residual shapes raise ValueError."""
    x = torch.randn(16, 64, dtype=torch.bfloat16)
    e = x.new_empty((0,))
    bad_da = torch.randn(1, 64, dtype=torch.bfloat16)
    bad_w = torch.ones(1, dtype=torch.float32)
    bad_res = torch.randn(1, 64, dtype=torch.bfloat16)
    bad_ring = torch.zeros(4, 1, dtype=torch.int32)
    good_ring = torch.zeros(4, 6, dtype=torch.int32)

    with pytest.raises(ValueError, match="da shape"):
        w6._nvfp4_single_load_dual_v1(x, bad_da, 2, True, False, 0, True, True)
    with pytest.raises(ValueError, match="da shape"):
        w6._nvfp4_single_load_delayed_v1(x, bad_da, good_ring, 0, 1.5, 2, True, False, False, 0, True, True, False)
    with pytest.raises(ValueError, match="amax_ring"):
        w6._nvfp4_single_load_delayed_v1(x, e, bad_ring, 0, 1.5, 0, True, False, False, 0, True, True, False)
    with pytest.raises(ValueError, match="site_idx"):
        w6._nvfp4_single_load_delayed_v1(x, e, good_ring, -1, 1.5, 0, True, False, False, 0, True, True, False)
    with pytest.raises(ValueError, match="RMSNorm weight"):
        w6._wave6_fused_rmsnorm_nvfp4_quant_v1(x, e, bad_w, 1e-6, False, True, True, True, True, True)
    with pytest.raises(ValueError, match="residual shape"):
        w6._wave6_fused_rmsnorm_nvfp4_quant_v1(x, bad_res, torch.ones(64), 1e-6, True, True, True, True, True, True)
    with pytest.raises(ValueError, match="RMSNorm weight"):
        w7._wave7_fused_rmsnorm_nvfp4_quant_v1(x, e, bad_w, 1e-6, False, True, True, True, True)
    with pytest.raises(ValueError, match="RMSNorm weight"):
        w7._wave7_fused_rmsnorm_mxfp8_quant_v1(x, e, bad_w, 1e-6, False, True, True)
    x128 = torch.randn(128, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="amax_ring"):
        w7._wave7_nvfp4_batched3_delayed_v1(x128, x128, x128, bad_ring, 0, 1.5, 0, True, False, False, 0, True, True)
    with pytest.raises(ValueError, match="requires at least"):
        w7._wave7_nvfp4_batched3_delayed_v1(x128, x128, x128, good_ring, 2, 1.5, 0, True, False, False, 0, True, True)
    with pytest.raises(ValueError, match="amax_ring"):
        w7._wave7_nvfp4_bhld_quant_delayed_v1(torch.randn(1, 2, 8, 64, dtype=torch.bfloat16), bad_ring, 0, 1.5, True, True, True, False)


def test_cpu_crossblock_trunk_sequence_grad_checkpoint_parity() -> None:
    """#1506: `run_crossblock_trunk_sequence(..., grad_checkpoint=True)` wraps blocks in non-reentrant checkpoint."""
    import copy
    from second_opt.vos.models import RMSNorm

    class _ToyPendingBlock(torch.nn.Module):
        def __init__(self, kind: str, dim: int) -> None:
            super().__init__()
            self.kind = kind
            self.lin = torch.nn.Linear(dim, dim, bias=False)

        def forward_5d_pending(
            self, x, pending_res, *, prompt_mask=None, registers=None, v0_resid=None, vis_gate=None,
            occ_logit=None, salience_map=None, return_kv=False, defer_output_residual=False, return_x_in_sum=False,
        ):
            x_s = (x + pending_res) if pending_res is not None else x
            delta = self.lin(x_s) * 0.1
            out = (x_s, delta) if defer_output_residual else (x_s + delta)
            if registers is not None:
                regs_out = registers + self.lin(registers) * 0.05
                return (out, regs_out, x_s) if return_x_in_sum else (out, regs_out)
            return (out, x_s) if return_x_in_sum else out

        def forward_flat_registers_pending(
            self, x_cat, pending_cat, *, grid_thw, n_prefix_tokens, prompt_mask=None, v0_resid=None,
            occ_logit=None, salience_map=None, return_kv=False, defer_output_residual=False, return_x_in_sum=False,
        ):
            xc = (x_cat + pending_cat) if pending_cat is not None else x_cat
            delta = self.lin(xc) * 0.1
            out = (xc, delta) if defer_output_residual else (xc + delta)
            return (out, xc) if return_x_in_sum else out

    torch.manual_seed(1510)
    B, T, Hp, Wp, D, R = 1, 2, 2, 2, 16, 4
    blks_a = torch.nn.ModuleList([_ToyPendingBlock("H", D), _ToyPendingBlock("G", D), _ToyPendingBlock("A", D)])
    blks_b = copy.deepcopy(blks_a)
    nf_a = RMSNorm(D)
    nf_b = copy.deepcopy(nf_a)
    x0 = torch.randn(B, T, Hp, Wp, D)
    r0 = torch.randn(B, R, D)

    xa, ra = x0.clone().requires_grad_(True), r0.clone().requires_grad_(True)
    out_a = w7.run_crossblock_trunk_sequence(blks_a, xa, regs=ra, norm_f=nf_a, tap_set={0, 2}, grad_checkpoint=False)
    (out_a["x"].sum() + out_a["regs"].sum() + sum(t.sum() for t in out_a["taps"])).backward()

    xb_in, rb_in = x0.clone().requires_grad_(True), r0.clone().requires_grad_(True)
    seen_ckpt: list[bool] = []
    orig_g = blks_b[1].forward_flat_registers_pending

    def _spy(*a, **kw):
        seen_ckpt.append(w6._is_checkpoint_first_pass() or w6._is_checkpoint_recomputing())
        return orig_g(*a, **kw)

    blks_b[1].forward_flat_registers_pending = _spy  # type: ignore[method-assign]
    out_b = w7.run_crossblock_trunk_sequence(blks_b, xb_in, regs=rb_in, norm_f=nf_b, tap_set={0, 2}, grad_checkpoint=True)
    (out_b["x"].sum() + out_b["regs"].sum() + sum(t.sum() for t in out_b["taps"])).backward()

    assert len(seen_ckpt) == 2 and all(seen_ckpt), f"Expected pass-1 + pass-2 under checkpoint, got {seen_ckpt}"
    assert torch.allclose(out_a["x"], out_b["x"], atol=1e-6)
    assert torch.allclose(xa.grad, xb_in.grad, atol=1e-6)
    for pa, pb in zip(blks_a.parameters(), blks_b.parameters()):
        assert torch.allclose(pa.grad, pb.grad, atol=1e-6)


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_gpu_explicit_vs_auto_seed_policy_and_b6_eager_delayed_parity() -> None:
    """#1506: explicit `auto_sr=False` (`sr_seed=17`) is invariant to ring rotations, while `auto_sr=True` delayed
    Wave 6 matches upstream `b6a1e0c` eager GPU-seed XOR when `_get_gpu_sr_seed_buf` is present."""
    from second_opt.vos import nvfp4_mlp as up_nv4

    dev = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(1511)
    x = torch.randn(128, 256, device=dev, dtype=torch.bfloat16)
    e = x.new_empty((0,))
    ring = w6.create_nvfp4_amax_ring(dev)
    other_ring = w6.create_nvfp4_amax_ring(dev)

    # 1. Explicit seed (auto_sr=False, sr_seed=17) in dual & delayed NEVER changes after unrelated ring rotation
    w6.seed_nvfp4_sr_rank(0, 99)
    d0 = w6._nvfp4_single_load_dual_v1(x, e, 0, True, True, 17, True, True, True, False, False)
    w6._nvfp4_rotate_amax_ring_v1(other_ring)
    d1 = w6._nvfp4_single_load_dual_v1(x, e, 0, True, True, 17, True, True, True, False, False)
    assert torch.equal(_u8(d0[0]), _u8(d1[0])) and torch.equal(_u8(d0[2]), _u8(d1[2]))

    # Seed `ring` slot 0 first so subsequent delayed calls stay warm
    w6._nvfp4_single_load_delayed_v1(x, e, ring, 0, 1.5, 0, True, False, False, 17, True, True, False, True, False)
    r0 = w6._nvfp4_single_load_delayed_v1(x, e, ring, 0, 1.5, 0, True, True, False, 17, True, True, False, True, False)
    w6._nvfp4_rotate_amax_ring_v1(other_ring)
    r1 = w6._nvfp4_single_load_delayed_v1(x, e, ring, 0, 1.5, 0, True, True, False, 17, True, True, False, True, False)
    assert torch.equal(_u8(r0[0]), _u8(r1[0])) and torch.equal(_u8(r0[2]), _u8(r1[2]))

    # 2. On b6a1e0c (`_get_gpu_sr_seed_buf` present), warm `auto_sr=True` delayed Wave 6 matches upstream bit-for-bit
    # even after a ring rotation advances `_get_gpu_sr_seed_buf(dev)` in eager!
    if hasattr(up_nv4, "_get_gpu_sr_seed_buf") and hasattr(up_nv4, "_nvfp4_single_load_delayed_v1"):
        ring_up = up_nv4.create_nvfp4_amax_ring(dev)
        ring_lab = w6.create_nvfp4_amax_ring(dev)
        w6.seed_nvfp4_sr_rank(0, 1234)
        up_nv4._nvfp4_single_load_delayed_v1(x, e, ring_up, 0, 1.5, 0, True, False, True, 0, True, True, False, True, False)
        up_nv4._nvfp4_rotate_amax_ring_v1(ring_up)
        u_warm = up_nv4._nvfp4_single_load_delayed_v1(x, e, ring_up, 0, 1.5, 0, True, True, True, 0, True, True, False, True, False)

        w6.seed_nvfp4_sr_rank(0, 1234)
        w6._nvfp4_single_load_delayed_v1(x, e, ring_lab, 0, 1.5, 0, True, False, True, 0, True, True, False, True, False)
        w6._nvfp4_rotate_amax_ring_v1(ring_lab)
        l_warm = w6._nvfp4_single_load_delayed_v1(x, e, ring_lab, 0, 1.5, 0, True, True, True, 0, True, True, False, True, False)
        for a, b in zip(u_warm, l_warm):
            assert torch.equal(_u8(a), _u8(b)) if a.dtype != torch.float32 else torch.equal(a, b)


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_gpu_multiblock_ckpt_shared_weight_and_gpu_seed_rotation_exactness() -> None:
    """#1524-3 + #1535-2: two stacked `checkpoint(use_reentrant=False)` blocks sharing `norm_w` AND rotating separate
    `amax_ring`s (mutating `_lab_gpu_sr_seed_buf` between Pass 1 of Block 0 and reverse-order Pass 2 of Block 0), plus
    cold Step-0 BHLD `wo` and ring-less `delayed=False` checkpointing, all match non-checkpointed eager bit-for-bit!"""
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(1512)
    M, K, H = 256, 256, 512
    x0 = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    r0 = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    nw0 = torch.ones(K, device=dev, dtype=torch.float32) + 0.05 * torch.randn(K, device=dev)
    w1a0, w2a0 = torch.randn(H, K, device=dev) * 0.04, torch.randn(K, H, device=dev) * 0.04
    w1b0, w2b0 = torch.randn(H, K, device=dev) * 0.04, torch.randn(K, H, device=dev) * 0.04
    gy = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.05

    for delayed in (True, False):
        # Reference (eager, no checkpoint) — sharing the SAME `nw` across 2 sequential blocks!
        ring0_ref = w6.create_nvfp4_amax_ring(dev) if delayed else None
        ring1_ref = w6.create_nvfp4_amax_ring(dev) if delayed else None
        ring0_ck = w6.create_nvfp4_amax_ring(dev) if delayed else None
        ring1_ck = w6.create_nvfp4_amax_ring(dev) if delayed else None
        for step in range(2):
            w6.seed_nvfp4_sr_rank(0, 500 + step)
            xr, rr = x0.clone().requires_grad_(True), r0.clone().requires_grad_(True)
            nwr = nw0.clone().requires_grad_(True)
            w1ar, w2ar = w1a0.clone().requires_grad_(True), w2a0.clone().requires_grad_(True)
            w1br, w2br = w1b0.clone().requires_grad_(True), w2b0.clone().requires_grad_(True)
            xs1, m1 = w6.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(
                xr, rr, nwr, w1ar, w2ar, amax_ring=ring0_ref, use_delayed_amax=delayed
            )
            xs2, m2 = w6.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(
                m1, xs1, nwr, w1br, w2br, amax_ring=ring1_ref, use_delayed_amax=delayed
            )
            (xs2 + m2).backward(gy)

            w6.seed_nvfp4_sr_rank(0, 500 + step)
            xc, rc = x0.clone().requires_grad_(True), r0.clone().requires_grad_(True)
            nwc = nw0.clone().requires_grad_(True)
            w1ac, w2ac = w1a0.clone().requires_grad_(True), w2a0.clone().requires_grad_(True)
            w1bc, w2bc = w1b0.clone().requires_grad_(True), w2b0.clone().requires_grad_(True)
            xs1c, m1c = torch.utils.checkpoint.checkpoint(
                lambda xi, ri: w6.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(
                    xi, ri, nwc, w1ac, w2ac, amax_ring=ring0_ck, use_delayed_amax=delayed
                ),
                xc, rc, use_reentrant=False,
            )
            xs2c, m2c = torch.utils.checkpoint.checkpoint(
                lambda xi, ri: w6.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(
                    xi, ri, nwc, w1bc, w2bc, amax_ring=ring1_ck, use_delayed_amax=delayed
                ),
                m1c, xs1c, use_reentrant=False,
            )
            (xs2c + m2c).backward(gy)
            assert torch.equal(xc.grad, xr.grad), f"delayed={delayed} step={step} dx mismatch"
            assert torch.equal(w1ac.grad, w1ar.grad), f"delayed={delayed} step={step} dw1a mismatch"
            assert torch.equal(w1bc.grad, w1br.grad), f"delayed={delayed} step={step} dw1b mismatch"
            assert torch.allclose(nwc.grad, nwr.grad, atol=1e-5, rtol=1e-5)

    # Cold Step-0 BHLD `wo` checkpoint recompute bit-exactness (#1535 upstream BHLD cold-ckpt note)
    bh_in = torch.randn(2, 4, 32, 64, device=dev, dtype=torch.bfloat16)
    wo_w = torch.randn(256, 256, device=dev, dtype=torch.float32) * 0.04
    g_bh = torch.randn(2, 32, 256, device=dev, dtype=torch.bfloat16) * 0.05
    ring_bh_r = w7.create_nvfp4_qkv_amax_ring(dev)
    ring_bh_c = w7.create_nvfp4_qkv_amax_ring(dev)
    w6.seed_nvfp4_sr_rank(0, 777)
    br, wr = bh_in.clone().requires_grad_(True), wo_w.clone().requires_grad_(True)
    yr = w7.fused_bhld_out_proj_nvfp4(br, wr, amax_ring=ring_bh_r, rotate_ring=True)
    yr.backward(g_bh)
    w6.seed_nvfp4_sr_rank(0, 777)
    bc, wc = bh_in.clone().requires_grad_(True), wo_w.clone().requires_grad_(True)
    yc = torch.utils.checkpoint.checkpoint(
        lambda bi: w7.fused_bhld_out_proj_nvfp4(bi, wc, amax_ring=ring_bh_c, rotate_ring=True),
        bc, use_reentrant=False,
    )
    yc.backward(g_bh)
    assert torch.equal(yc, yr) and torch.equal(bc.grad, br.grad) and torch.equal(wc.grad, wr.grad)


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
@pytest.mark.parametrize("delayed", [True, False])
def test_gpu_torch_compile_fullgraph_wave6_and_wave7(delayed: bool) -> None:
    """#1506: `torch.compile(fullgraph=True)` fwd+bwd succeeds with zero graph breaks / HOP / DataPtr errors."""
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(1513 + int(delayed))
    M, D, H = 256, 256, 512
    x = torch.randn(M, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    r = torch.randn(M, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    nw = (torch.ones(D, device=dev) + 0.05 * torch.randn(D, device=dev)).requires_grad_(True)
    w1 = (torch.randn(H, D, device=dev) * 0.04).requires_grad_(True)
    w2 = (torch.randn(D, H, device=dev) * 0.04).requires_grad_(True)
    ring_m = w6.create_nvfp4_amax_ring(dev) if delayed else None

    @torch.compile(fullgraph=True)
    def _fn_w6(xi, ri, nwi, w1i, w2i, ring_i):
        xs, y = w6.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(
            xi, ri, nwi, w1i, w2i, amax_ring=ring_i, use_delayed_amax=delayed
        )
        return xs + y

    out6 = _fn_w6(x, r, nw, w1, w2, ring_m)
    out6.float().square().mean().backward()
    assert x.grad is not None and w1.grad is not None and w2.grad is not None

    xq = torch.randn(M, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    nwq = (torch.ones(D, device=dev) + 0.05 * torch.randn(D, device=dev)).requires_grad_(True)
    wq = (torch.randn(D, D, device=dev) * 0.04).requires_grad_(True)
    wk = (torch.randn(D, D, device=dev) * 0.04).requires_grad_(True)
    wv = (torch.randn(D, D, device=dev) * 0.04).requires_grad_(True)
    ring_q = w7.create_nvfp4_qkv_amax_ring(dev) if delayed else None

    @torch.compile(fullgraph=True)
    def _fn_w7(xi, nwi, wqi, wki, wvi, ring_i):
        _, _, q, k, v = w7.fused_add_rmsnorm_shared_qkv_nvfp4(
            xi, None, nwi, wqi, wki, wvi, amax_ring=ring_i, use_delayed_amax=delayed
        )
        return q + k + v

    out7 = _fn_w7(xq, nwq, wq, wk, wv, ring_q)
    out7.float().square().mean().backward()
    assert xq.grad is not None and wq.grad is not None and wk.grad is not None and wv.grad is not None
    torch.cuda.synchronize()


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_gpu_non_16b_aligned_views_and_fp16_rtn_parity() -> None:
    """#1541: non-16B-aligned contiguous slices (`storage_offset=1` bf16/fp16) and FP16 RTN execute cleanly & match."""
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(1514)
    big_fp16 = torch.randn(128 * 256 + 3, device=dev, dtype=torch.float16)
    x_unaligned = big_fp16[1 : 1 + 128 * 256].view(128, 256)
    assert x_unaligned.is_contiguous() and (x_unaligned.data_ptr() & 15) != 0
    x_aligned = x_unaligned.clone()
    e = x_aligned.new_empty((0,))
    got = w6._nvfp4_single_load_dual_v1(x_unaligned, e, 0, True, False, 0, True, True)
    ref = w6._nvfp4_single_load_dual_v1(x_aligned, e, 0, True, False, 0, True, True)
    for a, b in zip(ref, got):
        assert torch.equal(_u8(a), _u8(b)) if a.dtype != torch.float32 else torch.equal(a, b)


# =============================================================================
# #1615 Bundle 1 Regression Tests (CPU + Blackwell GPU)
# =============================================================================


def test_cpu_compiled_checkpoint_sr_replay_and_gpu_seed_ordering() -> None:
    """#1615-B1-1 + #1615-B1-3b: `torch.compile(aot_eager, fullgraph=True)` + `checkpoint(use_reentrant=False)`
    draws 1 SR seed (not 2) on forward+recompute and matches eager gradients bit-for-bit across Wave 6 & Wave 7."""
    torch._dynamo.reset()
    torch.manual_seed(161501)
    M, D, H = 64, 128, 256
    x0 = torch.randn(M, D, dtype=torch.bfloat16)
    r0 = torch.randn(M, D, dtype=torch.bfloat16)
    nw0 = torch.ones(D, dtype=torch.float32) + 0.05 * torch.randn(D)
    w10 = torch.randn(H, D, dtype=torch.float32) * 0.05
    w20 = torch.randn(D, H, dtype=torch.float32) * 0.05
    gy = torch.randn(M, D, dtype=torch.bfloat16) * 0.1

    def _step_fn(xi, ri, nwi, w1i, w2i):
        def _inner(xa, ra):
            xs, y = w6.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(
                xa, ra, nwi, w1i, w2i, amax_ring=None, use_delayed_amax=False
            )
            return xs + y

        return torch.utils.checkpoint.checkpoint(_inner, xi, ri, use_reentrant=False)

    # Eager reference + seed draw count
    _set_sr_counter(7001)
    xe, re = x0.clone().requires_grad_(True), r0.clone().requires_grad_(True)
    nwe, w1e, w2e = nw0.clone().requires_grad_(True), w10.clone().requires_grad_(True), w20.clone().requires_grad_(True)
    ye = _step_fn(xe, re, nwe, w1e, w2e)
    cnt_after_eager_fwd = w6._WAVE6_SR_STEP_COUNTER
    ye.backward(gy)
    cnt_after_eager_bwd = w6._WAVE6_SR_STEP_COUNTER

    # Compiled aot_eager + fullgraph=True
    comp_step = torch.compile(_step_fn, backend="aot_eager", fullgraph=True)
    _set_sr_counter(7001)
    xc, rc = x0.clone().requires_grad_(True), r0.clone().requires_grad_(True)
    nwc, w1c, w2c = nw0.clone().requires_grad_(True), w10.clone().requires_grad_(True), w20.clone().requires_grad_(True)
    yc = comp_step(xc, rc, nwc, w1c, w2c)
    assert w6._WAVE6_SR_STEP_COUNTER == cnt_after_eager_fwd
    yc.backward(gy)
    assert w6._WAVE6_SR_STEP_COUNTER == cnt_after_eager_bwd
    assert torch.equal(yc, ye)
    assert torch.equal(xc.grad, xe.grad)
    assert torch.equal(w1c.grad, w1e.grad)
    assert torch.equal(w2c.grad, w2e.grad)

    # Wave 7 Shared-QKV compiled checkpoint SR replay
    wq0 = torch.randn(D, D, dtype=torch.float32) * 0.05
    wk0 = torch.randn(D, D, dtype=torch.float32) * 0.05
    wv0 = torch.randn(D, D, dtype=torch.float32) * 0.05

    def _qkv_ckpt(xi, nwi, wqi, wki, wvi):
        def _in_qkv(xa):
            _, _, q, k, v = w7.fused_add_rmsnorm_shared_qkv_nvfp4(
                xa, None, nwi, wqi, wki, wvi, amax_ring=None, use_delayed_amax=False
            )
            return q + k + v

        return torch.utils.checkpoint.checkpoint(_in_qkv, xi, use_reentrant=False)

    _set_sr_counter(8002)
    xqe, nwqe = x0.clone().requires_grad_(True), nw0.clone().requires_grad_(True)
    wqe, wke, wve = wq0.clone().requires_grad_(True), wk0.clone().requires_grad_(True), wv0.clone().requires_grad_(True)
    oqe = _qkv_ckpt(xqe, nwqe, wqe, wke, wve)
    oqe.backward(gy)
    qkv_cnt_ref = w6._WAVE6_SR_STEP_COUNTER

    comp_qkv = torch.compile(_qkv_ckpt, backend="aot_eager", fullgraph=True)
    _set_sr_counter(8002)
    xqc, nwqc = x0.clone().requires_grad_(True), nw0.clone().requires_grad_(True)
    wqc, wkc, wvc = wq0.clone().requires_grad_(True), wk0.clone().requires_grad_(True), wv0.clone().requires_grad_(True)
    oqc = comp_qkv(xqc, nwqc, wqc, wkc, wvc)
    oqc.backward(gy)
    assert w6._WAVE6_SR_STEP_COUNTER == qkv_cnt_ref
    assert torch.equal(oqc, oqe)
    assert torch.equal(xqc.grad, xqe.grad)
    assert torch.equal(wqc.grad, wqe.grad)


def test_cpu_nested_checkpoints_strided_norm_weight_and_slot4_ring_snap() -> None:
    """#1615-B1-2a/b: 2-level nested `checkpoint(use_reentrant=False)` with strided non-contiguous `norm_w` +
    rotating a shared `amax_ring` (`20x` scale jump!) between Pass 1 and Pass 2 stay 100% bit-exact with zero leaks."""
    import gc

    torch.manual_seed(161502)
    M, D, H = 64, 128, 256
    x0 = torch.randn(M, D, dtype=torch.bfloat16)
    r0 = torch.randn(M, D, dtype=torch.bfloat16)
    nw_full = torch.ones(2 * D, dtype=torch.float32) + 0.05 * torch.randn(2 * D)
    w10 = torch.randn(H, D, dtype=torch.float32) * 0.05
    w20 = torch.randn(D, H, dtype=torch.float32) * 0.05
    wq0 = torch.randn(D, D, dtype=torch.float32) * 0.05
    wk0 = torch.randn(D, D, dtype=torch.float32) * 0.05
    wv0 = torch.randn(D, D, dtype=torch.float32) * 0.05
    gy = torch.randn(M, D, dtype=torch.bfloat16) * 0.1

    # 1. Nested 2-level checkpoint + strided norm_w (`nw[::2]`, non-contiguous!)
    _set_sr_counter(9100)
    xr, rr = x0.clone().requires_grad_(True), r0.clone().requires_grad_(True)
    nwr_full = nw_full.clone().requires_grad_(True)
    nwr = nwr_full[::2]
    assert not nwr.is_contiguous()
    w1r, w2r = w10.clone().requires_grad_(True), w20.clone().requires_grad_(True)
    wqr, wkr, wvr = wq0.clone().requires_grad_(True), wk0.clone().requires_grad_(True), wv0.clone().requires_grad_(True)
    xs_r, m_r = w6.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(xr, rr, nwr, w1r, w2r, amax_ring=None, use_delayed_amax=False)
    _, _, qr, kr, vr = w7.fused_add_rmsnorm_shared_qkv_nvfp4(
        m_r, xs_r, nwr, wqr, wkr, wvr, amax_ring=None, use_delayed_amax=False
    )
    (qr + kr + vr).backward(gy)

    _set_sr_counter(9100)
    xc, rc = x0.clone().requires_grad_(True), r0.clone().requires_grad_(True)
    nwc_full = nw_full.clone().requires_grad_(True)
    nwc = nwc_full[::2]
    w1c, w2c = w10.clone().requires_grad_(True), w20.clone().requires_grad_(True)
    wqc, wkc, wvc = wq0.clone().requires_grad_(True), wk0.clone().requires_grad_(True), wv0.clone().requires_grad_(True)

    def _outer(xa, ra):
        def _inner(xb, rb):
            xs_i, m_i = w6.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(
                xb, rb, nwc, w1c, w2c, amax_ring=None, use_delayed_amax=False
            )
            _, _, qi, ki, vi = w7.fused_add_rmsnorm_shared_qkv_nvfp4(
                m_i, xs_i, nwc, wqc, wkc, wvc, amax_ring=None, use_delayed_amax=False
            )
            return qi + ki + vi

        return torch.utils.checkpoint.checkpoint(_inner, xa, ra, use_reentrant=False)

    out_c = torch.utils.checkpoint.checkpoint(_outer, xc, rc, use_reentrant=False)
    out_c.backward(gy)
    assert torch.equal(xc.grad, xr.grad)
    assert torch.equal(w1c.grad, w1r.grad)
    assert torch.equal(wqc.grad, wqr.grad)
    assert torch.allclose(nwc_full.grad, nwr_full.grad, atol=1e-5, rtol=1e-5)
    del out_c
    gc.collect()
    assert len(w6._W6_FRAME_REPLAY) == 0

    # 2. Shared warm `amax_ring` mutated (`20x` larger amax rotated into slot 4!) between Pass 1 and Pass 2
    ring = w6.create_nvfp4_amax_ring("cpu")
    e = x0.new_empty((0,))
    # Seed warm slot 4 at normal scale
    w6._nvfp4_single_load_delayed_v1(x0, e, ring, 0, 1.5, 0, True, False, True, 0, True, True, False)
    _set_sr_counter(9200)
    x_ref = x0.clone().requires_grad_(True)
    q_ref = w6._nvfp4_single_load_delayed_v1(x_ref.detach(), e, ring.clone(), 0, 1.5, 0, True, True, True, 0, True, True, False)

    replayed_scales: list[float] = []
    _set_sr_counter(9200)

    def _warm_delayed_op(xi):
        out = w6._nvfp4_single_load_delayed_v1(xi.detach(), e, ring, 0, 1.5, 0, True, True, True, 0, True, True, False)
        replayed_scales.append(float(out[4].item()))
        return xi * out[4].detach()

    x_ck = x0.clone().requires_grad_(True)
    y_ck = torch.utils.checkpoint.checkpoint(_warm_delayed_op, x_ck, use_reentrant=False)
    # Rotate a 20x larger amax into `ring[:, 4]` BEFORE backward triggers recompute!
    ring[:, 5] = w6._float_to_pos_i32(float(ring[0, 4].view(torch.float32).item()) * 20.0)
    w6._nvfp4_rotate_amax_ring_v1(ring)
    y_ck.sum().backward()
    assert len(replayed_scales) == 2
    assert replayed_scales[0] == replayed_scales[1] == float(q_ref[4].item())


def test_cpu_two_outstanding_cold_shared_qkv_checkpoints_and_aot_ring_seeding() -> None:
    """#1615-B1-2c/d/e: 2 outstanding cold Shared-QKV checkpoints sharing `amax_ring` (`0` `CheckpointError`),
    compiled `fullgraph=True` Step-0 -> Step-1 ring seeding (incl. all-zero Step-0 `-0.0f` sentinel), ring-less
    `fused_bhld_out_proj_nvfp4(use_delayed_amax=False)` `fullgraph=True`, and `inference_mode` cache safety."""
    torch._dynamo.reset()
    torch.manual_seed(161503)
    M, D = 64, 128  # 128 % 128 == 0 so `can_pack_w` is True!
    x1 = torch.randn(M, D, dtype=torch.bfloat16, requires_grad=True)
    x2 = torch.randn(M, D, dtype=torch.bfloat16, requires_grad=True)
    nw = (torch.ones(D, dtype=torch.float32) + 0.02 * torch.randn(D)).requires_grad_(True)
    wq = (torch.randn(D, D, dtype=torch.float32) * 0.05).requires_grad_(True)
    wk = (torch.randn(D, D, dtype=torch.float32) * 0.05).requires_grad_(True)
    wv = (torch.randn(D, D, dtype=torch.float32) * 0.05).requires_grad_(True)
    shared_ring = w7.create_nvfp4_qkv_amax_ring("cpu")

    def _run_qkv(xi):
        _, _, q, k, v = w7.fused_add_rmsnorm_shared_qkv_nvfp4(
            xi, None, nw, wq, wk, wv, amax_ring=shared_ring, use_delayed_amax=True
        )
        return q + k + v

    # Both cold forwards run BEFORE either backward (`ckpt2` bwd marks WQKV seeded before `ckpt1` recomputes!)
    o1 = torch.utils.checkpoint.checkpoint(_run_qkv, x1, use_reentrant=False)
    o2 = torch.utils.checkpoint.checkpoint(_run_qkv, x2, use_reentrant=False)
    (o1.float().sum() + o2.float().sum()).backward()
    assert x1.grad is not None and x2.grad is not None and wq.grad is not None

    # AOT `auto_functionalize` Step-0 -> Step-1 ring seeding (incl. all-zero Step-0!)
    ring_aot = w6.create_nvfp4_amax_ring("cpu")
    e = torch.empty((0,), dtype=torch.bfloat16)

    @torch.compile(backend="aot_eager", fullgraph=True)
    def _compiled_delayed(xi, ri):
        return w6._nvfp4_single_load_delayed_v1(xi, e, ri, 0, 1.5, 0, True, False, False, 0, True, False, False)[4]

    z_in = torch.zeros(32, 64, dtype=torch.bfloat16)
    sg0 = _compiled_delayed(z_in, ring_aot)
    assert float(sg0.item()) == pytest.approx(1e-12)
    assert int(ring_aot[0, 4].item()) == w6._RING_ZERO_SEEDED_SENTINEL
    assert w6._is_ring_site_seeded(ring_aot, 0) is True
    # Step 1 on live input uses `-0.0f` (`amax_raw > 0` False -> `1/6` cold-recovery guard, NOT `1e-12`!)
    sg1 = _compiled_delayed(torch.randn(32, 64, dtype=torch.bfloat16), ring_aot)
    assert float(sg1.item()) == pytest.approx(1.0 / 6.0, rel=1e-5)

    # Ring-less `fused_bhld_out_proj_nvfp4(..., use_delayed_amax=False)` under `fullgraph=True` (#1615-B1-2e)
    bh = torch.randn(2, 2, 16, 64, dtype=torch.bfloat16, requires_grad=True)
    wo = (torch.randn(128, 128, dtype=torch.float32) * 0.05).requires_grad_(True)

    @torch.compile(backend="aot_eager", fullgraph=True)
    def _bhld_ringless(bi, woi):
        _ = w7.create_nvfp4_qkv_amax_ring(bi.device)
        return w7.fused_bhld_out_proj_nvfp4(bi, woi, amax_ring=None, use_delayed_amax=False)

    y_bh = _bhld_ringless(bh, wo)
    y_bh.float().sum().backward()
    assert bh.grad is not None and wo.grad is not None

    # `torch.inference_mode()` never poisons `_EMPTY_SENTINELS` or `create_nvfp4_*_amax_ring`
    w7._EMPTY_SENTINELS.clear()
    with torch.inference_mode():
        s_inf = w7._empty_sentinel(torch.device("cpu"), torch.bfloat16)
        r_inf = w7.create_nvfp4_qkv_amax_ring("cpu")
    assert not s_inf.is_inference() and not r_inf.is_inference()


class _MiniPickleModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        from second_opt.vos.fp8_linear import FP8Config, FP8Linear
        from second_opt.vos.models import RMSNorm, VOSHybridBlock

        cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=1)
        self.blocks = torch.nn.ModuleList([
            VOSHybridBlock(d_model=128, d_ff=256, kind=k, l_cache=(2, 4, 4), mlp_type="relu2", head_dim=64)
            for k in ("H", "A", "G", "A")
        ])
        for b in self.blocks:
            for nm in ("wq", "wk", "wv", "wo"):
                if hasattr(b.mixer, nm) and getattr(b.mixer, nm) is not None:
                    setattr(b.mixer, nm, FP8Linear.from_linear(getattr(b.mixer, nm), cfg))
            b.mlp.w1 = FP8Linear.from_linear(b.mlp.w1, cfg)
            b.mlp.w2 = FP8Linear.from_linear(b.mlp.w2, cfg)
        self.norm_f = RMSNorm(128)


def test_cpu_int_spec_tag_i64_oob_guards_hooks_pickle_and_unpatch() -> None:
    """#1615-B1-3c + #1615-B1-4c/d + [P2]s + #1617-5/6: `i32`/`i64` stride tag, `fused_add_cat_prefix` & AsymKV OOB
    guards, `run_crossblock_trunk_sequence` hooks, `pickle` on Q1 blocks, FP32 `grad_x_sum` precision, and unpatch."""
    import pickle

    # 1. `_int_spec_tag` distinguishes `i32` vs `i64` (no `.param .u32` truncation collision!)
    assert w7._int_spec_tag(131072) != w7._int_spec_tag(4295098368)
    assert w7._int_spec_tag(1 << 30) != w7._int_spec_tag(1 << 31)
    assert w7._int_spec_tag((1 << 31) + 3) != w7._int_spec_tag(1 << 31)

    # 2. OOB operand validation on `fused_add_cat_prefix`, AsymKV bwd, and `_exec_rmsnorm_bwd_multi`
    regs = torch.randn(2, 4, 64, dtype=torch.bfloat16)
    x_tok = torch.randn(2, 16, 64, dtype=torch.bfloat16)
    bad_res_bcast = torch.randn(2, 1, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="res_tok shape"):
        w7.fused_add_cat_prefix(regs, x_tok, bad_res_bcast)
    with pytest.raises(ValueError, match="AsymKV L"):
        w7._wave7_rmsnorm_bwd_asym_kv_dsum_v1(
            torch.randn(16, 64), torch.ones(64), torch.ones(16),
            torch.randn(16, 64), torch.randn(16, 64), torch.randn(16, 64), torch.randn(16, 64),
            True, True, True, True, 1, 16, 4, 2, 4, 4, 2,
        )
    # Zero-frame `T=0` with `H=W=2` (`L = n_prefix = 4`, `L_kv = 4`, NOT `4 + 4 = 8`!)
    dx0, dw0 = w7._wave7_rmsnorm_bwd_asym_kv_dsum_v1(
        torch.randn(4, 64), torch.ones(64), torch.ones(4),
        torch.randn(4, 64), torch.randn(4, 64), torch.randn(4, 64), torch.randn(4, 64),
        True, True, True, True, 1, 4, 4, 0, 2, 2, 2,
    )
    assert dx0.shape == (4, 64) and dw0.shape == (64,)
    with pytest.raises(ValueError, match="rstd"):
        w7._exec_rmsnorm_bwd_multi(
            torch.randn(8, 64), torch.ones(64), torch.randn(8, 64), torch.randn(8, 64),
            torch.randn(8, 64), torch.randn(8, 64), torch.randn(8, 64),
            torch.ones(8, 1), False, False, False, False,
        )

    # 3. FP32 `grad_x_sum` (`1.001953125`) is NOT truncated to BF16 (`1.0`) in Shared-QKV backward
    x32 = torch.zeros(16, 64, dtype=torch.float32, requires_grad=True)
    r32 = torch.zeros(16, 64, dtype=torch.float32, requires_grad=True)
    nw32 = torch.ones(64, dtype=torch.float32, requires_grad=True)
    z_w = torch.zeros(64, 64, dtype=torch.float32, requires_grad=True)
    xs_o, _, qo, ko, vo = w7.fused_add_rmsnorm_shared_qkv_nvfp4(x32, r32, nw32, z_w, z_w, z_w, use_delayed_amax=False)
    fine_val = 1.0 + 1.0 / 512.0  # 1.001953125 (inexact in BF16 -> 1.0!)
    torch.autograd.backward([xs_o, qo], [torch.full_like(xs_o, fine_val), torch.zeros_like(qo)])
    assert x32.grad is not None and float(x32.grad[0, 0].item()) == pytest.approx(fine_val, abs=1e-7)

    # 4. Q1 `pickle.loads(pickle.dumps(model))` preserves live `_wave7_parent_blk_ref`, hooks fire in trunk runner,
    # and `unpatch_trunk_crossblock_l2_q1` cleans `_nvfp4_wave6_amax_ring` & preserves foreign wrappers!
    m = _MiniPickleModel()
    w7.patch_trunk_crossblock_l2_q1(m, mode="q1", nvfp4_skip_last_n=0, nvfp4_min_m=1)
    m_rt = pickle.loads(pickle.dumps(m))
    assert m_rt.blocks[1].mixer._wave7_parent_blk_ref() is m_rt.blocks[1]
    assert m_rt.blocks[2].mixer._wave7_parent_blk_ref() is m_rt.blocks[2]
    b1_rt = pickle.loads(pickle.dumps(m.blocks[1]))
    assert b1_rt.mixer._wave7_parent_blk_ref() is b1_rt

    # Register forward hook on block 1 & norm_f -> `run_crossblock_trunk_sequence` MUST fire both!
    hook_hits: list[str] = []
    h1 = m.blocks[1].register_forward_hook(lambda _mod, _in, _out: hook_hits.append("blk1"))
    hn = m.norm_f.register_forward_hook(lambda _mod, _in, _out: hook_hits.append("norm_f"))
    x_in = torch.randn(1, 2, 4, 4, 128)
    r_in = torch.randn(1, 4, 128)
    _ = w7.run_crossblock_trunk_sequence(m.blocks, x_in, regs=r_in, norm_f=m.norm_f, tap_set={3})
    h1.remove()
    hn.remove()
    assert "blk1" in hook_hits and "norm_f" in hook_hits

    # Foreign wrapper installed after Wave-7 patch is preserved on unpatch, and block[3] `_nvfp4_wave6_amax_ring` popped
    orig_run = m.blocks[1].mixer._run_out_proj
    foreign_fn = lambda *a, **kw: orig_run(*a, **kw)
    m.blocks[1].mixer._run_out_proj = foreign_fn  # type: ignore[method-assign]
    w7.unpatch_trunk_crossblock_l2_q1(m)
    assert m.blocks[1].mixer.__dict__.get("_run_out_proj") is foreign_fn
    assert "_nvfp4_wave6_amax_ring" not in m.blocks[3].mlp._buffers


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_gpu_1615_bundle1_fullgraph_ckpt_autocast_and_zero_sync() -> None:
    """#1615 Bundle 1 end-to-end GB300 GPU verification:
    1) `torch.compile(inductor, fullgraph=True)` + `checkpoint(use_reentrant=False)` 1-seed SR replay + `[1, 2]` GPU seed order,
    2) `fused_bhld_out_proj_nvfp4(use_delayed_amax=False)` under `fullgraph=True`,
    3) BF16 `65536.0` & mixed `[BF16, FP32, BF16]` weights under FP16 CUDA autocast (`0` `inf`),
    4) `0` host syncs on warm empty `(0, C)` & non-RHT GDN2 ref under `set_sync_debug_mode('error')`."""
    torch._dynamo.reset()
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(161504)

    # 1. Inductor `fullgraph=True` + `checkpoint(use_reentrant=False)` SR replay + GPU-seed advance ordering
    M, D, H = 128, 256, 512
    x0 = torch.randn(M, D, device=dev, dtype=torch.bfloat16)
    r0 = torch.randn(M, D, device=dev, dtype=torch.bfloat16)
    nw0 = torch.ones(D, device=dev, dtype=torch.float32)
    w10 = torch.randn(H, D, device=dev, dtype=torch.float32) * 0.04
    w20 = torch.randn(D, H, device=dev, dtype=torch.float32) * 0.04
    gy = torch.randn(M, D, device=dev, dtype=torch.bfloat16) * 0.05

    def _ckpt_mlp(xi, ri, nwi, w1i, w2i):
        return torch.utils.checkpoint.checkpoint(
            lambda xa, ra: sum(
                w6.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(xa, ra, nwi, w1i, w2i, amax_ring=None, use_delayed_amax=False)
            ),
            xi, ri, use_reentrant=False,
        )

    w6.seed_nvfp4_sr_rank(0, 4242)
    xe, re = x0.clone().requires_grad_(True), r0.clone().requires_grad_(True)
    ye = _ckpt_mlp(xe, re, nw0, w10, w20)
    ye.backward(gy)
    cnt_e = w6._WAVE6_SR_STEP_COUNTER

    comp_mlp = torch.compile(_ckpt_mlp, fullgraph=True)
    w6.seed_nvfp4_sr_rank(0, 4242)
    xc, rc = x0.clone().requires_grad_(True), r0.clone().requires_grad_(True)
    yc = comp_mlp(xc, rc, nw0, w10, w20)
    yc.backward(gy)
    assert w6._WAVE6_SR_STEP_COUNTER == cnt_e
    assert torch.equal(xc.grad, xe.grad)

    # Explicit GPU-seed advance ordering inside compiled graph (`[1, 2]`, never `[0, 0]`!)
    w6.seed_nvfp4_sr_rank(0, 5151)
    ring_ord = w6.create_nvfp4_amax_ring(dev)
    e_ord = x0.new_empty((0,))
    w6._nvfp4_single_load_delayed_v1(x0, e_ord, ring_ord, 0, 1.5, 0, True, False, True, 0, True, True, False)

    @torch.compile(fullgraph=True)
    def _two_advances(xi, ring_i):
        w6._nvfp4_rotate_amax_ring_v1(ring_i)
        q1 = w6._nvfp4_single_load_delayed_v1(xi, e_ord, ring_i, 0, 1.5, 0, True, True, True, 0, True, False, False)[0]
        w6._nvfp4_rotate_amax_ring_v1(ring_i)
        q2 = w6._nvfp4_single_load_delayed_v1(xi, e_ord, ring_i, 0, 1.5, 0, True, True, True, 0, True, False, False)[0]
        return q1.view(torch.uint8), q2.view(torch.uint8)

    w6.seed_nvfp4_sr_rank(0, 5151)
    ring_ord_e = ring_ord.clone()
    w6._mark_ring_site_seeded(ring_ord_e, 0)
    w6._nvfp4_rotate_amax_ring_v1(ring_ord_e)
    q1_e = _u8(w6._nvfp4_single_load_delayed_v1(x0, e_ord, ring_ord_e, 0, 1.5, 0, True, True, True, 0, True, False, False)[0])
    w6._nvfp4_rotate_amax_ring_v1(ring_ord_e)
    q2_e = _u8(w6._nvfp4_single_load_delayed_v1(x0, e_ord, ring_ord_e, 0, 1.5, 0, True, True, True, 0, True, False, False)[0])

    w6.seed_nvfp4_sr_rank(0, 5151)
    ring_ord_c = ring_ord.clone()
    w6._mark_ring_site_seeded(ring_ord_c, 0)
    q1_c, q2_c = _two_advances(x0, ring_ord_c)
    assert torch.equal(q1_c, q1_e) and torch.equal(q2_c, q2_e)

    # 2. Ring-less BHLD `wo` under CUDA `fullgraph=True`
    bh = torch.randn(2, 4, 32, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    wo = (torch.randn(256, 256, device=dev, dtype=torch.float32) * 0.04).requires_grad_(True)
    y_bh = torch.compile(
        lambda bi, woi: w7.fused_bhld_out_proj_nvfp4(bi, woi, amax_ring=None, use_delayed_amax=False), fullgraph=True
    )(bh, wo)
    y_bh.float().square().mean().backward()
    assert bh.grad is not None and wo.grad is not None

    # 3. BF16 `65536.0` & mixed `[BF16(65536.0), FP32(65536.0), BF16(65536.0)]` weights under FP16 CUDA autocast
    w_bf16_big = torch.full((128, 128), 65536.0, device=dev, dtype=torch.bfloat16)
    w_fp32_big = torch.full((128, 128), 65536.0, device=dev, dtype=torch.float32)
    ring_q = w7.create_nvfp4_qkv_amax_ring(dev)
    ring_q[:, :5] = w6._float_to_pos_i32(65536.0)
    w6.mark_nvfp4_amax_ring_seeded(ring_q, 0xFFFF)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        _, _, _, _, sg_dual = w6._nvfp4_single_load_dual_v1(
            w_bf16_big, e_ord, 0, True, False, 0, True, True, False, False, True
        )
        _, _, _, _, sg_del = w6._nvfp4_single_load_delayed_v1(
            w_bf16_big, e_ord, ring_q, 0, 1.25, 0, True, False, False, 0, True, True, False, False, True
        )
        _, _, _, _, sg_b3 = w7._wave7_nvfp4_batched3_delayed_v1(
            w_bf16_big, w_fp32_big, w_bf16_big, ring_q, w7.QKV_SITE_WQKV, 1.25, 0, True, False, False, 0, True, True
        )
    assert torch.isfinite(sg_dual).all() and torch.isfinite(sg_del).all() and torch.isfinite(sg_b3).all()

    # 4. Zero host syncs on warm empty `(0, C)` delayed Wave-6 & non-RHT GDN2 NVFP4 ref
    empty_0c = torch.empty((0, 128), device=dev, dtype=torch.bfloat16)
    o_mem = torch.randn(1, 2, 2, 16, 128, device=dev, dtype=torch.bfloat16)
    v_all = torch.randn(1, 32, 2, 128, device=dev, dtype=torch.bfloat16)
    o_nw = torch.ones(128, device=dev, dtype=torch.float32)
    d_sk = torch.ones(2, device=dev, dtype=torch.float32)
    # Warm up RHT caches before enabling sync error mode
    _ = w7._wave7_gdn2_out_norm_skip_nvfp4_quant_v1(o_mem, v_all, empty_0c, o_nw, d_sk, 0, 1e-6, False, True, True)
    torch.cuda.synchronize()
    prev_sync = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        _ = w6._nvfp4_single_load_delayed_v1(empty_0c, e_ord, ring_q, 0, 1.5, 0, True, False, False, 0, True, True, False)
        _ = w7._wave7_gdn2_out_norm_skip_nvfp4_quant_v1(o_mem, v_all, empty_0c, o_nw, d_sk, 0, 1e-6, False, True, True)
    finally:
        torch.cuda.set_sync_debug_mode(prev_sync)
    torch.cuda.synchronize()


# =============================================================================
# #1672 / #1674 / #1675 / #1680 / #1685 / #1694 / #1704 / #1714 / #1723 Suite
# =============================================================================


def test_cpu_1680_reentrant_ckpt_warm_cold_and_raw_rotate_op() -> None:
    """#1680-2 & #1680-3: `checkpoint(..., use_reentrant=True)` warm + cold + 2-layer chained Pass-1/Pass-2 exactness,
    and raw `torch.ops.gb300_lab.nvfp4_rotate_amax_ring_v1` under `torch.compile(fullgraph=True)` (`advance_seed=False`)."""
    torch._dynamo.reset()
    torch.manual_seed(168001)
    M, D, H = 64, 128, 256
    x0 = torch.randn(M, D, dtype=torch.bfloat16) * 4.0
    r0 = torch.randn(M, D, dtype=torch.bfloat16) * 2.0
    nw0 = torch.ones(D, dtype=torch.float32)
    w10 = torch.randn(H, D, dtype=torch.float32) * 0.25
    w20 = torch.randn(D, H, dtype=torch.float32) * 0.25
    gy = torch.randn(M, D, dtype=torch.bfloat16)

    # Seed a warm ring with a 10x historical spike so delayed scale != exact scale
    ring_w6 = w6.create_nvfp4_amax_ring("cpu")
    xs_s, ym_s = w6.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(
        (x0 * 10.0).requires_grad_(True), (r0 * 10.0).requires_grad_(True),
        nw0.clone().requires_grad_(True), w10.clone().requires_grad_(True), w20.clone().requires_grad_(True),
        amax_ring=ring_w6, use_delayed_amax=True, use_bwd_sr=False,
    )
    (xs_s + ym_s).backward(gy)

    # 1a. Wave-6 warm reentrant checkpoint vs non-checkpointed reference
    ring_ref = ring_w6.clone()
    w6.mark_nvfp4_amax_ring_seeded(ring_ref, 0xFF)
    xr, rr = x0.clone().requires_grad_(True), r0.clone().requires_grad_(True)
    xs_ref, ym_ref = w6.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(
        xr, rr, nw0, w10, w20, amax_ring=ring_ref, use_delayed_amax=True, use_bwd_sr=False
    )
    y_ref = xs_ref + ym_ref
    y_ref.backward(gy)

    ring_re = ring_w6.clone()
    w6.mark_nvfp4_amax_ring_seeded(ring_re, 0xFF)
    xc, rc = x0.clone().requires_grad_(True), r0.clone().requires_grad_(True)
    seen_w6: list[torch.Tensor] = []

    def _re_w6(xa, ra):
        xs, ym = w6.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(
            xa, ra, nw0, w10, w20, amax_ring=ring_re, use_delayed_amax=True, use_bwd_sr=False
        )
        out = xs + ym
        seen_w6.append(out.detach().float().clone())
        return out

    y_re = torch.utils.checkpoint.checkpoint(_re_w6, xc, rc, use_reentrant=True)
    y_re.backward(gy)
    assert len(seen_w6) == 2 and torch.equal(seen_w6[0], seen_w6[1])
    assert torch.equal(y_re, y_ref) and torch.equal(xc.grad, xr.grad)

    # 1b. Wave-7 QKV warm reentrant checkpoint Pass-1 == Pass-2
    wq0 = torch.randn(D, D, dtype=torch.float32) * 0.25
    wk0 = torch.randn(D, D, dtype=torch.float32) * 0.25
    wv0 = torch.randn(D, D, dtype=torch.float32) * 0.25
    ring_qkv = w7.create_nvfp4_qkv_amax_ring("cpu")
    _, _, qs, ks, vs = w7.fused_add_rmsnorm_shared_qkv_nvfp4(
        (x0 * 10.0).requires_grad_(True), None, nw0,
        wq0.clone().requires_grad_(True), wk0.clone().requires_grad_(True), wv0.clone().requires_grad_(True),
        amax_ring=ring_qkv, use_delayed_amax=True, use_bwd_sr=False,
    )
    (qs + ks + vs).backward(torch.randn_like(qs))
    ring_qkv_re = ring_qkv.clone()
    w6.mark_nvfp4_amax_ring_seeded(ring_qkv_re, 0xFFFF)
    seen_qkv: list[torch.Tensor] = []

    def _re_qkv(xa):
        _, _, q, k, v = w7.fused_add_rmsnorm_shared_qkv_nvfp4(
            xa, None, nw0, wq0, wk0, wv0, amax_ring=ring_qkv_re, use_delayed_amax=True, use_bwd_sr=False
        )
        o = q + k + v
        seen_qkv.append(o.detach().float().clone())
        return o

    xq = x0.clone().requires_grad_(True)
    yq = torch.utils.checkpoint.checkpoint(_re_qkv, xq, use_reentrant=True)
    yq.backward(gy)
    assert len(seen_qkv) == 2 and torch.equal(seen_qkv[0], seen_qkv[1])

    # 1c. 2-layer chained warm reentrant checkpoint matches non-checkpointed gradients bit-for-bit
    ring_2l_ref = ring_w6.clone()
    w6.mark_nvfp4_amax_ring_seeded(ring_2l_ref, 0xFF)
    ring_2l_re = ring_w6.clone()
    w6.mark_nvfp4_amax_ring_seeded(ring_2l_re, 0xFF)

    def _two_layer(xa, ra, ring):
        xs1, ym1 = w6.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(
            xa, ra, nw0, w10, w20, amax_ring=ring, use_delayed_amax=True, use_bwd_sr=False
        )
        xs2, ym2 = w6.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(
            ym1, xs1, nw0, w10, w20, amax_ring=ring, use_delayed_amax=True, use_bwd_sr=False
        )
        return xs2 + ym2

    xa_ref, ra_ref = x0.clone().requires_grad_(True), r0.clone().requires_grad_(True)
    _two_layer(xa_ref, ra_ref, ring_2l_ref).backward(gy)
    xa_re, ra_re = x0.clone().requires_grad_(True), r0.clone().requires_grad_(True)
    torch.utils.checkpoint.checkpoint(lambda a, b: _two_layer(a, b, ring_2l_re), xa_re, ra_re, use_reentrant=True).backward(gy)
    assert torch.equal(xa_re.grad, xa_ref.grad) and torch.equal(ra_re.grad, ra_ref.grad)

    # 2. Raw `torch.ops.gb300_lab.nvfp4_rotate_amax_ring_v1` under `torch.compile` does NOT mutate `sr_seed_buf`
    ring_op = w6.create_nvfp4_amax_ring("cpu")
    seed_buf = w6._CPU_ZERO_SEED_BUF.clone().fill_(0)

    @torch.compile(backend="aot_eager", fullgraph=True)
    def _raw_rotate(r, sb):
        torch.ops.gb300_lab.nvfp4_rotate_amax_ring_v1(r)
        return torch.ops.gb300_lab.w6_draw_sr_seed_pkt_v1(sb, False, 2, 0).clone()

    pkt = _raw_rotate(ring_op, seed_buf)
    assert int(pkt[0].item()) == 0


def test_cpu_1672_1674_1675_1694_ring_slices_hooks_dedup_ducktype_and_compiled_zero() -> None:
    """Covers #1672-3a/b/c, #1672-6a/b/c/d, #1674-2, #1675, #1694-2a, #1704-3, #1714-3a, and #1723 on CPU."""
    import copy
    import gc

    torch._dynamo.reset()
    torch.manual_seed(167201)

    # 1. #1672-3a & #1672-3b: contiguous row-slice views `ring[0:1]`, `ring[1:2]` + cold empty `(0, 64)` non-seeding
    base_ring = w6.create_nvfp4_amax_ring("cpu")
    e = torch.empty((0,), dtype=torch.bfloat16)
    x_zero_rows = torch.empty((0, 64), dtype=torch.bfloat16)
    w6._nvfp4_single_load_delayed_v1(x_zero_rows, e, base_ring, 0, 1.5, 0, True, False, False, 0, True, True, False)
    assert not w6._is_ring_site_seeded(base_ring, 0)

    x_live = torch.randn(16, 64, dtype=torch.bfloat16)
    view0 = base_ring[0:1]
    view1 = base_ring[1:2]
    w6._nvfp4_single_load_delayed_v1(x_live, e, view0, 0, 1.5, 0, True, False, False, 0, True, True, False)
    w6._nvfp4_single_load_delayed_v1(x_live, e, view1, 0, 1.5, 0, True, False, False, 0, True, True, False)
    assert w6._is_ring_site_seeded(base_ring, 0) and w6._is_ring_site_seeded(base_ring, 1)
    w6.reset_nvfp4_amax_ring(view1)
    assert w6._is_ring_site_seeded(base_ring, 0) and (not w6._is_ring_site_seeded(base_ring, 1))

    # 2. #1714-3a: negative view (`torch.neg` / `_neg_view`) is resolved by `_contig16`
    x_pos = torch.ones(16, 64, dtype=torch.bfloat16) * 2.0
    x_neg = x_pos._neg_view()
    assert x_neg.is_neg() and x_neg.is_contiguous()
    c_neg = w6._contig16(x_neg)
    assert not c_neg.is_neg() and torch.equal(c_neg, -x_pos)

    # 3. #1694-2a + #1704-3: `torch.compile(aot_eager, fullgraph=True)` + `grad_accum=2` + `ring.zero_()` before bwd
    r6 = w6.create_nvfp4_amax_ring("cpu")
    xa = torch.randn(4, 16, 64, requires_grad=True)
    ra = torch.randn(4, 16, 64, requires_grad=True)
    nw = torch.ones(64, requires_grad=True)
    w1 = (torch.randn(128, 64) * 0.1).requires_grad_(True)
    w2 = (torch.randn(64, 128) * 0.1).requires_grad_(True)
    cfn6 = torch.compile(
        lambda a, b: w6.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(a, b, nw, w1, w2, amax_ring=r6),
        backend="aot_eager", fullgraph=True,
    )
    s1, m1 = cfn6(xa, ra)
    s2, m2 = cfn6(xa * 1.1, ra * 0.9)
    r6.zero_()  # Mutates `r6._version` in-place before backward!
    (s1.sum() + m1.sum() + s2.sum() + m2.sum()).backward()
    assert xa.grad is not None and w1.grad is not None

    r7 = w7.create_nvfp4_qkv_amax_ring("cpu")
    wq = (torch.randn(128, 64) * 0.1).requires_grad_(True)
    wk = (torch.randn(128, 64) * 0.1).requires_grad_(True)
    wv = (torch.randn(128, 64) * 0.1).requires_grad_(True)
    cfn7 = torch.compile(
        lambda a, b: w7.fused_add_rmsnorm_shared_qkv_nvfp4(a, b, nw, wq, wk, wv, amax_ring=r7),
        backend="aot_eager", fullgraph=True,
    )
    xs1, _, q1, k1, v1 = cfn7(xa, ra)
    xs2, _, q2, k2, v2 = cfn7(xa * 1.1, ra * 0.9)
    r7.zero_()
    (xs1.sum() + q1.sum() + k1.sum() + v1.sum() + xs2.sum() + q2.sum() + k2.sum() + v2.sum()).backward()
    assert wq.grad is not None and wk.grad is not None and wv.grad is not None
    del s1, m1, s2, m2, xs1, q1, k1, v1, xs2, q2, k2, v2
    gc.collect()

    # 4. #1723: `use_packed_kv_fwd` accepted on both AsymKV functional wrappers (`aad1ea5` / `b8eb6f9` compat)
    x_asym = torch.randn(1, 12, 64, requires_grad=True)
    r_asym = torch.randn(1, 12, 64, requires_grad=True)
    nw_a = torch.ones(64, requires_grad=True)
    w_a = (torch.randn(64, 64) * 0.1).requires_grad_(True)
    xs_m, q_m, k_m, v_m = w7.fused_add_rmsnorm_asym_kv_qkv_mxfp8(
        x_asym, r_asym, nw_a, w_a, w_a, w_a, thw=(2, 2, 2), n_prefix_tokens=4, stride=2, use_packed_kv_fwd=True
    )
    xs_n, q_n, k_n, v_n = w7.fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
        x_asym, r_asym, nw_a, w_a, w_a, w_a, thw=(2, 2, 2), n_prefix_tokens=4, stride=2, use_packed_kv_fwd=True
    )
    assert q_m.shape == (1, 12, 64) and k_m.shape == (1, 9, 64) and q_n.shape == (1, 12, 64) and k_n.shape == (1, 9, 64)

    # 5. #1672-3c, #1672-6a/b/c/d, #1674-2, #1675: `.module` child attr, shared block dedup, inference_mode patch,
    #    `nvfp4_qkv_active` property ring reset, duck-typed `set_*_enabled`, global hooks, and guarded unpatch
    class _ModelWithModuleChild(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            from second_opt.vos.fp8_linear import FP8Config, FP8Linear
            from second_opt.vos.models import VOSHybridBlock

            cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=1)
            self.module = torch.nn.Linear(16, 16)  # Ordinary child named `.module` (#1672-6b)!
            b0 = VOSHybridBlock(d_model=128, d_ff=256, kind="G", l_cache=(2, 4, 4), mlp_type="relu2", head_dim=64)
            b1 = VOSHybridBlock(d_model=128, d_ff=256, kind="A", l_cache=(2, 4, 4), mlp_type="relu2", head_dim=64)
            for b in (b0, b1):
                for nm in ("wq", "wk", "wv", "wo"):
                    if hasattr(b.mixer, nm) and getattr(b.mixer, nm) is not None:
                        setattr(b.mixer, nm, FP8Linear.from_linear(getattr(b.mixer, nm), cfg))
                b.mlp.w1 = FP8Linear.from_linear(b.mlp.w1, cfg)
                b.mlp.w2 = FP8Linear.from_linear(b.mlp.w2, cfg)
            self.blocks = torch.nn.ModuleList([b0, b1, b0])  # Shared block alias `blocks[0] is blocks[2]` (#1672-6a)!

    mdl = _ModelWithModuleChild()
    with torch.inference_mode():  # #1675: patch inside inference_mode!
        rep = w7.patch_trunk_crossblock_l2_q1(mdl, mode="q1", nvfp4_skip_last_n=0, nvfp4_min_m=1)
    assert rep["blocks_patched"] == 2
    for buf in mdl.buffers():
        assert not buf.is_inference()

    # `#1672-3c`: direct `.nvfp4_qkv_active = False -> True` zeroes `_wave7_qkv_amax_ring`
    b0_q1 = mdl.blocks[0]
    b0_q1._wave7_q1_qkv_allowed = True  # enable Q1 on b0 for ring test
    qring = w7._get_or_init_qkv_ring(b0_q1, torch.device("cpu"))
    qring.fill_(12345)
    b0_q1.nvfp4_qkv_active = False
    b0_q1.nvfp4_qkv_active = True
    assert int(qring.abs().max().item()) == 0
    qring.fill_(99)
    assert w7.reset_all_nvfp4_amax_rings(mdl)["total"] >= 1
    assert int(qring.abs().max().item()) == 0

    # `#1733-1,5,6`: stride=1 AsymKV bwd across T=2 frames, BHLD `_neg_view()`, and `DataParallel` replica `wo`
    dx_s1, _ = w7._wave7_rmsnorm_bwd_asym_kv_dsum_v1(
        torch.zeros(2, 64), torch.ones(64), torch.ones(2),
        torch.zeros(2, 64), torch.ones(2, 64), torch.zeros(2, 64), torch.zeros(2, 64),
        False, True, False, False, 1, 2, 0, 2, 1, 1, 1,
    )
    assert torch.allclose(dx_s1, torch.ones(2, 64))

    bh_pos = torch.ones(1, 2, 16, 64, dtype=torch.bfloat16) * 2.0
    bh_neg = bh_pos._neg_view()
    r_bh = w7.create_nvfp4_qkv_amax_ring("cpu")
    q_bh_p = w7._wave7_nvfp4_bhld_quant_delayed_v1(bh_pos, r_bh.clone(), 8, 1.5, False, True, False, True)[0]
    q_bh_n = w7._wave7_nvfp4_bhld_quant_delayed_v1(bh_neg, r_bh.clone(), 8, 1.5, False, True, False, True)[0]
    assert not torch.equal(_u8(q_bh_p), _u8(q_bh_n))

    wo_orig = mdl.blocks[0].mixer.wo
    wo_orig.weight.data.fill_(1.0)
    wo_rep = wo_orig._replicate_for_data_parallel()
    wo_rep._parameters = wo_orig._parameters.copy()
    wo_rep._parameters["weight"] = torch.nn.Parameter(torch.full_like(wo_orig.weight, 2.0))
    x_dp = torch.ones(4, 128, dtype=wo_orig.weight.dtype)
    assert torch.allclose(wo_rep(x_dp).float(), wo_orig(x_dp).float() * 2.0, atol=1e-4)
    wo_rep2 = wo_rep._replicate_for_data_parallel()
    wo_rep2._parameters = wo_rep._parameters.copy()
    wo_rep2._parameters["weight"] = torch.nn.Parameter(torch.full_like(wo_orig.weight, 3.0))
    assert torch.allclose(wo_rep2(x_dp).float(), wo_orig(x_dp).float() * 3.0, atol=1e-4)
    wo_dc = copy.deepcopy(wo_rep)
    assert torch.allclose(wo_dc(x_dp).float(), wo_orig(x_dp).float() * 2.0, atol=1e-4)

    # `#1674-2`: duck-typed custom module toggled by `set_wave7_nvfp4_qkv_enabled` & `set_all_nvfp4_enabled`
    class _DuckQKV(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._wave7_q1_qkv_allowed = True
            self.nvfp4_qkv_active = True
            self.nvfp4_active = True

    duck = _DuckQKV()
    assert w7.set_wave7_nvfp4_qkv_enabled(duck, False) == 1 and duck.nvfp4_qkv_active is False
    assert w7.set_all_nvfp4_enabled(duck, True)["total"] >= 2 and duck.nvfp4_active is True

    # `#1672-6c`: global module forward hook fires inside `run_crossblock_trunk_sequence`
    ghits: list[int] = []
    gh = torch.nn.modules.module.register_module_forward_hook(lambda _m, _i, _o: ghits.append(1))
    try:
        _ = w7.run_crossblock_trunk_sequence(mdl.blocks[:2], torch.randn(1, 2, 4, 4, 128))
    finally:
        gh.remove()
    assert len(ghits) > 0

    # `#1672-6d`: subclassing a patched Wave-7 block stops out-of-order `unpatch_trunk_crossblock_l2_q1` from clobbering `__class__`
    class _SubWave7(type(mdl.blocks[1])):  # type: ignore[misc]
        pass

    mdl.blocks[1].__class__ = _SubWave7
    un_rep = w7.unpatch_trunk_crossblock_l2_q1(mdl)
    assert un_rep["blocks_restored"] == 1
    assert type(mdl.blocks[1]) is _SubWave7 and hasattr(mdl.blocks[1], "_orig_wave7_blk_cls")


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_gpu_1672_1680_1685_1694_1704_end_to_end_guardrails() -> None:
    """Blackwell GPU verification for #1672-5a/b, #1680-1, #1685-1, #1694-2a, and #1704-2."""
    from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import _rmsnorm_bwd_multi_v1

    torch._dynamo.reset()
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(170401)

    # 1. #1672-5a/b + #1704-2: lossless FP32 `x_sum` & `grad_x_sum` (`1e6 + 1.0 == 1000001.0`) under BF16 autocast!
    x32 = torch.zeros(16, 128, device=dev, dtype=torch.float32, requires_grad=True)
    r32 = torch.zeros(16, 128, device=dev, dtype=torch.float32, requires_grad=True)
    nw32 = torch.ones(128, device=dev, dtype=torch.float32, requires_grad=True)
    zw = torch.zeros(128, 128, device=dev, dtype=torch.float32, requires_grad=True)
    precise = 1000001.0  # rounds to 999424.0 if downcast to BF16!
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        xs_q, _, qq, _, _ = w7.fused_add_rmsnorm_shared_qkv_nvfp4(x32, r32, nw32, zw, zw, zw, use_delayed_amax=False)
        torch.autograd.backward([xs_q, qq], [torch.full_like(xs_q, precise, dtype=torch.float32), torch.zeros_like(qq)])
    assert xs_q.dtype == torch.float32 and qq.dtype == torch.bfloat16
    assert x32.grad is not None and x32.grad.dtype == torch.float32
    assert float(x32.grad[0, 0].item()) == precise

    x32_m = torch.zeros(16, 128, device=dev, dtype=torch.float32, requires_grad=True)
    r32_m = torch.zeros(16, 128, device=dev, dtype=torch.float32, requires_grad=True)
    zw1 = torch.zeros(256, 128, device=dev, dtype=torch.float32, requires_grad=True)
    zw2 = torch.zeros(128, 256, device=dev, dtype=torch.float32, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        xs_m, mo_m = w6.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(x32_m, r32_m, nw32, zw1, zw2, use_delayed_amax=False)
        torch.autograd.backward([xs_m, mo_m], [torch.full_like(xs_m, precise, dtype=torch.float32), torch.zeros_like(mo_m)])
    assert xs_m.dtype == torch.float32 and mo_m.dtype == torch.bfloat16
    assert x32_m.grad is not None and float(x32_m.grad[0, 0].item()) == precise

    # 2. #1685-1 + #1704-2: `LowerPrecisionFp` casts `fp16 -> bf16` under BF16 autocast while preserving `float64`!
    x16 = torch.randn(32, 128, device=dev, dtype=torch.float16)
    x64 = torch.randn(32, 128, device=dev, dtype=torch.float64)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ys16 = w7._wave7_fused_rmsnorm_nvfp4_quant_v1(x16, x16, nw32, 1e-6, True, True, True, True, False)[0]
        ys64 = w7._wave7_fused_rmsnorm_nvfp4_quant_v1(x64, x64, nw32.double(), 1e-6, True, True, True, True, False)[0]
    assert ys16.dtype == torch.bfloat16 and ys64.dtype == torch.float64

    # 3. #1680-1: `D = 8192` FP32 `_rmsnorm_bwd_multi_v1` & `_exec_rmsnorm_bwd_multi` (`nw=8`, 0 spills)
    x_8k = torch.randn(64, 8192, device=dev, dtype=torch.float32)
    w_8k = torch.ones(8192, device=dev, dtype=torch.float32)
    dy_8k = torch.randn(64, 8192, device=dev, dtype=torch.float32)
    rstd_8k = torch.rsqrt(x_8k.square().mean(dim=-1) + 1e-6)
    dx_8k, dw_8k = _rmsnorm_bwd_multi_v1(x_8k, w_8k, dy_8k, dy_8k, dy_8k, dy_8k, dy_8k, rstd_8k, True, True, True, True)
    dx_8k_e, dw_8k_e = w7._exec_rmsnorm_bwd_multi(x_8k, w_8k, dy_8k, dy_8k, dy_8k, dy_8k, dy_8k, rstd_8k, True, True, True, True)
    assert torch.allclose(dx_8k, dx_8k_e, atol=1e-4, rtol=1e-4)
    assert torch.allclose(dw_8k, dw_8k_e, atol=1e-4, rtol=1e-4)

    # 4. #1694-2a: Inductor `fullgraph=True` + `grad_accum=2` + `ring.zero_()` before `backward()` on GPU
    r6 = w6.create_nvfp4_amax_ring(dev)
    xg = torch.randn(4, 32, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    rg = torch.randn(4, 32, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    w1g = (torch.randn(256, 128, device=dev) * 0.05).requires_grad_(True)
    w2g = (torch.randn(128, 256, device=dev) * 0.05).requires_grad_(True)
    cfn6 = torch.compile(
        lambda a, b: w6.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(a, b, nw32, w1g, w2g, amax_ring=r6),
        fullgraph=True,
    )
    s1, m1 = cfn6(xg, rg)
    s2, m2 = cfn6(xg * 1.05, rg * 0.95)
    r6.zero_()
    (s1.float().sum() + m1.float().sum() + s2.float().sum() + m2.float().sum()).backward()
    assert xg.grad is not None and w1g.grad is not None

    r7 = w7.create_nvfp4_qkv_amax_ring(dev)
    wqg = (torch.randn(128, 128, device=dev) * 0.05).requires_grad_(True)
    wkg = (torch.randn(128, 128, device=dev) * 0.05).requires_grad_(True)
    wvg = (torch.randn(128, 128, device=dev) * 0.05).requires_grad_(True)
    cfn7 = torch.compile(
        lambda a, b: w7.fused_add_rmsnorm_shared_qkv_nvfp4(a, b, nw32, wqg, wkg, wvg, amax_ring=r7),
        fullgraph=True,
    )
    xs1, _, q1, k1, v1 = cfn7(xg, rg)
    xs2, _, q2, k2, v2 = cfn7(xg * 1.05, rg * 0.95)
    r7.zero_()
    (xs1.float().sum() + q1.float().sum() + k1.float().sum() + v1.float().sum() + xs2.float().sum() + q2.float().sum()).backward()
    assert wqg.grad is not None and wkg.grad is not None and wvg.grad is not None
    torch.cuda.synchronize()


# =============================================================================
# v5 Closure Suite (#1787, #1790, #1792, #1794, #1804)
# =============================================================================


def test_cpu_v5_1787_1790_1792_1794_comprehensive_guardrails() -> None:
    """CPU regression suite covering #1787-1,2,5, #1790-1a..d,2a..c,3a..c,4a..d,5a..b,6a..c, #1792-1..4, and #1804-3a."""
    import torch.fx as fx
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts
    from second_opt.vos.fp8_linear import FP8Config, FP8Linear
    from second_opt.vos.models import VOSHybridBlock
    from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import patch_asymkv_fused_mxfp8 as patch_asymkv_fa3d_mxfp8
    from gb300_speedup_lab.fp8_trunk.fa3d_fused_prep import patch_fa3d_fused_prep

    torch._dynamo.reset()
    torch.manual_seed(179001)

    # 1. #1787-1 + #1790-3a,b,c + #1792-2b: FP64 & mixed BF16 + FP32 residual/dsum precision
    regs64 = torch.randn(2, 4, 64, dtype=torch.float64, requires_grad=True)
    xt64 = torch.randn(2, 8, 64, dtype=torch.float64, requires_grad=True)
    rt64 = torch.randn(2, 8, 64, dtype=torch.float64, requires_grad=True)
    cat64 = w7.fused_add_cat_prefix(regs64, xt64, rt64)
    assert cat64.dtype == torch.float64
    assert torch.allclose(cat64, torch.cat([regs64, xt64 + rt64], dim=1), atol=1e-12, rtol=1e-12)
    cat64.sum().backward()
    assert regs64.grad is not None and regs64.grad.dtype == torch.float64

    regs_bf = torch.zeros(1, 2, 64, dtype=torch.bfloat16)
    xt_bf = torch.zeros(1, 4, 64, dtype=torch.bfloat16)
    rt_f32 = torch.full((1, 4, 64), 1000001.0, dtype=torch.float32)
    cat_mix = w7.fused_add_cat_prefix(regs_bf, xt_bf, rt_f32)
    assert cat_mix.dtype == torch.float32 and float(cat_mix[0, 2, 0].item()) == 1000001.0

    dx_a64, dw_a64 = w7._wave7_rmsnorm_bwd_asym_kv_dsum_v1(
        torch.randn(8, 64, dtype=torch.float64),
        torch.ones(64, dtype=torch.float64),
        torch.ones(8, dtype=torch.float32),
        torch.randn(8, 64, dtype=torch.float64),
        torch.randn(5, 64, dtype=torch.float64),
        torch.randn(5, 64, dtype=torch.float64),
        torch.full((8, 64), 1000001.0, dtype=torch.float64),
        True, True, True, True, 1, 8, 0, 2, 2, 2, 2,
    )
    assert dx_a64.dtype == torch.float64 and dw_a64.dtype == torch.float64

    dx_amix, _ = w7._wave7_rmsnorm_bwd_asym_kv_dsum_v1(
        torch.zeros(8, 64, dtype=torch.bfloat16),
        torch.ones(64, dtype=torch.float32),
        torch.ones(8, dtype=torch.float32),
        torch.zeros(8, 64, dtype=torch.bfloat16),
        torch.zeros(5, 64, dtype=torch.bfloat16),
        torch.zeros(5, 64, dtype=torch.bfloat16),
        torch.full((8, 64), 1000001.0, dtype=torch.float32),
        True, False, False, True, 1, 8, 0, 2, 2, 2, 2,
    )
    assert dx_amix.dtype == torch.float32 and float(dx_amix[0, 0].item()) == 1000001.0

    dx_mmix, _ = w7._exec_rmsnorm_bwd_multi(
        torch.zeros(8, 64, dtype=torch.bfloat16),
        torch.ones(64, dtype=torch.float32),
        torch.zeros(8, 64, dtype=torch.bfloat16),
        torch.zeros(8, 64, dtype=torch.bfloat16),
        torch.zeros(8, 64, dtype=torch.bfloat16),
        torch.zeros(8, 64, dtype=torch.bfloat16),
        torch.full((8, 64), 1000001.0, dtype=torch.float32),
        torch.ones(8, dtype=torch.float32),
        False, False, False, True,
    )
    assert dx_mmix.dtype == torch.float32 and float(dx_mmix[0, 0].item()) == 1000001.0

    # 2. #1790-1a (`retain_graph=True` 2nd backward), #1790-1b (`reset_nvfp4_amax_ring` before bwd), & #1790-1c (`saved_tensors_hooks(clone)`)
    M, D, H = 64, 128, 256
    r6_rg = w6.create_nvfp4_amax_ring("cpu")
    for _step in range(2):
        xa = torch.randn(M, D, dtype=torch.bfloat16, requires_grad=True)
        ra = torch.randn(M, D, dtype=torch.bfloat16, requires_grad=True)
        nw = torch.ones(D, dtype=torch.float32, requires_grad=True)
        w1 = (torch.randn(H, D, dtype=torch.float32) * 0.1).requires_grad_(True)
        w2 = (torch.randn(D, H, dtype=torch.float32) * 0.1).requires_grad_(True)
        with torch.autograd.graph.saved_tensors_hooks(lambda t: t.clone(), lambda t: t):
            xs, ym = w6.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(xa, ra, nw, w1, w2, amax_ring=r6_rg, use_bwd_sr=False)
        (xs.float().sum() + ym.float().sum()).backward(retain_graph=True)
        (xs.float().sum() * 0.5 + ym.float().sum() * 2.0).backward()
        assert xa.grad is not None and w1.grad is not None and w2.grad is not None

    r7_rg = w7.create_nvfp4_qkv_amax_ring("cpu")
    wq_big = (torch.randn(D, D, dtype=torch.float32) * 500.0).requires_grad_(True)
    wk_big = (torch.randn(D, D, dtype=torch.float32) * 500.0).requires_grad_(True)
    wv_big = (torch.randn(D, D, dtype=torch.float32) * 500.0).requires_grad_(True)
    xq1 = torch.randn(M, D, dtype=torch.bfloat16, requires_grad=True)
    rq1 = torch.randn(M, D, dtype=torch.bfloat16, requires_grad=True)
    nw_q = torch.ones(D, dtype=torch.float32, requires_grad=True)
    # Step 0 + reset_nvfp4_amax_ring BEFORE backward (#1790-1b: must NOT poison WQKV/DQKV with -0.0 sentinel!)
    xs_q1, _, q_1, k_1, v_1 = w7.fused_add_rmsnorm_shared_qkv_nvfp4(
        xq1, rq1, nw_q, wq_big, wk_big, wv_big, amax_ring=r7_rg, use_bwd_sr=False
    )
    w6.reset_nvfp4_amax_ring(r7_rg)
    (xs_q1.float().sum() + q_1.float().sum() + k_1.float().sum() + v_1.float().sum()).backward(retain_graph=True)
    (q_1.float().sum() * 2.0 + k_1.float().sum() + v_1.float().sum()).backward()
    assert not w6._is_ring_site_seeded(r7_rg, w7.QKV_SITE_WQKV)
    assert int(r7_rg[w7.QKV_SITE_DQKV, 4].item()) > 0  # freshly calibrated in Step-0 bwd (never -0.0 sentinel!)
    # Next step after reset must calibrate cleanly (not clip 500x weights to 452 via 1/6 fallback!)
    for _step in range(2):
        with torch.autograd.graph.saved_tensors_hooks(lambda t: t.clone(), lambda t: t):
            xs_q2, _, q_2, k_2, v_2 = w7.fused_add_rmsnorm_shared_qkv_nvfp4(
                xq1.detach().clone().requires_grad_(True),
                rq1.detach().clone().requires_grad_(True),
                nw_q, wq_big, wk_big, wv_big, amax_ring=r7_rg, use_bwd_sr=False,
            )
        assert q_2.float().abs().max().item() > 100.0
        (xs_q2.float().sum() + q_2.float().sum() + k_2.float().sum() + v_2.float().sum()).backward(retain_graph=True)
        (q_2.float().sum() * 0.5 + k_2.float().sum() + v_2.float().sum()).backward()

    # 3. #1790-1d: FX `eliminate_dead_code()` preserves delayed exec ops while SAC `PREFER_RECOMPUTE` stays recomputable!
    def _unused_exec_trace(a, r_snap, pkt, bh):
        _ = w6._nvfp4_single_load_delayed_exec_v1(a, a, r_snap, pkt, 0, 1.5, 0, True, False, True, False, False, False, False)
        _ = w7._wave7_nvfp4_batched3_delayed_exec_v1(a, a, a, r_snap, pkt, 0, 1.5, 0, True, False, True, False, False)
        _ = w7._wave7_nvfp4_bhld_quant_delayed_exec_v1(bh, r_snap, pkt, 0, 1.5, True, True, False, False, False)
        return a + 1.0

    gm_dce = torch.fx.experimental.proxy_tensor.make_fx(_unused_exec_trace)(
        torch.randn(128, 64, dtype=torch.bfloat16),
        w7.create_nvfp4_qkv_amax_ring("cpu"),
        torch.zeros((2,), dtype=torch.int32),
        torch.randn(1, 1, 16, 64, dtype=torch.bfloat16),
    )
    gm_dce.graph.eliminate_dead_code()
    kept_targets = {str(n.target) for n in gm_dce.graph.nodes if n.op == "call_function"}
    assert "gb300_lab.nvfp4_single_load_delayed_exec_v1.default" in kept_targets
    assert "gb300_lab.wave7_nvfp4_batched3_delayed_exec_v1.default" in kept_targets
    assert "gb300_lab.wave7_nvfp4_bhld_quant_delayed_exec_v1.default" in kept_targets
    assert not torch.utils.checkpoint._is_cacheable_effect(torch.ops.gb300_lab.nvfp4_single_load_delayed_exec_v1.default)

    # 4. #1790-2a, 2b, 2c: 2-microbatch checkpoint `ring_bwd` replay, SAC mixed `MUST_SAVE`/`MUST_RECOMPUTE`,
    #    non-contiguous weight `.requires_grad`, and nested `enable_grad()` inside reentrant checkpoint
    r6_ck = w6.create_nvfp4_amax_ring("cpu")
    w1_nc = (torch.randn(D, H, dtype=torch.float32) * 0.1).requires_grad_(True)  # .t() is non-contiguous!
    w2_nc = (torch.randn(H, D, dtype=torch.float32) * 0.1).requires_grad_(True)
    nw_ck = torch.ones(D, dtype=torch.float32, requires_grad=True)
    xm1 = torch.randn(M, D, dtype=torch.bfloat16, requires_grad=True)
    rm1 = torch.randn(M, D, dtype=torch.bfloat16, requires_grad=True)
    xm2 = (torch.randn(M, D, dtype=torch.bfloat16) * 5.0).requires_grad_(True)
    rm2 = (torch.randn(M, D, dtype=torch.bfloat16) * 5.0).requires_grad_(True)

    def _ckpt_mb(xa, ra):
        with torch.enable_grad():
            xs_i, ym_i = w6.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(
                xa, ra, nw_ck, w1_nc.t(), w2_nc.t(), amax_ring=r6_ck, use_bwd_sr=True
            )
            return xs_i + ym_i

    o_mb1 = torch.utils.checkpoint.checkpoint(_ckpt_mb, xm1, rm1, use_reentrant=True)
    o_mb2 = torch.utils.checkpoint.checkpoint(_ckpt_mb, xm2, rm2, use_reentrant=True)
    (o_mb1.float().sum() + o_mb2.float().sum()).backward()
    assert w1_nc.grad is not None and w2_nc.grad is not None

    # SAC mixed MUST_SAVE (1st seed draw) + MUST_RECOMPUTE (2nd seed draw)
    draw_calls = {"n": 0}

    def _sac_policy(_ctx, func, *_a, **_kw):
        if func == torch.ops.gb300_lab.w6_draw_sr_seed_pkt_v1.default:
            draw_calls["n"] += 1
            return CheckpointPolicy.MUST_SAVE if draw_calls["n"] == 1 else CheckpointPolicy.MUST_RECOMPUTE
        return CheckpointPolicy.PREFER_RECOMPUTE

    r6_sac = w6.create_nvfp4_amax_ring("cpu")
    xsac = torch.randn(M, D, dtype=torch.bfloat16, requires_grad=True)
    rsac = torch.randn(M, D, dtype=torch.bfloat16, requires_grad=True)
    o_sac = torch.utils.checkpoint.checkpoint(
        lambda a, b: sum(w6.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(a, b, nw_ck, w1_nc.t(), w2_nc.t(), amax_ring=r6_sac)),
        xsac, rsac, use_reentrant=False, context_fn=lambda: create_selective_checkpoint_contexts(_sac_policy),
    )
    o_sac.float().sum().backward()
    assert xsac.grad is not None

    # Non-contiguous `wq` in Wave-7 under reentrant checkpoint (#1790-2c)
    wq_nc = (torch.randn(D, D, dtype=torch.float32) * 0.1).requires_grad_(True)
    wk_nc = (torch.randn(D, D, dtype=torch.float32) * 0.1).requires_grad_(True)
    wv_nc = (torch.randn(D, D, dtype=torch.float32) * 0.1).requires_grad_(True)
    xq_nc = torch.randn(M, D, dtype=torch.bfloat16, requires_grad=True)
    yq_nc = torch.utils.checkpoint.checkpoint(
        lambda a: sum(w7.fused_add_rmsnorm_shared_qkv_nvfp4(a, None, nw_ck, wq_nc.t(), wk_nc.t(), wv_nc.t())[2:]),
        xq_nc, use_reentrant=True,
    )
    yq_nc.float().sum().backward()
    assert wq_nc.grad is not None and wk_nc.grad is not None and wv_nc.grad is not None

    # 5. #1787-5 (`__hash__ = None`), #1790-4b..d, #1790-5a..b, #1787-2, #1792-1,4, & #1804-3a
    class _UnhashableChild(torch.nn.Module):
        __hash__ = None  # type: ignore[assignment]

    class _CompositeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=1)
            b0 = VOSHybridBlock(d_model=256, d_ff=512, kind="G", l_cache=(2, 16, 16), mlp_type="relu2", head_dim=128, use_occ_freeze=True)
            b1 = VOSHybridBlock(
                d_model=256, d_ff=512, kind="A", l_cache=(2, 16, 16), mlp_type="relu2", head_dim=128,
                asym_kv_pool=True, asym_kv_min_hw=24, asym_kv_topk_k=4,
            )
            b2 = VOSHybridBlock(d_model=256, d_ff=512, kind="G", l_cache=(2, 16, 16), mlp_type="relu2", head_dim=128)
            for b in (b0, b1, b2):
                for nm in ("wq", "wk", "wv", "wo"):
                    if hasattr(b.mixer, nm) and getattr(b.mixer, nm) is not None:
                        setattr(b.mixer, nm, FP8Linear.from_linear(getattr(b.mixer, nm), cfg))
                b.mlp.w1 = FP8Linear.from_linear(b.mlp.w1, cfg)
                b.mlp.w2 = FP8Linear.from_linear(b.mlp.w2, cfg)
            b1._nvfp4_qkv_active = False  # pre-existing attr (#1790-4b)
            b1.register_buffer("_nvfp4_qkv_amax_ring", w7.create_nvfp4_qkv_amax_ring("cpu"), persistent=False)
            self.blocks = torch.nn.ModuleList([b0, b1, b2])

    cm = _CompositeModel()
    patch_fa3d_fused_prep(cm)
    patch_asymkv_fa3d_mxfp8(cm)
    cm.unhashable = _UnhashableChild()
    w6.patch_nvfp4_fused_relu2_wave6(cm)
    rep_cm = w7.patch_trunk_crossblock_l2_q1(cm, mode="q1", nvfp4_min_m=1)
    assert rep_cm["blocks_patched"] == 3 and rep_cm["q1_nvfp4_blocks"] == 1

    # #1792-1: `salience_map` on `Wave7LabAsymKVHybridBlock` with `H=W=16 < 24` AND `H=W=24 >= 24`, plus `occ_logit` on `G`!
    x_16 = torch.randn(1, 2, 16, 16, 256)
    sal_16 = torch.randn(1, 2, 16, 16)
    occ_16 = torch.randn(1, 2)
    out_g0 = cm.blocks[0](x_16, occ_logit=occ_16)
    out_a1_small = cm.blocks[1](out_g0, salience_map=sal_16)
    assert out_a1_small.shape == (1, 2, 16, 16, 256)
    x_24 = torch.randn(1, 2, 24, 24, 256)
    sal_24 = torch.randn(1, 2, 24, 24)
    out_a1_topk = cm.blocks[1](x_24, salience_map=sal_24)
    assert out_a1_topk.shape == (1, 2, 24, 24, 256)

    # #1787-2 & #1792-4: standalone mixer DP replica clears parent ref; block DP replica re-links & isolates ring!
    mix_rep = cm.blocks[1].mixer._replicate_for_data_parallel()
    assert mix_rep._wave7_parent_blk_ref() is None
    blk_rep = cm.blocks[1]._replicate_for_data_parallel()
    _ = blk_rep(x_16, salience_map=sal_16)
    assert blk_rep.mixer._wave7_parent_blk_ref() is blk_rep
    assert int(blk_rep._wave7_qkv_amax_ring.data_ptr()) != int(cm.blocks[1]._wave7_qkv_amax_ring.data_ptr())

    # #1790-4d & #1804-3a: inference_mode forward + reset_all_nvfp4_amax_rings resets native `_nvfp4_qkv_amax_ring` too
    with torch.inference_mode():
        _ = cm.blocks[1](x_16)
    cm.blocks[1]._nvfp4_qkv_amax_ring.fill_(777)
    rst = w7.reset_all_nvfp4_amax_rings(cm)
    assert rst["qkv_rings_reset"] >= 2 and int(cm.blocks[1]._nvfp4_qkv_amax_ring.abs().max().item()) == 0
    _ = w7.set_all_nvfp4_enabled(cm, False)
    _ = w7.set_all_nvfp4_enabled(cm, True)

    # #1790-5b: `_can_use_wo_mxfp8` rejects non-mxfp8 recipe
    tw_lin = FP8Linear.from_linear(torch.nn.Linear(128, 128, bias=False), FP8Config(enabled=True, recipe="rowwise", min_m=1))
    assert not w7._can_use_wo_mxfp8(tw_lin, torch.randn(16, 128), 16)

    # #1790-4b: unpatch restores pre-existing `_nvfp4_qkv_active == False`
    w7.unpatch_trunk_crossblock_l2_q1(cm)
    assert cm.blocks[1].__dict__.get("_nvfp4_qkv_active") is False

    # #1790-5a: weight-tied boundary block `[b0, b1, b1]` disables Q1 on `b1`!
    class _TiedBoundary(torch.nn.Module):
        def __init__(self, b_first, b_tied) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([b_first, b_tied, b_tied])

    tb = _TiedBoundary(cm.blocks[0], cm.blocks[2])
    rep_tb = w7.patch_trunk_crossblock_l2_q1(tb, mode="q1", nvfp4_min_m=1)
    assert rep_tb["q1_nvfp4_blocks"] == 0
    assert tb.blocks[1]._wave7_q1_qkv_allowed is False and tb.blocks[1].nvfp4_qkv_active is False
    w7.unpatch_trunk_crossblock_l2_q1(tb)
    w6.unpatch_nvfp4_fused_relu2_wave6(cm)

    # 6. #1790-6a, 6b, 6c & #1792-3: non-mult-64 `w2`/`wo` (`80`, `96`), `M==0` vs FakeTensor `C=96`, & `_neg_view()` GDN2
    for n_out in (80, 96):
        xw = torch.randn(32, 128, dtype=torch.bfloat16, requires_grad=True)
        w_n64 = (torch.randn(n_out, 128, dtype=torch.float32) * 0.1).requires_grad_(True)
        yl = w7.nvfp4_linear_wave7(xw, w_n64, use_delayed_amax=False)
        assert yl.shape == (32, n_out)
        yl.float().sum().backward()
        assert xw.grad is not None and w_n64.grad is not None and w_n64.grad.shape == (n_out, 128)

    h_0 = torch.empty((0, 96, 1, 1, 1), dtype=torch.bfloat16)
    v_0 = torch.empty((0, 1, 96), dtype=torch.bfloat16)
    ow_96 = torch.ones(96, dtype=torch.float32)
    real_hy0 = w7._wave7_hyena_outer_gate_nvfp4_quant_v1(h_0, h_0, v_0, ow_96, ow_96, 1e-6, False, True, True, True)
    with FakeTensorMode():
        fh = torch.empty((0, 96, 1, 1, 1), dtype=torch.bfloat16)
        fv = torch.empty((0, 1, 96), dtype=torch.bfloat16)
        fow = torch.empty((96,), dtype=torch.float32)
        fake_hy0 = w7._wave7_hyena_outer_gate_nvfp4_quant_v1(fh, fh, fv, fow, fow, 1e-6, False, True, True, True)
        assert fake_hy0[2].shape == real_hy0[2].shape == (0, 8)

    om_g = torch.zeros(1, 1, 2, 4, 128, dtype=torch.bfloat16)
    v_pos = torch.ones(1, 4, 2, 128, dtype=torch.bfloat16) * 2.0
    v_neg = v_pos._neg_view()
    onw_g = torch.ones(128, dtype=torch.float32)
    ds_g = torch.ones(2, dtype=torch.float32)
    q_gp = w7._wave7_gdn2_out_norm_skip_mxfp8_quant_v1(om_g, v_pos, om_g, onw_g, ds_g, 0, 1e-6, False)[1]
    q_gn = w7._wave7_gdn2_out_norm_skip_mxfp8_quant_v1(om_g, v_neg, om_g, onw_g, ds_g, 0, 1e-6, False)[1]
    assert not torch.equal(q_gp.view(torch.uint8), q_gn.view(torch.uint8))


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_gpu_v5_1787_1790_1792_1794_end_to_end() -> None:
    """Blackwell GPU verification for #1787, #1790, #1792, #1794, and #1804."""
    from second_opt.vos.fp8_linear import FP8Config, FP8Linear
    from second_opt.vos.models import VOSHybridBlock
    from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import patch_asymkv_fused_mxfp8 as patch_asymkv_fa3d_mxfp8
    from gb300_speedup_lab.fp8_trunk.fa3d_fused_prep import patch_fa3d_fused_prep

    torch._dynamo.reset()
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(179201)

    # 1. #1790-3a,b,c & #1792-2b: BF16 `x` + FP32 `residual` (`1000001.0`) under `autocast(bfloat16)` -> lossless FP32 `x_sum` & `dx`!
    M, D, H = 64, 128, 256
    precise = 1000001.0
    x_bf = torch.zeros(M, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    r_f32 = torch.full((M, D), precise, device=dev, dtype=torch.float32, requires_grad=True)
    nw = torch.ones(D, device=dev, dtype=torch.float32, requires_grad=True)
    zw1 = torch.zeros(H, D, device=dev, dtype=torch.float32, requires_grad=True)
    zw2 = torch.zeros(D, H, device=dev, dtype=torch.float32, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        xs_w6, ym_w6 = w6.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(x_bf, r_f32, nw, zw1, zw2, use_delayed_amax=False)
        assert xs_w6.dtype == torch.float32 and float(xs_w6[0, 0].item()) == precise and ym_w6.dtype == torch.bfloat16
        torch.autograd.backward([xs_w6, ym_w6], [torch.full_like(xs_w6, precise), torch.zeros_like(ym_w6)])
    assert r_f32.grad is not None and r_f32.grad.dtype == torch.float32 and float(r_f32.grad[0, 0].item()) == precise

    zwq = torch.zeros(D, D, device=dev, dtype=torch.float32, requires_grad=True)
    x_bf2 = torch.zeros(M, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    r_f32_2 = torch.full((M, D), precise, device=dev, dtype=torch.float32, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        xs_q, y_q, qq, _, _ = w7.fused_add_rmsnorm_shared_qkv_nvfp4(
            x_bf2, r_f32_2, nw, zwq, zwq, zwq, return_y=True, use_delayed_amax=False
        )
        assert xs_q.dtype == torch.float32 and float(xs_q[0, 0].item()) == precise
        assert y_q is not None and y_q.dtype == torch.bfloat16 and qq.dtype == torch.bfloat16
        torch.autograd.backward([xs_q, qq], [torch.full_like(xs_q, precise), torch.zeros_like(qq)])
    assert r_f32_2.grad is not None and float(r_f32_2.grad[0, 0].item()) == precise

    # 2. #1792-2a: `fuse_mode == 2` (`relu2_bwd`) under `autocast("cuda", dtype=torch.bfloat16)` preserves FP32 `h_pre`/`da`!
    h_tiny = torch.full((64, 128), 1e-39, device=dev, dtype=torch.float32)  # subnormal in FP32, underflows to 0.0 in FP16; test 1e-6 * 1e6 too!
    h_wide = torch.full((64, 128), 1e-20, device=dev, dtype=torch.float32)
    da_wide = torch.full((64, 128), 1e20, device=dev, dtype=torch.float32)  # overflows FP16 (max 65504) if downcast under fp16 autocast!
    e_gpu = torch.empty((0,), device=dev, dtype=torch.float32)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        qr_f2, sr_f2, _, _, sg_f2 = w6._nvfp4_single_load_dual_v1(h_wide, da_wide, 2, False, False, 0, True, False)
    assert torch.isfinite(sg_f2).all() and float(sg_f2.item()) > 0.0
    deq_f2 = w6.dequantize_nvfp4_reference(qr_f2, sr_f2, sg_f2, use_rht=False)[:64, :128]
    assert torch.allclose(deq_f2, torch.full_like(deq_f2, 2.0), atol=0.25, rtol=0.1)
    _ = (h_tiny, e_gpu)

    # 3. #1790-1a, 1b, 1c: GPU `retain_graph=True` 2x bwd + `saved_tensors_hooks(clone)` + `reset_nvfp4_amax_ring` before bwd
    r7g = w7.create_nvfp4_qkv_amax_ring(dev)
    wqg = (torch.randn(D, D, device=dev, dtype=torch.float32) * 200.0).requires_grad_(True)
    wkg = (torch.randn(D, D, device=dev, dtype=torch.float32) * 200.0).requires_grad_(True)
    wvg = (torch.randn(D, D, device=dev, dtype=torch.float32) * 200.0).requires_grad_(True)
    xg0 = torch.randn(M, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    rg0 = torch.randn(M, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    xsg, _, qg, kg, vg = w7.fused_add_rmsnorm_shared_qkv_nvfp4(xg0, rg0, nw, wqg, wkg, wvg, amax_ring=r7g)
    w6.reset_nvfp4_amax_ring(r7g)
    (xsg.float().sum() + qg.float().sum() + kg.float().sum() + vg.float().sum()).backward(retain_graph=True)
    (qg.float().sum() * 2.0 + kg.float().sum() + vg.float().sum()).backward()
    assert not w6._is_ring_site_seeded(r7g, w7.QKV_SITE_WQKV)

    for _ in range(2):
        with torch.autograd.graph.saved_tensors_hooks(lambda t: t.clone(), lambda t: t):
            xsg2, _, qg2, kg2, vg2 = w7.fused_add_rmsnorm_shared_qkv_nvfp4(
                xg0.detach().clone().requires_grad_(True),
                rg0.detach().clone().requires_grad_(True),
                nw, wqg, wkg, wvg, amax_ring=r7g,
            )
        assert qg2.float().abs().max().item() > 50.0
        (xsg2.float().sum() + qg2.float().sum() + kg2.float().sum() + vg2.float().sum()).backward(retain_graph=True)
        (qg2.float().sum() * 0.5 + kg2.float().sum() + vg2.float().sum()).backward()

    # 4. #1790-6a, 6c & #1792-1, 3: GPU non-mult-64 `w2`/`wo` (`80`, `96`), `_neg_view()` GDN2 & MXFP8, & `salience_map`/`occ_logit`
    for n_out in (80, 96):
        x_m = torch.randn(64, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        r_m = torch.randn(64, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        nw_m = torch.ones(128, device=dev, dtype=torch.float32, requires_grad=True)
        w1_m = (torch.randn(256, 128, device=dev) * 0.1).requires_grad_(True)
        w2_m = (torch.randn(n_out, 256, device=dev) * 0.1).requires_grad_(True)
        _, ym_n64 = w6.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(x_m, r_m if n_out == 128 else x_m, nw_m, w1_m, w2_m, use_delayed_amax=False)
        assert ym_n64.shape == (64, n_out)
        ym_n64.float().sum().backward()
        assert w2_m.grad is not None and w2_m.grad.shape == (n_out, 256)

        bh_in = torch.randn(2, 2, 32, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
        wo_n64 = (torch.randn(n_out, 128, device=dev) * 0.1).requires_grad_(True)
        y_bh = w7.fused_bhld_out_proj_nvfp4(bh_in, wo_n64, use_delayed_amax=False)
        assert y_bh.shape == (2, 32, n_out)
        y_bh.float().sum().backward()
        assert bh_in.grad is not None and wo_n64.grad is not None and wo_n64.grad.shape == (n_out, 128)

    xp_mx = torch.ones(64, 128, device=dev, dtype=torch.bfloat16) * 3.0
    qm_p = w7._exec_mxfp8_quant_swizzled(xp_mx, False, True)[0]
    qm_n = w7._exec_mxfp8_quant_swizzled(xp_mx._neg_view(), False, True)[0]
    assert not torch.equal(qm_p.view(torch.uint8), qm_n.view(torch.uint8))

    om_gg = torch.zeros(1, 2, 2, 16, 128, device=dev, dtype=torch.bfloat16)
    vp_gg = torch.ones(1, 32, 2, 128, device=dev, dtype=torch.bfloat16) * 2.0
    onw_gg = torch.ones(128, device=dev, dtype=torch.float32)
    ds_gg = torch.ones(2, device=dev, dtype=torch.float32)
    qg4_p = w7._wave7_gdn2_out_norm_skip_nvfp4_quant_v1(om_gg, vp_gg, om_gg, onw_gg, ds_gg, 0, 1e-6, True, True, False)[1]
    qg4_n = w7._wave7_gdn2_out_norm_skip_nvfp4_quant_v1(om_gg, vp_gg._neg_view(), om_gg, onw_gg, ds_gg, 0, 1e-6, True, True, False)[1]
    assert not torch.equal(_u8(qg4_p), _u8(qg4_n))

    class _GPUComp(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=1)
            b0 = VOSHybridBlock(d_model=256, d_ff=512, kind="G", l_cache=(2, 16, 16), mlp_type="relu2", head_dim=128, use_occ_freeze=True)
            b1 = VOSHybridBlock(
                d_model=256, d_ff=512, kind="A", l_cache=(2, 16, 16), mlp_type="relu2", head_dim=128,
                asym_kv_pool=True, asym_kv_min_hw=24, asym_kv_topk_k=4,
            )
            b2 = VOSHybridBlock(d_model=256, d_ff=512, kind="G", l_cache=(2, 16, 16), mlp_type="relu2", head_dim=128)
            for b in (b0, b1, b2):
                for nm in ("wq", "wk", "wv", "wo"):
                    if hasattr(b.mixer, nm) and getattr(b.mixer, nm) is not None:
                        setattr(b.mixer, nm, FP8Linear.from_linear(getattr(b.mixer, nm), cfg))
                b.mlp.w1 = FP8Linear.from_linear(b.mlp.w1, cfg)
                b.mlp.w2 = FP8Linear.from_linear(b.mlp.w2, cfg)
            self.blocks = torch.nn.ModuleList([b0, b1, b2])

    from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import patch_vos_mlp_nvfp4
    gcm = _GPUComp().to(device=dev, dtype=torch.bfloat16)
    patch_fa3d_fused_prep(gcm)
    patch_asymkv_fa3d_mxfp8(gcm)
    patch_vos_mlp_nvfp4(gcm, skip_last_n_blocks=0, min_m=1)
    w6.patch_nvfp4_fused_relu2_wave6(gcm)
    w7.patch_trunk_crossblock_l2_q1(gcm, mode="q1", nvfp4_min_m=1)
    xg_16 = torch.randn(1, 2, 16, 16, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
    yg_16 = gcm.blocks[1](gcm.blocks[0](xg_16, occ_logit=torch.randn(1, 2, device=dev)), salience_map=torch.randn(1, 2, 16, 16, device=dev))
    yg_16.float().sum().backward()
    assert xg_16.grad is not None
    xg_24 = torch.randn(1, 2, 24, 24, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
    yg_24 = gcm.blocks[1](xg_24, salience_map=torch.randn(1, 2, 24, 24, device=dev))
    yg_24.float().sum().backward()
    assert xg_24.grad is not None

    # 5. #1825-4c / #1828-2b: `torch.nn.parallel.replicate(gcm, [dev, dev])` post-broadcast ring storage isolation
    rep0, rep1 = torch.nn.parallel.replicate(gcm, [dev, dev])
    src_qkv_ptr = int(gcm.blocks[1]._wave7_qkv_amax_ring.data_ptr())
    r0_qkv_ptr = int(rep0.blocks[1]._wave7_qkv_amax_ring.data_ptr())
    r1_qkv_ptr = int(rep1.blocks[1]._wave7_qkv_amax_ring.data_ptr())
    assert len({src_qkv_ptr, r0_qkv_ptr, r1_qkv_ptr}) == 3
    src_mlp_ptr = int(gcm.blocks[1].mlp._nvfp4_wave6_amax_ring.data_ptr())
    r0_mlp_ptr = int(rep0.blocks[1].mlp._nvfp4_wave6_amax_ring.data_ptr())
    r1_mlp_ptr = int(rep1.blocks[1].mlp._nvfp4_wave6_amax_ring.data_ptr())
    assert len({src_mlp_ptr, r0_mlp_ptr, r1_mlp_ptr}) == 3

    # 6. #1830-1: 2-call shared-ring `torch.compile(backend="inductor")` ordering fence (`w6_fence_ring_exec_v1`) matches eager bit-for-bit!
    r_ind = w6.create_nvfp4_amax_ring(dev)
    r_eag = w6.create_nvfp4_amax_ring(dev)
    empty_ind = torch.empty((0,), device=dev, dtype=torch.bfloat16)

    def _two_shared_ring_eager(a: torch.Tensor, b: torch.Tensor, ring: torch.Tensor):
        w6._nvfp4_rotate_amax_ring_v1(ring)
        q1, _, _, _, sg1 = w6._nvfp4_single_load_delayed_v1(a, empty_ind, ring, 0, 1.0, 0, False, False, False, 0, True, False, False)
        q2, _, _, _, sg2 = w6._nvfp4_single_load_delayed_v1(b, empty_ind, ring, 0, 1.0, 0, False, False, False, 0, True, False, False)
        return q1, sg1, q2, sg2

    _two_shared_ring_ind = torch.compile(_two_shared_ring_eager, backend="inductor", fullgraph=True)
    for mult in (1.0, 2.0):
        ai = torch.ones((64, 128), device=dev, dtype=torch.bfloat16) * (0.25 * mult)
        bi = torch.ones((64, 128), device=dev, dtype=torch.bfloat16) * (64.0 * mult)
        q1_e, sge1, q2_e, sge2 = _two_shared_ring_eager(ai, bi, r_eag)
        q1_i, sgi1, q2_i, sgi2 = _two_shared_ring_ind(ai, bi, r_ind)
        assert torch.equal(sgi1, sge1) and torch.equal(sgi2, sge2)
        assert torch.equal(_u8(q1_i), _u8(q1_e)) and torch.equal(_u8(q2_i), _u8(q2_e))
        assert torch.equal(r_ind, r_eag)

    # 7. #1830-2b: Cold 2-forward shared-ring single `.backward()` max-merges sibling calibration instead of clobbering
    r_sh = w6.create_nvfp4_amax_ring(dev)
    xs1 = (torch.ones(64, 128, device=dev, dtype=torch.bfloat16) * 20.0).requires_grad_(True)
    xs2 = (torch.ones(64, 128, device=dev, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    w1_s = (torch.ones(256, 128, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    w2_s = (torch.ones(128, 256, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    ys1 = w6.nvfp4_relu2_mlp_wave6(xs1, w1_s, w2_s, amax_ring=r_sh)
    ys2 = w6.nvfp4_relu2_mlp_wave6(xs2, w1_s, w2_s, amax_ring=r_sh)
    (ys1.float().sum() * 100.0 + ys2.float().sum() * 0.01).backward()
    dy_s0 = r_sh[w6.SITE_DY, 0:1].view(torch.float32).item()
    assert dy_s0 > 1.0
    torch.cuda.synchronize()


def test_cpu_v5_cross_bundle_1825_1828_1830() -> None:
    """CPU regression checks for `#1825-2a` (view-aware `_W6_VIEW_TO_RING_HID`), `#1828-5a` (shared `inference_mode`
    ring rebinding), and `#1830-2b` (cold 2-forward shared-ring max-merge)."""
    # 1. #1825-2a: distinct views of the same base ring receive distinct handle IDs without overwriting
    base_r = w7.create_nvfp4_qkv_amax_ring("cpu")
    v_lo = base_r[:8]
    v_hi = base_r[8:]
    rid_lo = w6._w6_register_live_ring(v_lo)
    rid_hi = w6._w6_register_live_ring(v_hi)
    assert rid_lo != rid_hi
    out_lo = w6._w6_lookup_live_ring(rid_lo)
    out_hi = w6._w6_lookup_live_ring(rid_hi)
    assert out_lo is not None and out_hi is not None
    assert int(out_lo.data_ptr()) == int(v_lo.data_ptr()) and tuple(out_lo.shape) == tuple(v_lo.shape)
    assert int(out_hi.data_ptr()) == int(v_hi.data_ptr()) and tuple(out_hi.shape) == tuple(v_hi.shape)
    assert int(out_lo.data_ptr()) != int(out_hi.data_ptr())

    # 2. #1828-5a: shared `inference_mode()` ring across two modules stays shared after `reset_all_nvfp4_amax_rings`
    class _SharedInfHolder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.m1 = torch.nn.Module()
            self.m2 = torch.nn.Module()
            with torch.inference_mode():
                inf_qkv = torch.zeros((w7.NVFP4_QKV_RING_NUM_SITES, w6.NVFP4_RING_SLOTS), dtype=torch.int32)
                inf_mlp = torch.zeros((w6.NVFP4_RING_NUM_SITES, w6.NVFP4_RING_SLOTS), dtype=torch.int32)
            self.m1.register_buffer("_wave7_qkv_amax_ring", inf_qkv, persistent=False)
            self.m2.register_buffer("_wave7_qkv_amax_ring", inf_qkv, persistent=False)
            self.m1.register_buffer("_nvfp4_wave6_amax_ring", inf_mlp, persistent=False)
            self.m2.register_buffer("_nvfp4_wave6_amax_ring", inf_mlp, persistent=False)

    sh = _SharedInfHolder()
    assert sh.m1._wave7_qkv_amax_ring.is_inference()
    w7.reset_all_nvfp4_amax_rings(sh)
    assert not sh.m1._wave7_qkv_amax_ring.is_inference()
    assert sh.m1._wave7_qkv_amax_ring is sh.m2._wave7_qkv_amax_ring
    assert not sh.m1._nvfp4_wave6_amax_ring.is_inference()
    assert sh.m1._nvfp4_wave6_amax_ring is sh.m2._nvfp4_wave6_amax_ring

    sh2 = _SharedInfHolder()
    w6.reset_nvfp4_amax_rings(sh2)
    assert not sh2.m1._nvfp4_wave6_amax_ring.is_inference()
    assert sh2.m1._nvfp4_wave6_amax_ring is sh2.m2._nvfp4_wave6_amax_ring

    # 3. #1850-1(a)/(b)/(c): Outer `ExitStack(SAC)` + inner plain `checkpoint`, nested `ExitStack(SAC)`, & enclosing custom op
    import contextlib
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint as ckpt_fn, create_selective_checkpoint_contexts

    call_no = {"i": 0}
    target_op = torch.ops.gb300_lab.nvfp4_single_load_dual_v1.default

    def _pol_fn(ctx_s, op, *a, **k):
        if op is target_op:
            call_no["i"] += 1
            return CheckpointPolicy.MUST_SAVE if (call_no["i"] % 2 == 1) else CheckpointPolicy.MUST_RECOMPUTE
        return CheckpointPolicy.PREFER_RECOMPUTE

    def _exitstack_sac():
        c_f, c_r = create_selective_checkpoint_contexts(_pol_fn)

        @contextlib.contextmanager
        def _wrap(cm):
            with contextlib.ExitStack() as st:
                st.enter_context(torch.amp.autocast("cpu", enabled=False))
                st.enter_context(cm)
                yield

        return _wrap(c_f), _wrap(c_r)

    x_s = torch.randn(64, 128, dtype=torch.float32, requires_grad=True)
    e_s = torch.empty((0,), dtype=torch.float32)
    seen_q2: list[torch.Tensor] = []

    def _inner_plain(z: torch.Tensor) -> torch.Tensor:
        q1, sr1, _, _, sg1 = w6._nvfp4_single_load_dual_v1(z.detach(), e_s, 0, False, True, 0, True, False, False, True)
        dq1 = w6.dequantize_nvfp4_reference(q1, sr1, sg1, use_rht=False)[:64, :128]
        return (z * z) * 0.5 + dq1.detach()

    def _outer_sac_plus_plain(z: torch.Tensor) -> torch.Tensor:
        h = ckpt_fn(_inner_plain, z, use_reentrant=False)
        q2, sr2, _, _, sg2 = w6._nvfp4_single_load_dual_v1((h * 10.0).detach(), e_s, 0, False, True, 0, True, False, False, True)
        seen_q2.append(q2.view(torch.uint8).clone())
        dq2 = w6.dequantize_nvfp4_reference(q2, sr2, sg2, use_rht=False)[:64, :128]
        return (h * h) * 1.5 + dq2.detach()

    call_no["i"] = 0
    w6.seed_nvfp4_sr_rank(0, 777)
    y_nr = ckpt_fn(_outer_sac_plus_plain, x_s, use_reentrant=False, context_fn=_exitstack_sac)
    y_nr.sum().backward()
    assert len(seen_q2) == 2 and torch.equal(seen_q2[0], seen_q2[1])

    seen_qb: list[torch.Tensor] = []

    def _nested_sac(z: torch.Tensor) -> torch.Tensor:
        def _in_sac(u: torch.Tensor) -> torch.Tensor:
            qa, sra, _, _, sga = w6._nvfp4_single_load_dual_v1(u.detach(), e_s, 0, False, True, 0, True, False, False, True)
            qb, srb, _, _, sgb = w6._nvfp4_single_load_dual_v1((u * 4.0).detach(), e_s, 0, False, True, 0, True, False, False, True)
            seen_qb.append(qb.view(torch.uint8).clone())
            dqa = w6.dequantize_nvfp4_reference(qa, sra, sga, use_rht=False)[:64, :128]
            dqb = w6.dequantize_nvfp4_reference(qb, srb, sgb, use_rht=False)[:64, :128]
            return (u * u) * 2.0 + (dqa + dqb).detach()

        return ckpt_fn(_in_sac, z, use_reentrant=False, context_fn=_exitstack_sac)

    call_no["i"] = 0
    x_s2 = torch.randn(64, 128, dtype=torch.float32, requires_grad=True)
    y_ns = ckpt_fn(_nested_sac, x_s2, use_reentrant=False, context_fn=_exitstack_sac)
    y_ns.sum().backward()
    assert x_s2.grad is not None and len(seen_qb) >= 2 and all(torch.equal(seen_qb[0], qx) for qx in seen_qb[1:])

    # 4. #1851-2: `MUST_SAVE` custom op inside SAC must NOT shift a subsequent un-enclosed Python `_w6_ckpt_fifo_step` call
    seen_py_draw: list[int] = []

    def _sac_op_then_py(z: torch.Tensor) -> torch.Tensor:
        qa, sra, _, _, sga = w6._nvfp4_single_load_dual_v1(z.detach(), e_s, 0, False, True, 0, True, False, False, True)
        _, py_val = w6._w6_ckpt_fifo_step(lambda: 987654321, queue_tag="sr_col")
        seen_py_draw.append(int(py_val))
        dqa = w6.dequantize_nvfp4_reference(qa, sra, sga, use_rht=False)[:64, :128]
        return (z * z) * 3.0 + dqa.detach()

    call_no["i"] = 0  # Call #1 (`qa`) gets `MUST_SAVE` (draws `"sr_col"` inside custom op; skipped on Pass 2!)
    x_s3 = torch.randn(64, 128, dtype=torch.float32, requires_grad=True)
    y_py = ckpt_fn(_sac_op_then_py, x_s3, use_reentrant=False, context_fn=_exitstack_sac)
    y_py.sum().backward()
    assert seen_py_draw == [987654321, 987654321], f"SAC MUST_SAVE shifted un-enclosed FIFO: {seen_py_draw}"

    # 5. #1852-2a: Shared multi-slot slab `saved_tensors_hooks` (`slab[0].copy_(pkt1)`, `slab[1].copy_(pkt2)`) zero cross-slot aliasing
    r_l1 = torch.zeros((2, w6.NVFP4_RING_SLOTS), dtype=torch.int32)
    r_l1[0, 4] = 1065353216  # seeded_mask bit 0 -> 1
    r_l2 = torch.zeros((2, w6.NVFP4_RING_SLOTS), dtype=torch.int32)
    r_l2[1, 4] = 1065353216  # seeded_mask bit 1 -> 2
    rid_l1 = w6._w6_register_live_ring(r_l1)
    rid_l2 = w6._w6_register_live_ring(r_l2)
    assert rid_l1 != rid_l2
    slab = torch.empty((2, 2, w6.NVFP4_RING_SLOTS), dtype=torch.int32)
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
        pkt_l1 = w6._w6_snap_bwd_ring_v1(r_l1)
        pkt_l2 = w6._w6_snap_bwd_ring_v1(r_l2)
    slab[0].copy_(pkt_l1)
    slab[1].copy_(pkt_l2)
    m0 = w6._get_pkt_plan_meta(slab[0])
    m1 = w6._get_pkt_plan_meta(slab[1])
    assert m0 == {"live_rid": rid_l1, "seeded_mask": 1}, f"Bad slab[0] meta: {m0}"
    assert m1 == {"live_rid": rid_l2, "seeded_mask": 2}, f"Bad slab[1] meta: {m1}"


def test_offline_v5_1787_w6_w7_sm103a_ptxas_zero_spills() -> None:
    """#1787-3: Offline `sm_103a` `ptxas-blackwell` (`-lineinfo -v --regAllocOptLevel=2` & `-O3`) zero-spill verification
    across hot Wave-6 `_nvfp4_single_load_128x128_kernel` and Wave-7 `_wave7_nvfp4_bhld_single_load_128x128_kernel`
    specializations (including `bf16`/`fp32`, `USE_RHT=True`, `IS_DELAYED=True`, `SR_COL=False|True`, and Walnut `R=2` `L=4610`)."""
    import os
    import pathlib
    import re
    import subprocess
    import tempfile
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    ptxas_bin = pathlib.Path(triton.__file__).parent / "backends/nvidia/bin/ptxas-blackwell"
    assert ptxas_bin.exists(), f"Missing ptxas-blackwell at {ptxas_bin}"
    tgt = GPUTarget("cuda", 103, 32)
    spill_re = re.compile(r"(\d+)\s+bytes\s+stack\s+frame,\s*(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads")
    scratch_base = pathlib.Path.home() / ".cache" / "w6_w7_v5_ptxas_check"
    scratch_base.mkdir(parents=True, exist_ok=True)

    def _run_ptxas(label: str, fn, sig: dict[str, str], cexprs: dict[str, object], div16_idx: list[int], nw: int, mx: int | None) -> None:
        attrs = {(i,): [["tt.divisibility", 16]] for i in div16_idx}
        opts: dict[str, object] = {"num_warps": nw, "num_stages": 2}
        if mx is not None:
            opts["maxnreg"] = mx
        cc = triton.compile(ASTSource(fn=fn, signature=sig, constexprs=cexprs, attrs=attrs), target=tgt, options=opts)
        assert int(getattr(cc, "n_spills", 0)) == 0, f"{label}: cc.n_spills={cc.n_spills}"
        assert int(getattr(cc.metadata, "shared", 0)) <= 99 * 1024, f"{label}: SMEM={cc.metadata.shared}"
        with tempfile.TemporaryDirectory(dir=str(scratch_base)) as td:
            ptx_p = os.path.join(td, "k.ptx")
            pathlib.Path(ptx_p).write_text(cc.asm["ptx"], encoding="utf-8")
            for flag in ("--regAllocOptLevel=2", "-O3"):
                cmd = [str(ptxas_bin), "-v", "-lineinfo", flag, "--gpu-name=sm_103a"]
                if mx is not None:
                    cmd.append(f"--maxrregcount={mx}")
                cmd.extend([ptx_p, "-o", os.devnull])
                cp = subprocess.run(cmd, capture_output=True, text=True, check=True)
                mm = spill_re.search(cp.stderr)
                assert mm is not None, cp.stderr
                sb, st, ld = int(mm.group(1)), int(mm.group(2)), int(mm.group(3))
                assert (sb, st, ld) == (0, 0, 0), f"{label} ({flag}) spilled on sm_103a: {(sb, st, ld)}\n{cp.stderr}"

    # 1. Wave-6 `_nvfp4_single_load_128x128_kernel`
    fn6 = w6._nvfp4_single_load_128x128_kernel
    for dt in ("*bf16", "*fp32"):
        for fm, rht, is_del, sr_c in (
            (0, True, True, False),
            (0, True, False, False),
            (0, True, True, True),
            (1, True, True, False),
            (2, True, True, False),
            (0, False, True, False),
        ):
            nw = 4 if (not sr_c and rht) else 8
            mx = 255 if nw == 8 else None
            ptrs6 = {
                "x_ptr": dt, "da_ptr": dt, "q64_ptr": "*bf16",
                "amax_i32_ptr": "*i32", "next_amax_i32_ptr": "*i32", "s_global_ptr": "*fp32",
                "q_row_u16_ptr": "*u16", "s_row_u32_ptr": "*u32",
                "q_col_u16_ptr": "*u16", "s_col_u32_ptr": "*u32", "sr_seed_ptr": "*i64",
            }
            i32s6 = {"R": 4098, "R_pad": 4160, "C": 2048, "nc_atoms": 32, "nr_atoms": 65, "sr_seed": 7}
            cex6 = {
                "FUSE_MODE": fm, "USE_RHT": rht, "USE_SR": False, "USE_PTX": True,
                "NEED_ROW": True, "NEED_COL": True, "TRACK_NEXT_AMAX": is_del,
                "IS_DELAYED": is_del, "SR_COL": sr_c, "IS_WEIGHT": False, "USE_GPU_SEED": sr_c,
            }
            sig6: dict[str, str] = {}
            div6: list[int] = []
            for idx, nm in enumerate(fn6.arg_names):
                if nm in cex6:
                    sig6[nm] = "constexpr"
                elif nm in ptrs6:
                    sig6[nm] = ptrs6[nm]
                    if nm not in ("amax_i32_ptr", "next_amax_i32_ptr"):
                        div6.append(idx)
                elif nm == "scale_mult":
                    sig6[nm] = "fp32"
                else:
                    sig6[nm] = "i32"
                    if i32s6[nm] % 16 == 0:
                        div6.append(idx)
            _run_ptxas(f"w6({dt},fm={fm},rht={int(rht)},del={int(is_del)},sr={int(sr_c)})", fn6, sig6, cex6, div6, nw, mx)

    # 2. Wave-7 `_wave7_nvfp4_bhld_single_load_128x128_kernel` (both div16 L=4608 and Walnut R=2 non-div16 L=4610)
    fn7 = w7._wave7_nvfp4_bhld_single_load_128x128_kernel
    for dt in ("*bf16", "*fp16", "*fp32"):
        for rht, is_del, sr_c, L_val in (
            (True, True, False, 4608),
            (True, True, False, 4610),
            (True, False, False, 4610),
            (True, True, True, 4610),
            (False, True, False, 4610),
        ):
            nw = 4 if (not sr_c and rht) else 8
            mx = 255 if nw == 8 else None
            M_val = 2 * L_val
            M_pad = ((M_val + 63) // 64) * 64
            ptrs7 = {
                "attn_ptr": dt, "q64_ptr": "*bf16",
                "amax_i32_ptr": "*i32", "next_amax_i32_ptr": "*i32", "s_global_ptr": "*fp32",
                "q_row_u16_ptr": "*u16", "s_row_u32_ptr": "*u32",
                "q_col_u16_ptr": "*u16", "s_col_u32_ptr": "*u32", "sr_seed_ptr": "*i64",
            }
            i32s7 = {
                "s_b": 16 * L_val * 128, "s_h": L_val * 128, "s_l": 128,
                "M": M_val, "M_pad": M_pad, "L": L_val, "C": 2048, "D": 128,
                "nc_atoms": 32, "nr_atoms": M_pad // 64, "sr_seed": 7,
            }
            cex7 = {
                "USE_RHT": rht, "USE_SR": False, "USE_PTX": True,
                "NEED_ROW": True, "NEED_COL": True, "TRACK_NEXT_AMAX": is_del,
                "IS_DELAYED": is_del, "SR_COL": sr_c, "USE_GPU_SEED": sr_c,
            }
            sig7: dict[str, str] = {}
            div7: list[int] = []
            for idx, nm in enumerate(fn7.arg_names):
                if nm in cex7:
                    sig7[nm] = "constexpr"
                elif nm in ptrs7:
                    sig7[nm] = ptrs7[nm]
                    if nm not in ("amax_i32_ptr", "next_amax_i32_ptr"):
                        div7.append(idx)
                elif nm == "scale_mult":
                    sig7[nm] = "fp32"
                else:
                    sig7[nm] = "i32"
                    if i32s7[nm] % 16 == 0:
                        div7.append(idx)
            _run_ptxas(f"w7({dt},rht={int(rht)},del={int(is_del)},sr={int(sr_c)},L={L_val})", fn7, sig7, cex7, div7, nw, mx)


def test_cpu_v6_1859_1860_closures() -> None:
    """Comprehensive CPU + AOTDispatcher + opcheck regression suite covering 100% of `#1859` (`1–5`) & `#1860` (`1–5`)."""
    import contextlib
    import copy
    import gc
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint as ckpt_fn, create_selective_checkpoint_contexts
    from gb300_speedup_lab.fp8_trunk import nvfp4_mlp as nv4m
    from second_opt.vos.models import VOSHybridBlock, VOSMLP

    # --- #1859-1: float64 residual cancellation (`1e12 - 1e12 + 1.0`) & FP32 rstd overflow (`x = 1e40`) ---
    x64_c = torch.full((4, 64), 1e12, dtype=torch.float64)
    r64_c = torch.full((4, 64), -1e12 + 1.0, dtype=torch.float64)
    w64_c = torch.ones((64,), dtype=torch.float64)
    xs_n4, yo_n4, *_ = w7._wave7_fused_rmsnorm_nvfp4_quant_v1(
        x64_c, r64_c, w64_c, 1e-6, True, True, False, True, False, False
    )
    assert torch.allclose(xs_n4, torch.ones_like(xs_n4), atol=1e-4)
    assert torch.allclose(yo_n4, torch.ones_like(yo_n4), atol=1e-4)

    x64_big = torch.full((4, 64), 1e40, dtype=torch.float64)
    e64 = torch.empty((0,), dtype=torch.float64)
    _, yo_mx, *_ = w7._wave7_fused_rmsnorm_mxfp8_quant_v1(x64_big, e64, w64_c, 1e-6, False, True, False)
    assert torch.allclose(yo_mx, torch.ones_like(yo_mx), atol=1e-6)
    _, yo_n4_big, *_ = w7._wave7_fused_rmsnorm_nvfp4_quant_v1(
        x64_big, e64, w64_c, 1e-6, False, True, False, True, False, False
    )
    assert torch.allclose(yo_n4_big, torch.ones_like(yo_n4_big), atol=1e-6)
    _, rstd_w6_big, qr_w6_big, sr_w6_big, _, _, sgr_w6_big, _ = w6._wave6_fused_rmsnorm_nvfp4_quant_v1(
        x64_big, e64, w64_c, 1e-6, False, False, True, False, True, False, False
    )
    dq_w6_big = w6.dequantize_nvfp4_reference(qr_w6_big, sr_w6_big, sgr_w6_big, use_rht=False)[:4, :64]
    assert torch.allclose(dq_w6_big, torch.ones_like(dq_w6_big), atol=0.25)

    # --- #1859-2a: reused pool tensor `pool[0].copy_(snap_b)` & reused slab view `v0.copy_(s2)` ---
    ra = w6.create_nvfp4_amax_ring("cpu")
    ra[0, 4] = 1065353216
    rb = w6.create_nvfp4_amax_ring("cpu")
    rida = w6._w6_register_live_ring(ra)
    ridb = w6._w6_register_live_ring(rb)
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
        sa = w6._w6_snap_bwd_ring_v1(ra)
        sb = w6._w6_snap_bwd_ring_v1(rb)
    pool_buf = torch.empty_like(sa)
    pool_buf.copy_(sa)
    assert w6._get_pkt_plan_meta(pool_buf) == {"live_rid": rida, "seeded_mask": 1}
    pool_buf.copy_(sb)
    assert w6._get_pkt_plan_meta(pool_buf) == {"live_rid": ridb, "seeded_mask": 0}
    slab2 = torch.empty((2, *sa.shape), dtype=torch.int32)
    v0 = slab2[0]
    v0.copy_(sa)
    assert w6._get_pkt_plan_meta(v0) == {"live_rid": rida, "seeded_mask": 1}
    v0.copy_(sb)
    assert w6._get_pkt_plan_meta(v0) == {"live_rid": ridb, "seeded_mask": 0}

    # --- #1859-2b: `checkpoint(use_reentrant=True)` + `saved_tensors_hooks(clone)` wrapping `backward()` ---
    ring_re = w6.create_nvfp4_amax_ring("cpu")
    w1_re = torch.randn(128, 64, requires_grad=True)
    w2_re = torch.randn(64, 128, requires_grad=True)
    x_re = torch.randn(16, 64, requires_grad=True)
    y_re = ckpt_fn(
        lambda xin: w6.nvfp4_relu2_mlp_wave6(xin, w1_re, w2_re, amax_ring=ring_re, use_rht=False, use_delayed_amax=True),
        x_re,
        use_reentrant=True,
    )
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t.clone(), lambda t: t):
        y_re.sum().backward()
    assert int(ring_re[w6.SITE_DY, 4].item()) != 0 and int(ring_re[w6.SITE_DH, 4].item()) != 0

    # --- #1859-2c: `w6_snap_bwd_ring_v1(r.detach())` survives temp GC ---
    r_det_live = w6.create_nvfp4_amax_ring("cpu")
    snap_det = w6._w6_snap_bwd_ring_v1(r_det_live.detach())
    gc.collect()
    lr_det = w6._w6_resolve_live_ring_opt(snap_det)
    assert lr_det is not None and int(lr_det.data_ptr()) == int(r_det_live.data_ptr())

    # --- #1859-3: Cold 2-forward shared-ring single backward max-merges into `[:5]` ---
    r_2f = w6.create_nvfp4_amax_ring("cpu")
    e_f = torch.empty((0,), dtype=torch.float32)
    w6._nvfp4_single_load_bwd_snap_v1(
        torch.full((16, 64), 32.0), e_f, r_2f, 0, 1.5, 0, False, False, False, 0, True, False, False
    )
    v32 = int(r_2f[0, 4].item())
    assert v32 > 0
    w6._nvfp4_single_load_bwd_snap_v1(
        torch.full((16, 64), 1.0), e_f, r_2f, 0, 1.5, 0, False, False, False, 0, True, False, False
    )
    assert int(r_2f[0, 4].item()) == v32

    r_bhld = w7.create_nvfp4_qkv_amax_ring("cpu")
    w7._wave7_nvfp4_bhld_quant_delayed_v1(torch.full((1, 2, 8, 64), 32.0), r_bhld, 0, 1.5, False, True, False, False)
    vb32 = int(r_bhld[0, 4].item())
    # Simulate cold snapshot from sibling forward #2 (`slot 4 == 0` in `ring_snap`, `live_ring` already seeded!)
    w7._impl_wave7_nvfp4_bhld_quant_delayed_core(
        torch.full((1, 2, 8, 64), 1.0), torch.zeros_like(r_bhld), r_bhld, 0, 1.5, False, True, False, False
    )
    assert int(r_bhld[0, 4].item()) == vb32

    # --- #1859-4 & #1860-4a,4b: Mixed active/inactive shared inference rings, custom ring shapes, & CPU rotate seed ---
    class _MixedCoOwners(torch.nn.Module):
        def __init__(self, first_active: bool) -> None:
            super().__init__()
            self.b1 = torch.nn.Module()
            self.b2 = torch.nn.Module()
            self.b1._wave7_q1_qkv_allowed = True  # type: ignore[attr-defined]
            self.b2._wave7_q1_qkv_allowed = True  # type: ignore[attr-defined]
            self.b1.nvfp4_qkv_active = first_active  # type: ignore[attr-defined]
            self.b2.nvfp4_qkv_active = not first_active  # type: ignore[attr-defined]
            self.m1 = w6.Wave6NVFP4ReLU2MLP(64, 128)
            self.m2 = w6.Wave6NVFP4ReLU2MLP(64, 128)
            self.m1.nvfp4_active = first_active
            self.m2.nvfp4_active = not first_active
            with torch.inference_mode():
                q_inf = torch.zeros((16, 6), dtype=torch.int32)
                s_inf = torch.zeros((2, 6), dtype=torch.int32)
                m_inf = torch.zeros((12, 6), dtype=torch.int32)
            self.b1.register_buffer("_wave7_qkv_amax_ring", q_inf, persistent=False)
            self.b2.register_buffer("_wave7_qkv_amax_ring", q_inf, persistent=False)
            self.b1.register_buffer("_wave7_salience_wq_amax_ring", s_inf, persistent=False)
            self.b2.register_buffer("_wave7_salience_wq_amax_ring", s_inf, persistent=False)
            self.m1.register_buffer("_nvfp4_wave6_amax_ring", m_inf, persistent=False)
            self.m2.register_buffer("_nvfp4_wave6_amax_ring", m_inf, persistent=False)

    for fa in (False, True):
        mc = _MixedCoOwners(fa)
        w7.set_all_nvfp4_enabled(mc, True)
        assert not mc.b1._wave7_qkv_amax_ring.is_inference()
        assert mc.b1._wave7_qkv_amax_ring is mc.b2._wave7_qkv_amax_ring
        assert tuple(mc.b1._wave7_salience_wq_amax_ring.shape) == (2, 6)
        assert not mc.b1._wave7_salience_wq_amax_ring.is_inference()
        assert mc.b1._wave7_salience_wq_amax_ring is mc.b2._wave7_salience_wq_amax_ring
        assert tuple(mc.m1._nvfp4_wave6_amax_ring.shape) == (12, 6)
        assert not mc.m1._nvfp4_wave6_amax_ring.is_inference()
        assert mc.m1._nvfp4_wave6_amax_ring is mc.m2._nvfp4_wave6_amax_ring

    mc2 = _MixedCoOwners(True)
    w6.reset_nvfp4_amax_rings(mc2)
    assert tuple(mc2.m1._nvfp4_wave6_amax_ring.shape) == (12, 6)
    w7.reset_wave7_amax_rings(mc2)
    assert tuple(mc2.b1._wave7_salience_wq_amax_ring.shape) == (2, 6)

    for ns_rot in (3, 6, 8):
        r_rot = torch.zeros((ns_rot, 6), dtype=torch.int32)
        sb_rot = torch.tensor([7], dtype=torch.int32)
        w6._nvfp4_rotate_amax_ring_and_seed_v1(r_rot, sb_rot)
        assert int(sb_rot[0].item()) != 7

    # --- #1860-1a, 1b, 1c: Compiled seed_pkt calibration, unmapped bwd_snap immutability, & opcheck under hooks ---
    r_op = w6.create_nvfp4_amax_ring("cpu")
    w6._w6_register_live_ring(r_op)
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t.clone(), lambda t: t):
        torch.library.opcheck(
            w6._w6_snap_bwd_ring_v1, (r_op,), test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic")
        )
    torch.library.opcheck(
        w6._w6_bind_seed_pkt_v1,
        (torch.zeros((4,), dtype=torch.int32), torch.zeros((4,), dtype=torch.int32)),
        test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic"),
    )

    @torch.compile(backend="aot_eager", fullgraph=True)
    def _c_sl_pkt(x_in: torch.Tensor, r_in: torch.Tensor, pkt_in: torch.Tensor) -> torch.Tensor:
        return w6._nvfp4_single_load_delayed_v1(
            x_in, torch.empty((0,)), r_in, 0, 1.5, 0, False, True, False, 0, True, False, False, seed_pkt=pkt_in
        )[4]

    r_cpkt = w6.create_nvfp4_amax_ring("cpu")
    _ = _c_sl_pkt(torch.full((16, 64), 6.0), r_cpkt, torch.tensor([123, 0, 0, 0], dtype=torch.int32))
    assert int(r_cpkt[0, 4].item()) != 0

    @torch.compile(backend="aot_eager", fullgraph=True)
    def _c_b3_pkt(x_in: torch.Tensor, r_in: torch.Tensor, pkt_in: torch.Tensor) -> torch.Tensor:
        return w7._wave7_nvfp4_batched3_delayed_v1(
            x_in, x_in, x_in, r_in, 0, 1.25, 0, False, True, False, 0, True, False, False, seed_pkt=pkt_in
        )[4]

    r_b3pkt = w7.create_nvfp4_qkv_amax_ring("cpu")
    r_b3pkt[0, :5] = 1065353216
    w6._mark_ring_site_seeded(r_b3pkt, 0)
    _ = _c_b3_pkt(torch.full((128, 64), 12.0), r_b3pkt, torch.tensor([321, 0, 0, 0], dtype=torch.int32))
    assert int(r_b3pkt[0, 5].item()) != 0

    @torch.compile(backend="aot_eager", fullgraph=True)
    def _c_unmapped_bwd(x16: torch.Tensor, x128: torch.Tensor, rb_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s1 = w6._nvfp4_single_load_bwd_snap_v1(
            x16, torch.empty((0,)), rb_in, 0, 1.5, 0, False, False, False, 0, True, False, False
        )[4]
        s2 = w7._wave7_nvfp4_batched3_bwd_snap_v1(
            x128, x128, x128, rb_in, 0, 1.5, 1, False, False, False, 0, True, False, False
        )[4]
        return s1, s2

    rb_ro = torch.zeros((16, 6), dtype=torch.int32)
    _ = _c_unmapped_bwd(torch.full((16, 64), 8.0), torch.full((16, 128), 8.0), rb_ro)
    assert int(rb_ro.abs().sum().item()) == 0

    # --- #1860-2a, 2b: `nvfp4_mlp` un-enclosed SAC Python draw + nested SAC in ONE checkpoint frame ---
    c_no = {"k": 0}
    op_m3 = torch.ops.gb300_lab.nvfp4_quant_dual_auto_sr_v1.default
    op_w6 = torch.ops.gb300_lab.nvfp4_single_load_dual_v1.default

    def _pol_m3(ctx_s, op, *a, **kw):
        if op in (op_m3, op_w6):
            c_no["k"] += 1
            return CheckpointPolicy.MUST_SAVE if (c_no["k"] % 2 == 1) else CheckpointPolicy.MUST_RECOMPUTE
        return CheckpointPolicy.PREFER_RECOMPUTE

    seen_m3_py: list[int] = []

    def _m3_op_then_py(z: torch.Tensor) -> torch.Tensor:
        e0 = torch.empty((0,), dtype=torch.float32)
        qr, sr, _, _, sgr = nv4m._nvfp4_quant_dual_auto_sr_v1(z.detach(), e0, 0, False, True, True, False, False, False)
        py_s, _ = nv4m._ckpt_draw_or_replay_sr(True, "cpu", False, lambda: 987654321)
        seen_m3_py.append(int(py_s))
        dq = nv4m.dequantize_nvfp4_reference(qr, sr, sgr, use_rht=False)[:64, :64]
        return (z * z) * 2.0 + dq.detach()

    c_no["k"] = 0
    z_m3 = torch.randn(64, 64, requires_grad=True)
    ckpt_fn(
        _m3_op_then_py, z_m3, use_reentrant=False, context_fn=lambda: create_selective_checkpoint_contexts(_pol_m3)
    ).sum().backward()
    assert seen_m3_py == [987654321, 987654321], f"Bad m3 py draw: {seen_m3_py}"

    # Nested SAC inside ONE checkpoint frame: outer `MUST_RECOMPUTE`, inner saves `#0` and recomputes `#1`
    def _nested_single_frame_ctx():
        o_f, o_r = create_selective_checkpoint_contexts(lambda c, op, *a, **k: CheckpointPolicy.MUST_RECOMPUTE)
        i_f, i_r = create_selective_checkpoint_contexts(_pol_m3)

        @contextlib.contextmanager
        def _cm(ca, cb):
            with contextlib.ExitStack() as st:
                st.enter_context(ca)
                st.enter_context(cb)
                yield

        return _cm(o_f, i_f), _cm(o_r, i_r)

    seen_w6_1: list[torch.Tensor] = []
    seen_m3_1: list[torch.Tensor] = []

    def _fn_1frame_nested(z: torch.Tensor) -> torch.Tensor:
        e0 = torch.empty((0,), dtype=torch.float32)
        _ = w6._nvfp4_single_load_dual_v1(z.detach(), e0, 0, False, True, 0, True, False, False, True)
        q1_w, sr1_w, _, _, sg1_w = w6._nvfp4_single_load_dual_v1((z * 3.0).detach(), e0, 0, False, True, 0, True, False, False, True)
        seen_w6_1.append(q1_w.view(torch.uint8).clone())
        _ = nv4m._nvfp4_quant_dual_auto_sr_v1(z.detach(), e0, 0, False, True, True, False, False, False)
        q1_m, _, _, _, _ = nv4m._nvfp4_quant_dual_auto_sr_v1((z * 5.0).detach(), e0, 0, False, True, True, False, False, False)
        seen_m3_1.append(q1_m.view(torch.uint8).clone())
        dq = w6.dequantize_nvfp4_reference(q1_w, sr1_w, sg1_w, use_rht=False)[:64, :64]
        return (z * z) + dq.detach()

    c_no["k"] = 0
    z_nf = torch.randn(64, 64, requires_grad=True)
    ckpt_fn(_fn_1frame_nested, z_nf, use_reentrant=False, context_fn=_nested_single_frame_ctx).sum().backward()
    assert len(seen_w6_1) == 2 and torch.equal(seen_w6_1[0], seen_w6_1[1])
    assert len(seen_m3_1) == 2 and torch.equal(seen_m3_1[0], seen_m3_1[1])

    # --- #1860-3: Non-mult-16 `w2` (`10`, `24`) backward when `need_dh=False, need_dw2=True` ---
    for w2_rows in (10, 24):
        for del_on in (False, True):
            for rht_on in (False, True):
                x_nm = torch.randn(16, 64, requires_grad=False)
                r_nm = torch.randn(16, 64, requires_grad=False)
                nw_nm = torch.ones(64, requires_grad=False)
                w1_nm = torch.randn(128, 64, requires_grad=False)
                w2_nm1 = torch.randn(w2_rows, 128, requires_grad=True)
                ring_nm1 = w6.create_nvfp4_amax_ring("cpu") if del_on else None
                _, out_nm1 = w6.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(
                    x_nm, r_nm, nw_nm, w1_nm, w2_nm1, amax_ring=ring_nm1, use_rht=rht_on, use_delayed_amax=del_on
                )
                out_nm1.sum().backward()
                assert w2_nm1.grad is not None and tuple(w2_nm1.grad.shape) == (w2_rows, 128)

                w2_nm2 = torch.randn(w2_rows, 128, requires_grad=True)
                ring_nm2 = w6.create_nvfp4_amax_ring("cpu") if del_on else None
                out_nm2 = w6.nvfp4_relu2_mlp_wave6(
                    x_nm, w1_nm, w2_nm2, amax_ring=ring_nm2, use_rht=rht_on, use_delayed_amax=del_on
                )
                out_nm2.sum().backward()
                assert w2_nm2.grad is not None and tuple(w2_nm2.grad.shape) == (w2_rows, 128)

    # --- #1859-5a,5b,5c & #1860-5a,5b,5c: Shallow copy, DP replica GC/re-patch lineage, last-blk MLP, & pair override ---
    from second_opt.vos.fp8_linear import FP8Config, FP8Linear

    class _MiniNet3(torch.nn.Module):
        def __init__(self, custom_last: bool = False) -> None:
            super().__init__()
            cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=1)
            b0 = VOSHybridBlock(d_model=128, d_ff=256, kind="H", l_cache=(2, 4, 4), mlp_type="relu2", head_dim=64, drop_path=0.0)
            b1 = VOSHybridBlock(d_model=128, d_ff=256, kind="G", l_cache=(2, 4, 4), mlp_type="relu2", head_dim=64, drop_path=0.0)
            if custom_last:
                class _CustomSubBlk(VOSHybridBlock):
                    pass
                b2: torch.nn.Module = _CustomSubBlk(d_model=128, d_ff=256, kind="A", l_cache=(2, 4, 4), mlp_type="relu2", head_dim=64, drop_path=0.0)
            else:
                b2 = VOSHybridBlock(d_model=128, d_ff=256, kind="A", l_cache=(2, 4, 4), mlp_type="relu2", head_dim=64, drop_path=0.0)
            self.blocks = torch.nn.ModuleList([b0, b1, b2])
            for b in self.blocks:
                for nm in ("wq", "wk", "wv", "wo"):
                    if hasattr(b.mixer, nm) and getattr(b.mixer, nm) is not None:
                        setattr(b.mixer, nm, FP8Linear.from_linear(getattr(b.mixer, nm), cfg))
                b.mlp.w1 = FP8Linear.from_linear(b.mlp.w1, cfg)
                b.mlp.w2 = FP8Linear.from_linear(b.mlp.w2, cfg)

    # #1859-5c: custom subclass at `blocks[-1]` gets 0 stray `_wave7_pre_gate_blk_state`
    net_c = _MiniNet3(custom_last=True)
    w7.patch_trunk_crossblock_l2_q1(net_c, mode="q1", nvfp4_skip_last_n=0, nvfp4_min_m=1)
    assert not hasattr(net_c.blocks[-1], "_wave7_pre_gate_blk_state")
    w7.unpatch_trunk_crossblock_l2_q1(net_c)

    # #1859-5a: `copy.copy(hy.wo)` rebinds `_W7Bound.obj` to `wo_copy`
    net_cp = _MiniNet3()
    w7.patch_trunk_crossblock_l2_q1(net_cp, mode="q1", nvfp4_skip_last_n=1, nvfp4_min_m=1)
    hy_wo = net_cp.blocks[0].mixer.wo
    with torch.no_grad():
        hy_wo.weight.copy_(torch.eye(128))
    wo_copy = copy.copy(hy_wo)
    wo_copy.weight = torch.nn.Parameter(torch.zeros(128, 128))
    assert wo_copy.forward.obj is wo_copy
    assert float(wo_copy(torch.ones(2, 128))[0, 0].item()) == 0.0
    w7.unpatch_trunk_crossblock_l2_q1(net_cp)

    # #1859-5b & #1860-5a: chained DP replica `rep1 -> rep2` with `del rep1; gc.collect()` + last-block gated MLP
    net_dp = _MiniNet3()
    nv4m.patch_vos_mlp_nvfp4(net_dp, skip_last_n_blocks=1, min_m=1)
    w6.patch_nvfp4_fused_relu2_wave6(net_dp)
    w7.patch_trunk_crossblock_l2_q1(net_dp, mode="q1", nvfp4_skip_last_n=0, nvfp4_min_m=1)
    rep1_b1 = net_dp.blocks[1]._replicate_for_data_parallel()
    rep2_b1 = rep1_b1._replicate_for_data_parallel()
    rep1_b2_mlp = net_dp.blocks[2].mlp._replicate_for_data_parallel()
    rep2_b2_mlp = rep1_b2_mlp._replicate_for_data_parallel()
    del rep1_b1, rep1_b2_mlp
    gc.collect()
    st_unp = w7.unpatch_trunk_crossblock_l2_q1(net_dp)
    assert st_unp["mlps_restored"] == 1
    assert not isinstance(rep2_b1, w7._Wave7BlockMixin)
    assert type(rep2_b2_mlp) in (VOSMLP, nv4m.NVFP4ReLU2MLP) and not hasattr(rep2_b2_mlp, "_wave7_orig_mlp_state")
    # Wave-6 chained `rep1 -> rep2` with `del rep1; gc.collect()`
    rep1_m0 = net_dp.blocks[0].mlp._replicate_for_data_parallel()
    rep2_m0 = rep1_m0._replicate_for_data_parallel()
    del rep1_m0
    gc.collect()
    w6.unpatch_nvfp4_fused_relu2_wave6(net_dp)
    assert type(rep2_m0) is nv4m.NVFP4ReLU2MLP

    # #1860-5b: `patch(rep1); rep2 = rep1._replicate_for_data_parallel(); unpatch(orig)` keeps `rep1` & `rep2` active!
    net_rr = _MiniNet3()
    nv4m.patch_vos_mlp_nvfp4(net_rr, skip_last_n_blocks=0, min_m=1)
    w6.patch_nvfp4_fused_relu2_wave6(net_rr)
    r1_w6 = net_rr.blocks[0].mlp._replicate_for_data_parallel()
    w6.patch_nvfp4_fused_relu2_wave6(r1_w6)
    r2_w6 = r1_w6._replicate_for_data_parallel()
    w6.unpatch_nvfp4_fused_relu2_wave6(net_rr)
    assert type(r1_w6) is w6.Wave6NVFP4ReLU2MLP and type(r2_w6) is w6.Wave6NVFP4ReLU2MLP
    w6.unpatch_nvfp4_fused_relu2_wave6(r1_w6)
    assert type(r1_w6) is nv4m.NVFP4ReLU2MLP and type(r2_w6) is nv4m.NVFP4ReLU2MLP

    net_rr7 = _MiniNet3()
    w7.patch_trunk_crossblock_l2_q1(net_rr7, mode="q1", nvfp4_skip_last_n=1, nvfp4_min_m=1)
    r1_b1 = net_rr7.blocks[1]._replicate_for_data_parallel()
    w7.patch_trunk_crossblock_l2_q1(r1_b1, mode="l2")
    r2_b1 = r1_b1._replicate_for_data_parallel()
    w7.unpatch_trunk_crossblock_l2_q1(net_rr7)
    assert isinstance(r1_b1, w7._Wave7BlockMixin) and isinstance(r2_b1, w7._Wave7BlockMixin)
    w7.unpatch_trunk_crossblock_l2_q1(r1_b1)
    assert type(r1_b1) is VOSHybridBlock and type(r2_b1) is VOSHybridBlock

    # #1860-5c: Wave-7 `_apply_norm2_mlp_pair` instance override honored by `forward_5d_pending` & `forward_flat_registers_pending`
    net_ov = _MiniNet3()
    w7.patch_trunk_crossblock_l2_q1(net_ov, mode="l2")
    blk_g = net_ov.blocks[1]
    called_ov: list[str] = []
    orig_pair = blk_g._apply_norm2_mlp_pair
    blk_g._apply_norm2_mlp_pair = lambda xb, md, dp_v: (called_ov.append("hit") or orig_pair(xb, md, dp_v))  # type: ignore[method-assign]
    _ = blk_g.forward_5d_pending(torch.randn(1, 1, 4, 4, 128), torch.randn(1, 1, 4, 4, 128), defer_output_residual=True)
    _ = blk_g.forward_flat_registers_pending(
        torch.randn(1, 18, 128), torch.randn(1, 18, 128), grid_thw=(1, 4, 4), n_prefix_tokens=2, defer_output_residual=True
    )
    assert called_ov == ["hit", "hit"], f"Expected 2 hits, got {called_ov}"
    w7.unpatch_trunk_crossblock_l2_q1(net_ov)

    # 8. Proactive #1872-1a, 1b, 1c (nested SAC inner MUST_SAVE -> outer MUST_RECOMPUTE + ParentOp->ChildOp + inner plain ckpt)
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts
    if not hasattr(torch.ops, "gb300_test_sac1872"):
        w6_sac_log: list[tuple[bool, int]] = []
        m3_sac_log: list[int] = []

        @torch.library.custom_op("gb300_test_sac1872::leaf_w6", mutates_args=())
        def _leaf_w6(x: torch.Tensor) -> torch.Tensor:
            rep, s = w6._w6_ckpt_fifo_step(lambda: w6._next_wave6_sr_seed() & 0x7FFFFFFF, queue_tag="sac1872")
            w6_sac_log.append((bool(rep), int(s)))
            return x.clone()

        @_leaf_w6.register_fake
        def _(x: torch.Tensor) -> torch.Tensor:
            return torch.empty_like(x)

        torch.library.register_autograd("gb300_test_sac1872::leaf_w6", lambda ctx, g: g)

        @torch.library.custom_op("gb300_test_sac1872::parent_w6", mutates_args=())
        def _parent_w6(x: torch.Tensor) -> torch.Tensor:
            y = torch.ops.gb300_test_sac1872.leaf_w6.default(x)
            rep, s = w6._w6_ckpt_fifo_step(lambda: w6._next_wave6_sr_seed() & 0x7FFFFFFF, queue_tag="sac1872")
            w6_sac_log.append((bool(rep), int(s)))
            return y + 1.0

        @_parent_w6.register_fake
        def _(x: torch.Tensor) -> torch.Tensor:
            return torch.empty_like(x)

        torch.library.register_autograd("gb300_test_sac1872::parent_w6", lambda ctx, g: g)

        @torch.library.custom_op("gb300_test_sac1872::leaf_m3", mutates_args=())
        def _leaf_m3(x: torch.Tensor) -> torch.Tensor:
            s, _ = nv4m._ckpt_draw_or_replay_sr(True, x.device, False)
            m3_sac_log.append(int(s))
            return x.clone()

        @_leaf_m3.register_fake
        def _(x: torch.Tensor) -> torch.Tensor:
            return torch.empty_like(x)

        torch.library.register_autograd("gb300_test_sac1872::leaf_m3", lambda ctx, g: g)

        # #1872-1c (variant i): sequential inner MUST_SAVE -> outer MUST_RECOMPUTE on BOTH W6 and M3
        in_pair_w6 = create_selective_checkpoint_contexts(lambda _c, _op, *_a, **_k: CheckpointPolicy.MUST_SAVE)
        p_w6 = [0]

        def _fn_seq_w6(t: torch.Tensor) -> torch.Tensor:
            idx = p_w6[0]
            p_w6[0] += 1
            with (in_pair_w6[0] if idx == 0 else in_pair_w6[1]):
                u = torch.ops.gb300_test_sac1872.leaf_w6.default(t)
            v = torch.ops.gb300_test_sac1872.leaf_w6.default(u)
            return v * v

        x_s1 = torch.randn(4, requires_grad=True)
        out_s1 = checkpoint(
            _fn_seq_w6,
            x_s1,
            use_reentrant=False,
            context_fn=lambda: create_selective_checkpoint_contexts(
                lambda _c, _op, *_a, **_k: CheckpointPolicy.MUST_RECOMPUTE
            ),
        )
        out_s1.sum().backward()
        assert len(w6_sac_log) == 3
        assert w6_sac_log[0][0] is False and w6_sac_log[1][0] is False and w6_sac_log[2][0] is True
        assert w6_sac_log[2][1] == w6_sac_log[1][1] and w6_sac_log[2][1] != w6_sac_log[0][1]

        in_pair_m3 = create_selective_checkpoint_contexts(lambda _c, _op, *_a, **_k: CheckpointPolicy.MUST_SAVE)
        p_m3 = [0]

        def _fn_seq_m3(t: torch.Tensor) -> torch.Tensor:
            idx = p_m3[0]
            p_m3[0] += 1
            with (in_pair_m3[0] if idx == 0 else in_pair_m3[1]):
                u = torch.ops.gb300_test_sac1872.leaf_m3.default(t)
            v = torch.ops.gb300_test_sac1872.leaf_m3.default(u)
            return v * v

        x_s2 = torch.randn(4, requires_grad=True)
        out_s2 = checkpoint(
            _fn_seq_m3,
            x_s2,
            use_reentrant=False,
            context_fn=lambda: create_selective_checkpoint_contexts(
                lambda _c, _op, *_a, **_k: CheckpointPolicy.MUST_RECOMPUTE
            ),
        )
        out_s2.sum().backward()
        assert len(m3_sac_log) == 3 and m3_sac_log[2] == m3_sac_log[1] and m3_sac_log[2] != m3_sac_log[0]

        # #1872-1b & #1872-1c (variant ii): ParentOp (MUST_SAVE) -> ChildOp followed by standalone ChildOp (MUST_RECOMPUTE)
        w6_sac_log.clear()

        def _pol_parent_save(_c, op, *_a, **_k):
            if op == torch.ops.gb300_test_sac1872.parent_w6.default:
                return CheckpointPolicy.MUST_SAVE
            return CheckpointPolicy.MUST_RECOMPUTE

        def _fn_pc_w6(t: torch.Tensor) -> torch.Tensor:
            u = torch.ops.gb300_test_sac1872.parent_w6.default(t)
            v = torch.ops.gb300_test_sac1872.leaf_w6.default(u)
            return v * v

        x_s3 = torch.randn(4, requires_grad=True)
        out_s3 = checkpoint(
            _fn_pc_w6,
            x_s3,
            use_reentrant=False,
            context_fn=lambda: create_selective_checkpoint_contexts(_pol_parent_save),
        )
        out_s3.sum().backward()
        # Pass 1: child(0), parent(1), standalone child(2); Pass 2: parent cached -> standalone child replays (2)!
        assert len(w6_sac_log) == 4 and w6_sac_log[3] == (True, w6_sac_log[2][1])

    # 9. Proactive #1872-5a, 5b, 5c: shared storage across `base_r` & `base_r.detach()`, native seed eviction, & retryable failure
    net_5 = _MiniNet3()
    b_mid = VOSHybridBlock(d_model=128, d_ff=256, kind="G", l_cache=(2, 4, 4), mlp_type="relu2", head_dim=64, drop_path=0.0)
    for _nm5 in ("wq", "wk", "wv", "wo"):
        if hasattr(b_mid.mixer, _nm5) and getattr(b_mid.mixer, _nm5) is not None:
            setattr(b_mid.mixer, _nm5, FP8Linear.from_linear(getattr(b_mid.mixer, _nm5), FP8Config(enabled=True, recipe="mxfp8", min_m=1)))
    b_mid.mlp.w1 = FP8Linear.from_linear(b_mid.mlp.w1, FP8Config(enabled=True, recipe="mxfp8", min_m=1))
    b_mid.mlp.w2 = FP8Linear.from_linear(b_mid.mlp.w2, FP8Config(enabled=True, recipe="mxfp8", min_m=1))
    net_5.blocks.insert(2, b_mid)  # blocks[1] and blocks[2] are both interior (1..2 of 4) with q1_allowed=True!
    w7.patch_trunk_crossblock_l2_q1(net_5, mode="q1", nvfp4_skip_last_n=1, nvfp4_min_m=1)
    with torch.inference_mode():
        inf_base = torch.full((4, w6.NVFP4_RING_SLOTS), 7, dtype=torch.int32)
        inf_det = inf_base.detach()
    net_5.blocks[1]._wave7_qkv_amax_ring = inf_base  # type: ignore[attr-defined]
    net_5.blocks[2]._wave7_qkv_amax_ring = inf_det  # type: ignore[attr-defined]
    net_5.blocks[1].nvfp4_qkv_active = False  # type: ignore[attr-defined]
    net_5.blocks[2].nvfp4_qkv_active = True  # type: ignore[attr-defined]
    # Simulate a transient error during ring reset (#1872-5c): `blocks[1].nvfp4_qkv_active` must stay False and succeed on retry!
    orig_reset_fn = w7._reset_qkv_or_mlp_ring_on_mod

    def _boom_once(*a, **kw):
        raise RuntimeError("transient_reset_error")

    w7._reset_qkv_or_mlp_ring_on_mod = _boom_once  # type: ignore[assignment]
    try:
        try:
            w7.set_wave7_nvfp4_qkv_enabled(net_5, True)
            raise AssertionError("Expected transient_reset_error")
        except RuntimeError as e:
            assert "transient_reset_error" in str(e)
        assert net_5.blocks[1].nvfp4_qkv_active is False
    finally:
        w7._reset_qkv_or_mlp_ring_on_mod = orig_reset_fn  # type: ignore[assignment]

    w7.set_wave7_nvfp4_qkv_enabled(net_5, True)
    r_b0 = net_5.blocks[1]._wave7_qkv_amax_ring
    r_b1 = net_5.blocks[2]._wave7_qkv_amax_ring
    assert not r_b0.is_inference() and not r_b1.is_inference()
    assert r_b0.data_ptr() == r_b1.data_ptr(), "base_r and base_r.detach() must keep shared storage!"
    assert int(r_b0.abs().sum().item()) == 0
    w7.unpatch_trunk_crossblock_l2_q1(net_5)

    # 10. Proactive #1881-2a,2b, #1882-2c, #1883-4a, #1884-3b,4 closures
    # #1884-3b: Outer plain checkpoint + inner MUST_SAVE SAC on BOTH W6 and M3
    in_plain_w6 = create_selective_checkpoint_contexts(lambda _c, _op, *_a, **_k: CheckpointPolicy.MUST_SAVE)
    p_pw6 = [0]
    seen_pw6: list[tuple[bool, int]] = []

    @torch.library.custom_op("gb300_test_sac1872::plain_w6", mutates_args=())
    def _plain_w6(x: torch.Tensor) -> torch.Tensor:
        rep, s = w6._w6_ckpt_fifo_step(lambda: w6._next_wave6_sr_seed() & 0x7FFFFFFF, queue_tag="plain1884")
        seen_pw6.append((bool(rep), int(s)))
        return x.clone()

    @_plain_w6.register_fake
    def _(x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)

    torch.library.register_autograd("gb300_test_sac1872::plain_w6", lambda ctx, g: g)

    def _fn_plain_outer(t: torch.Tensor) -> torch.Tensor:
        idx = p_pw6[0]
        p_pw6[0] += 1
        with (in_plain_w6[0] if idx == 0 else in_plain_w6[1]):
            u = torch.ops.gb300_test_sac1872.plain_w6.default(t)
        v = torch.ops.gb300_test_sac1872.plain_w6.default(u)
        return v * v

    xp1 = torch.randn(4, requires_grad=True)
    checkpoint(_fn_plain_outer, xp1, use_reentrant=False).sum().backward()
    assert len(seen_pw6) == 3 and seen_pw6[2] == (True, seen_pw6[1][1]) and seen_pw6[2][1] != seen_pw6[0][1]

    # #1884-4: non-contiguous 2D `sr_seed_buf` (`bank.t()`) advances element (0, 0) in place!
    r_nc_seed = w6.create_nvfp4_amax_ring("cpu")
    bank = torch.tensor([[11, 22], [33, 44]], dtype=torch.int32)
    bank_t = bank.t()
    assert not bank_t.is_contiguous()
    w6._nvfp4_rotate_amax_ring_and_seed_v1(r_nc_seed, bank_t)
    assert int(bank_t[0, 0].item()) != 11 and int(bank_t[0, 1].item()) == 33 and int(bank_t[1, 0].item()) == 22

    # #1882-2c: non-contiguous `ring_bwd` unpacked by `saved_tensors_hooks`
    r_nc_bwd = w6.create_nvfp4_amax_ring("cpu")
    xa_nc = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
    ra_nc = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
    nw_nc = torch.ones(128, dtype=torch.float32, requires_grad=True)
    w1_nc = (torch.randn(256, 128, dtype=torch.float32) * 0.1).requires_grad_(True)
    w2_nc = (torch.randn(128, 256, dtype=torch.float32) * 0.1).requires_grad_(True)
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: t.t().contiguous().t() if (t.ndim == 2 and t.dtype == torch.int32) else t, lambda t: t
    ):
        xs_nc, ym_nc = w6.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(
            xa_nc, ra_nc, nw_nc, w1_nc, w2_nc, amax_ring=r_nc_bwd, use_bwd_sr=False
        )
        (xs_nc.float().sum() + ym_nc.float().sum()).backward()
    assert xa_nc.grad is not None and int(r_nc_bwd[w6.SITE_DY, 4].item()) > 0

    # #1883-4a: Cold 2-forward shared-ring single-backward (`gq1=1000, gq2=1`) must NOT lock `QKV_SITE_DQKV` to `gq2=1`!
    r7_2f = w7.create_nvfp4_qkv_amax_ring("cpu")
    wq_2f = (torch.randn(128, 128, dtype=torch.float32) * 0.1).requires_grad_(True)
    wk_2f = (torch.randn(128, 128, dtype=torch.float32) * 0.1).requires_grad_(True)
    wv_2f = (torch.randn(128, 128, dtype=torch.float32) * 0.1).requires_grad_(True)
    nw_2f = torch.ones(128, dtype=torch.float32, requires_grad=True)
    x_2f1 = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
    r_2f1 = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
    x_2f2 = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
    r_2f2 = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
    _, _, q1_2f, k1_2f, v1_2f = w7.fused_add_rmsnorm_shared_qkv_nvfp4(
        x_2f1, r_2f1, nw_2f, wq_2f, wk_2f, wv_2f, amax_ring=r7_2f, use_bwd_sr=False
    )
    _, _, q2_2f, k2_2f, v2_2f = w7.fused_add_rmsnorm_shared_qkv_nvfp4(
        x_2f2, r_2f2, nw_2f, wq_2f, wk_2f, wv_2f, amax_ring=r7_2f, use_bwd_sr=False
    )
    loss_2f = (q1_2f.float().sum() + k1_2f.float().sum() + v1_2f.float().sum()) * 1000.0 + (
        q2_2f.float().sum() + k2_2f.float().sum() + v2_2f.float().sum()
    )
    loss_2f.backward()
    dq_val = float(r7_2f[w7.QKV_SITE_DQKV, 4].view(torch.float32).item())
    w6._nvfp4_rotate_amax_ring_v1(r7_2f)
    dq_rot = float(r7_2f[w7.QKV_SITE_DQKV, 4].view(torch.float32).item())
    assert dq_val > 500.0 and dq_rot > 500.0, f"Expected >500.0 DQKV amax, got pre={dq_val}, rot={dq_rot}"

    # #1881-2a,2b: Subclass `__reduce_ex__` & `None` `__getstate__` preserved by `_w7_reduce_ex_mod`
    from second_opt.vos.fp8_linear import FP8Linear

    red_calls: list[int] = []

    class _CustomRedFP8Linear(FP8Linear):
        def __reduce_ex__(self, proto: int = 4):
            red_calls.append(int(proto))
            return super().__reduce_ex__(proto)

    class _NoneStateFP8Linear(FP8Linear):
        def __getstate__(self):
            return None

    clin = _CustomRedFP8Linear(128, 128, bias=False)
    w7._patch_fp8_linear_wo_override(clin)
    clin_cp = copy.copy(clin)
    assert len(red_calls) == 1 and clin_cp.forward.obj is clin_cp
    nlin = _NoneStateFP8Linear(128, 128, bias=False)
    w7._patch_fp8_linear_wo_override(nlin)
    nlin_cp = copy.copy(nlin)
    assert "__setstate__" not in nlin_cp.__dict__

    # #1886-1: Enclosing composite custom op `parent_op` entering inner `M_inner(MUST_SAVE)` for Call #0 then exiting for Call #1
    in_1886 = create_selective_checkpoint_contexts(lambda _c, _op, *_a, **_k: CheckpointPolicy.MUST_SAVE)
    seen_1886: list[tuple[bool, int]] = []

    @torch.library.custom_op("gb300_test_sac1872::child1886", mutates_args=())
    def _child1886(x: torch.Tensor) -> torch.Tensor:
        rep, s = w6._w6_ckpt_fifo_step(lambda: w6._next_wave6_sr_seed() & 0x7FFFFFFF, queue_tag="q1886")
        seen_1886.append((bool(rep), int(s)))
        return x.clone()

    @_child1886.register_fake
    def _(x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)

    torch.library.register_autograd("gb300_test_sac1872::child1886", lambda ctx, g: g)

    @torch.library.custom_op("gb300_test_sac1872::parent1886", mutates_args=())
    def _parent1886(x: torch.Tensor, p_idx: int) -> torch.Tensor:
        with (in_1886[0] if p_idx == 0 else in_1886[1]):
            u = torch.ops.gb300_test_sac1872.child1886.default(x)
        v = torch.ops.gb300_test_sac1872.child1886.default(u)
        return v + 1.0

    @_parent1886.register_fake
    def _(x: torch.Tensor, p_idx: int) -> torch.Tensor:
        return torch.empty_like(x)

    torch.library.register_autograd("gb300_test_sac1872::parent1886", lambda ctx, g: (g, None))

    p_1886 = [0]

    def _fn_1886(t: torch.Tensor) -> torch.Tensor:
        idx = p_1886[0]
        p_1886[0] += 1
        return torch.ops.gb300_test_sac1872.parent1886.default(t, idx) * t

    x_1886 = torch.randn(4, requires_grad=True)
    checkpoint(
        _fn_1886,
        x_1886,
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(
            lambda _c, _op, *_a, **_k: CheckpointPolicy.MUST_RECOMPUTE
        ),
    ).sum().backward()
    assert len(seen_1886) == 3 and seen_1886[2] == (True, seen_1886[1][1]) and seen_1886[2][1] != seen_1886[0][1]


def test_cpu_v7_1904_1905_closures() -> None:
    """Verify 100% of `#1904` (`1a, 1b, 2a, 2b, 2c, 3x8, 4, 5`) + `#1905` (`1x4, 2a..2d, 3, 4, 5, P2-1, P2-2`) + `#1897-1`."""
    import copy
    import functools
    import gc
    import pickle
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts
    from second_opt.vos.fp8_linear import FP8Config, FP8Linear
    from second_opt.vos.models import VOSHybridBlock

    import gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2 as w6
    import gb300_speedup_lab.fp8_trunk.nvfp4_mlp as nv4m
    import gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock as w7

    def _make_tiny_trunk(n_layers: int = 4) -> torch.nn.Module:
        class _TinyTrunk(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                blks = []
                for _ in range(n_layers):
                    b = VOSHybridBlock(
                        d_model=128, d_ff=256, kind="G", l_cache=(2, 4, 4), mlp_type="relu2", head_dim=64, drop_path=0.0
                    )
                    for nm in ("wq", "wk", "wv", "wo"):
                        if hasattr(b.mixer, nm) and getattr(b.mixer, nm) is not None:
                            setattr(
                                b.mixer,
                                nm,
                                FP8Linear.from_linear(getattr(b.mixer, nm), FP8Config(enabled=True, recipe="mxfp8", min_m=1)),
                            )
                    b.mlp.w1 = FP8Linear.from_linear(b.mlp.w1, FP8Config(enabled=True, recipe="mxfp8", min_m=1))
                    b.mlp.w2 = FP8Linear.from_linear(b.mlp.w2, FP8Config(enabled=True, recipe="mxfp8", min_m=1))
                    blks.append(b)
                self.blocks = torch.nn.ModuleList(blks)

        return _TinyTrunk()

    # --- 1. #1904-1a, 1b & #1905-3: DP replica pickle, copy/deepcopy decoupling, & custom ring assignment ---
    net_dp = _make_tiny_trunk(n_layers=4)
    nv4m.patch_vos_mlp_nvfp4(net_dp, min_m=1)
    w6.patch_nvfp4_fused_relu2_wave6(net_dp)
    w7.patch_trunk_crossblock_l2_q1(net_dp, mode="q1", nvfp4_min_m=1)

    w6_orig = net_dp.blocks[0].mlp
    w6_rep = w6_orig._replicate_for_data_parallel()
    b1_orig = net_dp.blocks[1]
    b1_rep = b1_orig._replicate_for_data_parallel()
    wo_orig = net_dp.blocks[1].mixer.wo
    wo_rep = wo_orig._replicate_for_data_parallel()

    # #1904-1a: pickle.dumps succeeds on all 3 DP replica types
    for r_obj in (w6_rep, b1_rep, wo_rep):
        rt_obj = pickle.loads(pickle.dumps(r_obj))
        assert type(rt_obj) is type(r_obj)

    # #1905-3: copy.copy(rep) & copy.deepcopy(rep) do NOT clone subsequent ring assignments
    for copy_fn in (copy.copy, copy.deepcopy):
        w6_cp = copy_fn(w6_rep)
        custom_r6 = w6.create_nvfp4_amax_ring("cpu")
        w6_cp._nvfp4_wave6_amax_ring = custom_r6
        assert w6_cp._nvfp4_wave6_amax_ring is custom_r6
        b1_cp = copy_fn(b1_rep)
        custom_r7 = w7.create_nvfp4_qkv_amax_ring("cpu")
        b1_cp._wave7_qkv_amax_ring = custom_r7
        assert b1_cp._wave7_qkv_amax_ring is custom_r7

    # #1904-1b: copy/deepcopy of replica -> _replicate_for_data_parallel() does NOT link to orig
    w6_cp_src = copy.copy(w6_rep)
    w6_cp_rep2 = w6_cp_src._replicate_for_data_parallel()
    w6_dc_src = copy.deepcopy(w6_rep)
    w6_dc_rep2 = w6_dc_src._replicate_for_data_parallel()
    b1_cp_src = copy.copy(b1_rep)
    b1_cp_rep2 = b1_cp_src._replicate_for_data_parallel()
    b1_dc_src = copy.deepcopy(b1_rep)
    b1_dc_rep2 = b1_dc_src._replicate_for_data_parallel()

    w7.unpatch_trunk_crossblock_l2_q1(net_dp)
    w6.unpatch_nvfp4_fused_relu2_wave6(net_dp)
    assert isinstance(w6_cp_rep2, w6.Wave6NVFP4ReLU2MLP) and isinstance(w6_dc_rep2, w6.Wave6NVFP4ReLU2MLP)
    assert isinstance(b1_cp_rep2, w7._Wave7BlockMixin) and isinstance(b1_dc_rep2, w7._Wave7BlockMixin)

    # --- 2. #1904-2a,2b,2c & #1905-2a,2b,2c,2d: Shared-storage slices, 3D slabs, shifted views, seed slab, unpatch ---
    slab16 = torch.zeros((16, w6.NVFP4_RING_SLOTS), dtype=torch.int32)
    r0_s, r1_s = slab16[:8], slab16[8:]
    w6.mark_nvfp4_amax_ring_seeded(r0_s, 0x1)
    w6.mark_nvfp4_amax_ring_seeded(r1_s, 0x1)
    assert w6._RING_SEEDED_MASK[w6._ring_key(slab16)] == ((1 << 8) | 1)
    w6.reset_nvfp4_amax_ring(r1_s)
    assert w6._RING_SEEDED_MASK[w6._ring_key(slab16)] == 0x1  # #1904-2a

    # #1904-2c: detached row slice preserves off == 8
    _, det_off = w6._resolve_base_ring_and_offset(slab16[8:].detach())
    assert det_off == 8

    # #1905-2a: _w6_clone_dp_ring_buf shifts & masks slice bits accurately
    slab_dp = torch.zeros((16, w6.NVFP4_RING_SLOTS), dtype=torch.int32)
    w6.mark_nvfp4_amax_ring_seeded(slab_dp[:8], 0xFF)
    cl_unseeded = w6._w6_clone_dp_ring_buf(slab_dp[8:])
    assert w6._RING_SEEDED_MASK.get(w6._ring_key(cl_unseeded), 0) == 0
    w6.reset_nvfp4_amax_ring(slab_dp[:8])
    w6.mark_nvfp4_amax_ring_seeded(slab_dp[8:], 0xFF)
    cl_seeded = w6._w6_clone_dp_ring_buf(slab_dp[8:])
    assert w6._RING_SEEDED_MASK.get(w6._ring_key(cl_seeded), 0) == 0xFF

    # #1905-2b: disjoint seed-buffer slices get distinct handle IDs
    seed_slab = torch.tensor([111, 222], dtype=torch.int32)
    sid0 = w6._w6_register_live_seed_buf(seed_slab[0:1])
    sid1 = w6._w6_register_live_seed_buf(seed_slab[1:2])
    assert sid0 != sid1
    lb0 = w6._w6_lookup_live_seed_buf(sid0)
    lb1 = w6._w6_lookup_live_seed_buf(sid1)
    assert lb0 is not None and int(lb0.item()) == 111
    assert lb1 is not None and int(lb1.item()) == 222

    # #1905-2d: 3D slab & non-multiple-of-6 storage_offset views never collide
    slab3d = torch.zeros((2, 8, w6.NVFP4_RING_SLOTS), dtype=torch.int32)
    s3_0, s3_1 = slab3d[0], slab3d[1]
    w6.mark_nvfp4_amax_ring_seeded(s3_0, 0xFF)
    w6.mark_nvfp4_amax_ring_seeded(s3_1, 0x0)
    assert w6._RING_SEEDED_MASK[w6._ring_key(s3_0)] == 0xFF
    raw_100 = torch.zeros((105,), dtype=torch.int32)
    u0 = raw_100[1:49].view(8, 6)
    u1 = raw_100[49:97].view(8, 6)
    u2 = raw_100[2:50].view(8, 6)
    w6.mark_nvfp4_amax_ring_seeded(u0, 0xFF)
    w6.mark_nvfp4_amax_ring_seeded(u1, 0x0)
    assert (w6._RING_SEEDED_MASK[w6._ring_key(u0)] & 0xFF) == 0xFF
    raw2_100 = torch.zeros((105,), dtype=torch.int32)
    v0 = raw2_100[1:49].view(8, 6)
    v2 = raw2_100[50:98].view(8, 6)
    w6.mark_nvfp4_amax_ring_seeded(v0, 0xFF)
    w6.reset_nvfp4_amax_ring(v2)
    assert (w6._RING_SEEDED_MASK[w6._ring_key(v0)] & 0xFF) == 0xFF
    _ = u2

    # #1904-2b & #1905-2c: inference_mode shared QKV slab remap & partial single-block unpatch preserve sibling mask
    net_inf = _make_tiny_trunk(n_layers=4)
    w7.patch_trunk_crossblock_l2_q1(net_inf, mode="q1", nvfp4_min_m=1)
    with torch.inference_mode():
        qslab_inf = torch.zeros((32, w6.NVFP4_RING_SLOTS), dtype=torch.int32)
        qslab_inf[0, :5] = 1065353216
        qslab_inf[16, :5] = 1065353216
        r_inf_1 = qslab_inf[:16]
        r_inf_2 = qslab_inf[16:]
    b_i1, b_i2 = net_inf.blocks[1], net_inf.blocks[2]
    b_i1.register_buffer("_wave7_qkv_amax_ring", r_inf_1, persistent=False)
    b_i2.register_buffer("_wave7_qkv_amax_ring", r_inf_2, persistent=False)
    w6._RING_SEEDED_MASK[w6._ring_key(qslab_inf)] = (1 << 16) | 1
    b_i2.__dict__["_nvfp4_qkv_active"] = False
    w7.set_wave7_nvfp4_qkv_enabled(net_inf, True)
    new_b1_r = b_i1._wave7_qkv_amax_ring
    new_b2_r = b_i2._wave7_qkv_amax_ring
    nb_base, _ = w6._resolve_base_ring_and_offset(new_b1_r)
    assert not new_b1_r.is_inference() and not new_b2_r.is_inference()
    assert w6._RING_SEEDED_MASK.get(w6._ring_key(nb_base), 0) == 0x1  # #1904-2b
    assert new_b1_r._version == new_b2_r._version

    qslab_up = torch.zeros((32, w6.NVFP4_RING_SLOTS), dtype=torch.int32)
    b_i1.register_buffer("_wave7_qkv_amax_ring", qslab_up[:16], persistent=False)
    b_i2.register_buffer("_wave7_qkv_amax_ring", qslab_up[16:], persistent=False)
    w6.mark_nvfp4_amax_ring_seeded(qslab_up[:16], 0xFFFF)
    w6.mark_nvfp4_amax_ring_seeded(qslab_up[16:], 0xFFFF)
    w7.unpatch_trunk_crossblock_l2_q1(b_i1)
    assert w6._RING_SEEDED_MASK.get(w6._ring_key(qslab_up), 0) == 0xFFFF0000  # #1905-2c

    # --- 3. #1904-3 (8/8 nested ckpt), #1905-1 (4/4 reverse SAC->plain/reentrant), & #1897-1 (noop lag) ---
    if not hasattr(torch.ops.gb300_test_sac1904, "op_w6"):
        _st_1904: dict[str, Any] = {
            "log_w6": [],
            "log_m3": [],
            "ctr_w6": [100],
            "ctr_m3": [200],
        }
        w6._TEST_SAC1904_STATE = _st_1904  # type: ignore[attr-defined]

        def _draw_w6() -> int:
            _st_1904["ctr_w6"][0] += 1
            return int(_st_1904["ctr_w6"][0])

        def _draw_m3() -> int:
            _st_1904["ctr_m3"][0] += 1
            return int(_st_1904["ctr_m3"][0])

        @torch.library.custom_op("gb300_test_sac1904::op_w6", mutates_args=())
        def _op_w6(x: torch.Tensor) -> torch.Tensor:
            _, s = w6._w6_ckpt_fifo_step(_draw_w6, queue_tag="q1904")
            _st_1904["log_w6"].append(int(s))
            return x * 1.0 + 0.0

        @_op_w6.register_fake
        def _(x: torch.Tensor) -> torch.Tensor:
            return torch.empty_like(x)

        torch.library.register_autograd("gb300_test_sac1904::op_w6", lambda ctx, g: g)

        @torch.library.custom_op("gb300_test_sac1904::op_m3", mutates_args=())
        def _op_m3(x: torch.Tensor) -> torch.Tensor:
            s, _ = nv4m._ckpt_draw_or_replay_sr(True, "cpu", False, _draw_m3)
            _st_1904["log_m3"].append(int(s))
            return x * 1.0 + 0.0

        @_op_m3.register_fake
        def _(x: torch.Tensor) -> torch.Tensor:
            return torch.empty_like(x)

        torch.library.register_autograd("gb300_test_sac1904::op_m3", lambda ctx, g: g)

        @torch.library.custom_op("gb300_test_sac1904::cond_w6", mutates_args=())
        def _cond_w6(x: torch.Tensor, active: bool) -> torch.Tensor:
            if active:
                _, s = w6._w6_ckpt_fifo_step(_draw_w6, queue_tag="q1904_c")
                _st_1904["log_w6"].append(int(s))
            return x * 1.0 + 0.0

        @_cond_w6.register_fake
        def _(x: torch.Tensor, active: bool) -> torch.Tensor:
            return torch.empty_like(x)

        torch.library.register_autograd("gb300_test_sac1904::cond_w6", lambda ctx, g: (g, None))

        @torch.library.custom_op("gb300_test_sac1904::cond_m3", mutates_args=())
        def _cond_m3(x: torch.Tensor, active: bool) -> torch.Tensor:
            if active:
                s, _ = nv4m._ckpt_draw_or_replay_sr(True, "cpu", False, _draw_m3)
                _st_1904["log_m3"].append(int(s))
            return x * 1.0 + 0.0

        @_cond_m3.register_fake
        def _(x: torch.Tensor, active: bool) -> torch.Tensor:
            return torch.empty_like(x)

        torch.library.register_autograd("gb300_test_sac1904::cond_m3", lambda ctx, g: (g, None))

    st_1904 = w6._TEST_SAC1904_STATE  # type: ignore[attr-defined]
    log_w6 = st_1904["log_w6"]
    log_m3 = st_1904["log_m3"]
    ctr_w6 = st_1904["ctr_w6"]
    ctr_m3 = st_1904["ctr_m3"]
    sac1904_ran = 0

    for op_fn, log_ref, ctr_ref in (
        (torch.ops.gb300_test_sac1904.op_w6.default, log_w6, ctr_w6),
        (torch.ops.gb300_test_sac1904.op_m3.default, log_m3, ctr_m3),
    ):
        def _save0_recomp1_ctx():
            seen_c = [0]

            def _pol(_c, op, *_a, **_k):
                if op == op_fn:
                    k = seen_c[0]
                    seen_c[0] += 1
                    return CheckpointPolicy.MUST_SAVE if k == 0 else CheckpointPolicy.MUST_RECOMPUTE
                return CheckpointPolicy.PREFER_RECOMPUTE

            return create_selective_checkpoint_contexts(_pol)

        # #1904-3 Case A: Outer SAC(MUST_RECOMPUTE) -> inner plain -> manual M_in(MUST_SAVE) on #0
        log_ref.clear()
        ctr_ref[0] = 100
        x_t = torch.randn(4, requires_grad=True)
        in_pairs: dict[int, tuple[Any, Any]] = {}

        def _inner_manual(u: torch.Tensor) -> torch.Tensor:
            st_in = w6._get_ckpt_frame_stack()
            fid_in = id(st_in[-1][0]) if st_in else 0
            if not (st_in and st_in[-1][1]):
                pair = create_selective_checkpoint_contexts(lambda _c, _o, *_a, **_k: CheckpointPolicy.MUST_SAVE)
                in_pairs[fid_in] = pair
                cm = pair[0]
            else:
                cm = in_pairs[fid_in][1]
            with cm:
                u = op_fn(u)
            return op_fn(u) * u

        checkpoint(
            lambda z: checkpoint(_inner_manual, z, use_reentrant=False) * z,
            x_t,
            use_reentrant=False,
            context_fn=lambda: create_selective_checkpoint_contexts(
                lambda _c, _o, *_a, **_k: CheckpointPolicy.MUST_RECOMPUTE
            ),
        ).sum().backward()
        assert log_ref == [101, 102, 101, 102, 102], f"Case A mismatch: {log_ref}"

        # #1904-3 Case B: Outer plain -> inner SAC(SAVE #0, RECOMP #1)
        log_ref.clear()
        ctr_ref[0] = 100
        x_t = torch.randn(4, requires_grad=True)
        checkpoint(
            lambda z: checkpoint(
                lambda u: op_fn(op_fn(u)) * u, z, use_reentrant=False, context_fn=_save0_recomp1_ctx
            ) * z,
            x_t,
            use_reentrant=False,
        ).sum().backward()
        assert log_ref == [101, 102, 101, 102, 102], f"Case B mismatch: {log_ref}"

        # #1904-3 Case C: Outer SAC(MUST_RECOMPUTE) -> inner SAC(SAVE #0, RECOMP #1)
        log_ref.clear()
        ctr_ref[0] = 100
        x_t = torch.randn(4, requires_grad=True)
        checkpoint(
            lambda z: checkpoint(
                lambda u: op_fn(op_fn(u)) * u, z, use_reentrant=False, context_fn=_save0_recomp1_ctx
            ) * z,
            x_t,
            use_reentrant=False,
            context_fn=lambda: create_selective_checkpoint_contexts(
                lambda _c, _o, *_a, **_k: CheckpointPolicy.MUST_RECOMPUTE
            ),
        ).sum().backward()
        assert log_ref == [101, 102, 101, 102, 102], f"Case C mismatch: {log_ref}"

        # #1904-3 Case D: Outer plain -> inner SAC(SAVE #0, RECOMP #1) -> outer op #2
        log_ref.clear()
        ctr_ref[0] = 100
        x_t = torch.randn(4, requires_grad=True)
        checkpoint(
            lambda z: op_fn(
                checkpoint(lambda u: op_fn(op_fn(u)) * u, z, use_reentrant=False, context_fn=_save0_recomp1_ctx)
            ) * z,
            x_t,
            use_reentrant=False,
        ).sum().backward()
        assert log_ref == [101, 102, 103, 101, 102, 103, 102], f"Case D mismatch: {log_ref}"

        # #1905-1 Reverse SAC Guard Leak: Outer SAC(MUST_SAVE) -> inner plain (use_reentrant=False & True)
        for reentrant_flag in (False, True):
            # Variant i: standalone outer `with f_ctx:` wrapping `checkpoint(..., use_reentrant=reentrant_flag)`
            log_ref.clear()
            ctr_ref[0] = 500
            x_t = torch.randn(4, requires_grad=True)
            f_out_s, _ = create_selective_checkpoint_contexts(
                lambda _c, _o, *_a, **_k: CheckpointPolicy.MUST_SAVE
            )
            with f_out_s:
                y_rev = checkpoint(lambda u: op_fn(u) * u, x_t, use_reentrant=reentrant_flag)
            y_rev.sum().backward()
            assert log_ref == [501, 501], f"#1905-1 standalone reentrant={reentrant_flag}: {log_ref}"

            # Variant ii: outer `checkpoint(..., context_fn=MUST_SAVE)` wrapping inner `checkpoint(..., use_reentrant=reentrant_flag)`
            log_ref.clear()
            ctr_ref[0] = 600
            x_t = torch.randn(4, requires_grad=True)
            checkpoint(
                lambda z: checkpoint(lambda u: op_fn(u) * u, z, use_reentrant=reentrant_flag) * z,
                x_t,
                use_reentrant=False,
                context_fn=lambda: create_selective_checkpoint_contexts(
                    lambda _c, _o, *_a, **_k: CheckpointPolicy.MUST_SAVE
                ),
            ).sum().backward()
            assert log_ref == [601, 601], f"#1905-1 nested reentrant={reentrant_flag}: {log_ref}"

            # Variant iii (#1915-3): __slots__ WrapCM(MUST_SAVE) & outer plain -> manual `with M_out(MUST_SAVE):` -> inner plain
            class _SlotsWrapCM:
                __slots__ = ("_inner",)

                def __init__(self, inner_cm):
                    self._inner = inner_cm

                def __enter__(self):
                    return self._inner.__enter__()

                def __exit__(self, *exc):
                    return self._inner.__exit__(*exc)

            log_ref.clear()
            ctr_ref[0] = 650
            x_t = torch.randn(4, requires_grad=True)

            def _slots_wrap_ctx():
                fc, bc = create_selective_checkpoint_contexts(
                    lambda _c, _o, *_a, **_k: CheckpointPolicy.MUST_SAVE
                )
                return _SlotsWrapCM(fc), _SlotsWrapCM(bc)

            checkpoint(
                lambda z: checkpoint(lambda u: op_fn(u) * u, z, use_reentrant=reentrant_flag) * z,
                x_t,
                use_reentrant=False,
                context_fn=_slots_wrap_ctx,
            ).sum().backward()
            assert log_ref == [651, 651], f"#1915-3 SlotsWrapCM reentrant={reentrant_flag}: {log_ref}"

            log_ref.clear()
            ctr_ref[0] = 680
            x_t = torch.randn(4, requires_grad=True)
            man_pairs: dict[int, tuple[Any, Any]] = {}

            def _outer_man_save(z: torch.Tensor) -> torch.Tensor:
                st_m = w6._get_ckpt_frame_stack()
                fid_m = id(st_m[-1][0]) if st_m else 0
                if not (st_m and st_m[-1][1]):
                    pr = create_selective_checkpoint_contexts(
                        lambda _c, _o, *_a, **_k: CheckpointPolicy.MUST_SAVE
                    )
                    man_pairs[fid_m] = pr
                    cm_m = pr[0]
                else:
                    cm_m = man_pairs[fid_m][1]
                with cm_m:
                    return checkpoint(lambda u: op_fn(u) * u, z, use_reentrant=reentrant_flag) * z

            checkpoint(_outer_man_save, x_t, use_reentrant=False).sum().backward()
            assert log_ref == [681, 681], f"#1915-3 manual outer: {log_ref}"
        sac1904_ran += 1

    assert sac1904_ran == 2

    # #1897-1: Inner MUST_SAVE conditional no-op (`active=False`) sharing `sac_key` must not shift outer Pass-2 index
    for cond_fn, log_ref, ctr_ref in (
        (torch.ops.gb300_test_sac1904.cond_w6.default, log_w6, ctr_w6),
        (torch.ops.gb300_test_sac1904.cond_m3.default, log_m3, ctr_m3),
    ):
        log_ref.clear()
        ctr_ref[0] = 700
        in_cond_pair = create_selective_checkpoint_contexts(lambda _c, _o, *_a, **_k: CheckpointPolicy.MUST_SAVE)
        pass_c = [0]

        def _fn_cond_lag(z: torch.Tensor) -> torch.Tensor:
            p = pass_c[0]
            pass_c[0] += 1
            with (in_cond_pair[0] if p == 0 else in_cond_pair[1]):
                z = cond_fn(z, False)
            z = cond_fn(z, True)
            z = cond_fn(z, True)
            return z * z

        x_t = torch.randn(4, requires_grad=True)
        checkpoint(
            _fn_cond_lag,
            x_t,
            use_reentrant=False,
            context_fn=lambda: create_selective_checkpoint_contexts(
                lambda _c, _o, *_a, **_k: CheckpointPolicy.MUST_RECOMPUTE
            ),
        ).sum().backward()
        assert log_ref == [701, 702, 701, 702], f"#1897-1 lag mismatch: {log_ref}"

    # --- 4. #1904-4, #1905-4, & #1910-3a: Custom/inherited/partialmethod `__copy__` + foreign `__reduce_ex__` ---
    def _orig_sub_copy(self_l, tag_val: int = 77):
        cls_l = type(self_l)
        cp_l = cls_l.__new__(cls_l)
        cp_l.__dict__.update(self_l.__dict__)
        cp_l._parameters = dict(self_l._parameters)
        cp_l._buffers = dict(self_l._buffers)
        cp_l._modules = dict(self_l._modules)
        cp_l.copy_tag = tag_val
        return cp_l

    class _CustomCopyFP8Linear(FP8Linear):
        def __copy__(self):
            return _orig_sub_copy(self, 11)

    class _ChildCopyFP8Linear(_CustomCopyFP8Linear):
        def __copy__(self):
            cp = super().__copy__()
            cp.child_tag = 22
            return cp

    class _PartialCopyFP8Linear(FP8Linear):
        __copy__ = functools.partialmethod(_orig_sub_copy, tag_val=33)

    orig_cls_cp = _CustomCopyFP8Linear.__dict__["__copy__"]
    orig_pm_cp = _PartialCopyFP8Linear.__dict__["__copy__"]
    c_lin = _CustomCopyFP8Linear(128, 128, bias=False)
    ch_lin = _ChildCopyFP8Linear(128, 128, bias=False)
    pm_lin = _PartialCopyFP8Linear(128, 128, bias=False)
    w7._patch_fp8_linear_wo_override(c_lin)
    w7._patch_fp8_linear_wo_override(ch_lin)
    w7._patch_fp8_linear_wo_override(pm_lin)
    c_cp = copy.copy(c_lin)
    ch_cp = copy.copy(ch_lin)
    pm_cp = copy.copy(pm_lin)
    assert c_cp.forward.obj is c_cp and c_cp.copy_tag == 11
    c_rep = c_lin._replicate_for_data_parallel()
    c_rep_cp = copy.copy(c_rep)
    assert c_rep_cp.forward.obj is c_rep_cp and c_rep_cp.copy_tag == 11
    assert ch_cp.forward.obj is ch_cp and ch_cp.copy_tag == 11 and ch_cp.child_tag == 22
    assert pm_cp.forward.obj is pm_cp and pm_cp.copy_tag == 33
    for m_un in (c_lin, c_cp, c_rep, c_rep_cp, ch_lin, ch_cp, pm_lin, pm_cp):
        w7._w7_remove_dp_replicate(m_un)
    assert _CustomCopyFP8Linear.__dict__["__copy__"] is orig_cls_cp
    assert _PartialCopyFP8Linear.__dict__["__copy__"] is orig_pm_cp

    # #1905-4: Foreign `__reduce_ex__` installed after Wave-7 is NEVER clobbered when `orig_rx is not None`
    wo_fx = FP8Linear(128, 128, bias=False)
    orig_custom_rx = lambda proto=4: FP8Linear.__reduce_ex__(wo_fx, proto)  # noqa: E731
    foreign_rx = lambda proto=4: FP8Linear.__reduce_ex__(wo_fx, proto)  # noqa: E731
    wo_fx.__dict__["__reduce_ex__"] = orig_custom_rx
    w7._patch_fp8_linear_wo_override(wo_fx)
    wo_fx.__dict__["__reduce_ex__"] = foreign_rx
    w7._w7_remove_dp_replicate(wo_fx)
    assert wo_fx.__dict__["__reduce_ex__"] is foreign_rx

    # --- 5. #1904-5: `same_rot_ep` prevents pre-rotation cold backward from polluting post-rotation `[:5]` ---
    r7_rot = w7.create_nvfp4_qkv_amax_ring("cpu")
    wq_r = (torch.randn(128, 128, dtype=torch.float32) * 0.1).requires_grad_(True)
    wk_r = (torch.randn(128, 128, dtype=torch.float32) * 0.1).requires_grad_(True)
    wv_r = (torch.randn(128, 128, dtype=torch.float32) * 0.1).requires_grad_(True)
    nw_r = torch.ones(128, dtype=torch.float32, requires_grad=True)
    x_r1 = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
    res_r1 = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
    x_r2 = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
    res_r2 = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
    _, _, qr1, kr1, vr1 = w7.fused_add_rmsnorm_shared_qkv_nvfp4(
        x_r1, res_r1, nw_r, wq_r, wk_r, wv_r, amax_ring=r7_rot, use_bwd_sr=False
    )
    _, _, qr2, kr2, vr2 = w7.fused_add_rmsnorm_shared_qkv_nvfp4(
        x_r2, res_r2, nw_r, wq_r, wk_r, wv_r, amax_ring=r7_rot, use_bwd_sr=False
    )
    (qr2.float().sum() + kr2.float().sum() + vr2.float().sum()).backward()
    w6._nvfp4_rotate_amax_ring_v1(r7_rot)
    post_rot_s4 = float(r7_rot[w7.QKV_SITE_DQKV, 4].view(torch.float32).item())
    ((qr1.float().sum() + kr1.float().sum() + vr1.float().sum()) * 2000.0).backward()
    after_bwd1_s4 = float(r7_rot[w7.QKV_SITE_DQKV, 4].view(torch.float32).item())
    after_bwd1_s5 = float(r7_rot[w7.QKV_SITE_DQKV, 5].view(torch.float32).item())
    assert after_bwd1_s4 == post_rot_s4 and after_bwd1_s5 > 500.0

    # --- 6. #1905-5: Compiled `last_blk.mlp` (`OptimizedModule`) gated when `nvfp4_skip_last_n=0` ---
    net_c7 = _make_tiny_trunk(n_layers=4)
    net_c7.blocks[-1].mlp = torch.compile(net_c7.blocks[-1].mlp, backend="aot_eager")
    res_c7 = w7.patch_trunk_crossblock_l2_q1(net_c7, mode="q1", nvfp4_skip_last_n=0, nvfp4_min_m=1)
    assert res_c7["block7_mlp_gated"] == 1
    un_c7 = w7.unpatch_trunk_crossblock_l2_q1(net_c7)
    assert un_c7["mlps_restored"] == 1

    # --- 7. #1905 [P2-1] & [P2-2]: `_neg_view` inference ring materialization + standalone `w6_snap_bwd_ring_v1` ---
    with torch.inference_mode():
        inf_pos = torch.arange(1, 7, dtype=torch.int32).view(1, 6)
        inf_neg = torch._neg_view(inf_pos)
    mat_neg = w6._materialize_non_inference_ring_view(inf_neg, {}, [])
    assert not mat_neg.is_inference() and mat_neg.is_neg()
    assert torch.equal(mat_neg, torch.tensor([[-1, -2, -3, -4, -5, -6]], dtype=torch.int32))

    fresh_r = w6.create_nvfp4_amax_ring("cpu")
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t.clone(), lambda t: t):
        sn_f = w6._w6_snap_bwd_ring_v1(fresh_r)
        torch.library.opcheck(
            w6._w6_snap_bwd_ring_v1, (fresh_r,), test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic")
        )
    sn_clone = sn_f.clone()
    gc.collect()
    lr_f = w6._w6_resolve_live_ring_opt(sn_clone)
    assert lr_f is not None and int(lr_f.data_ptr()) == int(fresh_r.data_ptr())


_V8_GLOBAL_CMS: list[Any] = []


def test_cpu_v8_1926_1928_closures() -> None:
    """CPU & FakeTensor(`cuda:1`) regression suite for `#1926` (`1..4`), `#1928` (`1..4`), and `#1891`."""
    import contextlib
    import copy
    import pickle
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts
    from second_opt.vos.fp8_linear import FP8Linear
    import gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2 as w6
    import gb300_speedup_lab.fp8_trunk.nvfp4_mlp as nv4m
    import gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock as w7

    # --- 1. #1926-1 & #1928-1: Manual/anonymous/@contextmanager/ExitStack/global SAC + guarded `sac_lag` ---
    if not hasattr(torch.ops.gb300_test_sac1928, "op_w6"):
        _st_1928: dict[str, Any] = {"log_w6": [], "log_m3": [], "ctr_w6": [0], "ctr_m3": [0]}
        w6._TEST_SAC1928_STATE = _st_1928  # type: ignore[attr-defined]

        def _dw6() -> int:
            _st_1928["ctr_w6"][0] += 1
            return int(_st_1928["ctr_w6"][0])

        def _dm3() -> int:
            _st_1928["ctr_m3"][0] += 1
            return int(_st_1928["ctr_m3"][0])

        @torch.library.custom_op("gb300_test_sac1928::op_w6", mutates_args=())
        def _op_w6(x: torch.Tensor) -> torch.Tensor:
            _, s = w6._w6_ckpt_fifo_step(_dw6, queue_tag="q1928")
            _st_1928["log_w6"].append(int(s))
            return x * 1.0 + 0.0

        @_op_w6.register_fake
        def _(x: torch.Tensor) -> torch.Tensor:
            return torch.empty_like(x)

        torch.library.register_autograd("gb300_test_sac1928::op_w6", lambda ctx, g: g)

        @torch.library.custom_op("gb300_test_sac1928::op_m3", mutates_args=())
        def _op_m3(x: torch.Tensor) -> torch.Tensor:
            s, _ = nv4m._ckpt_draw_or_replay_sr(True, "cpu", False, _dm3)
            _st_1928["log_m3"].append(int(s))
            return x * 1.0 + 0.0

        @_op_m3.register_fake
        def _(x: torch.Tensor) -> torch.Tensor:
            return torch.empty_like(x)

        torch.library.register_autograd("gb300_test_sac1928::op_m3", lambda ctx, g: g)

        @torch.library.custom_op("gb300_test_sac1928::cond_w6", mutates_args=())
        def _cond_w6(x: torch.Tensor, active: bool) -> torch.Tensor:
            if active:
                _, s = w6._w6_ckpt_fifo_step(_dw6, queue_tag="q1928_c")
                _st_1928["log_w6"].append(int(s))
            return x * 1.0 + 0.0

        @_cond_w6.register_fake
        def _(x: torch.Tensor, active: bool) -> torch.Tensor:
            return torch.empty_like(x)

        torch.library.register_autograd("gb300_test_sac1928::cond_w6", lambda ctx, g: (g, None))

        @torch.library.custom_op("gb300_test_sac1928::cond_m3", mutates_args=())
        def _cond_m3(x: torch.Tensor, active: bool) -> torch.Tensor:
            if active:
                s, _ = nv4m._ckpt_draw_or_replay_sr(True, "cpu", False, _dm3)
                _st_1928["log_m3"].append(int(s))
            return x * 1.0 + 0.0

        @_cond_m3.register_fake
        def _(x: torch.Tensor, active: bool) -> torch.Tensor:
            return torch.empty_like(x)

        torch.library.register_autograd("gb300_test_sac1928::cond_m3", lambda ctx, g: (g, None))

    st_1928 = w6._TEST_SAC1928_STATE  # type: ignore[attr-defined]
    ran_1928 = 0
    for op_fn, cond_fn, log_ref, ctr_ref in (
        (
            torch.ops.gb300_test_sac1928.op_w6.default,
            torch.ops.gb300_test_sac1928.cond_w6.default,
            st_1928["log_w6"],
            st_1928["ctr_w6"],
        ),
        (
            torch.ops.gb300_test_sac1928.op_m3.default,
            torch.ops.gb300_test_sac1928.cond_m3.default,
            st_1928["log_m3"],
            st_1928["ctr_m3"],
        ),
    ):
        for re_flag in (False, True):
            # Anonymous `create_selective_checkpoint_contexts(...)[0]`
            log_ref.clear()
            ctr_ref[0] = 100
            x_t = torch.randn(4, requires_grad=True)
            with create_selective_checkpoint_contexts(lambda _c, _o, *_a, **_k: CheckpointPolicy.MUST_SAVE)[0]:
                y_t = checkpoint(lambda u: op_fn(u) * u, x_t, use_reentrant=re_flag)
            y_t.sum().backward()
            assert log_ref == [101, 101]

            # `@contextmanager` helper wrapping SAC mode
            @contextlib.contextmanager
            def _helper_save():
                fc, _ = create_selective_checkpoint_contexts(lambda _c, _o, *_a, **_k: CheckpointPolicy.MUST_SAVE)
                with fc:
                    yield

            log_ref.clear()
            ctr_ref[0] = 800
            x_t = torch.randn(4, requires_grad=True)
            with _helper_save():
                y_t = checkpoint(lambda u: op_fn(u) * u, x_t, use_reentrant=re_flag)
            y_t.sum().backward()
            assert log_ref == [801, 801]

            # `ExitStack` outer SAC mode
            log_ref.clear()
            ctr_ref[0] = 950
            x_t = torch.randn(4, requires_grad=True)
            with contextlib.ExitStack() as es:
                es.enter_context(
                    create_selective_checkpoint_contexts(lambda _c, _o, *_a, **_k: CheckpointPolicy.MUST_SAVE)[0]
                )
                y_t = checkpoint(lambda u: op_fn(u) * u, x_t, use_reentrant=re_flag)
            y_t.sum().backward()
            assert log_ref == [951, 951]

            # Global `_V8_GLOBAL_CMS` outer SAC with inner `with nullcontext():` reading `_V8_GLOBAL_CMS`
            _V8_GLOBAL_CMS.clear()
            _V8_GLOBAL_CMS.extend(
                create_selective_checkpoint_contexts(lambda _c, _o, *_a, **_k: CheckpointPolicy.MUST_SAVE)
            )
            log_ref.clear()
            ctr_ref[0] = 200
            x_t = torch.randn(4, requires_grad=True)

            def _inner_glob(u: torch.Tensor) -> torch.Tensor:
                with contextlib.nullcontext():
                    _ = _V8_GLOBAL_CMS
                    return op_fn(u) * u

            with _V8_GLOBAL_CMS[0]:
                y_t = checkpoint(_inner_glob, x_t, use_reentrant=re_flag)
            y_t.sum().backward()
            assert log_ref == [201, 201]

        # #1928-1: `sac_lag` skips `MUST_SAVE`-guarded `p1_idx=1` and lands strictly on `p1_idx=2, 3`
        log_ref.clear()
        ctr_ref[0] = 700
        in_p = create_selective_checkpoint_contexts(lambda _c, _o, *_a, **_k: CheckpointPolicy.MUST_SAVE)
        pc = [0]

        def _fn_cl(z: torch.Tensor) -> torch.Tensor:
            p = pc[0]
            pc[0] += 1
            with (in_p[0] if p == 0 else in_p[1]):
                z = cond_fn(z, False)
                z = cond_fn(z, True)
            z = cond_fn(z, True)
            z = cond_fn(z, True)
            return z * z

        x_t = torch.randn(4, requires_grad=True)
        checkpoint(
            _fn_cl,
            x_t,
            use_reentrant=False,
            context_fn=lambda: create_selective_checkpoint_contexts(
                lambda _c, _o, *_a, **_k: CheckpointPolicy.MUST_RECOMPUTE
            ),
        ).sum().backward()
        assert log_ref == [701, 702, 703, 702, 703], f"#1928-1 mismatch: {log_ref}"
        ran_1928 += 1
    assert ran_1928 == 2

    # --- 2. #1926-2, #1926-3, #1928-2a,2b, & #1928-3a,3b: `copy.copy`, unpatch, buffer-set, & foreign `_W7Bound` ---
    def _orig_sub_copy(self_l: Any, tag_val: int = 77) -> Any:
        cls_l = type(self_l)
        cp_l = cls_l.__new__(cls_l)
        cp_l.__dict__.update(self_l.__dict__)
        cp_l._parameters = dict(self_l._parameters)
        cp_l._buffers = dict(self_l._buffers)
        cp_l._modules = dict(self_l._modules)
        if "_non_persistent_buffers_set" in self_l.__dict__:
            cp_l._non_persistent_buffers_set = set(self_l._non_persistent_buffers_set)
        cp_l.copy_tag = tag_val
        return cp_l

    class _CCLin(FP8Linear):
        def __copy__(self):
            return _orig_sub_copy(self, 11)

    class _StaticCopyFP8(FP8Linear):
        @staticmethod
        def __copy__(obj):
            return _orig_sub_copy(obj, 101)

    class _ClassMethodCopyFP8(FP8Linear):
        @classmethod
        def __copy__(cls, obj):
            return _orig_sub_copy(obj, 202)

    class _DispCopyFP8(FP8Linear):
        pass

    orig_cclin_cp = _CCLin.__dict__["__copy__"]
    lin2 = _CCLin(128, 128, bias=False)
    w7._patch_fp8_linear_wo_override(lin2)
    w7_rep_fn = lin2._replicate_for_data_parallel
    lin2._replicate_for_data_parallel = lambda: w7_rep_fn()
    w7._w7_remove_dp_replicate(lin2)
    assert "_wave7_dp_hooked" not in lin2.__dict__
    assert "__reduce_ex__" not in lin2.__dict__
    assert _CCLin.__dict__["__copy__"] is orig_cclin_cp
    assert id(lin2._replicate_for_data_parallel()) not in w7._W7_DP_REPLICA_TO_ROOT

    m_p = _CCLin(128, 128, bias=False)
    m_u = _CCLin(128, 128, bias=False)
    m_u.__dict__["__copy__"] = lambda: (_ for _ in ()).throw(RuntimeError("WRONG_INST_COPY"))
    w7._patch_fp8_linear_wo_override(m_p)
    assert copy.copy(m_u).copy_tag == 11
    w7._w7_remove_dp_replicate(m_p)

    copy._copy_dispatch[_DispCopyFP8] = lambda obj: _orig_sub_copy(obj, 303)
    orig_disp = copy._copy_dispatch[_DispCopyFP8]
    try:
        st_p, st_u = _StaticCopyFP8(128, 128, bias=False), _StaticCopyFP8(128, 128, bias=False)
        cm_p, cm_u = _ClassMethodCopyFP8(128, 128, bias=False), _ClassMethodCopyFP8(128, 128, bias=False)
        dp_p, dp_u = _DispCopyFP8(128, 128, bias=False), _DispCopyFP8(128, 128, bias=False)
        for m_in in (st_p, cm_p, dp_p):
            w7._patch_fp8_linear_wo_override(m_in)
        st_p_cp, st_u_cp = copy.copy(st_p), copy.copy(st_u)
        cm_p_cp, cm_u_cp = copy.copy(cm_p), copy.copy(cm_u)
        dp_p_cp, dp_u_cp = copy.copy(dp_p), copy.copy(dp_u)
        assert st_p_cp.copy_tag == 101 and st_p_cp.forward.obj is st_p_cp and st_u_cp.copy_tag == 101
        assert cm_p_cp.copy_tag == 202 and cm_p_cp.forward.obj is cm_p_cp and cm_u_cp.copy_tag == 202
        assert dp_p_cp.copy_tag == 303 and dp_p_cp.forward.obj is dp_p_cp and dp_u_cp.copy_tag == 303
        for m_in in (st_p, st_p_cp, cm_p, cm_p_cp, dp_p, dp_p_cp):
            w7._w7_remove_dp_replicate(m_in)
        assert copy._copy_dispatch[_DispCopyFP8] is orig_disp
    finally:
        copy._copy_dispatch.pop(_DispCopyFP8, None)

    wo1 = FP8Linear(128, 128, bias=False)
    wo2 = FP8Linear(128, 128, bias=False)
    wo1.register_buffer("persist_buf", torch.ones(4), persistent=True)
    w7._patch_fp8_linear_wo_override(wo1)
    w7._patch_fp8_linear_wo_override(wo2)
    wo1.other_fwd = wo2.forward
    wo1_cp = copy.copy(wo1)
    wo1_cp.register_buffer("persist_buf", torch.ones(4), persistent=False)
    assert "persist_buf" in wo1.state_dict()
    assert wo1_cp.other_fwd.obj is wo2
    wo1_pk = pickle.loads(pickle.dumps(wo1))
    assert wo1_pk.other_fwd.obj is not wo1_pk
    m6 = w6.Wave6NVFP4ReLU2MLP(128, 256, mlp_type="relu2")
    m6.register_buffer("persist_buf", torch.ones(4), persistent=True)
    m6_cp = copy.copy(m6)
    m6_cp.register_buffer("persist_buf", torch.ones(4), persistent=False)
    assert "persist_buf" in m6.state_dict()

    # --- 3. #1926-4 & #1928-4: Per-site `site_rot_epochs` across shared slabs & `mark_nvfp4_amax_ring_seeded` ---
    slab = torch.zeros((32, w6.NVFP4_RING_SLOTS), dtype=torch.int32)
    r0, r1 = slab[:16], slab[16:]
    wq = (torch.randn(128, 128) * 0.1).requires_grad_(True)
    wk = (torch.randn(128, 128) * 0.1).requires_grad_(True)
    wv = (torch.randn(128, 128) * 0.1).requires_grad_(True)
    nw = torch.ones(128, requires_grad=True)
    x1 = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
    rs1 = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
    x2 = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
    rs2 = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
    _, _, q1, k1, v1 = w7.fused_add_rmsnorm_shared_qkv_nvfp4(x1, rs1, nw, wq, wk, wv, amax_ring=r0, use_bwd_sr=False)
    _, _, q2, k2, v2 = w7.fused_add_rmsnorm_shared_qkv_nvfp4(x2, rs2, nw, wq, wk, wv, amax_ring=r0, use_bwd_sr=False)
    (q2.float().sum() + k2.float().sum() + v2.float().sum()).backward()
    w6.reset_nvfp4_amax_ring(r1)
    ((q1.float().sum() + k1.float().sum() + v1.float().sum()) * 2000.0).backward()
    assert float(r0[w7.QKV_SITE_DQKV, 4].view(torch.float32).item()) > 500.0

    rr = w7.create_nvfp4_qkv_amax_ring("cpu")
    x1 = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
    rs1 = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
    x2 = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
    rs2 = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
    _, _, q1, k1, v1 = w7.fused_add_rmsnorm_shared_qkv_nvfp4(x1, rs1, nw, wq, wk, wv, amax_ring=rr, use_bwd_sr=False)
    _, _, q2, k2, v2 = w7.fused_add_rmsnorm_shared_qkv_nvfp4(x2, rs2, nw, wq, wk, wv, amax_ring=rr, use_bwd_sr=False)
    (q2.float().sum() + k2.float().sum() + v2.float().sum()).backward()
    w6._nvfp4_rotate_amax_ring_v1(rr)
    post_rot = float(rr[w7.QKV_SITE_DQKV, 4].view(torch.float32).item())
    w6.mark_nvfp4_amax_ring_seeded(rr, 0xFFFF)
    ((q1.float().sum() + k1.float().sum() + v1.float().sum()) * 2000.0).backward()
    assert float(rr[w7.QKV_SITE_DQKV, 4].view(torch.float32).item()) == post_rot

    # --- 4. #1891, #1949, #1951, & #1953: Unconditional `FakeTensor("cuda:1")` across all 16 proxies + wrappers & Dynamo ---
    import warnings
    import gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 as m1
    import gb300_speedup_lab.fp8_trunk.nvfp4_fused_rmsnorm as nv4rn

    all_mods = (m1, nv4m, nv4rn, w6, w7)
    for mod_chk in all_mods:
        exposed_fns = [
            v
            for v in vars(mod_chk).values()
            if isinstance(v, type) and issubclass(v, torch.autograd.Function) and v.__module__ == mod_chk.__name__
        ]
        assert not exposed_fns, f"Exposed raw Function subclass in {mod_chk.__name__}: {exposed_fns}"

    proxy_classes = (
        m1._FusedRMSNormSharedQKVMXFP8Fn,
        m1._FusedAddRMSNormLinearMXFP8Fn,
        m1._FusedAddRMSNormReLU2MLPMXFP8Fn,
        nv4m._NVFP4ReLU2MLPFn,
        nv4rn._FusedAddRMSNormNVFP4ReLU2MLPFn,
        w6._Wave6FusedAddRMSNormNVFP4ReLU2MLPFn,
        w6._Wave6NVFP4ReLU2MLPFn,
        w7._Wave7AddRMSNormSharedQKVMXFP8Fn,
        w7._Wave7AddRMSNormAsymKVQKVMXFP8Fn,
        w7._Wave7AddRMSNormSharedQKVNVFP4Fn,
        w7._Wave7AddRMSNormAsymQNVFP4KVMXFP8Fn,
        w7._Wave7BHLDOutProjNVFP4Fn,
        w7._Wave7NVFP4LinearFn,
        w7._Wave7HyenaOuterGateWoMXFP8Fn,
        w7._Wave7HyenaOuterGateWoNVFP4Fn,
        w7._Wave7GDN2CoreWoFusedFn,
    )
    assert len(proxy_classes) == 16
    for pcls in proxy_classes:
        assert not issubclass(pcls, torch.autograd.Function) and "apply" in pcls.__dict__

    with warnings.catch_warnings(record=True) as caught_w:
        warnings.simplefilter("always")
        # Unconditionally include `"cuda:1"` even on 1-GPU `CUDA_VISIBLE_DEVICES=1` post-CUDA-init!
        for fdev in ("cuda:1", "cuda:0", "cpu"):
            with FakeTensorMode():
                fx3 = torch.randn(2, 34, 128, device=fdev, dtype=torch.bfloat16, requires_grad=True)
                fres3 = torch.randn(2, 34, 128, device=fdev, dtype=torch.bfloat16, requires_grad=True)
                fx = torch.randn(64, 128, device=fdev, dtype=torch.bfloat16, requires_grad=True)
                fres = torch.randn(64, 128, device=fdev, dtype=torch.bfloat16, requires_grad=True)
                fnw = torch.ones(128, device=fdev, dtype=torch.float32, requires_grad=True)
                fw1 = torch.randn(256, 128, device=fdev, dtype=torch.bfloat16, requires_grad=True)
                fw2 = torch.randn(128, 256, device=fdev, dtype=torch.bfloat16, requires_grad=True)
                fwq = torch.randn(128, 128, device=fdev, dtype=torch.bfloat16, requires_grad=True)
                fwk = torch.randn(128, 128, device=fdev, dtype=torch.bfloat16, requires_grad=True)
                fwv = torch.randn(128, 128, device=fdev, dtype=torch.bfloat16, requires_grad=True)
                fh_hy = torch.randn(2, 128, 2, 4, 4, device=fdev, dtype=torch.bfloat16, requires_grad=True)
                fz_hy = torch.randn(2, 128, 2, 4, 4, device=fdev, dtype=torch.bfloat16, requires_grad=True)
                fv_hy = torch.randn(2, 32, 128, device=fdev, dtype=torch.bfloat16, requires_grad=True)
                fsc_hy = torch.ones(128, device=fdev, dtype=torch.float32, requires_grad=True)
                # Direct 16/16 `_*Fn.apply` calls + public wrappers:
                outs: list[torch.Tensor] = []
                ym1, qm1, km1, vm1 = m1.fused_rmsnorm_shared_qkv_mxfp8(fx3, fnw, fwq, fwk, fwv, return_y=True)
                assert ym1 is not None
                outs.extend([ym1, qm1, km1, vm1])
                outs.extend(m1._FusedAddRMSNormLinearMXFP8Fn.apply(fx, fres, fnw, fw1, 1e-6, True, True, True, True))
                outs.extend(
                    m1._FusedAddRMSNormReLU2MLPMXFP8Fn.apply(fx, fres, fnw, fw1, fw2, 1e-6, True, True, True, True, True)
                )
                y_m3_fk = nv4m.nvfp4_relu2_mlp(fx3, fw1, fw2)
                outs.append(y_m3_fk)
                outs.extend(nv4rn.fused_add_rmsnorm_nvfp4_relu2_mlp(fx3, fres3, fnw, fw1, fw2))
                outs.extend(w6.fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(fx3, fres3, fnw, fw1, fw2))
                outs.append(w6.nvfp4_relu2_mlp_wave6(fx3, fw1, fw2))
                xs8, _, fq8, fk8, fv8 = w7.fused_add_rmsnorm_shared_qkv_mxfp8(fx3, fres3, fnw, fwq, fwk, fwv)
                outs.extend([xs8, fq8, fk8, fv8])
                outs.extend(
                    w7.fused_add_rmsnorm_asym_kv_qkv_mxfp8(
                        fx3, fres3, fnw, fwq, fwk, fwv, thw=(2, 4, 4), n_prefix_tokens=2
                    )
                )
                xs4, _, fq4, fk4, fv4 = w7.fused_add_rmsnorm_shared_qkv_nvfp4(fx3, fres3, fnw, fwq, fwk, fwv)
                outs.extend([xs4, fq4, fk4, fv4])
                outs.extend(
                    w7.fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
                        fx3, fres3, fnw, fwq, fwk, fwv, thw=(2, 4, 4), n_prefix_tokens=2
                    )
                )
                fa_bhld = torch.randn(2, 2, 32, 64, device=fdev, dtype=torch.bfloat16, requires_grad=True)
                outs.append(w7.fused_bhld_out_proj_nvfp4(fa_bhld, fwq))
                outs.append(w7.nvfp4_linear_wave7(fx3, fwq))
                fregs = torch.randn(2, 4, 128, device=fdev, dtype=torch.bfloat16, requires_grad=True)
                outs.append(w7.fused_add_cat_prefix(fregs, fx3, fres3))
                outs.append(
                    w7.fused_hyena_outer_gate_wo_mxfp8(fh_hy, fz_hy, fv_hy, fsc_hy, fnw, fwq, use_shortcut=True)
                )
                outs.append(
                    w7.fused_hyena_outer_gate_wo_nvfp4(fh_hy, fz_hy, fv_hy, fsc_hy, fnw, fwq, use_shortcut=True)
                )
                gq = torch.randn(2, 10, 2, 64, device=fdev, dtype=torch.bfloat16, requires_grad=True)
                gspi = torch.ones(2, 10, 2, device=fdev, dtype=torch.float32, requires_grad=True)
                gat = torch.ones(2, 2, 2, device=fdev, dtype=torch.float32, requires_grad=True)
                gonw = torch.ones(64, device=fdev, dtype=torch.float32, requires_grad=True)
                gdsk = torch.ones(2, device=fdev, dtype=torch.float32, requires_grad=True)
                gcos = torch.ones(1, device=fdev, dtype=torch.float32)
                go_out, gs_fin = w7._Wave7GDN2CoreWoFusedFn.apply(
                    gq, gq, gq, gspi, gat, gat, gat, gonw, gdsk, fwq,
                    gcos, gcos, gcos, False, 2, 2, 4, 2, False, 1e-6,
                    False, None, False, True, True, False, w7.DEFAULT_QKV_HEADROOMS, True, True,
                )
                outs.extend([go_out, gs_fin])
                for o_t in outs:
                    assert o_t.device == torch.device(fdev) and o_t.requires_grad
                    if o_t.grad_fn is not None:
                        assert not type(o_t.grad_fn).__name__.endswith("FnBackward"), type(o_t.grad_fn).__name__
                if fdev == "cpu":
                    g1 = torch.autograd.grad(y_m3_fk.sum(), fx3, create_graph=True)[0]
                    g2 = torch.autograd.grad(g1.sum(), fw1)[0]
                    assert g2 is not None and g2.shape == fw1.shape

        # Unscoped `cuda:1` FakeTensor outside `with FakeTensorMode():`
        with FakeTensorMode():
            fx_un = torch.randn(64, 128, device="cuda:1", dtype=torch.bfloat16, requires_grad=True)
            fw1_un = torch.randn(256, 128, device="cuda:1", dtype=torch.bfloat16, requires_grad=True)
            fw2_un = torch.randn(128, 256, device="cuda:1", dtype=torch.bfloat16, requires_grad=True)
        y_un = nv4m.nvfp4_relu2_mlp(fx_un, fw1_un, fw2_un)
        assert y_un.device == torch.device("cuda:1") and y_un.requires_grad

    ptr_warns = [str(w_item.message) for w_item in caught_w if "data_ptr" in str(w_item.message)]
    assert not ptr_warns, f"Unexpected FakeTensor data_ptr warnings: {ptr_warns}"

    # #1952 / #1953: Python 3.13 Dynamo `fullgraph=False` (across graph break) + `fullgraph=True` on split proxies
    cx = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
    cres = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
    cnw = torch.ones(128, dtype=torch.float32, requires_grad=True)
    cw1 = torch.randn(256, 128, dtype=torch.bfloat16, requires_grad=True)
    cw2 = torch.randn(128, 256, dtype=torch.bfloat16, requires_grad=True)

    def _comp_probe(a: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        torch._dynamo.graph_break()
        xs_c, ym_c = w6._Wave6FusedAddRMSNormNVFP4ReLU2MLPFn.apply(
            a, r, cnw, cw1, cw2, None, 1e-6, True, False, False, w6.DEFAULT_SITE_HEADROOMS,
            True, True, True, True, True, None,
        )
        y_w6_c = w6._Wave6NVFP4ReLU2MLPFn.apply(
            xs_c, cw1, cw2, None, True, False, False, w6.DEFAULT_SITE_HEADROOMS, True, True, True, None
        )
        return ym_c + y_w6_c

    out_gb = torch.compile(_comp_probe, backend="aot_eager", fullgraph=False)(cx, cres)
    out_gb.float().sum().backward()
    assert cx.grad is not None
    out_fg = torch.compile(
        lambda a: w6._Wave6NVFP4ReLU2MLPFn.apply(
            a, cw1, cw2, None, True, False, False, w6.DEFAULT_SITE_HEADROOMS, True, True, True, None
        ),
        backend="aot_eager",
        fullgraph=True,
    )(cx.detach().requires_grad_(True))
    assert out_fg.shape == (64, 128)

    # #1954-P1-3: `make_fx(..., tracing_mode="fake")` preserves real custom ops (`gb300_lab::*`), not dense ATen fallback
    from torch.fx.experimental.proxy_tensor import make_fx

    gm_fx = make_fx(lambda a, b, c: w6.nvfp4_relu2_mlp_wave6(a, b, c), tracing_mode="fake")(
        cx.detach(), cw1.detach(), cw2.detach()
    )
    assert "gb300_lab" in gm_fx.code

    with FakeTensorMode(allow_non_fake_inputs=True):
        fx_m1 = torch.randn(2, 34, 128, device="cuda:0", dtype=torch.bfloat16, requires_grad=True)
        fnw_m1 = torch.ones(128, device="cuda:0", dtype=torch.float32, requires_grad=True)
        fwq_m1 = torch.randn(128, 128, device="cuda:0", dtype=torch.bfloat16, requires_grad=True)
        fwk_m1 = torch.randn(128, 128, device="cuda:0", dtype=torch.bfloat16, requires_grad=True)
        fwv_m1 = torch.randn(128, 128, device="cuda:0", dtype=torch.bfloat16, requires_grad=True)
        fw1_m1 = torch.randn(256, 128, device="cuda:0", dtype=torch.bfloat16, requires_grad=True)
        fw2_m1 = torch.randn(128, 256, device="cuda:0", dtype=torch.bfloat16, requires_grad=True)
        q_fg = torch.compile(
            lambda a: m1.fused_rmsnorm_shared_qkv_mxfp8(a, fnw_m1, fwq_m1, fwk_m1, fwv_m1)[1]
            + nv4m.nvfp4_relu2_mlp(a, fw1_m1, fw2_m1),
            backend=lambda gm, ex: gm,
            fullgraph=True,
        )(fx_m1)
        assert q_fg.shape == (2, 34, 128)









