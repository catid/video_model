"""G30 CPU, offline Blackwell and live CUDA_VISIBLE_DEVICES=1 regression gates."""
from contextlib import nullcontext
import ctypes
import importlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from unittest.mock import Mock

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from gb300_speedup_lab.walnut_h4k4_lab import g30_400m_sub1000_sm103 as g
from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import scan

gpu1 = pytest.mark.skipif(
    not (os.environ.get("CUDA_VISIBLE_DEVICES") == "1" and torch.cuda.is_available()
         and torch.cuda.get_device_capability(0) == (10, 3)), reason="requires GPU1 sm_103")


def _specs():
    for blhd in (False, True):
        outer = 2 if blhd else 32
        yield (g._g30_kv_kernel, "*u8 *u8 *u8 *u8",
               dict(INNER=19464 * 4096 // outer, WIDTH=19584 * 4096 // outer), 4)
        yield (g._g30_bound_kernel, "*bf16 *fp8e4nv *fp32 *fp32 *fp32 fp32",
               dict(H=16, L=65544, BLHD=blhd), 1)
    yield g._g30_max_kernel, "*fp32 *fp32", dict(N=262176), 4
    yield g._g30_decide_kernel, "*fp32 *fp32 *i32", dict(N=257), 4
    yield g._g30_do_kernel, "*bf16 *i32 *fp8e4nv *i32 fp32", dict(TILES=131088), 4
    yield g._g30_finish_kernel, "*i32 *fp32 *fp32 *i32 *i32 fp32 fp32 fp32", {}, 4
    yield g._g30_ds_kernel, "*bf16 *bf16 *fp32", {}, 4
    yield g._g30_rfft_pack_kernel, "*bf16 *fp32 *fp32 *bf16 *bf16 i32", dict(C=2048, GT=128, P=256), 4


def test_offline_sm103a_spills_and_instructions(monkeypatch):
    ptxas = Path(triton.__file__).resolve().parent / "backends/nvidia/bin/ptxas-blackwell"
    assert ptxas.is_file()
    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setattr(triton.knobs.cache, "dir", tmp)
        for fn, types, constants, nw in _specs():
            sig = dict(zip(fn.arg_names, types.split() + ["constexpr"] * len(constants), strict=True))
            attrs = {(i,): [["tt.divisibility", 16]] for i, t in enumerate(types.split())
                     if t.startswith("*") and not (fn is g._g30_ds_kernel and i < 2)}
            options = {"num_warps": nw, "enable_fp_fusion": True}
            if fn is g._g30_rfft_pack_kernel:
                options["num_stages"] = 1
            obj = triton.compile(ASTSource(fn, sig, constants, attrs), target=GPUTarget("cuda", 103, 32),
                                 options=options)
            ptx = obj.asm["ptx"]
            assert ".target sm_103a" in ptx
            assert not re.search(r"\b(?:atom|red)\.|\b(?:div|rem)\.(?:\w+\.)*[us]64\b", ptx)
            assert not scan(ptx)
            assert not re.search(r"@!?%p\d+\s+(?:bar|barrier)\.", ptx)
            if fn is g._g30_ds_kernel:
                assert "sizePerThread = [1]" in obj.asm["ttgir"]
            if fn is g._g30_rfft_pack_kernel:
                # G29 emits 160. Keep the Nyquist pair on TF32 MMA too.
                assert ptx.count("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32") == 136
                assert "fma.rn.f32" not in ptx
            file = Path(tmp) / "kernel.ptx"
            file.write_text(ptx)
            for flags in ([], ["-lineinfo", "--regAllocOptLevel=2"]):
                result = subprocess.run([str(ptxas), "-v", "--gpu-name=sm_103a", "-O3", *flags,
                                         str(file), "-o", os.devnull], check=True, capture_output=True, text=True)
                sizes = re.findall(r"(\d+) bytes (?:stack frame|spill stores|spill loads)", result.stderr)
                assert sizes == ["0", "0", "0"], (fn.__name__, constants, flags, result.stderr)


@pytest.fixture(scope="module")
def providers():
    return tuple(importlib.import_module(name) for name in (g._A3D, g._HYENA, g._G29))


def test_install_stack(providers, monkeypatch):
    a, w, g29 = providers
    model = torch.nn.Linear(2, 2)
    params = tuple(model.parameters())
    base = a._s15_cudnn_fp8_exec_bwd, a._s15_fast_triton_launch, w._hyena640_fftconv2d_fwd_op
    with g29.install_g29_400m_sub900(model):
        pack = w._w10_fast_triton_launch
        with g.install_g30_400m_sub1000(model) as h:
            assert h.report["installed"]
            assert h.report["patched"] == ("_s15_fast_triton_launch", "_hyena640_fftconv2d_fwd_op")
            assert a._s15_cudnn_fp8_exec_bwd is base[0]
            with pytest.raises(RuntimeError, match="enable_padding"):
                g.install_g30_400m_sub1000(enable_padding=True)
            h2 = g.install_g30_400m_sub1000()
            assert g.g30_status()["refs"] == 2
            assert g.uninstall_g30_400m_sub1000()["refs"] == 1
            assert h2.uninstall()["refs"] == 1
            assert all(x is y for x, y in zip(model.parameters(), params))
        assert h.uninstall()["refs"] == 0 and w._w10_fast_triton_launch is pack
        assert base == (a._s15_cudnn_fp8_exec_bwd, a._s15_fast_triton_launch, w._hyena640_fftconv2d_fwd_op)
        with g.install_g30_400m_sub1000(enable_padding=True) as h:
            assert "_s15_cudnn_fp8_exec_bwd" in h.report["patched"]
            assert a._s15_cudnn_fp8_exec_bwd is not base[0]
            with pytest.raises(RuntimeError, match="enable_padding"):
                g.install_g30_400m_sub1000()
        assert a._s15_cudnn_fp8_exec_bwd is base[0]
    with monkeypatch.context() as mp:
        mp.setattr(w, "_hyena640_fftconv2d_fwd_op", None)
        with pytest.raises(RuntimeError, match="Unexpected"):
            g.install_g30_400m_sub1000(enable_padding=True)
        assert base[:2] == (a._s15_cudnn_fp8_exec_bwd, a._s15_fast_triton_launch)
    with pytest.raises(TypeError):
        g.install_g30_400m_sub1000(1)
    with monkeypatch.context() as mp:
        mp.setattr(a, "_s15_fast_triton_launch", base[1])
        with g.install_g30_400m_sub1000():
            foreign = object()
            a._s15_fast_triton_launch = foreign
            with pytest.raises(RuntimeError, match="changed"):
                g.install_g30_400m_sub1000()
        assert a._s15_fast_triton_launch is foreign


def test_bench_paths_without_padding():
    counts = dict(quantized=40, spectra_reused=20, padded=0, replayed=0, parity_failures=0)
    g._check_bench_paths(counts, counts)
    for name in ("quantized", "spectra_reused"):
        with pytest.raises(RuntimeError, match="inactive"):
            g._check_bench_paths(counts, {**counts, name: 0, "padded": 8})
    with pytest.raises(RuntimeError, match="inactive"):
        g._check_bench_paths({"parity_failures": 1}, counts)


def test_native_passthrough(providers, monkeypatch):
    a, _, _ = providers
    sentinel = object()
    monkeypatch.setattr(a, "_s15_cudnn_fp8_exec_bwd", lambda *args, **kw: (args, kw))
    monkeypatch.setattr(a, "_s15_fast_triton_launch", lambda *args: sentinel)
    with g.install_g30_400m_sub1000():
        args = (torch.zeros(1),) * 8 + (0.125, torch.bfloat16)
        assert a._s15_cudnn_fp8_exec_bwd(*args, ds_amax_ptr=42) == (args, {"ds_amax_ptr": 42})
        assert a._s15_fast_triton_launch(None, "", (), (), {}, "cpu") is sentinel


def _inputs(device, blhd, qlen=24, kvlen=136, heads=2):
    def sample(n):
        t = torch.randn(2, n, heads, 128, device=device, dtype=torch.bfloat16).transpose(1, 2)
        return t if blhd else t.contiguous()
    q, k, v, o, do = (sample(n) for n in (qlen, kvlen, kvlen, qlen, qlen))
    stats = torch.full((*q.shape[:3], 1), 10., device=device)
    return (q.to(g._FP8), k.to(g._FP8), v.to(g._FP8), o, do.to(g._FP8), stats,
            torch.ones(4, device=device), torch.ones(3, device=device), 128**-0.5, torch.bfloat16)


def test_raw_tensor_storage_extent():
    # Offset and gaps put the last element at index 11, despite numel == 6.
    t = torch.empty(12).as_strided((2, 3), (6, 2), 1)
    assert g._valid_raw_tensor(t)
    t.untyped_storage().resize_(12 * t.element_size() - 1)
    assert not g._valid_raw_tensor(t)
    assert not g._valid_raw_tensor(torch.empty(0))
    assert g._valid_raw_tensor(torch.ones(1).expand(8))


@pytest.mark.parametrize("kind", ["zero", "neg", "short"])
def test_cpu_attention_and_quant_reject_invalid_storage(providers, monkeypatch, kind):
    a, _, _ = providers
    args = list(_inputs("cpu", False))
    monkeypatch.setattr(g, "_sm103", lambda x: True)
    monkeypatch.setattr(g, "_Q", args[0].shape)
    monkeypatch.setattr(g, "_KV", args[1].shape)
    assert g._eligible(*args)
    qs = args[6]
    if kind == "zero":
        qs = torch._efficientzerotensor(qs.shape)
    elif kind == "neg":
        qs = torch._neg_view(qs)
    else:
        qs.untyped_storage().resize_(qs.element_size() * 3)
    args[6] = qs
    assert not g._eligible(*args)

    n = 2048
    monkeypatch.setattr(g, "_Q_NUMEL", n)
    state = g._Installation()
    state.active = True
    original = Mock()
    launch = g._quant(a, original, state)
    runtime = (torch.empty(n, dtype=g._BF), torch.zeros(24, dtype=torch.int32), qs,
               torch.empty(n, dtype=g._FP8), torch.empty(3), n, 2.5, 0.022, torch.zeros(6, dtype=torch.int32), 1.25)
    call = (a._s15_fp8_do_delayed_quant_kernel, (), (1,), runtime,
            dict(UPDATE_NEXT=True, HAS_DS_HIST=True), torch.device("cpu"))
    assert launch(*call) is original.return_value
    original.assert_called_once_with(*call)
    assert state.counts["quantized"] == 0


@pytest.mark.parametrize("blhd", [True, False])
@pytest.mark.parametrize("danger", ["none", "low", "nan", "dominant"])
def test_cpu_pad_and_history(blhd, danger):
    args = _inputs("cpu", blhd)
    q, k, v, o, do, stats, qs, bs, sm, dt = args
    if danger == "low":
        stats[1, 0, 0, 0] = -99
    if danger == "nan":
        o[0, 0, 0, 0] = torch.nan
    slot = torch.tensor(-3.)
    state = g._Installation()
    calls = []

    def execute(q, kp, vp, *rest, ds_amax_ptr):
        n = kp.shape[2]
        calls.append(n)
        for val, pad in ((k, kp), (v, vp)):
            assert torch.equal(pad[:, :, :136].view(torch.uint8), val.view(torch.uint8))
            assert not pad[:, :, 136:].view(torch.uint8).any()
            assert g._physical(pad, blhd).is_contiguous()
        if n == 136:
            assert slot.item() == -3
            assert (ds_amax_ptr == slot.data_ptr()) == (danger != "none")
        peak = 0.0 if danger == "dominant" and n != 136 else 1.0
        ctypes.c_float.from_address(ds_amax_ptr).value = peak
        return q.float(), kp.float(), vp.float()

    got = g._padded_backward(execute, args, slot, state)
    assert slot.item() == 1 and calls == [256, 136]
    assert state.counts["padded"] == int(danger == "none")
    assert state.counts["replayed"] == int(danger != "none")
    for actual, expected in zip(got, (q, k, v)):
        assert torch.equal(actual, expected.float())


@pytest.mark.parametrize("different", [None, "dq", "dk", "dv", "amax"])
def test_cpu_attention_math_and_plan_gate(different):
    torch.manual_seed(124)
    q, k, v, _, do, _, qs, bs, sm, dt = _inputs("cpu", True)
    # Freeze the real forward normalizer and output, including BF16 rounding.
    logits = q.float() @ k.float().transpose(-1, -2) * sm
    stats = logits.logsumexp(-1, keepdim=True)
    o = (logits.softmax(-1) @ v.float()).to(dt)
    args = q, k, v, o, do, stats, qs, bs, sm, dt
    state = g._Installation()
    slot = torch.empty(())
    calls = []

    def execute(q, kp, vp, o, do, stats, qs, bs, sm, dtype, ds_amax_ptr):
        calls.append(kp.size(2))
        padded = kp.size(2) != k.size(2)
        prob = (q.float() @ kp.float().transpose(-1, -2) * sm - stats).exp()
        delta = (o.float() * do.float()).sum(-1, keepdim=True)
        ds = (do.float() @ vp.float().transpose(-1, -2) - delta) * prob * sm
        peak = ds.abs().amax().item() + int(padded and different == "amax")
        ctypes.c_float.from_address(ds_amax_ptr).value = peak
        ds8 = (ds * 448).clamp(-448, 448).to(g._FP8).float()
        p8 = (prob * 448).to(g._FP8).float()
        dq = (ds8 @ kp.float()) / 448
        grads = (dq.to(dtype), (ds8.transpose(-1, -2) @ q.float() / 448).to(dtype),
                 (p8.transpose(-1, -2) @ do.float() / 448).to(dtype))
        if padded and different in ("dq", "dk", "dv"):
            grad = grads[("dq", "dk", "dv").index(different)]
            grad[0, 0, 0, 0] += 1.
        return grads

    peak = torch.empty(())
    ref = execute(*args, ds_amax_ptr=peak.data_ptr())
    for _ in range(2):
        got = g._padded_backward(execute, args, slot, state)
        assert torch.equal(peak, slot)
        for x, y in zip(got, ref):
            assert torch.equal(x, y)
    assert calls == [136, 256, 136, 136 if different else 256]
    assert state.counts["parity_failures"] == int(different is not None)
    check, = state.checked.values()
    assert check["passed"] == (different is None)
    assert check["dq_ok"] == (different != "dq")
    for name in ("amax", "dk", "dv"):
        assert check[name + "_equal"] == (different != name)


@pytest.mark.parametrize("blhd", [True, False])
def test_cpu_sparse_dq_rounding_keeps_padding(blhd):
    args = _inputs("cpu", blhd, qlen=192)
    state = g._Installation()
    calls = []
    slot = torch.tensor(-1.)

    def execute(q, k, v, *rest, ds_amax_ptr):
        calls.append(k.size(2))
        ctypes.c_float.from_address(ds_amax_ptr).value = 1.
        dq = torch.ones_like(q, dtype=g._BF)
        if k.size(2) == 256:
            dq[0, 0, 0, 0] += torch.finfo(g._BF).eps
        return dq, k.bfloat16(), v.bfloat16()

    for _ in range(2):
        g._padded_backward(execute, args, slot, state)
        assert slot.item() == 1.
        slot.fill_(-1.)
    assert calls == [256, 136, 256]
    assert state.counts["padded"] == 2 and state.counts["parity_failures"] == 0
    check, = state.checked.values()
    assert check["passed"] and check["dq_changed"] == 1
    assert 0 < check["dq_rel_l2"] < 5e-5


def test_cpu_dq_rounding_limits():
    ref = torch.ones((1, 1, 4097, 128), dtype=g._BF)
    dq = ref.clone()
    # A sparse outlier can pass the relative test but exceed two peak ulps.
    dq[0, 0, -1, 0] += 3 * torch.finfo(g._BF).eps
    assert not g._dq_parity(dq, ref)["dq_ok"]
    # Many small errors can pass both magnitude limits.
    dq.copy_(ref)
    ref[:, :, :8] = 0
    dq[:, :, :8] = 1e-6
    assert not g._dq_parity(dq, ref)["dq_ok"]
    ref.zero_()
    dq.zero_()
    dq[0, 0, 0, 0] = 1e-6
    assert not g._dq_parity(dq, ref)["dq_ok"]
    for value in (torch.nan, torch.inf):
        dq[0, 0, 0, 0] = value
        assert not g._dq_parity(dq, ref)["dq_ok"]


@pytest.fixture
def cpu_fft(monkeypatch):
    monkeypatch.setattr(g, "_geometry", lambda *args: True)
    monkeypatch.setattr(g, "_sm103", lambda x: True)
    monkeypatch.setattr(g, "_SPEC", (2, 2))
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    fft = Mock()
    monkeypatch.setattr(g, "_fft", fft)
    return fft


def test_cpu_hyena_materializes_lazy_inputs(cpu_fft):
    x = torch._neg_view(torch.ones(2, 2, dtype=g._BF))
    k = torch._efficientzerotensor((2, 2))
    sc = torch._neg_view(torch.arange(2.))
    dy = torch.full((2, 2), 1+2j).conj()
    xr = torch._efficientzerotensor(g._SPEC, dtype=g._BF)
    xi = torch._neg_view(torch.full(g._SPEC, 3., dtype=g._BF))
    inputs = (x, k, sc, dy, xr, xi)
    assert all(not g._valid_raw_tensor(t) for t in inputs)
    # Invoke the bodies directly so dispatcher fallbacks cannot resolve lazy bits for us.
    g._hyena._init_fn(x, k, sc, 63, 63)
    g._hyena_bwd._init_fn(*inputs, 63, 63)
    fwd, bwd = cpu_fft.call_args_list
    for actual in (fwd.args, (*bwd.args, bwd.kwargs["dy"], *bwd.kwargs["saved"])):
        for got, src in zip(actual, inputs):
            assert g._valid_raw_tensor(got) and got.is_contiguous()
            torch.testing.assert_close(got, src.clone())


@pytest.mark.parametrize("index", range(6))
def test_cpu_hyena_rejects_short_storage(cpu_fft, index):
    inputs = [torch.empty(2, 2, dtype=g._BF) for _ in range(6)]
    t = inputs[index]
    t.untyped_storage().resize_(t.numel() * t.element_size() - 1)
    if index < 3:
        with pytest.raises(ValueError, match="storage"):
            g._hyena(*inputs[:3], 63, 63)
    with pytest.raises(ValueError, match="storage"):
        g._hyena_bwd(*inputs, 63, 63)
    cpu_fft.assert_not_called()


def _compare_hyena(device, backend):
    x = torch.randn(2, 4, 2, 4, 4, device=device, requires_grad=True)
    k = torch.randn(1, 2, 7, 7, device=device, requires_grad=True)
    sc = torch.randn(4, device=device, requires_grad=True)
    dy = torch.randn_like(x)
    fn = torch.compile(g._hyena, fullgraph=True, backend=backend) if backend else g._hyena
    # The provider registers AutocastCUDA only. Model G30's CPU activation cast explicitly.
    ref = torch.ops.second_opt.hyena640_fftconv2d_fwd(x.bfloat16(), k, sc, 3, 3)
    with torch.amp.autocast(device, dtype=torch.bfloat16):
        out, xr, xi = fn(x, k, sc, 3, 3)
    assert xr.numel() == xi.numel() == 0 and not xr.requires_grad
    def values(y):
        return (y, *torch.autograd.grad(y, (x, k, sc), dy.to(y.dtype)))
    for left, right in zip(values(out), values(ref)):
        torch.testing.assert_close(left, right, atol=0, rtol=0, check_stride=True)


@pytest.mark.parametrize("backend", [None, "aot_eager"])
def test_cpu_hyena(providers, backend):
    _compare_hyena("cpu", backend)


def test_cpu_hyena_fallback_opcheck(providers):
    x = torch.randn(2, 4, 2, 4, 4, requires_grad=True)
    k = torch.randn(1, 2, 7, 7, requires_grad=True)
    sc = torch.randn(4, requires_grad=True)
    args = x, k, sc, 3, 3
    op = torch.ops.g30_400m.hyena.default
    checks = torch.library.opcheck(op, args)
    assert checks["test_aot_dispatch_dynamic"] == "SUCCESS"

    dy = torch.randn_like(x)
    ref = torch.ops.second_opt.hyena640_fftconv2d_fwd(*args)
    expected = torch.autograd.grad(ref, (x, k, sc), dy)
    out, _, _ = torch.compile(op, fullgraph=True, backend="aot_eager")(*args)
    # Reproduce the first compiled backward's missing conjugate dispatch even
    # on PyTorch builds that already preserve the key.
    key = torch._C.DispatchKey.Conjugate
    with torch._C._SetExcludeDispatchKeyGuard(key, True):
        actual = torch.autograd.grad(out, (x, k, sc), dy)
        assert torch._C._dispatch_tls_is_dispatch_key_excluded(key)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype,target", [(torch.float64, g._BF), (torch.float32, g._BF),
                                         (torch.float16, g._BF), (g._BF, torch.float16)])
def test_forward_amp_cpu(providers, monkeypatch, dtype, target):
    x = torch.randn(2, 4, 2, 4, 4, dtype=dtype)
    k, sc = torch.randn(1, 2, 7, 7), torch.randn(4)
    provider = Mock(side_effect=lambda x, *rest: x.clone())
    monkeypatch.setattr(torch.ops.second_opt, "hyena640_fftconv2d_fwd", provider)
    with torch.amp.autocast("cpu", dtype=target):
        y, _, _ = g._hyena(x, k, sc, 3, 3)
    torch.testing.assert_close(y, x if dtype == torch.float64 else x.to(target), rtol=0, atol=0)
    assert provider.call_args.args[1] is k and provider.call_args.args[2] is sc


def test_fake_amp(providers):
    from torch._subclasses.fake_tensor import FakeTensorMode
    for op in ("hyena", "hyena_bwd"):
        for key in ("AutocastCPU", "AutocastCUDA", "Meta"):
            assert torch._C._dispatch_has_kernel_for_dispatch_key("g30_400m::" + op, key)
    with FakeTensorMode(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        x = torch.empty(2, 4, 2, 4, 4).transpose(-1, -2)
        k, sc = torch.empty(1, 2, 7, 7), torch.empty(4)
        y, xr, xi = g._hyena(x, k, sc, 3, 3)
        assert y.is_contiguous() and y.dtype == g._BF and y.shape == x.shape
        grads = g._hyena_bwd(x, k, sc, y, xr, xi, 3, 3)
        assert [v.shape for v in grads] == [x.shape, k.shape, sc.shape]


def test_fake_cuda_production_shapes(providers, monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode
    monkeypatch.setattr(g, "_sm103", lambda x: x.is_cuda)
    with FakeTensorMode():
        x = torch.empty(g._X, dtype=g._BF, device="cuda")
        k = torch.empty(g._FILTER, device="cuda")
        sc = torch.empty(2048, device="cuda")
        y, xr, xi = g._hyena(x, k, sc, 63, 63)
        assert xr.shape == xi.shape == g._SPEC
        assert all(t.is_contiguous() and t.dtype == g._BF for t in (y, xr, xi))
        dx, dk, ds = g._hyena_bwd(x, k, sc, y, xr, xi, 63, 63)
        assert dx.shape == x.shape and dk.shape == k.shape and ds.shape == sc.shape
        assert dk.dtype == ds.dtype == torch.float32 and dx.dtype == g._BF
        # First and last spectrum dimensions are equal, so this changes only the layout.
        bad_spec = (xr.new_empty(1), xr.float(), torch.empty(g._SPEC, dtype=g._BF), xr.transpose(0, -1))
        for bad_dy in (y.new_empty(1), torch.empty(g._X, dtype=g._BF)):
            with pytest.raises(ValueError, match="gradient or spectrum"):
                g._hyena_bwd_fake(x, k, sc, bad_dy, xr, xi, 63, 63)
        for bad in bad_spec:
            for r, i in ((bad, xi), (xr, bad)):
                with pytest.raises(ValueError, match="gradient or spectrum"):
                    g._hyena_bwd_fake(x, k, sc, y, r, i, 63, 63)


def test_forward_amp_preserves_fake_cuda_double(providers):
    from torch._subclasses.fake_tensor import FakeTensorMode
    with FakeTensorMode():
        x = torch.empty(g._X, dtype=torch.float64, device="cuda")
        k, sc = torch.empty(g._FILTER, device="cuda"), torch.empty(2048, device="cuda")
        y, xr, xi = g._forward_amp(x, k, sc, 63, 63)
        assert y.dtype == torch.float64 and xr.numel() == xi.numel() == 0


def test_hyena_fake_delegates_fallback(providers, monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode
    with FakeTensorMode():
        x, k, sc = torch.empty(3), torch.empty(4), torch.empty(5)
        fwd = Mock(return_value=torch.empty(7))
        bwd = Mock(return_value=(torch.empty(8), torch.empty(9), torch.empty(10)))
        monkeypatch.setattr(torch.ops.second_opt, "hyena640_fftconv2d_fwd", fwd)
        monkeypatch.setattr(torch.ops.second_opt, "hyena640_fftconv2d_bwd", bwd)
        y, xr, xi = g._hyena_fake(x, k, sc, 3, 4)
        assert y is fwd.return_value and xr.numel() == xi.numel() == 0
        fwd.assert_called_once_with(x, k, sc, 3, 4)
        # Empty spectra force fallback even on a matching device and geometry.
        monkeypatch.setattr(g, "_geometry", lambda *args: True)
        monkeypatch.setattr(g, "_sm103", lambda x: True)
        assert g._hyena_bwd_fake(x, k, sc, y, xr, xi, 3, 4) is bwd.return_value
        bwd.assert_called_once_with(x, k, sc, y, 3, 4)


def _ddp(device):
    import torch.distributed as dist
    if dist.is_initialized():
        pytest.skip("requires a fresh process group")
    if device == "cpu":
        from torch.testing._internal.distributed.fake_pg import FakeStore
        dist.init_process_group("fake", rank=0, world_size=1, store=FakeStore())
    else:
        dist.init_process_group("nccl", rank=0, world_size=1, store=dist.HashStore())
    try:
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.k = torch.nn.Parameter(torch.randn(1, 2, 7, 7, device=device))
                self.sc = torch.nn.Parameter(torch.randn(4, device=device))

            def forward(self, x):
                return g._hyena(x, self.k, self.sc, 3, 3)[0]

        m = Block()
        x = torch.randn(2, 4, 2, 4, 4, device=device)
        with g.install_g30_400m_sub1000(m):
            compiled = torch.compile(m, backend="aot_eager" if device == "cpu" else "inductor", fullgraph=True)
            ddp = torch.nn.parallel.DistributedDataParallel(compiled, static_graph=True)
            if device == "cpu":
                def identity(state, bucket):
                    result = torch.futures.Future()
                    result.set_result(bucket.buffer())
                    return result
                ddp.register_comm_hook(None, identity)
            for _ in range(2):
                ddp.zero_grad(set_to_none=True)
                with torch.amp.autocast(device, dtype=torch.bfloat16):
                    y = ddp(x)
                y.float().square().mean().backward()
                assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
    finally:
        dist.destroy_process_group()


def test_cpu_ddp_static_graph(providers):
    _ddp("cpu")


@gpu1
def test_gpu1_ddp_static_graph(providers):
    _ddp("cuda")


@gpu1
@pytest.mark.parametrize("blhd", [True, False])
def test_gpu1_native_cudnn_pad_and_guard(providers, blhd):
    a, _, g29 = providers
    q, k, v, _, do, _, qs, bs, sm, dt = _inputs("cuda", blhd, 65544, 19464, 16)
    assert a.is_cudnn_fp8_sdpa_available(q.device)
    ring = a.create_s15_amax_ring(q.device)
    ds = a._s15_get_ds_ring(ring)
    ptr = ds.data_ptr() + 20
    qs[:3] = 1.
    bs[1] = 448.
    bs[2] = 1. / 448.
    o, stats = a._s15_cudnn_fp8_exec_fwd(q, k, v, qs, sm, dt)
    args = q, k, v, o, do, stats, qs, bs, sm, dt
    with g29.install_g29_400m_sub900():
        ref = a._s15_cudnn_fp8_exec_bwd(*args, ds_amax_ptr=ptr)
        history = ds.clone()
        ds.zero_()
        with g.install_g30_400m_sub1000(enable_padding=True):
            got = a._s15_cudnn_fp8_exec_bwd(*args, ds_amax_ptr=ptr)
            assert g.g30_status()["padded"] == 1
            assert torch.equal(ds, history)
            for actual, expected in zip(got, ref):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            stats[0, 0, 0] = -3.
            a._s15_cudnn_fp8_exec_bwd(*args, ds_amax_ptr=ptr)
            assert g.g30_status()["replayed"] == 1


@gpu1
@pytest.mark.parametrize("hist", [0., 4.])
def test_gpu1_native_do(providers, hist):
    a, _, _ = providers
    x = torch.randn(g._Q, device="cuda", dtype=g._BF).flatten()
    qs = torch.tensor([1., 1., 1., 3.], device="cuda")
    ds = torch.zeros(6, device="cuda")
    ds[4] = hist

    def run():
        ring = a.create_s15_amax_ring(x.device)
        ring.view(torch.float32)[3, 4:] = 2.
        out, bs = torch.empty_like(x, dtype=g._FP8), qs.new_empty(3)
        args = x, ring, qs, out, bs, x.numel(), 2.5, 0.022, ds.view(torch.int32), 1.25
        a._s15_fast_triton_launch(a._s15_fp8_do_delayed_quant_kernel, ("test_g30",), (320,), args,
                                  dict(UPDATE_NEXT=True, BLOCK=8192, HAS_DS_HIST=True, num_warps=8), x.device)
        return out.view(torch.uint8), ring, bs

    ref = run()
    with g.install_g30_400m_sub1000():
        got = run()
        assert g.g30_status()["quantized"] == 1
    for actual, expected in zip(got, ref):
        assert torch.equal(actual, expected)


@gpu1
def test_gpu1_saved_fft_fullgraph(providers):
    _, w, g29 = providers
    x = torch.randn(g._X, device="cuda", dtype=g._BF, requires_grad=True)
    k = (torch.randn(g._FILTER, device="cuda") * 0.01).requires_grad_()
    sc = torch.randn(2048, device="cuda", requires_grad=True)
    dy = torch.randn_like(x)

    def run(fn):
        with torch.amp.autocast("cuda", dtype=g._BF):
            y = fn(x, k, sc, 63, 63)
        return y, *torch.autograd.grad(y, (x, k, sc), dy)

    with g29.install_g29_400m_sub900():
        ref = run(w.triton_hyena_fftconv2d_640)
        with g.install_g30_400m_sub1000():
            got = run(torch.compile(w.triton_hyena_fftconv2d_640, fullgraph=True))
            assert g.g30_status()["spectra_reused"] == 1
    for actual, expected in zip(got, ref):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0, check_stride=True)


def _compare_pack(device):
    # Start at group 1 and span a group boundary in each batch. Keep
    # production strides within each spectrum and exercise all 65 bins.
    w, g29 = (importlib.import_module(name) for name in (g._HYENA, g._G29))
    tab = w._w10_get_1d_dft_tables(64, 127, 128, 63, torch.device(device))
    x = torch.randn((2, 24, 16, 64, 64), dtype=g._BF, device=device)
    for prefix in ("Wr", "Wrg"):
        wr, wi = tab[prefix + "_re"], tab[prefix + "_im"]
        assert wi[:, 64].abs().max() > 0
        ref = [x.new_empty((2, 65, 64, 256)) for _ in range(2)]
        got = [torch.full_like(t, torch.nan) for t in ref]
        for kernel, out in ((g29._g29_rfft_pack_kernel, ref), (g._g30_rfft_pack_kernel, got)):
            kernel[(8, 128)](x, wr, wi, *out, 1, C=24, GT=128, P=256, num_warps=4, num_stages=1)
        for actual, expected in zip(got, ref):
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@gpu1
def test_gpu1_rfft_pack():
    _compare_pack("cuda")


def _interpret():
    """Run real kernel bodies on small CPU tensors, including the guard's layout map."""
    torch.manual_seed(81)
    for blhd in (True, False):
        _, k, v, o, do, stats, _, bs, sm, _ = _inputs("cpu", blhd)
        stats.uniform_(2., 12.)
        kp, vp = g._pad_pair(k, v)
        a, b = torch.empty_like(kp), torch.empty_like(vp)
        outer = 2 if blhd else 4
        inner, width = k.numel() // outer, kp.numel() // outer
        g._g30_kv_kernel[(triton.cdiv(width, 2048), outer)](
            *(x.view(torch.uint8) for x in (k, v, a, b)), inner, width)
        for actual, expected in ((a, kp), (b, vp)):
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        # FP8 decoding in the interpreter differs across Triton releases.
        # Use decoded dO here. GPU1 exercises the e4m3 conversion.
        do = do.float()
        part = torch.empty(stats.numel() // 8)
        g._g30_bound_kernel[(part.numel(),)](o, do, stats, bs, part, sm, 2, 24, blhd)
        prod = g._physical(o.float() * do, blhd).reshape(-1, 128)
        z = g._physical(stats, blhd).reshape(-1)
        bound = (prod.sum(-1).abs() + prod.abs().sum(-1) / 1024) * sm * (-z).exp() * 1.01
        torch.testing.assert_close(part, bound.view(-1, 8).amax(1), rtol=1.e-5, atol=1.e-7)
    inp = torch.zeros(1025)
    inp[-1] = 5.
    blocks = torch.empty(2)
    g._g30_max_kernel[(2,)](inp, blocks, inp.numel())
    accept = torch.empty((), dtype=torch.int32)
    for peak in (3., 5., 6., float("inf"), float("nan")):
        g._g30_decide_kernel[(1,)](blocks, torch.tensor(peak), accept, 2)
        assert bool(accept) == (peak == 6.)

    x = torch.zeros(4 * 2048, dtype=g._BF)
    x[0], x[2048], x[4096], x[-1] = 1., -2., 3., -4.
    x[1], x[2049] = torch.nan, torch.inf
    ring = torch.zeros(24, dtype=torch.int32)
    part = torch.zeros(1024, dtype=torch.int32)
    ds = torch.zeros(6, dtype=torch.int32)
    g._g30_do_kernel[(3,)](x, ring, torch.empty_like(x, dtype=g._FP8), part, 2.5, TILES=4)
    assert part[:3].view(torch.float32).tolist() == [4., 2., 3.]
    bwd = torch.empty(3)
    for current, hist, prev in [(0., 0., 3.), (2., 8., 7.)]:
        ring.view(torch.float32)[22:] = torch.tensor([current, prev])
        ds.view(torch.float32)[4] = hist
        g._g30_finish_kernel[(1,)](ring, torch.ones(4), bwd, ds, part, 2.5, 0.25, 1.25)
        a = current * 2.5 if current else .5
        est = max(a * .25, hist * 1.25)
        torch.testing.assert_close(bwd, torch.tensor([a/448, 448/est, est/448]))
        assert ring.view(torch.float32)[23] == max(4., prev)
    x, dy = (torch.randint(-3, 4, (2, 65536)).bfloat16() for _ in range(2))
    result = torch.zeros(2, 4)
    g._g30_ds_kernel[(2, 2)](x, dy, result)
    assert torch.equal(result[:, :2], (x.float() * dy).view(2, 2, -1).sum(-1))
    _compare_pack("cpu")


def test_triton_cpu_interpreter():
    subprocess.run([sys.executable, "-B", __file__, "--interpret"], check=True,
                   env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "TRITON_INTERPRET": "1",
                        "PYTHONDONTWRITEBYTECODE": "1"})


if __name__ == "__main__":
    if sys.argv[1:] == ["--interpret"]:
        _interpret()
    else:
        g.main()
