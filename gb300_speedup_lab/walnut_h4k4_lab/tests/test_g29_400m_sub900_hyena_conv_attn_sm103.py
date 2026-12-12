"""G29 operator, installation, CPU, offline Blackwell and GPU1 parity tests."""
import contextlib
import itertools
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from gb300_speedup_lab.walnut_h4k4_lab import g29_400m_sub900_hyena_conv_attn_sm103 as g


def _gpu1():
    return (os.environ.get("CUDA_VISIBLE_DEVICES") == "1" and torch.cuda.is_available()
            and torch.cuda.get_device_capability(0) == (10, 3))


requires_sm103 = pytest.mark.skipif(not _gpu1(), reason="requires CUDA_VISIBLE_DEVICES=1 and sm_103")


def _specs():
    for fn, types in [
        (g._g29_rfft_pack_kernel, "*bf16 *fp32 *fp32 *bf16 *bf16 i32"),
        (g._g29_irfft_unpack_kernel, "*bf16 *bf16 *bf16 *fp32 *fp32 *fp32 *bf16 i32"),
    ]:
        yield fn, types, dict(C=2048, GT=128, P=256), dict(num_stages=1)
    for h, c in [(1024, 32), (512, 64), (256, 128)]:
        yield (g._g29_dw_wgrad_kernel, "*bf16 *bf16 *fp32",
               dict(H=h, W=h, C=c, BW=8 if c <= 64 else 4), dict(num_stages=1))
    for mode in (1, 2):
        yield g._g29_gelu_recompute_kernel, "*bf16 *bf16 *bf16 i32", dict(MODE=mode), dict(maxnreg=128)
    for residual in (True, False):
        yield (g._g29_asymkv_kernel, "*bf16 *bf16 *fp32 *bf16 *fp32 *bf16 *bf16 i32 i32 i32 i32 i32",
               dict(C=2048, EPS=1e-6, HAS_RES=residual), dict(maxnreg=128))
    for update, ds in itertools.product((False, True), repeat=2):
        yield (g._g29_do_quant_kernel, "*bf16 *i32 *i32 *i32 *fp32 *fp8e4nv *fp32 i32 fp32 fp32 fp32 fp32 fp32",
               dict(UPDATE_NEXT=update, HAS_DS=ds), {})
    yield g._g29_do_amax_kernel, "*i32 *i32 i32", {}, {}


def test_offline_sm103a_spills(monkeypatch):
    """Assemble the aligned production signatures without a CUDA driver."""
    ptxas = Path(triton.__file__).parent / "backends/nvidia/bin/ptxas-blackwell"
    if not ptxas.is_file():
        pytest.skip("Blackwell assembler unavailable")
    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setattr(triton.knobs.cache, "dir", tmp)
        for fn, types, constants, options in _specs():
            sig = dict(zip(fn.arg_names, types.split() + ["constexpr"] * len(constants), strict=True))
            attrs = {(i,): [["tt.divisibility", 16]] for i, t in enumerate(sig.values()) if t.startswith("*")}
            obj = triton.compile(ASTSource(fn, sig, constants, attrs), target=GPUTarget("cuda", 103, 32),
                                 options={"num_warps": 4, "enable_fp_fusion": True, **options})
            ptx = obj.asm["ptx"]
            atomic = re.search(r"\b(?:atom|red)\.(?:\w+\.)*(?:global|shared)\b", ptx)
            assert atomic is None, (fn.__name__, constants, atomic)
            path = Path(tmp) / "kernel.ptx"
            path.write_text(ptx)
            for flags in ([], ["-lineinfo", "--regAllocOptLevel=2"]):
                result = subprocess.run([str(ptxas), "-v", "--gpu-name=sm_103a", "-O3", *flags,
                                         str(path), "-o", os.devnull], check=True, capture_output=True, text=True)
                sizes = re.findall(r"(\d+) bytes (?:stack frame|spill stores|spill loads)", result.stderr)
                assert sizes == ["0", "0", "0"], (fn.__name__, constants, flags, result.stderr)


@pytest.fixture(scope="module")
def providers():
    from gb300_speedup_lab.walnut_h4k4_lab import g25_1024_decoder_stem_fusions_sm103 as conv
    from gb300_speedup_lab.walnut_h4k4_lab import g26_1024_fp8sdpa_bwd_pad128_sm103 as attn
    return conv, attn


def test_clean_imports():
    import ast
    tree = ast.parse(Path(g.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(a.name.split(".")[0] in sys.stdlib_module_names | {"torch", "triton"} for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module.split(".")[0] in sys.stdlib_module_names | {"torch", "triton"}


def test_lifecycle_and_composition(providers, monkeypatch):
    conv, attn = providers
    model = torch.nn.Linear(4, 2)
    params = tuple(model.parameters())
    old = conv._cnx_wide_bwd_op, attn._g26_bf16_norm1_asymkv_qkv_fwd
    with g.install_g29_400m_sub900(model) as h:
        assert h.report["refs"] == 1
        assert conv._cnx_wide_bwd_op is g._cnx_bwd
        assert attn._g26_bf16_norm1_asymkv_qkv_fwd is g._asymkv_qkv
        h2 = g.install_g29(model)
        assert h2.report["refs"] == 2
        assert h2.uninstall()["refs"] == h2.uninstall()["refs"] == 1
    assert (conv._cnx_wide_bwd_op, attn._g26_bf16_norm1_asymkv_qkv_fwd) == old
    assert tuple(model.parameters()) == params
    assert h.uninstall() == {"refs": 0, "patched": ()}
    # Do not destroy a subsequently installed wrapper on release.
    with monkeypatch.context() as mp:
        foreign = object()
        mp.setattr(conv, "_cnx_wide_bwd_op", old[0])
        with g.install_g29():
            conv._cnx_wide_bwd_op = foreign
            with pytest.raises(RuntimeError, match="changed"):
                g.install_g29()
        assert conv._cnx_wide_bwd_op is foreign


def test_rollback(providers, monkeypatch):
    conv, attn = providers
    before = conv._cnx_wide_bwd_op, sys.modules[g._S15]._s15_fast_triton_launch
    monkeypatch.setattr(attn, "_g26_bf16_norm1_asymkv_qkv_fwd", object())
    with pytest.raises(RuntimeError, match="Unexpected operator"):
        g.install_g29()
    assert before == (conv._cnx_wide_bwd_op, sys.modules[g._S15]._s15_fast_triton_launch)
    assert g.g29_status()["refs"] == 0


def test_fallback_for_unknown_launchers():
    from types import SimpleNamespace
    sentinel = object()
    kernel = object()
    host = SimpleNamespace(_w10_rfft1d_pack_kernel=kernel, _s15_fp8_do_delayed_quant_ds_ptr_kernel=kernel)
    calls = []

    def original(*args, **kw):
        calls.append((args, kw))
        return sentinel

    assert g._hyena_launch(host, original)(kernel, "rfft1d_pack", (), (8,), (), {}, "cpu",
                                            allow_fast=False) is sentinel
    assert g._attention_launch(host, original)(kernel, (), (8,), (), {}, "cpu") is sentinel
    assert len(calls) == 2 and calls[0][1] == {"allow_fast": False}


def _compare(fn, inputs, *, compile_backend=None, amp=False):
    """Compare outputs and all incoming gradients including absent gradients."""
    device = inputs[0].device.type

    tangents = []

    def run(call):
        xs = tuple(t.detach().requires_grad_(t.requires_grad) for t in inputs)
        with torch.amp.autocast(device, enabled=amp, dtype=torch.bfloat16):
            values = call(*xs)
            ys = values if isinstance(values, tuple) else (values,)
        if not tangents:
            tangents.extend(torch.randn_like(y) for y in ys)
        grads = torch.autograd.grad(ys, tuple(t for t in xs if t.requires_grad), tangents, allow_unused=True)
        return tuple(t.detach() if t is not None else None for t in (*ys, *grads))

    ref = run(fn)
    with g.install_g29():
        tested = torch.compile(fn, fullgraph=True, backend=compile_backend) if compile_backend else fn
        actual = run(tested)
    for got, want in zip(actual, ref, strict=True):
        if want is None:
            assert got is None
        else:
            torch.testing.assert_close(got, want, rtol=0, atol=0, check_stride=True)


def _conv_case(conv, device, mode, partial=False):
    def rand(*shape):
        return torch.randn(*shape, device=device, requires_grad=True)
    c, mid = 128, 512
    h = rand(2, c, 3, 5).to(memory_format=torch.channels_last)
    w1 = rand(mid, c, 1, 1).to(memory_format=torch.channels_last)
    w2 = rand(c, mid, 1, 1)
    if partial:
        w2 = w2.detach()

    def call(h, x, w1, w2):
        return conv.g25_convnext_pw_mlp_resid(h, x, w1, w2, gelu_approximate=mode)
    return call, (h, rand(*h.shape), w1, w2)


def _attention_case(attn, device, residual, h=4, only_k=False):
    b, t, w, prefix = 2, 3, 4, 3
    c = 2048 if device == "cuda" else 32
    length = prefix + t*h*w

    def rand(*shape, dtype=torch.float32):
        return torch.randn(*shape, dtype=dtype, device=device, requires_grad=True)

    def call(x, r, nw, wq, wk, wv):
        xs, q, k, v = attn.g26_bf16_norm1_asymkv_qkv(x, r if residual else None, nw, wq, wk, wv,
                                                     b, length, prefix, t, h, w, 2, 1e-6)
        if only_k:
            return k
        return (xs, q, k, v) if residual else (q, k, v)

    x = rand(b*length, c, dtype=torch.bfloat16)
    return call, (x, rand(*x.shape, dtype=x.dtype), rand(c), rand(32, c), rand(16, c), rand(16, c))


@pytest.mark.parametrize("mode,partial", [("none", False), ("tanh", False), ("none", True)])
def test_cpu_conv_autocast(providers, mode, partial):
    _compare(*_conv_case(providers[0], "cpu", mode, partial), amp=True, compile_backend="aot_eager")


@pytest.mark.parametrize("residual,h,partial", [(True, 4, False), (False, 4, False), (True, 3, True)])
def test_cpu_asymkv_autocast(providers, residual, h, partial):
    _compare(*_attention_case(providers[1], "cpu", residual, h, partial), amp=True, compile_backend="aot_eager")


@pytest.mark.parametrize("stacked", [False, True])
@torch.no_grad()
def test_cpu_asymkv_causal_requires_mask(providers, monkeypatch, stacked):
    attn = providers[1]
    mod = attn.FlashAttention3D(128, qk_norm=False, use_3d_rope=False, use_out_proj=False,
                                backend="pytorch", asym_kv_pool=True, asym_kv_min_hw=2)
    mod.wq.weight.zero_()
    mod.wk.weight.zero_()
    mod.wv.weight.copy_(torch.eye(128))
    # One prefix and four prompt tokens, then four queries sharing one future K/V.
    x = torch.zeros(1, 9, 128)
    x[:, 5:] = 6.
    geom = dict(grid_thw=(2, 2, 2), n_prefix_tokens=1)
    mask = torch.ones(9, 6, dtype=torch.bool)
    mask[:5, 5] = False
    with (attn.install_g26a(mod) if stacked else contextlib.nullcontext()), g.install_g29(mod):
        with monkeypatch.context() as mp:
            # Fail even on CPU if the unmasked request reaches FP8 eligibility.
            mp.setattr(sys.modules[g._S15], "_can_use_s15_on_fa3d",
                       lambda *a, **kw: pytest.fail("causal flag dropped before S15"))
            with pytest.raises(ValueError, match="causal attn_mask"):
                mod(x, **geom, is_causal=True)
        mod.is_causal = True
        with pytest.raises(ValueError, match="causal attn_mask"):
            mod(x, **geom, attn_mask=mask[:1])
        out, kv = mod(x, **geom, attn_mask=mask, return_kv=True)
        assert kv[0].shape[1] == 6
        torch.testing.assert_close(out, x / 6)
        torch.testing.assert_close(mod(x, **geom, is_causal=False), torch.ones_like(x))
        with pytest.raises(ValueError, match="causal attn_mask"):
            mod(x, **geom, external_kv=kv, is_causal=True)
        torch.testing.assert_close(mod(x, **geom, external_kv=kv, attn_mask=mask), out)
        # A single frame has equal lengths and keeps ordinary causal SDPA.
        dense = x[:, 4:8]
        expected = dense.cumsum(1) / torch.arange(1, 5).view(1, 4, 1)
        torch.testing.assert_close(mod(dense, grid_thw=(1, 2, 2), is_causal=True), expected)


def test_fake_and_autocast(providers):
    for name in ("cnx_wide_bwd", "asymkv_qkv"):
        for key in ("Meta", "AutocastCPU", "AutocastCUDA"):
            assert torch._C._dispatch_has_kernel_for_dispatch_key("g29_400m::" + name, key)
    with torch._subclasses.fake_tensor.FakeTensorMode(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        x = torch.empty(2*65544, 2048, dtype=torch.bfloat16)
        w = torch.empty(2048, 2048)
        out = g._asymkv_qkv(x, x, torch.empty(2048), w, w, w, 2, 65544, 8, 16, 64, 64, 2, 1e-6, True)
        assert out[3].shape == (2*19464, 2048)
        assert out[1].dtype == torch.float32 and out[4].dtype == torch.bfloat16
        h = torch.empty(32, 128, 256, 256, memory_format=torch.channels_last)
        w1 = torch.empty(512, 128, 1, 1, memory_format=torch.channels_last)
        w2 = torch.empty(128, 512, 1, 1)
        dh, dw1, empty = g._cnx_bwd(h, h, torch.empty(32*256*256, 512), w1, w2, 1, True, True, False)
        assert dh.stride() == h.stride() and dw1.stride() == w1.stride() and empty.numel() == 0


def _interpreted_math():
    # Small exact integers avoid depending on emulation of TF32 MMA and
    # bfloat rounding. Check nonzero group offset, two batches and Nyquist.
    torch.manual_seed(92)
    torch.set_num_threads(1)
    x = torch.randint(-2, 3, (2, 4, 16, 64, 64)).bfloat16()
    wr = torch.zeros(64, 128)
    wr[:, :64] = torch.eye(64)
    wr[0, 64] = 1
    wi = torch.zeros_like(wr)
    wi[:, :64] = torch.eye(64).flip(0)
    re, im = (torch.empty(65, 64, 64, dtype=x.dtype) for _ in range(2))
    g._g29_rfft_pack_kernel[(2, 64)](x, wr, wi, re, im, 1, C=4, GT=32, P=64)
    ref = x[:, 2:].reshape(64, 64, 64).permute(2, 1, 0)
    assert torch.equal(re[:64], ref) and torch.equal(im[:64], ref.flip(0))
    assert torch.equal(re[64], ref[0]) and not im[64].any()
    out = torch.zeros_like(x)
    scale = torch.arange(4).float()
    g._g29_irfft_unpack_kernel[(2, 64)](
        re, im, x, scale, wr.T.contiguous(), wi.T.contiguous(), out, 1, C=4, GT=32, P=64)
    want = x[:, 2:] * scale[None, 2:, None, None, None]
    want[..., 0] += x[:, 2:, ..., 0]
    assert torch.equal(out[:, 2:], want) and not out[:, :2].any()

    data = torch.randint(0, 2, (2, 19, 64)).bfloat16() * 2 - 1
    q, xs = torch.empty_like(data), torch.empty_like(data)
    kv = data.new_empty(2, 7, 64)
    rs = torch.empty(2, 19)
    g._g29_asymkv_kernel[(7, 2)](data, data, torch.ones(64), xs, rs, q, kv, 19, 3, 7, 4, 4,
                                 C=64, EPS=0., HAS_RES=True)
    pools = data[:, 3:].reshape(2, 2, 2, 2, 2, 64).mean((2, 4))
    assert torch.equal(q, data) and torch.equal(xs, 2 * data) and (rs == 0.5).all()
    assert torch.equal(kv, torch.cat((data[:, :3], pools.flatten(1, 2)), 1))

    x, grad = (torch.randint(-2, 3, (1, 8, 16, 32)).bfloat16() for _ in range(2))
    part = torch.empty(1, 8, 32, 9)
    g._g29_dw_wgrad_kernel[(2, 4, 1)](grad, x, part, H=8, W=16, C=32, BW=8)
    padded = torch.nn.functional.pad(x, (0, 0, 1, 1, 1, 1))
    for j in range(9):
        patch = padded[:, j//3:j//3+8, j%3:j%3+16]
        want = (grad * patch).float().reshape(1, 4, 2, 2, 8, 32).sum((2, 4)).reshape(1, 8, 32)
        assert torch.equal(part[..., j], want)

    # Three persistent CTAs, with a second iteration and a masked tail.
    do = torch.zeros(3 * 2048 + 1, dtype=torch.bfloat16)
    do[0], do[2048], do[4096], do[-1] = 1., -2., 3., -4.
    do[1], do[2049] = float("nan"), float("inf")
    ring = torch.zeros(24, dtype=torch.int32)
    part = torch.empty(3, dtype=torch.int32)
    g._g29_do_quant_kernel[(3,)](
        do, ring, ring, part, torch.ones(4), torch.empty_like(do, dtype=torch.float8_e4m3fn),
        torch.empty(3), do.numel(), 1., .25, 1., .01, 1., UPDATE_NEXT=True, HAS_DS=False)
    assert part.view(torch.float32).tolist() == [4., 2., 3.]
    for previous in (1., 5.):
        ring.view(torch.float32)[23] = previous
        g._g29_do_amax_kernel[(1,)](part, ring, part.numel())
        assert ring.view(torch.float32)[23] == max(previous, 4.)
        assert not ring[:23].any()


def test_triton_cpu_interpreter():
    # Triton selects its interpreter at import time.
    subprocess.run([sys.executable, "-B", __file__, "--interpret"], check=True,
                   env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "TRITON_INTERPRET": "1",
                        "PYTHONDONTWRITEBYTECODE": "1"})


def _ddp(providers, device):
    import torch.distributed as dist
    if dist.is_initialized():
        pytest.skip("requires an isolated process group")
    if device == "cpu":
        from torch.testing._internal.distributed.fake_pg import FakeStore
        dist.init_process_group("fake", rank=0, world_size=1, store=FakeStore())
    else:
        dist.init_process_group("nccl", rank=0, world_size=1, store=dist.HashStore())
    try:
        call, tensors = _attention_case(providers[1], device, True)

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weights = torch.nn.ParameterList([torch.nn.Parameter(t) for t in tensors[2:]])

            def forward(self, x, residual):
                return call(x, residual, *self.weights)

        def identity(state, bucket):
            fut = torch.futures.Future()
            fut.set_result(bucket.buffer())
            return fut

        model = Block()
        with g.install_g29(model):
            compiled = torch.compile(model, fullgraph=True, backend="aot_eager" if device == "cpu" else "inductor")
            ddp = torch.nn.parallel.DistributedDataParallel(compiled, static_graph=True)
            if device == "cpu":
                ddp.register_comm_hook(None, identity)
            for _ in range(2):
                ddp.zero_grad(set_to_none=True)
                with torch.amp.autocast(device, dtype=torch.bfloat16):
                    values = ddp(*tensors[:2])
                sum(v.float().sum() for v in values).backward()
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    finally:
        dist.destroy_process_group()


def test_cpu_static_graph_fake_group(providers):
    _ddp(providers, "cpu")


@pytest.fixture
def launches(monkeypatch):
    # Check the selected specialization, so an accidental fallback cannot
    # pass parity by comparing the baseline to itself.
    seen = set()

    class Probe:
        def __init__(self, kernel):
            self.kernel = kernel

        def __getitem__(self, grid):
            def invoke(*args, **kwargs):
                compiled = self.kernel[grid](*args, **kwargs)
                assert compiled.n_spills == 0
                seen.add(self.kernel.__name__)
                return compiled
            return invoke

    for name, fn in vars(g).items():
        if name.startswith("_g29_") and name.endswith("_kernel"):
            monkeypatch.setattr(g, name, Probe(fn))
    return seen


@requires_sm103
def test_gpu_static_graph_nccl(providers):
    _ddp(providers, "cuda")


@requires_sm103
@pytest.mark.parametrize("residual", [False, True])
def test_gpu_asymkv(providers, residual, launches):
    _compare(*_attention_case(providers[1], "cuda", residual), compile_backend="inductor", amp=True)
    assert "_g29_asymkv_kernel" in launches


@requires_sm103
@pytest.mark.parametrize("mode", ["none", "tanh"])
def test_gpu_conv(providers, mode, launches):
    _compare(*_conv_case(providers[0], "cuda", mode), compile_backend="inductor", amp=True)
    assert "_g29_gelu_recompute_kernel" in launches


@requires_sm103
def test_gpu_hyena(providers, launches):
    hyena = sys.modules[g._HYENA]
    x = torch.randn(1, 2048, 16, 64, 64, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    k = torch.randn(1, 256, 127, 127, device="cuda", requires_grad=True) * 0.01
    sc = torch.randn(2048, device="cuda", requires_grad=True)
    _compare(lambda a, b, c: hyena.triton_hyena_fftconv2d_640(a, b, c, 63, 63),
             (x, k, sc), compile_backend="inductor", amp=True)
    assert "_g29_rfft_pack_kernel" in launches
    assert "_g29_irfft_unpack_kernel" in launches


@requires_sm103
@pytest.mark.parametrize("h,c", [(1024, 32), (512, 64), (256, 128)])
def test_gpu_dw(providers, h, c, launches):
    dw = sys.modules["second_opt.vos.models"]._get_fused_gn()
    x = torch.randn(1, c, h, h, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weights = tuple(torch.randn(*s, device="cuda", requires_grad=True) for s in ((c, 1, 3, 3), (c,), (c,)))
    _compare(lambda *t: dw.fused_dw3x3_gn(*t, num_groups=8),
             (x.to(memory_format=torch.channels_last), *weights), compile_backend="inductor", amp=True)
    assert "_g29_dw_wgrad_kernel" in launches


@requires_sm103
@pytest.mark.parametrize("bhld", [False, True])
def test_gpu_delayed_sdpa(providers, bhld, launches):
    s15 = sys.modules[g._S15]
    inputs = [torch.randn(2, length, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
              for length in (520, 264, 264)]
    do = torch.randn_like(inputs[0]).transpose(1, 2)
    if bhld:
        do = do.contiguous()

    def pair():
        ring = s15.create_s15_amax_ring(inputs[0].device)
        for _ in range(2):
            out = s15.s15_fa3d_qkv_prep_fp8_sdpa(*inputs, amax_ring=ring, out_bhld=bhld)
            grads = torch.autograd.grad(out, inputs, do)
        return out, *grads, ring

    ref = pair()
    with g.install_g29():
        got = pair()
    for actual, expected in zip(got, ref, strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert "_g29_do_quant_kernel" in launches
    assert "_g29_do_amax_kernel" in launches


def _bench(enable):
    """Run one arm per fresh process with Flagship v3 on PYTHONPATH."""
    import json
    import statistics
    import time

    if not _gpu1():
        raise SystemExit("The benchmark requires GPU1 (CUDA_VISIBLE_DEVICES=1) on sm_103")
    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile, patch_channels_last_1x1
    from gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa import patch_fa3d_fused_fp8_sdpa
    from gb300_speedup_lab.fp8_trunk.gluon_mxfp8_s15c_sm103 import patch_trunk_wave13_mxfp8_sm103
    from gb300_speedup_lab.walnut_h4k4_lab import stack_435353a_on_h4k4 as stack
    from gb300_speedup_lab.walnut_h4k4_lab import alf_and_query_mask_dropin as ALF
    from gb300_speedup_lab.walnut_h4k4_lab.g25_1024_anchorcv_mfbank_sm103 import install_g25b2
    from gb300_speedup_lab.walnut_h4k4_lab.g25_1024_decoder_stem_fusions_sm103 import install_g25b1
    from gb300_speedup_lab.walnut_h4k4_lab.g26_1024_fp8sdpa_bwd_pad128_sm103 import install_g26a
    from gb300_speedup_lab.walnut_h4k4_lab.g26_1024_hyena_prefft_bwd_sm103 import install_g26b
    from gb300_speedup_lab.walnut_h4k4_lab.g26_1024_gmoe_dau_swiglu_router_sm103 import install_g26c
    from gb300_speedup_lab.walnut_h4k4_lab.g27_1024_mxfp8_dualquant_dswiglu_sm103 import install_g27a
    from gb300_speedup_lab.walnut_h4k4_lab.g27_1024_conv_okls_sm103 import install_g27c
    from gb300_speedup_lab.walnut_h4k4_lab.g28_flagship_v3_compat_fast_teacher_sm103 import install_g28a_flagship_v3_compat
    from gb300_speedup_lab.walnut_h4k4_lab.g28c_flagship_v3_orthogonal_sm103 import install_g28c1

    dev = torch.device("cuda", 0)
    torch.manual_seed(7001)
    frames = [torch.randn(2, 16, 3, 1024, 1024, device=dev, dtype=torch.bfloat16) for _ in range(2)]
    prompts = [(torch.rand(2, 1, 1024, 1024, device=dev) > 0.6).bfloat16() for _ in range(2)]
    masks = [(torch.rand(2, 16, 1, 1024, 1024, device=dev) > 0.65).float() for _ in range(2)]
    torch.manual_seed(1234)
    model = stack.build_walnut_h4k4_model(stack.WalnutH4K4Config(img_size=1024, t_len=16), device=dev,
        extra_kwargs=dict(use_fp8_sdpa=True, use_ptr_dist_bank=True, ptr_dist_k_fg=4, ptr_dist_k_neg=4,
                          scale_norm_dustbin=True, s4_occ_scale_norm=True, use_s4_occ_iou_head=True,
                          use_v_rmsnorm=True, vis_pre_head=True, vis_pre_into_mfbank=True, mfbank_causal_best=True,
                          mfbank_inward_logit_scale=True, gmoe_per_group_norm=True, gmoe_router_logit_scale=1.15,
                          gmoe_router_logit_softcap=3.5, gmoe_stabilize_v2=True, gmoe_yg_softcap_c=12.,
                          mem_corrupt_prob=0., mem_corrupt_noise_std=1., mem_corrupt_fp_blob_prob=0.25)).train()
    fp8 = sys.modules["second_opt.vos.fp8_linear"]
    cfg = fp8.FP8Config(recipe="mxfp8", min_dim=256, grad_dtype="e4m3fn", fp8_eval=False)
    fp8.convert_vos_trunk_to_fp8(model, cfg)
    stack._convert_gmoe_shared_to_mxfp8(model, cfg)
    if hasattr(model, "enable_channels_last_conv"):
        model.enable_channels_last_conv()
    patch_channels_last_1x1(model)
    rng = torch.Generator().manual_seed(1311)
    experts, other = [], []
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ("s4_occ_iou_head.fc2.weight" in name or "vis_pre_head" in name) and not p.abs().max().item():
                p.copy_(torch.randn(p.shape, generator=rng).to(p) * 0.03)
            if p.requires_grad:
                if p.ndim == 3 and ("experts.w1" in name or "experts.w2" in name):
                    p._gmoe_packed_3d = True
                    experts.append(p)
                else:
                    other.append(p)
        for name, buf in model.named_buffers():
            if name.endswith("route_bias"):
                buf.copy_(torch.randn(buf.shape, generator=rng).to(buf) * 0.08)
    groups = [{"params": p, "name": n, "cautious": True, "cautious_wd": True}
              for p, n in ((other, "matrix_and_aux"), (experts, "aux_experts"))]
    opt = sys.modules["second_opt.optimizers.common"].CautiousAdamW(
        groups, lr=1e-4, weight_decay=0.05, cautious=True, cautious_wd=True, use_cudagraph=True)
    patch_fa3d_fused_fp8_sdpa(model)
    patch_trunk_wave13_mxfp8_sm103(model)
    with contextlib.ExitStack() as cleanup:
        for install in (install_g25b1, install_g25b2, install_g26a, install_g26b, install_g26c, install_g27a):
            cleanup.callback(install(model).uninstall)
        cleanup.callback(install_g27c(model=model, optimizer=opt, enable_okls_opt_overhaul=False).uninstall)
        cleanup.callback(install_g28a_flagship_v3_compat(model=model, optimizer=opt).uninstall)
        c1 = install_g28c1(model, optimizer=opt)
        cleanup.callback(c1.uninstall)
        if not c1.report["installed"]:
            raise RuntimeError(c1.report)
        if enable:
            cleanup.enter_context(g.install_g29(model, optimizer=opt))
        # G28A replaces this builder with the Flagship v3 implementation at install time.
        criterion = ALF.build_walnut_h4k4_gen20d_criterion(dev)
        apply_regional_compile(model, criterion=criterion, mode="default", dynamic=False)

        def step():
            opt.zero_grad(set_to_none=True)
            for frame, prompt, mask in zip(frames, prompts, masks):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    o = model(frame, prompt, return_aux=True)
                    loss, _ = criterion(o["mask_logits"], mask, occ_logits=o.get("occ_logits"),
                                        aux_mask_logits=o.get("aux_mask_logits"),
                                        pass1_mask_logits_s4=o.get("pass1_mask_logits_s4"), return_metrics=False)
                    loss = loss.float() / 2
                loss.backward()
            opt.step()
            return loss.detach()

        for _ in range(3):
            step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(5):
            start = time.perf_counter()
            last = step()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
        print(json.dumps(dict(arm="g29" if enable else "base_c1", step_ms=times,
                              step_ms_median=statistics.median(times), last_micro_loss=float(last),
                              peak_alloc_GB=torch.cuda.max_memory_allocated() / 2**30, hooks=g.g29_status())))


if __name__ == "__main__":
    if sys.argv[1:] == ["--interpret"]:
        _interpreted_math()
    elif sys.argv[1:] in (["--bench"], ["--bench-c1"]):
        _bench(sys.argv[1] == "--bench")
    else:
        raise SystemExit("Use --bench or --bench-c1 with the Flagship v3 environment on GPU1")
