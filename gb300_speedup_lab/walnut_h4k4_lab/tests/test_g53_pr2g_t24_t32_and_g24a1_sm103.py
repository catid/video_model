"""G53 admission, isolated PR-2G equivalence, actual launches and replay gates."""
from contextlib import ExitStack, nullcontext
import gc
import hashlib
import json
import os
import tempfile
from pathlib import Path
import weakref

import pytest
import torch
from torch import nn
import torch.distributed as dist

from gb300_speedup_lab.walnut_h4k4_lab import g53_pr2g_t24_t32_and_g24a1_sm103 as g

ck, g46 = g.g45.ck, g.g46
PR2G = g46.bank is not None and Path(g46.bank.__file__).resolve().parents[2] == g._SRC
pr2g = pytest.mark.skipif(not PR2G, reason="requires PR-2G v6")
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires guarded SM103 GPU1")
SHAPES = [(b, t) for b in (1, 2) for t in g._FRAMES]


@pytest.fixture(autouse=True)
def clean():
    torch.manual_seed(53)
    assert not g.g53_status()["installed"]
    yield
    assert not g.g53_status()["installed"] and not g46.g46_status()["installed"]


@pytest.fixture(scope="session")
def evidence():
    data = dict(corr={}, g46={}, g24a1={}, opcheck={}, ddp={}, causality={})
    yield data
    path = os.environ.get("G53_EVIDENCE")
    if path:
        assert Path(path).parent.resolve() == g._WORK and torch.cuda.is_available()
        data["trunk_ptx"] = g._trunk_audit()
        Path(path).write_text(json.dumps(data, indent=2, allow_nan=False))


def test_source_boundary():
    if PR2G:
        g._check_source()
    else:
        with pytest.raises(RuntimeError, match="expected PR-2G|mixed source tree"), g.install_g53():
            pytest.fail("accepted a foreign source tree")


@pr2g
@pytest.mark.parametrize("t", g._FRAMES)
def test_control(t):
    h = g._harness(t, 6, 6)
    cfg = h.spec(g._ARM)
    assert (h.HW, h.T, h.MBS, h.GA) == (1024, t, 2 if t == 16 else 1, 2 if t == 16 else 4)
    assert cfg["objbank_mode"] == "none" and cfg["seed"] == 1414
    assert h.MBS == cfg["micro_batch_size"] and h.GA == cfg["grad_accum"]
    assert h.SRC == g._SRC and h.WORK == g._WORK
    assert g._VERSION == "v2" and g._COMMIT.startswith("b79454a")


@pytest.mark.parametrize("b,t", SHAPES)
def test_abi(b, t):
    for key in ("mf", *g._ACV):
        layout = list(g._layout(key, b, t))
        c = 128 if key == "mf" else 192
        assert layout[0] == ((b, t, 4096, c), torch.bfloat16)
        assert g._geometry(key, (torch.empty(layout[0][0], device="meta"),)) is None
        if key == "dq":
            assert layout[-1] == ((b*t, 64), torch.float32)
        if key != "mf":
            assert layout[1] == ((b, 4096, 192), torch.bfloat16)
    # B300 lacks the separate drow kernel used by the G42 audit.
    if ck is not None and hasattr(ck, "_mf_bank_q2_bwd_drow_kernel"):
        assert len(list(g._cases(b, t))) == 7


@pr2g
def test_lifecycle_and_ownership(monkeypatch):
    slots = [g.g42._SLOT, *(g.g45._SLOTS[k] for k in g._ACV)]
    before = {k: getattr(ck, k) for k in slots}
    with g.install_g53():
        assert g.g53_status()["active"] and g46.g46_status()["levers"] == ["g26a", "g26b"]
        assert all(getattr(ck, k) is not v for k, v in before.items())
        with pytest.raises(RuntimeError):
            with g.install_g53():
                pytest.fail("conflicting installation")
    assert all(getattr(ck, k) is v for k, v in before.items())
    foreign = object()
    with monkeypatch.context() as mp:
        mp.setattr(ck, slots[-1], before[slots[-1]])
        with g.install_g53(enable_g24a1=True):
            assert g46.g46_status()["enable_g24"]
            mp.setattr(ck, slots[-1], foreign)
            assert not g.g53_status()["active"]
        assert getattr(ck, slots[-1]) is foreign
    assert getattr(ck, slots[-1]) is before[slots[-1]]


@pr2g
@pytest.mark.parametrize("provider", ["g35", "g36"])
def test_reject_bank_provider(provider, monkeypatch):
    # Exercise G36 independently even though it normally acquires G35.
    monkeypatch.setattr(getattr(g46, provider), provider + "_status", lambda: {"installed": True})
    original = ck._mf_bank_q2_bwd_impl
    for install in (g.install_g53, g._trunk):
        with pytest.raises(RuntimeError, match="G35 or G36"), install():
            pytest.fail("accepted a preinstalled bank provider")
        assert ck._mf_bank_q2_bwd_impl is original
        assert not g.g53_status()["installed"] and not g46.g46_status()["installed"]


@pr2g
def test_rollback(monkeypatch):
    original = ck._mf_bank_q2_bwd_impl
    monkeypatch.setattr(g._LongTrunk, "bind_qkv", lambda self: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        with g.install_g53():
            pytest.fail("expected binding failure")
    assert ck._mf_bank_q2_bwd_impl is original
    assert not g46.g46_status()["installed"]


def _tiny(mode="none"):
    return g46.models.CorrHyena4DV3(g46.models.VOSModelConfig(
        family="corr_4d_v3", img_size=64, t_len=4, d_model=64, n_layers=4,
        layer_pattern=tuple("AAAA"), d_ff=128, head_dim=32, dec_dim=64,
        stem_c2=16, stem_c4=32, corr_feat_dim=32, corr_mid_dim=32, corr_radius=1,
        corr_mid_requery=True, objbank_mode=mode, objbank_dim=16, objbank_num_parts=2,
        causal_temporal=mode == "none", hyena_backend="pytorch", use_iter_corr_2pass=True,
        ic2_causal_proto=True, mfbank_causal_best=True))


@pr2g
@pytest.mark.parametrize("bridge_first", [False, True])
@pytest.mark.parametrize("release_bridge_first", [False, True])
def test_g39_fast_bridge(bridge_first, release_bridge_first, monkeypatch):
    cls = g.g52.g39.LiveKDBridge
    decoder = g46.models.DecoderIterCorr2Pass
    block = g46.models.VOSHybridBlock
    original = cls.__init__, cls._read_write, decoder.forward, block._run_norm1_qkv_pending
    student, teacher = _tiny(), _tiny("pos_bank")
    mixer = student.blocks[0].mixer
    x = torch.randn(1, 4, 3, 64, 64)
    prompt = (x[:, 0, :1] > 0).float()
    # Trace the registered op itself. The upstream and lab G1 modules can
    # both look patched even though only one serves torch.ops.
    calls = []

    def trace(owner, original, *args):
        calls.append((owner is g46._current, original.__module__))
        return tuple(t.clone() for t in args[:6])

    monkeypatch.setattr(g, "_prefft", trace)
    with ExitStack() as kd, ExitStack() as speed:
        if bridge_first:
            bridge = kd.enter_context(cls(teacher, student, fast=True))
        speed.enter_context(g.install_g53(student))
        if not bridge_first:
            bridge = kd.enter_context(cls(teacher, student, fast=True))
        assert g.g53_status()["active"]
        probe = torch.zeros(1)
        torch.ops.walnut_g1.pre_fft_btchw_saved_bwd_v1.default(
            *([probe] * 12), True, probe, probe, 1e-6, True)
        assert calls == [(True, g.__package__ + ".hyena_a_to_h_and_seam_fusions")]
        result = bridge(x, prompt, objbank_update_last_n=2)
        assert torch.isfinite(result.loss) and result.next_state is not None
        result.loss.backward()
        assert any(p.grad is not None and p.grad.count_nonzero() for p in student.parameters())
        assert all(p.grad is None for p in teacher.parameters())
        if release_bridge_first:
            kd.close()
            assert g.g53_status()["active"]
        else:
            speed.close()
            assert not g.g53_status()["installed"]
            assert torch.isfinite(bridge(x, prompt).loss)
    assert (cls.__init__, cls._read_write, decoder.forward, block._run_norm1_qkv_pending) == original
    assert "_inspect_causal_attn_mask" not in vars(mixer)
    assert "_validate_v0_resid_layout" not in vars(mixer)
    assert "_forward_from_qkv" not in vars(teacher.blocks[0].mixer)


@pr2g
@pytest.mark.parametrize("lever,error", [
    ("g25b1", "G25-B1.*model"), ("g27a", "G27-A.*model"),
    ("g27c_conv", "G27-C.*model"), ("g27c_opt", "G27-C.*optimizer"),
])
def test_reject_preinstalled_levers(lever, error):
    from second_opt.optimizers.common import CautiousAdamW
    from second_opt.vos.gmoe.layers import SwiGLUMLP
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g25_1024_decoder_stem_fusions_sm103 as g25,
        g27_1024_mxfp8_dualquant_dswiglu_sm103 as g27a,
        g27_1024_conv_okls_sm103 as g27c,
    )

    model = SwiGLUMLP(128, 128) if lever == "g27a" else _tiny()
    opt = CautiousAdamW(model.parameters())
    install, status = {
        "g25b1": (lambda: g25.install_g25b1(model), lambda: g25.g25b1_status(model)),
        "g27a": (lambda: g27a.install_g27a(model, enable_tma_dualquant=False),
                 lambda: g27a.g27a_status(model)),
        "g27c_conv": (lambda: g27c.install_g27c(model=model),
                      lambda: g27c.g27c_status(model=model)["model"]),
        "g27c_opt": (lambda: g27c.install_g27c(optimizer=opt),
                     lambda: g27c.g27c_status(optimizer=opt)["optimizer"]),
    }[lever]
    with install():
        before = status()
        assert before["installed"] and before["refs"] == 1
        with pytest.raises(RuntimeError, match=error), g.install_g53(model, opt):
            pytest.fail("conflicting installation")
        assert not g.g53_status()["installed"] and not g46.g46_status()["installed"]
        with g.install_g53(nn.Identity()):
            assert g.g53_status()["active"]
        assert status() == before
    with g.install_g53(model, opt):
        assert g.g53_status()["active"]


@pr2g
def test_retired_wrappers(monkeypatch):
    model = _tiny()
    opt = torch.optim.AdamW(model.parameters())
    refs = weakref.ref(model), weakref.ref(opt)
    calls = []
    monkeypatch.setattr(g.g37, "_batch_scale", lambda x, mask: calls.append(mask))
    x = torch.ones(4, 8, dtype=torch.bfloat16)
    with g.install_g53(model, opt):
        retired = getattr(ck, g.g42._SLOT)
        drop = g46.models._drop_path
        drop(x, 0.5, True)
        assert len(calls) == 1
        g46.uninstall_g46()
        assert g.g53_status()["installed"] and not g.g53_status()["active"]
        assert drop(x, 0.5, True).shape == x.shape
        assert len(calls) == 1
    del model, opt
    gc.collect()
    assert retired and all(ref() is None for ref in refs)
    with g.install_g53():
        assert drop(x, 0.5, True).shape == x.shape
        assert len(calls) == 1


def _inputs(b, t):
    def phi(c):
        x = torch.randn(b, t, 4096, c, device="cuda")
        return nn.functional.normalize(x, dim=-1).bfloat16().requires_grad_()

    def scalar(v):
        return torch.tensor([v], device="cuda", requires_grad=True)

    frames = torch.arange(t, dtype=torch.int32, device="cuda").expand(b, -1)
    weights = torch.rand(b, t, device="cuda")
    mf = (phi(128), torch.rand(b, t, 4096, 2, device="cuda"), (frames - 1).clamp_min(0),
          (torch.rand_like(weights) * frames).int(), weights, 1 - weights, scalar(12.25), scalar(-0.7), 0.05)
    q = phi(192)
    m = torch.rand(b, 4096, 2, device="cuda")
    fg = (m[..., 1] > 0.6).byte()
    acv = (q, q[:, 0].detach().clone().requires_grad_(), m, fg, fg.amax(1), 1 - fg.amin(1),
           torch.rand(4096, 2, device="cuda") * 2 - 1, scalar(-0.7), scalar(12.25), True, True, True, True)
    return mf, acv


def _exact(xs, refs):
    total = 0
    for x, y in zip(xs, refs, strict=True):
        assert x.dtype == y.dtype and x.shape == y.shape and torch.isfinite(x).all()
        diff = (x.contiguous().view(torch.uint8) != y.contiguous().view(torch.uint8)).count_nonzero().item()
        assert diff == 0
        total += x.nbytes
    return dict(tensors=len(xs), compared_bytes=total, differing_bytes=0, max_abs=0.0)


def _mf_args(x, y, dy):
    return (*x[:4], x[6], *y[:3], *y[5:], *dy)


def _ops():
    return {"mf": (ck._mf_bank_flash_q2_fwd_v1_op, ck._mf_bank_flash_q2_bwd_v1_op, 6, _mf_args),
            "acv": (ck._anchor_cv_q2_fwd_v1_op, ck._anchor_cv_q2_bwd_v1_op, 8, g.g45._backward_args)}


@torch.no_grad()
def _isolated_ms(fwd, bwd, backward_args, x, dy):
    """Time paired operator calls after compilation. Keep setup outside CUDA events."""
    samples = {"pr2g": [], "g53": []}
    for rep in range(8):
        for key in (("g53", "pr2g") if rep % 2 else ("pr2g", "g53")):
            with g.install_g53() if key == "g53" else nullcontext():
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record()
                y = fwd(*x)
                bwd(*backward_args(x, y, dy))
                end.record()
                end.synchronize()
                if rep >= 2:
                    samples[key].append(begin.elapsed_time(end))
    return samples


@pr2g
@gpu
@pytest.mark.parametrize("b,t", SHAPES)
def test_isolated(b, t, evidence):
    # Direct Q2 op oracle. At B=1,T=16 Walnut's optional score-buffer
    # front end bypasses the Q2 forward entirely. Check that separately.
    g.g42._gpu()
    row = {}
    for (name, (fwd, bwd, count, args)), x in zip(_ops().items(), _inputs(b, t), strict=True):
        y = fwd(*x)
        dy = [torch.randn_like(a) for a in y[:count]]
        i = 2 if name == "mf" else 1
        dy[i] = nn.functional.pad(dy[i], (0, 6))[..., :dy[i].shape[-1]]
        params = [v for v in x if isinstance(v, torch.Tensor) and v.requires_grad]
        ref = torch.autograd.grad(y[:count], params, dy)
        with g.install_g53():
            z = fwd(*x)
            actual = torch.autograd.grad(z[:count], params, dy)
            status = g.g53_status()
            hits = {k: v for k, v in status["kernel_hits"].items() if k.startswith(name)}
            assert set(hits.values()) == {1}, hits
            row[name] = dict(fwd=_exact(z, y), bwd=_exact(actual, ref), hits=hits,
                             ptx_sha256=status["ptx_sha256"])
        row[name]["fwd_bwd_ms"] = _isolated_ms(fwd, bwd, args, x, dy)
    evidence["corr"][f"{b}x{t}"] = row


@pr2g
@gpu
def test_correlation_after_trunk_release():
    with g.install_g53():
        g46.uninstall_g46()
        for (fwd, _, count, _), x in zip(_ops().values(), _inputs(1, 24), strict=True):
            y = fwd(*x)[:count]
            torch.autograd.backward(y, [torch.randn_like(v) for v in y])
        assert not any(g.g53_status()["kernel_hits"].values())


@pr2g
@gpu
@pytest.mark.parametrize("t", [24, 32])
def test_opcheck(t, evidence):
    results = {}
    with g.install_g53():
        for (name, (fwd, bwd, count, args)), x in zip(_ops().items(), _inputs(1, t), strict=True):
            results[name + "_fwd"] = torch.library.opcheck(fwd, x)
            y = fwd(*x)
            replay = args(x, y, [torch.randn_like(a) for a in y[:count]])
            inputs = tuple(a.detach() if isinstance(a, torch.Tensor) else a for a in replay)
            results[name + "_bwd"] = torch.library.opcheck(bwd, inputs)
        assert min(g.g53_status()["kernel_hits"].values()) > 0
    assert all(set(r.values()) == {"SUCCESS"} for r in results.values())
    evidence["opcheck"][str(t)] = results


class _Correlation(nn.Module):
    def __init__(self, m, a):
        super().__init__()
        self.phi, self.sc, self.zd = (nn.Parameter(m[i]) for i in (0, 6, 7))
        self.q, self.k, self.dust, self.scale = (nn.Parameter(a[i]) for i in (0, 1, 7, 8))

    def forward(self, m, a):
        bank = torch.ops.second_opt.mf_bank_flash_q2_fwd_v1.default(
            self.phi, *m, self.sc, self.zd, 0.05)
        acv = torch.ops.second_opt.anchor_cv_q2_fwd_v1.default(
            self.q, self.k, *a, self.dust, self.scale, True, True, True, True)
        return bank[:6] + acv[:8]


@pr2g
@gpu
@pytest.mark.parametrize("t", [24, 32])
def test_fullgraph_static_ddp(t, tmp_path, evidence):
    from torch._dynamo.utils import counters, graph_break_reasons
    m, a = _inputs(1, t)
    layer = _Correlation(m, a)
    args = m[1:6], a[2:7]
    ref = layer(*args)
    dy = [torch.randn_like(y) for y in ref]
    expected = torch.autograd.grad(ref, tuple(layer.parameters()), dy)
    dist.init_process_group("gloo", init_method=(tmp_path / "g53").as_uri(), rank=0, world_size=1)
    try:
        counters.clear()
        graph_break_reasons.clear()
        # Match Walnut regional compile. Bucket splitting would insert
        # intentional graph breaks between the two independent custom ops.
        with torch._dynamo.config.patch(optimize_ddp=False), g.install_g53(layer):
            compiled = torch.compile(layer, fullgraph=True, dynamic=False)
            ddp = nn.parallel.DistributedDataParallel(compiled, device_ids=[0], static_graph=True)
            for _ in range(3):
                ddp.zero_grad(set_to_none=True)
                result = ddp(*args)
                torch.autograd.backward(result, dy)
                _exact(result, ref)
                _exact([p.grad for p in layer.parameters()], expected)
            hits = g.g53_status()["kernel_hits"]
            assert min(hits.values()) >= 3 and not graph_break_reasons and not counters["graph_break"]
            evidence["ddp"][str(t)] = dict(backend="gloo", world_size=dist.get_world_size(),
                                           fullgraph=True, static_graph=ddp.static_graph,
                                           graph_breaks=0, iterations=3, hits=hits)
    finally:
        dist.destroy_process_group()


def _relative_error(actual, reference):
    assert actual.shape == reference.shape
    ref = reference.detach().float()
    error = torch.linalg.vector_norm(actual.detach().float() - ref) / torch.linalg.vector_norm(ref)
    assert error.isfinite()
    return error.item()


@pr2g
@gpu
@pytest.mark.parametrize("t", [24, 32])
def test_attention(t, evidence):
    a = g46.attn
    # The standalone cuDNN executor needs the same lazy initialization as the model.
    assert a.is_cudnn_fp8_sdpa_available(torch.device("cuda", 0))
    nq, nk = 8 + 4096 * t, 4104 + (t - 1) * 1024

    def fp8(n):
        x = torch.randn(1, n, 16, 128, device="cuda", dtype=torch.bfloat16)
        return x.transpose(1, 2).to(torch.float8_e4m3fn)

    q, k, v, do = (fp8(n) for n in (nq, nk, nk, nq))
    # One active query tile allows a dense FP32 oracle for all keys.
    do.view(torch.uint8)[:, :, 1024:].zero_()
    qs = torch.ones(4, device="cuda")
    bs = torch.tensor([1., 448., 1. / 448.], device="cuda")
    sm = 128 ** -.5
    o, stats = a._s15_cudnn_fp8_exec_fwd(q, k, v, qs, sm, torch.bfloat16)
    args = q, k, v, o, do, stats, qs, bs, sm, torch.bfloat16
    ring = a.create_s15_amax_ring(q.device)
    ds = a._s15_get_ds_ring(ring)
    ptr = ds.data_ptr() + 20
    native = a._s15_cudnn_fp8_exec_bwd(*args, ds_amax_ptr=ptr)
    history = ds.clone()
    assert history.view(torch.float32)[5] > 0
    ds.zero_()
    with g.install_g53():
        padded = a._s15_cudnn_fp8_exec_bwd(*args, ds_amax_ptr=ptr)
        assert g46.g46_status()["kernel_hits"]["bwd_pad128"] == 1
        assert torch.equal(ds, history)
        parity = g.g30._dq_parity(padded[0], native[0])
        assert parity["dq_ok"], parity
        _exact(padded[1:], native[1:])
    qr, kr, vr = (x[0, 0].float().requires_grad_() for x in (q[:, :, :1024], k, v))
    ref = ((qr @ kr.T) * sm).softmax(-1) @ vr
    grads = torch.autograd.grad(ref, (qr, kr, vr), do[0, 0, :1024].float())
    errors = {"out": _relative_error(o[0, 0, :1024], ref)}
    for name, got, expected in zip(("dq", "dk", "dv"), padded, grads, strict=True):
        errors[name] = _relative_error(got[0, 0, :len(expected)], expected)
    assert max(errors.values()) < .08
    evidence["g46"][f"pad128_{t}"] = dict(fp32_rel_l2=errors, **parity, ds_amax=ds.view(torch.float32)[5].item())


@pr2g
@gpu
@pytest.mark.parametrize("t", [24, 32])
def test_norm_qkv(t, evidence):
    thw = t, 64, 64
    block = g46.models.VOSHybridBlock(
        2048, 4096, "A", thw, head_dim=128, use_3d_rope=False, rope_mode="none",
        causal_temporal=False, asym_kv_pool=True, hyena_backend="pytorch",
    ).cuda()
    x = torch.randn(1, 8 + 4096*t, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    res = torch.randn_like(x, requires_grad=True)
    mx = block.mixer
    params = (x, res, block.norm1.weight, mx.wq.weight, mx.wk.weight, mx.wv.weight)
    with g.install_g53():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            total, _, q, k, v, fused = block._run_norm1_qkv_pending(
                x, res, thw=thw, n_prefix_tokens=8, return_y=False)
        assert fused and g46.g46_status()["kernel_hits"]["bf16_norm1_asymkv_qkv_fwd"] == 1
        out = (total, q, k, v)
        dy = tuple(torch.randn_like(z) for z in out)
        grads = torch.autograd.grad(out, params, dy)

    leaves = tuple(p.detach().float().requires_grad_() for p in params)
    nw, wq, wk, wv = leaves[-4:]
    summed = leaves[0] + leaves[1]
    norm = nn.functional.rms_norm(summed, (2048,), nw, block.norm1.eps)
    pooled = norm[:, 4104:].reshape(1, t - 1, 32, 2, 32, 2, 2048).mean((3, 5))
    kv = torch.cat((norm[:, :4104], pooled.flatten(1, 3)), dim=1)
    reference = (summed, norm @ wq.T, kv @ wk.T, kv @ wv.T)
    expected = torch.autograd.grad(reference, leaves, tuple(z.float() for z in dy))
    names = ["total", "q", "k", "v", "dx", "dres", "dnorm", "dwq", "dwk", "dwv"]
    errors = {key: _relative_error(got, ref)
              for key, got, ref in zip(names, (*out, *grads), (*reference, *expected), strict=True)}
    assert max(errors.values()) < .02
    evidence["g46"][f"norm_qkv_{t}"] = dict(fp32_rel_l2=errors)


@pr2g
@gpu
@pytest.mark.parametrize("t", [24, 32])
@pytest.mark.parametrize("causal", [False, True])
def test_prefft(t, causal, evidence):
    g.g42._gpu()
    shape = (1, t, 64, 64, 2048)
    qkv = tuple(torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    weights = (torch.randn(6144, 1, 1, 3, 3, device="cuda") * .25,
               torch.randn(6144, 1, 3, 1, 1, device="cuda") * .5,
               torch.ones(2048, device="cuda"))
    dz = torch.randn(1, t, 2048, 64, 64, device="cuda", dtype=torch.bfloat16) * .01
    dv = torch.randn_like(qkv[0]) * .01
    cutoff = t // 2
    if causal:
        dz[:, cutoff:].zero_()
        dv[:, cutoff:].zero_()

    def run(dtype):
        inputs = tuple(x.detach().to(dtype).requires_grad_() for x in qkv) + tuple(
            x.detach().requires_grad_() for x in weights)
        z, v = g46.g1._g1_pre_fft_btchw_saved_fwd_op(*inputs, 1e-6, causal, True)[:2]
        grads = torch.autograd.grad((z, v), inputs, (dz.to(dtype), dv.to(dtype)))
        return z.detach(), v.detach(), *grads

    reference = run(torch.float32)
    native = run(torch.bfloat16)
    with g.install_g53() as owner:
        actual = run(torch.bfloat16)
        assert g46.g46_status()["kernel_hits"]["prefft_bwd"] == 1
        hashes = {k: g.g45._ptx_hash(g.g26b.LAST_COMPILED[k]) for k in ("qk_bwd", "v_bwd", "dw2d")}
        if causal:
            grads = actual[2:5]
            assert all(dx[:, :cutoff].count_nonzero() for dx in grads)
            future = max(dx[:, cutoff:].abs().max().item() for dx in grads)
            assert future == 0
            for x in qkv:
                x[:, cutoff:].normal_()
            changed = run(torch.bfloat16)
            assert all(not torch.equal(a[:, cutoff:], b[:, cutoff:])
                       for a, b in zip(actual[:2], changed[:2], strict=True))
            prefix = max((a[:, :cutoff] - b[:, :cutoff]).abs().max().item()
                         for a, b in zip(actual[:2], changed[:2], strict=True))
            hits = g46.g46_status()["kernel_hits"]["prefft_bwd"]
            causal_hits = g.g26b.G26_STATS["bwd_ts2"] - owner.trunk.start_b.get("bwd_ts2", 0)
            assert prefix == 0 and hits == causal_hits == 2
            evidence["causality"][str(t)] = dict(
                shape=list(shape), cutoff=cutoff, prefix_delta_max_abs=prefix, future_grad_max_abs=future,
                prefft_bwd=hits, bwd_ts2=causal_hits)
    names = ("z", "v", "dx_q", "dx_k", "dx_v", "dw_spatial", "dw_temporal", "dw_norm")
    errors, native_errors = {}, {}
    for key, got, base, ref in zip(names, actual, native, reference, strict=True):
        errors[key] = _relative_error(got, ref)
        native_errors[key] = _relative_error(got, base)
        assert native_errors[key] < 1e-4 and errors[key] < .025
    name = "prefft_causal" if causal else "prefft"
    evidence["g46"][f"{name}_{t}"] = dict(fp32_rel_l2=errors, native_rel_l2=native_errors, ptx_sha256=hashes)


@pr2g
@gpu
@pytest.mark.parametrize("b,t", g._FFT_SHAPES)
def test_g24a1(b, t, evidence):
    z = torch.randn(b, t, 2048, 64, 64, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    kernel = (torch.randn(1, 32, 127, 127, device="cuda") / 128).requires_grad_()
    shortcut = torch.randn(2048, device="cuda", requires_grad=True)
    dy = torch.randn_like(z)
    with g.install_g53(enable_g24a1=True):
        y = g46.hyena_nd.nvsubq_fused_fftconv2d_btchw(z, kernel, shortcut, 63, 63, 128)
        grads = torch.autograd.grad(y, (z, kernel, shortcut), dy)
        hits = g46.g46_status()["kernel_hits"]["tc_fft128"]
        assert hits == 1
    inputs = tuple(x.detach().float().requires_grad_() for x in (z, kernel, shortcut))
    ref = g.g24.ref_conv(*inputs, 63, 63)
    expected = torch.autograd.grad(ref, inputs, dy.float())
    errors = {key: _relative_error(got, target) for key, got, target in zip(
        ("out", "dx", "dk", "dshortcut"), (y, *grads), (ref, *expected), strict=True)}
    assert max(errors.values()) < .02
    fft = evidence["g24a1"]
    fft.setdefault("by_shape", {})[f"{b}x{t}"] = dict(fp32_rel_l2=errors, tc_fft128=hits)
    if (b, t) == (2, 16):
        fft["fp32_rel_l2"] = errors  # Preserve the original v2 control field.


def _write_fixture_rank(rank, root, step, rendezvous):
    """Exercise the PR-2G collective checkpoint writer with a tiny CPU model."""
    from types import SimpleNamespace
    from second_opt.vos import train_vos

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=8)
    try:
        ctx = SimpleNamespace(is_main=rank == 0, rank=rank, world_size=8, is_distributed=True)
        model = nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(model.parameters())

        def payloads(gen):
            meta = dict(format_version=1, fork_gen_id=gen, fork_step=step, fixture=True,
                        world_size=8, model_preset="linear_fixture")
            return dict(meta=meta, model_state_dict=model.state_dict(), fork_gen_id=gen), meta

        def shard(gen):
            return dict(rank=rank, world_size=8, fork_step=step, fork_gen_id=gen,
                        optimizer=optimizer.state_dict())

        train_vos._save_fork_generation_collective(
            root, step, ctx, build_rank0_payloads=payloads, build_rank_payload=shard)
    finally:
        dist.destroy_process_group()


def _local_fork(donor):
    from second_opt.vos import graft_harness

    if "G53_DONOR_DIR" in os.environ:
        return Path(os.environ["G53_DONOR_DIR"])
    root = g._WORK / "regression_fixture"
    root.mkdir(exist_ok=True)
    step = int(donor.name.removeprefix("fork_step"))
    # FileStore can persist after group teardown. Never join an old rendezvous.
    with tempfile.TemporaryDirectory(dir=g._WORK) as directory:
        url = (Path(directory) / "rendezvous").as_uri()
        torch.multiprocessing.start_processes(_write_fixture_rank, (root, step, url), nprocs=8,
                                              start_method="fork")
    for rank in range(8):
        graft_harness.load_fork_blobs_cpu(root, expected_world_size=8, rank=rank, weights_only=True)
    return root


def _regression(*, local=False):
    """Run the six unmodified mirror suites with the stack live and CUDA hidden."""
    from second_opt.vos import graft_harness
    from unittest.mock import patch

    torch.backends.mkldnn.enabled = False
    torch.set_num_threads(2)
    files = sorted((g._SRC.parent / "tests").glob("test_pr2[bcdefg]_*.py"))
    assert len(files) == 6 and not torch.cuda.is_available()
    # The v294 parity test uses a machine-specific absolute donor path.
    # An optional local path maps only that input to a mounted mirror or
    # test fixture. PR-2G still reads and validates the manifest and shards.
    donor = Path(g._spec(g._ARM)["resume_from_fork"])
    with ExitStack() as stack:
        if local:
            source = _local_fork(donor)
            assert source.is_dir() and not donor.exists()

            class LocalPath(type(donor)):
                def __new__(cls, *args):
                    if len(args) == 1 and args[0] == str(donor):
                        return source
                    return super().__new__(cls, *args)

            stack.enter_context(patch.object(graft_harness, "Path", LocalPath))
        stack.enter_context(g.install_g53())
        rc = pytest.main(["-q", "-p", "no:cacheprovider", "-o", "addopts=",
                          "-k", "not test_v269_specs", *map(str, files)])
        assert g.g53_status()["active"] and not any(g.g53_status()["kernel_hits"].values())
        return rc


@pr2g
def test_provenance():
    hashes = g._verify()
    assert set(hashes) == set(g._paths())
    for name, path in g._paths().items():
        assert hashes[name] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert g._MODULE.stat().st_mtime_ns < g._TESTS.stat().st_mtime_ns
    assert g._DEFAULT_G24A1 is False


def test_aggregate_conservative_loss_and_signed_time():
    def pair(base, fast, loss):
        return dict(comparison=dict(baseline_ms=base, candidate_ms=fast, ms_saved_per_step=base - fast,
                                    step0=0., step1=loss, peak_alloc_GiB=[3., 2.],
                                    loss_gate_pass=loss <= g._LIMIT))

    result = g._summarize([pair(12., 9., 0.), pair(14., 15., .0002)])
    assert result["ms_saved_per_step"] == 1.
    assert result["step1"] == .0002 and not result["loss_gate_pass"]


def test_reject_incomplete_ptx():
    row = dict(target="sm_103a", kernel="example", ptx_sha256="0"*64, stack=0, spill_stores=0,
               spill_loads=0, atomics=0, div64=0, pred_barriers=0, spill_bytes_by_mode={}, by_mode={})
    with pytest.raises(ValueError):
        g._validate_ptx([row])


@pr2g
def test_saved_report_if_present():
    if not g._OUTPUT.exists():
        return
    g._verify_report()
    report = json.loads(g._OUTPUT.read_text())
    data = report["isolated"]
    trunk = data["trunk_ptx"]
    ddp = data["ddp"]["32"]
    causal = data["causality"]["24"]
    arm = report["benchmarks"]["24"]["forward"]["results"]["g53"]
    for obj, key, bad in (
        (data["g24a1"], "by_shape", {}),
        (data["g24a1"]["by_shape"]["1x24"], "tc_fft128", 0),
        (data["g24a1"]["by_shape"]["1x32"]["fp32_rel_l2"], "dk", .02),
        (arm, "runtime_audit", []),
        (arm, "runtime_audit", arm["runtime_audit"][:-1]),
        (trunk[0], "ptx_sha256", trunk[1]["ptx_sha256"]),
        (data["opcheck"]["24"], "mf_fwd", {"test_schema": "SUCCESS"}),
        (ddp, "world_size", 0),
        (ddp, "backend", "nccl"),
        (ddp["hits"], "acv_dq", 2),
        (causal, "cutoff", 8),
        (causal, "future_grad_max_abs", 1e-8),
        (causal, "prefix_delta_max_abs", 1e-8),
        (causal, "bwd_ts2", 0),
    ):
        old = obj[key]
        obj[key] = bad
        with pytest.raises(ValueError):
            g._validate(report)
        obj[key] = old


@pr2g
@gpu
def test_walnut_1gib_fast_path_kept():
    from second_opt.vos.sm103_speedups import acv_q2_sm103 as acv
    x = _inputs(1, 16)[1]
    fwd = ck._anchor_cv_q2_fwd_v1_op
    with ExitStack() as stack:
        if acv.patch_acv_q2_sm103():
            stack.callback(acv.unpatch_acv_q2_sm103)
        y = fwd(*x)
        dy = [torch.randn_like(a) for a in y[:8]]
        params = x[0], x[1], x[7], x[8]
        ref = torch.autograd.grad(y[:8], params, dy)
        with g.install_g53():
            z = fwd(*x)
            _exact(z, y)
            _exact(torch.autograd.grad(z[:8], params, dy), ref)
            hits = g.g53_status()["kernel_hits"]
            assert hits["acv_fwd"] == 0 and hits["acv_dq"] == hits["acv_dk"] == 1
