"""Tests for Task G16-A1b (`g16_gst_v2_wy4_fused_glue_sm103`): fused slot-pool kernels, the fused WY4 GDN2 mixer
(clip + streaming step), dispatcher, CroissAttn invariants. Reuses the A1 GDN2 test helpers (mixer factory, clip /
rollout drivers and the independent FP64 sequential-rank-1 reference of the whole mixer)."""
from __future__ import annotations

import copy
import os
import re

import pytest
import torch
import torch.nn as nn

from gb300_speedup_lab.walnut_h4k4_lab import g16_gst_v2_wy4_fused_glue_sm103 as FG
from gb300_speedup_lab.walnut_h4k4_lab import g16_gst_v2_wy4_gdn2 as GD
from gb300_speedup_lab.walnut_h4k4_lab import stateful_streaming_128m as ss
from gb300_speedup_lab.walnut_h4k4_lab import test_g16_gst_v2_wy4_gdn2 as TG

HERE = os.path.dirname(os.path.abspath(__file__))
CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not CUDA, reason="needs CUDA")
torch.backends.cuda.matmul.allow_tf32 = False


def _fused(*a, device="cuda", **kw):
    m = TG._make_wy4(*a, device=device, **kw)
    m.__class__ = FG.FusedGDN2WY4Mixer
    return m


def _rel(a, b):
    a, b = a.detach().double(), b.detach().double()
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))


def _slot_inputs(B, R, T, N, H, D, *, dt=torch.float64, seed=0, device="cuda", strided=False):
    g = torch.Generator().manual_seed(seed)
    L = R + T * N
    if strided:   # q|k|v interleaved like a fused QKV projection: inner stride 1, row stride 3*H*D
        big = torch.randn(B, L, 3, H, D, generator=g, dtype=dt).to(device)
        k, v = big[:, :, 1], big[:, :, 2]
    else:
        k = torch.randn(B, L, H, D, generator=g, dtype=dt).to(device)
        v = torch.randn(B, L, H, D, generator=g, dtype=dt).to(device)
    s = (torch.randn(B, L, H * 4, generator=g, dtype=dt) * 2).to(device)
    ang = torch.rand(N, D // 2, generator=g, dtype=dt).to(device) * 6
    return k, v, s, ang.cos(), ang.sin()


# ----------------------------------------------------------------------------- hygiene / CPU


def test_hygiene():
    for fn in ("g16_gst_v2_wy4_fused_glue_sm103.py", "test_g16_gst_v2_wy4_fused_glue_sm103.py"):
        src = open(os.path.join(HERE, fn)).read()
        assert ("." + "gemini") not in src and ("b300_400m_scratch" + "/") not in src
        for mod in ("nvSub" + "quadratic", "subquadratic" + "_ops_torch", "tvm" + "_ffi", "qua" + "ck", "warp"):
            assert not re.search(rf"^\s*(import|from)\s+{mod}\b", src, re.M), (fn, mod)
        assert ("atomic" + "_add") not in src and ("tl." + "atomic") not in src


def test_split_policy():
    for N in (1, 15, 16, 17, 576, 1024, 4100, 16384, 65536):
        for bth in (1, 3, 8, 256, 4096):
            chunk, ns = FG._split(N, bth)
            assert chunk % FG._BN == 0 and ns >= 1 and (ns - 1) * chunk < N <= ns * chunk
            assert ns <= FG._MAX_SPLITS


def test_slot_pool_reference_matches_a1_semantics_fp64():
    """The fused reference = A1's token prep (silu -> L2 -> spatial RoPE) + `wy4_form_slots`, in FP64."""
    from second_opt.vos.attention_3d import apply_3d_rope_pytorch
    B, R, T, N, H, D = 2, 3, 2, 12, 2, 16
    k, v, s, cos, sin = _slot_inputs(B, R, T, N, H, D, device="cpu")
    ks, vs = FG.slot_pool_reference(k, v, s, cos, sin, R, T, N, True)
    u = torch.nn.functional.normalize(torch.nn.functional.silu(k[:, R:]), p=2.0, dim=-1, eps=1e-6)
    u = apply_3d_rope_pytorch(u.reshape(B * T, N, H, D), cos, sin).view(B, T, N, H, D).permute(0, 1, 3, 2, 4)
    vv = v[:, R:].view(B, T, N, H, D).permute(0, 1, 3, 2, 4)
    ks2, vs2 = FG.W4.wy4_form_slots(u, vv, s[:, R:].reshape(B, T, N, H, 4))
    assert _rel(ks, ks2.double()) < 1e-6 and _rel(vs, vs2.double()) < 1e-6   # wy4_form_slots pools in FP32


def test_slot_pool_reference_eps_branch_grad_matches_kernel_math():
    """All-strongly-negative raw keys (||silu(k)|| <= 1e-6): the reference autograd uses F.normalize's eps branch."""
    B, R, T, N, H, D = 1, 0, 1, 5, 1, 64
    k, v, s, cos, sin = _slot_inputs(B, R, T, N, H, D, device="cpu")
    k = (k.abs() * -1 - 60.0).requires_grad_(True)              # silu(-60) ~ -5e-25 -> norm << 1e-6
    ks, vs = FG.slot_pool_reference(k, v, s, cos, sin, R, T, N, True)
    (ks.sum() + vs.sum()).backward()
    assert bool(torch.isfinite(k.grad).all())


def test_convert_unconvert_roundtrip_cpu_and_fallback():
    m = TG._make_v1(device="cpu")

    class Hold(nn.Module):
        def __init__(self, mm):
            super().__init__()
            self.m = mm

    h = Hold(m)
    sd0 = {k: v.clone() for k, v in h.state_dict().items()}
    ids0 = {k: id(p) for k, p in h.named_parameters()}
    rep = FG.convert_gdn2_to_wy4_fused_(h)
    assert rep["fused"] == ["m"] and type(h.m) is FG.FusedGDN2WY4Mixer and isinstance(h.m, GD.GDN2WY4Mixer)
    rep_again = FG.convert_gdn2_to_wy4_fused_(h)                 # idempotent
    assert rep_again["converted"] == 0 and rep_again["already_wy4"] == ["m"] and type(h.m) is FG.FusedGDN2WY4Mixer
    x = torch.randn(2, 5, 4, 6, 64)
    ref = copy.deepcopy(h.m)
    ref.__class__ = GD.GDN2WY4Mixer
    assert torch.equal(h.m(x), ref(x))                     # CPU: fused class falls back to A1's path exactly
    rep2 = FG.unconvert_gdn2_from_wy4_fused_(h)
    assert rep2["unfused"] == ["m"] and type(h.m).__name__ == "FrameChunkGatedDeltaNet2"
    sd1 = h.state_dict()
    assert sd1.keys() == sd0.keys() and all(torch.equal(sd1[k], sd0[k]) for k in sd0)
    assert {k: id(p) for k, p in h.named_parameters()} == ids0


def test_dispatcher_refcount_buried_and_routing():
    orig = ss._gdn2_step
    calls = []
    fused_m = TG._make_wy4(device="cpu")
    fused_m.__class__ = FG.FusedGDN2WY4Mixer
    stock_m = TG._make_v1(device="cpu")
    real_fused = FG.fused_wy4_gdn2_step
    try:
        FG.fused_wy4_gdn2_step = lambda m, x, st, **kw: calls.append("fused") or "F"
        a = FG.install_fused_wy4_stream_dispatch()
        b = FG.install_fused_wy4_stream_dispatch()
        assert a["installed"] and b["refs"] == 2 and ss._gdn2_step is FG._dispatch_fused
        assert ss._gdn2_step(fused_m, None, None, step_idx=0) == "F"
        FG.uninstall_fused_wy4_stream_dispatch()
        assert ss._gdn2_step is FG._dispatch_fused
        # buried: a later wrapper on top; our uninstall must keep us as a valid pass-through
        def top(m, x, st, **kw):
            return FG._dispatch_fused(m, x, st, **kw)
        ss._gdn2_step = top
        r = FG.uninstall_fused_wy4_stream_dispatch()
        assert r.get("buried") == 1 and ss._gdn2_step is top
        ss._gdn2_step = FG._dispatch_fused     # the top wrapper unwinds
        FG.install_fused_wy4_stream_dispatch()  # re-activate in place, prev kept
        r = FG.uninstall_fused_wy4_stream_dispatch()
        assert r.get("restored") == 1 and ss._gdn2_step is orig
        assert FG.dispatch_state() == {"refs": 0, "active": False, "prev_recorded": False, "installed": False}
    finally:
        FG.fused_wy4_gdn2_step = real_fused
        ss._gdn2_step = orig
        FG._STATE.update({"refs": 0, "prev": None, "active": False})
    assert calls == ["fused"]
    assert stock_m is not None


# ----------------------------------------------------------------------------- GPU: slot pool kernels


SLOT_SHAPES = [(2, 0, 3, 35, 3, 64, True, False), (1, 4, 2, 16, 2, 128, True, True), (2, 0, 1, 36, 8, 128, False, False),
               (1, 0, 1, 1024, 8, 128, True, False), (4, 2, 8, 24, 8, 64, True, True), (1, 0, 2, 7, 1, 64, True, False),
               # large-N / few-head specs: NS hits the 256 cap (combine BS = 256), both head dims
               (1, 0, 1, 8200, 1, 64, True, False), (1, 1, 1, 4100, 3, 128, True, False)]


@gpu
@pytest.mark.parametrize("B,R,T,N,H,D,rope,strided", SLOT_SHAPES)
def test_slot_pool_fwd_bwd_fp64_parity(B, R, T, N, H, D, rope, strided):
    k, v, s, cos, sin = _slot_inputs(B, R, T, N, H, D, strided=strided, seed=B * 7 + N)
    k, v, s = (x.detach().requires_grad_(True) for x in (k, v, s))
    ks64, vs64 = FG.slot_pool_reference(k, v, s, cos, sin, R, T, N, rope)
    g = torch.Generator().manual_seed(1)
    gk = torch.randn(ks64.shape, generator=g, dtype=torch.float64).cuda()
    gv = torch.randn(vs64.shape, generator=g, dtype=torch.float64).cuda()
    ((ks64 * gk).sum() + (vs64 * gv).sum()).backward()
    k32, v32, s32 = (x.detach().float().requires_grad_(True) for x in (k, v, s))
    ks, vs = FG.slot_pool(k32, v32, s32, cos.float(), sin.float(), R, T, N, rope)
    ((ks * gk.float()).sum() + (vs * gv.float()).sum()).backward()
    for a, b in ((ks, ks64), (vs, vs64), (k32.grad, k.grad), (v32.grad, v.grad), (s32.grad, s.grad)):
        assert bool(torch.isfinite(a).all()) and _rel(a, b) < 1e-5
    if R > 0:
        assert float(k32.grad[:, :R].abs().max()) == 0.0 and float(s32.grad[:, :R].abs().max()) == 0.0


@gpu
def test_slot_pool_strided_input_and_bf16():
    B, R, T, N, H, D = 2, 1, 3, 40, 4, 128
    g = torch.Generator().manual_seed(3)
    big = torch.randn(B, R + T * N, 3, H, D, generator=g).cuda()
    k_s, v_s = big[:, :, 1], big[:, :, 2]
    assert not k_s.is_contiguous()
    s = torch.randn(B, R + T * N, H * 4, generator=g).cuda()
    ang = torch.rand(N, D // 2, generator=g).cuda() * 6
    a = FG.slot_pool(k_s, v_s, s, ang.cos(), ang.sin(), R, T, N, True)
    b = FG.slot_pool(k_s.contiguous(), v_s.contiguous(), s, ang.cos(), ang.sin(), R, T, N, True)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    c = FG.slot_pool(k_s.bfloat16(), v_s.bfloat16(), s.bfloat16(), ang.cos(), ang.sin(), R, T, N, True)
    assert _rel(c[0], a[0]) < 2e-2 and _rel(c[1], a[1]) < 2e-2


@gpu
def test_slot_pool_deterministic():
    k, v, s, cos, sin = _slot_inputs(2, 2, 4, 50, 8, 128, dt=torch.float32, seed=5)
    outs = []
    for _ in range(3):
        kk, vv, sv = (x.detach().clone().requires_grad_(True) for x in (k, v, s))
        ks, vs = FG.slot_pool(kk, vv, sv, cos, sin, 2, 4, 50, True)
        (ks.square().sum() + vs.sum()).backward()
        outs.append([ks.detach(), vs.detach(), kk.grad, vv.grad, sv.grad])
    for o in outs[1:]:
        assert all(torch.equal(a, b) for a, b in zip(outs[0], o))


# ----------------------------------------------------------------------------- GPU: fused mixer


@gpu
@pytest.mark.parametrize("occ,R,use_vis,use_init", [(False, 0, False, False), (True, 3, True, True),
                                                     (True, 0, False, True), (False, 2, True, False)])
def test_fused_mixer_matches_a1_and_fp64_reference(occ, R, use_vis, use_init):
    B, T, Hs, Ws, C, D = 2, 5, 4, 6, 64, 64
    m_f = _fused(C, D, (T, Hs, Ws), occ=occ, seed=3)
    m_a = copy.deepcopy(m_f)
    m_a.__class__ = GD.GDN2WY4Mixer
    g = torch.Generator().manual_seed(4)
    x = torch.randn(B, T, Hs, Ws, C, generator=g).cuda().requires_grad_(True)
    prefix = torch.randn(B, R, C, generator=g).cuda() if R else None
    fv = torch.rand(B, T, generator=g).cuda() if use_vis else None
    oc = torch.randn(B, T, generator=g).cuda() if occ else None
    init = torch.randn(B, m_f.n_heads, D, D, generator=g).cuda() * 0.1 if use_init else None
    yf, Sf = TG._clip(m_f, x, R=R, prefix=prefix, frame_vis=fv, occ=oc, init=init)
    ya, Sa = TG._clip(m_a, x, R=R, prefix=prefix, frame_vis=fv, occ=oc, init=init)
    assert _rel(yf, ya) < 1e-5 and _rel(Sf, Sa) < 1e-5
    y64, S64 = TG._fp64_reference(m_a, x, prefix=prefix, frame_vis=fv, occ=oc, init=init)
    assert _rel(yf, y64) < 1e-5 and _rel(Sf, S64) < 1e-5
    gy = torch.randn(yf.shape, generator=g).cuda()
    pf = [x] + [p for p in m_f.parameters()]
    pa = [x] + [p for p in m_a.parameters()]
    gf = torch.autograd.grad((yf * gy).sum() + Sf.sum(), pf, allow_unused=True)
    ga = torch.autograd.grad((ya * gy).sum() + Sa.sum(), pa, allow_unused=True)
    for a, b in zip(gf, ga):
        assert (a is None) == (b is None)
        if a is not None:   # two FP32 evaluation orders (fused registers vs unfused torch): <= 5e-5 per tensor
            assert bool(torch.isfinite(a).all()) and _rel(a, b) < 5e-5


@gpu
@pytest.mark.parametrize("occ,R", [(False, 0), (True, 3)])
def test_fused_clip_equals_fused_step(occ, R):
    B, T, Hs, Ws, C, D = 2, 6, 5, 5, 256, 128
    m = _fused(C, D, (T, Hs, Ws), occ=occ, seed=5).eval()
    g = torch.Generator().manual_seed(6)
    x = torch.randn(B, T, Hs, Ws, C, generator=g).cuda()
    prefix = torch.randn(B, R, C, generator=g).cuda() if R else None
    oc = torch.randn(B, T, generator=g).cuda() if occ else None
    with torch.no_grad():
        yc, Sc = TG._clip(m, x, R=R, prefix=prefix, occ=oc)
        ys, Ss = TG._rollout(m, x, prefix=prefix, occ=oc, step=FG.fused_wy4_gdn2_step)
    assert _rel(ys, yc) < 1e-5 and _rel(Ss, Sc) < 1e-5
    # grad-enabled step == no-grad step
    st = ss._GDN2BlockState()
    with torch.enable_grad():
        y_g = FG.fused_wy4_gdn2_step(m, x[:, :1].requires_grad_(True), st, step_idx=0,
                                     occ_logit=None if oc is None else oc[:, :1], prefix_tokens=prefix)
    assert _rel(y_g, ys[:, :1]) < 1e-6


@gpu
def test_fused_strict_causality_fwd_bwd():
    B, T, Hs, Ws, C, D = 1, 7, 4, 4, 64, 64
    t0 = 3
    m = _fused(C, D, (T, Hs, Ws), seed=8)
    x = torch.randn(B, T, Hs, Ws, C, device="cuda", requires_grad=True)
    y = m(x)
    y[:, : t0 + 1].square().sum().backward()
    assert float(x.grad[:, t0 + 1:].abs().max()) == 0.0 and float(x.grad[:, : t0 + 1].abs().max()) > 0.0
    x2 = x.detach().clone()
    x2[:, t0 + 1:] = torch.randn_like(x2[:, t0 + 1:]) * 4
    with torch.no_grad():
        assert torch.equal(m(x.detach())[:, : t0 + 1], m(x2)[:, : t0 + 1])


@gpu
def test_fused_fullgraph_compile_zero_breaks():
    import torch._dynamo.utils as du

    B, T, Hs, Ws, C, D = 2, 4, 4, 4, 128, 128
    m = _fused(C, D, (T, Hs, Ws), seed=9)
    x = torch.randn(B, T, Hs, Ws, C, device="cuda", requires_grad=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ye = m(x)
    ye.float().square().mean().backward()
    ge = [p.grad.clone() for p in m.parameters()]
    m.zero_grad(set_to_none=True)
    du.counters.clear()
    fn = torch.compile(m, fullgraph=True, dynamic=False)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        yc = fn(x)
    yc.float().square().mean().backward()
    assert sum(du.counters["graph_break"].values()) == 0
    assert _rel(yc, ye) < 2e-2
    for a, p in zip(ge, m.parameters()):
        assert p.grad is not None and bool(torch.isfinite(p.grad).all())
        assert (a - p.grad).abs().max().item() <= 5e-2 * max(1.0, a.abs().max().item())


@gpu
def test_fused_step_cuda_graph_zero_alloc():
    B, Hs, Ws, C, D = 1, 6, 6, 128, 128
    m = _fused(C, D, (1, Hs, Ws), seed=10).to(torch.bfloat16).eval()
    xt = torch.randn(B, 1, Hs, Ws, C, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        st = ss._GDN2BlockState()
        FG.fused_wy4_gdn2_step(m, xt, st, step_idx=0)
        S_static = st.S.clone()
        ref_st = ss._GDN2BlockState()
        ref_st.S = S_static.clone()
        refs = [FG.fused_wy4_gdn2_step(m, xt, ref_st, step_idx=1 + i).clone() for i in range(3)]
        st.S = S_static
        out_static = torch.empty_like(refs[0])

        def body():
            out_static.copy_(FG.fused_wy4_gdn2_step(m, xt, st, step_idx=1))
            S_static.copy_(st.S)
            st.S = S_static
        s0 = S_static.clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            body()
        torch.cuda.current_stream().wait_stream(s)
        S_static.copy_(s0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            body()
        S_static.copy_(s0)
        torch.cuda.synchronize()
        mem0 = torch.cuda.memory_allocated()
        for i in range(3):
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out_static, refs[i])
        assert torch.cuda.memory_allocated() == mem0


@gpu
def test_dispatcher_routes_real_steps_bit_exact():
    B, T, Hs, Ws, C, D = 1, 3, 4, 4, 64, 64
    m_f = _fused(C, D, (T, Hs, Ws), seed=12).eval()
    m_s = TG._make_v1(C, D, (T, Hs, Ws), device="cuda", seed=12).eval()
    x = torch.randn(B, T, Hs, Ws, C, device="cuda")
    with torch.no_grad():
        ref_f, _ = TG._rollout(m_f, x, step=FG.fused_wy4_gdn2_step)
        ref_s, _ = TG._rollout(m_s, x, step=ss._gdn2_step)
        before = dict(FG.FUSED_STATS)
        with GD.wy4_stream_dispatch(), FG.fused_wy4_stream_dispatch():
            out_f, _ = TG._rollout(m_f, x, step=lambda *a, **k: ss._gdn2_step(*a, **k))
            out_s, _ = TG._rollout(m_s, x, step=lambda *a, **k: ss._gdn2_step(*a, **k))
    assert torch.equal(out_f, ref_f) and torch.equal(out_s, ref_s)
    assert FG.FUSED_STATS["fused"] - before["fused"] == T
    assert FG.dispatch_state()["installed"] is False and GD.dispatch_state()["installed"] is False


@gpu
def test_real_student_convert_forward_backward():
    from gb300_speedup_lab.walnut_h4k4_lab.phase7_128m_online_distill import build_phase7_student_128m

    torch.manual_seed(0)
    model = build_phase7_student_128m("cuda", img_size=384, t_len=8, with_qm=False, sm103_stack="none")
    rep = FG.convert_gdn2_to_wy4_fused_(model)
    assert len(rep["fused"]) == 2
    mix = [m for m in model.modules() if isinstance(m, FG.FusedGDN2WY4Mixer)]
    assert all(m.n_heads == 8 and m.head_dim == 128 for m in mix)
    m = mix[0]
    C = m.d_in if hasattr(m, "d_in") else m.d_model
    x = torch.randn(2, 8, 24, 24, C, device="cuda", requires_grad=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = m(x)
    y.float().square().mean().backward()
    assert bool(torch.isfinite(y).all()) and all(p.grad is not None and bool(torch.isfinite(p.grad).all())
                                                 for p in m.parameters() if p.requires_grad)
    FG.unconvert_gdn2_from_wy4_fused_(model)
    assert not any(isinstance(mm, GD.GDN2WY4Mixer) for mm in model.modules())


@gpu
def test_slot_pool_eps_branch_kernel_vs_fp64():
    """Tokens with ||silu(k)|| <= 1e-6 (strongly negative raw keys) take F.normalize's eps branch in fwd AND bwd."""
    B, R, T, N, H, D = 1, 0, 2, 20, 2, 64
    k, v, s, cos, sin = _slot_inputs(B, R, T, N, H, D, seed=21)
    k = k.clone()
    k[:, ::3] = -k[:, ::3].abs() - 40.0                           # every 3rd token in the eps regime
    k, v, s = (x.detach().requires_grad_(True) for x in (k, v, s))
    ks64, vs64 = FG.slot_pool_reference(k, v, s, cos, sin, R, T, N, True)
    g = torch.Generator().manual_seed(2)
    gk = torch.randn(ks64.shape, generator=g, dtype=torch.float64).cuda()   # (||ks||^2 would have zero grad)
    gv = torch.randn(vs64.shape, generator=g, dtype=torch.float64).cuda()
    ((ks64 * gk).sum() + (vs64 * gv).sum()).backward()
    k32, v32, s32 = (x.detach().float().requires_grad_(True) for x in (k, v, s))
    ks, vs = FG.slot_pool(k32, v32, s32, cos.float(), sin.float(), R, T, N, True)
    ((ks * gk.float()).sum() + (vs * gv.float()).sum()).backward()
    for a, b in ((ks, ks64), (vs, vs64), (k32.grad, k.grad), (v32.grad, v.grad), (s32.grad, s.grad)):
        assert bool(torch.isfinite(a).all()) and _rel(a, b) < 1e-5
    # the eps-regime tokens' raw-key grads (scaled by 1/eps, not projected) match the FP64 reference too
    eps_tok = k32.grad[:, ::3]
    assert _rel(eps_tok, k.grad[:, ::3]) < 1e-4 and float(k.grad[:, ::3].abs().max()) > 0


@gpu
@pytest.mark.parametrize("R", [3, 0])
def test_fused_prefix_under_bf16_autocast_trains(R):
    """Regression (#2606): under BF16 autocast the prefix seed S0 is BF16; the fused clip path must still run the FP32
    recurrence, with finite grads, and match A1 within BF16 tolerance; the grad-enabled step path too."""
    B, T, Hs, Ws, C, D = 2, 4, 4, 4, 256, 128
    m_f = _fused(C, D, (T, Hs, Ws), occ=True, seed=13)
    m_a = copy.deepcopy(m_f)
    m_a.__class__ = GD.GDN2WY4Mixer
    g = torch.Generator().manual_seed(14)
    x = torch.randn(B, T, Hs, Ws, C, generator=g).cuda().requires_grad_(True)
    prefix = torch.randn(B, R, C, generator=g).cuda() if R else None
    oc = torch.randn(B, T, generator=g).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        yf, Sf = TG._clip(m_f, x, R=R, prefix=prefix, occ=oc)
        ya, Sa = TG._clip(m_a, x, R=R, prefix=prefix, occ=oc)
    assert Sf.dtype == torch.float32 and _rel(yf.float(), ya.float()) < 3e-2 and _rel(Sf, Sa) < 3e-2
    (yf.float().square().mean() + Sf.square().mean()).backward()
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in m_f.parameters()
               if p.requires_grad)
    st = ss._GDN2BlockState()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y1 = FG.fused_wy4_gdn2_step(m_f, x[:, :1], st, step_idx=0, occ_logit=oc[:, :1], prefix_tokens=prefix)
    y1.float().sum().backward()
    assert st.S.dtype == torch.float32 and bool(torch.isfinite(y1).all())
    if R:   # the prefix seed is FP32-exact under autocast (no BF16 rounding of S0)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            kp = m_f.wk(prefix).view(B, R, m_f.n_heads, D)
            vp = m_f.wv(prefix).view(B, R, m_f.n_heads, D)
            s32 = FG._prefix_seed_fp32(m_f, kp, vp)
        assert s32.dtype == torch.float32
        ref = torch.matmul(torch.nn.functional.normalize(torch.nn.functional.silu(kp.double()), p=2.0, dim=-1,
                                                         eps=1e-6).permute(0, 2, 1, 3).transpose(-1, -2),
                           vp.double().permute(0, 2, 1, 3)) / float(R)
        assert _rel(s32, ref) < 1e-5
