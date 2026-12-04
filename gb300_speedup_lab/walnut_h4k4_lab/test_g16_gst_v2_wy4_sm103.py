"""Tests for Task G16-A1 (`g16_gst_v2_wy4_sm103`): exact M=4 WY recurrence kernels, autograd op, streaming step,
cleanroom block, duck-typed v1 patcher, CroissAttn invariants (causality, determinism, fullgraph), contractivity."""
from __future__ import annotations

import math
import os
import re

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from gb300_speedup_lab.walnut_h4k4_lab import g16_gst_v2_wy4_sm103 as G

HERE = os.path.dirname(os.path.abspath(__file__))
CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not CUDA, reason="needs CUDA")


def make_inputs(B, T, H, D, N, *, dt=torch.float64, seed=0, device="cpu", s0=True):
    g = torch.Generator().manual_seed(seed)
    k = F.normalize(torch.randn(B, T, H, 4, D, generator=g, dtype=dt), dim=-1)
    v = torch.randn(B, T, H, 4, D, generator=g, dtype=dt)
    a = torch.rand(B, T, H, D, generator=g, dtype=dt) * 0.3 + 0.7
    b = torch.rand(B, T, H, 4, generator=g, dtype=dt) * 2
    w = torch.rand(B, T, H, 4, generator=g, dtype=dt)
    q = F.normalize(torch.randn(B, T, H, N, D, generator=g, dtype=dt), dim=-1)
    S0 = torch.randn(B, H, D, D, generator=g, dtype=dt) * 0.1 if s0 else None
    out = [x.to(device) for x in (q, k, v, a, b, w)]
    return out + [S0.to(device) if S0 is not None else None]


# ----------------------------------------------------------------------------- hygiene


def test_hygiene():
    for fn in ("g16_gst_v2_wy4_sm103.py", "test_g16_gst_v2_wy4_sm103.py"):
        src = open(os.path.join(HERE, fn)).read()
        assert ("." + "gemini") not in src and ("b300_400m_scratch" + "/") not in src
        for mod in ("nvSub" + "quadratic", "subquadratic" + "_ops_torch", "tvm" + "_ffi", "qua" + "ck", "warp"):
            assert not re.search(rf"^\s*(import|from)\s+{mod}\b", src, re.M), (fn, mod)
        assert ("atomic" + "_add") not in src and ("tl." + "atomic") not in src


# ----------------------------------------------------------------------------- references / math


def test_wy_closed_form_equals_sequential_fp64():
    q, k, v, a, b, w, S0 = make_inputs(2, 7, 3, 16, 5)
    x = G.wy4_states_reference(k, v, a, b, w, S0)
    y = G.wy4_states_reference(k, v, a, b, w, S0, sequential=True)
    assert (x - y).abs().max().item() < 1e-12


def test_contractive_homogeneous_map_and_bounded_state():
    """w = 0: ||S_t||_2 <= ||S_{t-1}||_2 for every frame (beta in [0,2], unit keys, alpha <= 1); with writes the
    state obeys ||S_t|| <= ||S_{t-1}|| + sum_m w_m ||v_m|| and stays bounded over T = 160 frames."""
    q, k, v, a, b, w, S0 = make_inputs(2, 160, 3, 16, 2, seed=3)
    b = b.clamp(0, 2)
    b[:, ::7] = 2.0                                                   # extreme erase (reflection) frames
    b[:, 3::11] = 0.0
    S = G.wy4_states_reference(k, v, a, b, torch.zeros_like(w), S0)
    n = torch.linalg.matrix_norm(torch.cat([S0[:, None], S], 1), ord=2)
    assert bool((n[:, 1:] <= n[:, :-1] * (1 + 1e-12) + 1e-14).all())
    S = G.wy4_states_reference(k, v, a, b, w, S0)
    n = torch.linalg.matrix_norm(torch.cat([S0[:, None], S], 1), ord=2)
    inc = (w * torch.linalg.vector_norm(v, dim=-1)).sum(-1)           # [B, T, H]
    assert bool((n[:, 1:] <= n[:, :-1] + inc + 1e-10).all())
    assert float(n.max()) < 50.0


def test_gates_ranges():
    raw = torch.randn(3, 5, 4, 16 + 8) * 10
    vis = torch.rand(3, 5, 1, 1)
    al, be, w = G.wy4_gates(raw, vis, 16)
    assert al.shape == (3, 5, 4, 16) and be.shape == (3, 5, 4, 4) and w.shape == (3, 5, 4, 4)
    assert bool((al > 0).all() and (al <= 1).all() and (be >= 0).all() and (be <= 2).all())
    assert bool((w >= 0).all() and (w <= 1).all())


def test_form_slots_unit_keys():
    k = F.normalize(torch.randn(2, 3, 4, 10, 16), dim=-1)
    v = torch.randn(2, 3, 4, 10, 16)
    ks, vs = G.wy4_form_slots(k, v, torch.randn(2, 3, 10, 4, 4))
    assert ks.shape == (2, 3, 4, 4, 16) and torch.allclose(ks.norm(dim=-1), torch.ones(2, 3, 4, 4), atol=1e-5)


# ----------------------------------------------------------------------------- block (CPU, FP64 reference path)


def test_block_clip_equals_step_fp64_with_regs():
    torch.manual_seed(0)
    blk = G.GStV2WY4Block(96, 3, ref_hw=(4, 5)).double().eval()
    x = torch.randn(2, 6, 4, 5, 96, dtype=torch.float64)
    regs = torch.randn(2, 6, 4, 96, dtype=torch.float64)
    with torch.no_grad():
        yc, rc = blk.forward_clip(x, regs)
        st = blk.init_state(2, 4, 5, "cpu")
        st.S = st.S.double()
        ys, rs = [], []
        for t in range(6):
            y, r, st = blk.forward_step(x[:, t], st, regs[:, t])
            ys.append(y)
            rs.append(r)
    assert (torch.stack(ys, 1) - yc).abs().max().item() < 1e-12
    assert (torch.stack(rs, 1) - rc).abs().max().item() < 1e-12


def test_block_all_params_get_finite_grads_and_causal():
    torch.manual_seed(1)
    blk = G.GStV2WY4Block(64, 2, ref_hw=(3, 3)).double()
    x = torch.randn(1, 8, 3, 3, 64, dtype=torch.float64, requires_grad=True)
    y, _ = blk.forward_clip(x)
    y[:, :4].square().sum().backward()
    for n, p in blk.named_parameters():
        assert p.grad is not None and bool(torch.isfinite(p.grad).all()), n
    assert float(x.grad[:, 4:].abs().max()) == 0.0 and float(x.grad[:, :4].abs().max()) > 0.0
    x2 = x.detach().clone()
    x2[:, 4:] = torch.randn_like(x2[:, 4:]) * 5
    with torch.no_grad():
        assert torch.equal(blk.forward_clip(x.detach())[0][:, :4], blk.forward_clip(x2)[0][:, :4])


class CausalSTGatedDeltaNetBlock(G._GStV1Like):   # same class NAME as hyena_attn_128m v1 (duck-typed patch target)
    def forward_clip(self, x, regs=None, return_delta=False):  # pragma: no cover - replaced by the WY4 mixin
        raise AssertionError("v1 forward must not run after the patch")


def test_duck_typed_patch_and_unpatch_zero_residue():
    torch.manual_seed(2)
    model = nn.Sequential(CausalSTGatedDeltaNetBlock(64, 2, ref_hw=(3, 3)), nn.Linear(4, 4),
                          CausalSTGatedDeltaNetBlock(64, 2, ref_hw=(3, 3)))
    v1_cls = type(model[0])
    keep = {n: p for n, p in model.named_parameters() if ".gate_up." not in n and ".salience_proj." not in n}
    old_up, old_sal = model[0].gate_up, model[0].salience_proj
    sd_before = {k: v.clone() for k, v in model.state_dict().items()}
    rep = G.patch_student_128m_with_gst_v2_wy4(model, gdn2=False)
    assert rep["v1_blocks"] == ["0", "2"]
    assert isinstance(model[0], v1_cls) and isinstance(model[0], G._WY4Mixin)
    for n, p in model.named_parameters():
        if n in keep:
            assert p is keep[n]
    assert not hasattr(model[0], "gate_up") and hasattr(model[0], "wy4_gate_up")
    # alpha rows copied from v1's retention rows
    assert torch.equal(model[0].wy4_gate_up.bias.view(2, 32 + 8)[:, :32], old_up.bias.view(2, 3, 32)[:, 0])
    y, _ = model[0].forward_clip(torch.randn(1, 3, 3, 3, 64))
    assert torch.isfinite(y).all()
    G.patch_student_128m_with_gst_v2_wy4(model, gdn2=False)        # idempotent: already patched blocks skipped
    rep2 = G.unpatch_student_128m_with_gst_v2_wy4(model)
    assert rep2["v1_blocks"] == ["0", "2"]
    assert type(model[0]) is v1_cls and model[0].gate_up is old_up and model[0].salience_proj is old_sal
    assert "_wy4_stash" not in model[0].__dict__ and not hasattr(model[0], "wy4_gate_up")
    sd_after = model.state_dict()
    assert sd_after.keys() == sd_before.keys() and all(torch.equal(sd_after[k], sd_before[k]) for k in sd_after)


def test_rank_lift_protocol_runs_and_bounded():
    r = G.rank_lift_protocol(D=16, H=1, T=40, N=64, C=32, n_obj=6, sharpness=8.0, retention=0.9, burn_in=8)
    assert r["eff_rank_wy4"] > 1.0 and r["eff_rank_v1_m1"] > 1.0
    assert r["max_spec_norm_wy4"] < 10.0 and r["max_spec_norm_v1"] < 10.0


# ----------------------------------------------------------------------------- GPU kernels


SHAPES = [(2, 9, 3, 64, 40), (1, 1, 2, 64, 7), (3, 17, 5, 128, 33), (1, 16, 8, 128, 16), (2, 8, 12, 64, 24)]


@gpu
@pytest.mark.parametrize("B,T,H,D,N", SHAPES)
def test_kernel_fwd_bwd_fp64_parity(B, T, H, D, N):
    torch.backends.cuda.matmul.allow_tf32 = False
    ins64 = [x.requires_grad_(True) for x in make_inputs(B, T, H, D, N, device="cuda", seed=B * 100 + T)]
    o64, s64 = G.gst_v2_wy4_reference(*ins64)
    g = torch.Generator().manual_seed(9)
    do = torch.randn(o64.shape, generator=g, dtype=torch.float64).cuda()
    ds = torch.randn(s64.shape, generator=g, dtype=torch.float64).cuda()
    ((o64 * do).sum() + (s64 * ds).sum()).backward()
    ins32 = [x.detach().float().requires_grad_(True) for x in ins64]
    o32, s32 = G.gst_v2_wy4_recurrence(*ins32)
    ((o32 * do.float()).sum() + (s32 * ds.float()).sum()).backward()
    rel = lambda a, b: float((a.double() - b).abs().max() / b.abs().max().clamp_min(1e-30))
    assert rel(o32, o64) < 1e-5 and rel(s32, s64) < 1e-5
    for a, b in zip(ins32, ins64):
        assert bool(torch.isfinite(a.grad).all()) and rel(a.grad, b.grad) < 1e-5


@gpu
@pytest.mark.parametrize("D", [64, 128])
def test_kernel_clip_equals_step_and_inplace(D):
    torch.backends.cuda.matmul.allow_tf32 = False
    q, k, v, a, b, w, S0 = [x.float() for x in make_inputs(2, 12, 4, D, 20, device="cuda", seed=D)]
    o_clip, sT = G.gst_v2_wy4_recurrence(q, k, v, a, b, w, S0)
    S = S0.clone()
    out = torch.empty(2, 4, 20, D, device="cuda")
    os_ = []
    for t in range(12):
        r = G.gst_v2_wy4_step_1frame(q[:, t], k[:, t], v[:, t], a[:, t], b[:, t], w[:, t], S, out=out)
        assert r is out
        os_.append(out.clone())
    assert (torch.stack(os_, 1) - o_clip).abs().max().item() < 1e-5
    assert (S - sT).abs().max().item() < 1e-5
    # BF16 queries (production readout dtype): tight tolerance vs the FP32 path
    S = S0.clone()
    qb = q.bfloat16()
    ob = [G.gst_v2_wy4_step_1frame(qb[:, t], k[:, t], v[:, t], a[:, t], b[:, t], w[:, t], S) for t in range(12)]
    oc, _ = G.gst_v2_wy4_recurrence(qb, k, v, a, b, w, S0)
    assert oc.dtype == torch.bfloat16 and (torch.stack(ob, 1).float() - oc.float()).abs().max().item() < 2e-2


@gpu
def test_kernel_deterministic_bit_exact():
    ins = [x.float().requires_grad_(True) for x in make_inputs(2, 10, 6, 128, 30, device="cuda", seed=4)]
    res = []
    for _ in range(3):
        for x in ins:
            x.grad = None
        o, s = G.gst_v2_wy4_recurrence(*ins)
        (o.square().sum() + s.sum()).backward()
        res.append([o.detach().clone(), s.detach().clone()] + [x.grad.clone() for x in ins])
    for r in res[1:]:
        assert all(torch.equal(a, b) for a, b in zip(res[0], r))


@gpu
@pytest.mark.parametrize("D", [64, 128])
def test_kernel_strict_causality_fwd_and_bwd(D):
    t0 = 5
    q, k, v, a, b, w, S0 = [x.float() for x in make_inputs(1, 12, 3, D, 9, device="cuda", seed=7)]
    ins = [x.clone().requires_grad_(True) for x in (q, k, v, a, b, w)]
    o, _ = G.gst_v2_wy4_recurrence(*ins, S0)
    o[:, : t0 + 1].square().sum().backward()
    for x in ins:
        assert float(x.grad[:, t0 + 1:].abs().max()) == 0.0
        assert float(x.grad[:, : t0 + 1].abs().max()) > 0.0
    pert = []
    g = torch.Generator(device="cuda").manual_seed(1)
    for x in (q, k, v, a, b, w):
        y = x.clone()
        y[:, t0 + 1:] = torch.rand(y[:, t0 + 1:].shape, generator=g, device="cuda", dtype=y.dtype) * 3
        pert.append(y)
    o2, _ = G.gst_v2_wy4_recurrence(*pert, S0)
    assert torch.equal(o.detach()[:, : t0 + 1], o2[:, : t0 + 1])


@gpu
def test_step_cuda_graph_zero_alloc():
    D = 128
    q, k, v, a, b, w, S0 = [x.float() for x in make_inputs(1, 1, 8, D, 64, device="cuda", seed=11)]
    q1, k1, v1, a1, b1, w1 = (x[:, 0].contiguous() for x in (q, k, v, a, b, w))
    q1 = q1.bfloat16()
    S = S0.clone()
    out = torch.empty(1, 8, 64, D, device="cuda", dtype=torch.bfloat16)
    G.gst_v2_wy4_step_1frame(q1, k1, v1, a1, b1, w1, S, out=out)        # warm (compile + scratch)
    S.copy_(S0)
    ref_S = S0.clone()
    refs = []
    for _ in range(3):
        refs.append(G.gst_v2_wy4_step_1frame(q1, k1, v1, a1, b1, w1, ref_S).clone())
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        G.gst_v2_wy4_step_1frame(q1, k1, v1, a1, b1, w1, S, out=out)
    torch.cuda.current_stream().wait_stream(s)
    S.copy_(S0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        G.gst_v2_wy4_step_1frame(q1, k1, v1, a1, b1, w1, S, out=out)
    S.copy_(S0)
    torch.cuda.synchronize()
    m0 = torch.cuda.memory_allocated()
    for i in range(3):
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, refs[i])
    assert torch.cuda.memory_allocated() == m0
    assert torch.equal(S, ref_S)


@gpu
def test_block_fullgraph_compile_matches_eager_zero_breaks():
    import torch._dynamo.utils as du

    torch.manual_seed(3)
    blk = G.GStV2WY4Block(256, 4, ref_hw=(6, 6)).cuda()
    x = torch.randn(2, 5, 6, 6, 256, device="cuda", requires_grad=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ye, _ = blk.forward_clip(x)
    ye.float().square().mean().backward()
    ge = [p.grad.clone() for p in blk.parameters()]
    gxe = x.grad.clone()
    blk.zero_grad(set_to_none=True)
    x.grad = None
    du.counters.clear()
    fn = torch.compile(blk.forward_clip, fullgraph=True, dynamic=False)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        yc, _ = fn(x)
    yc.float().square().mean().backward()
    assert sum(du.counters["graph_break"].values()) == 0
    assert (yc.float() - ye.float()).abs().max().item() < 5e-2
    for a, b in zip(ge, [p.grad for p in blk.parameters()]):
        assert b is not None and bool(torch.isfinite(b).all())
        assert (a - b).abs().max().item() <= 5e-2 * max(1.0, a.abs().max().item())
    assert (gxe - x.grad).abs().max().item() <= 5e-2 * max(1.0, gxe.abs().max().item())


@gpu
def test_block_gpu_clip_equals_step_fp32():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(5)
    blk = G.GStV2WY4Block(768, 12, ref_hw=(6, 6)).cuda().eval()
    x = torch.randn(1, 7, 6, 6, 768, device="cuda")
    with torch.no_grad():
        yc, _ = blk.forward_clip(x)
        st = blk.init_state(1, 6, 6, "cuda")
        ys = []
        for t in range(7):
            y, _, st = blk.forward_step(x[:, t], st)
            ys.append(y)
    assert (torch.stack(ys, 1) - yc).abs().max().item() < 1e-5


@gpu
def test_long_horizon_bounded_gpu():
    q, k, v, a, b, w, S0 = [x.float() for x in make_inputs(1, 256, 4, 64, 4, device="cuda", seed=21)]
    a = a.clamp(max=0.95)                                                # alpha in [0.70, 0.95]
    _o, _ = G.gst_v2_wy4_recurrence(q, k, v, a, b, w, S0)
    S_all = G.wy4_states(k, v, a, b, w, S0)
    n = torch.linalg.matrix_norm(S_all.double(), ord=2)
    inc = float((w * torch.linalg.vector_norm(v, dim=-1)).sum(-1).max())
    bound = float(torch.linalg.matrix_norm(S0.double(), ord=2).max()) + inc / (1 - float(a.max()))
    assert bool(torch.isfinite(S_all).all()) and float(n.max()) <= bound * (1 + 1e-5)


# ----------------------------------------------------------------------------- erasure / contractivity gates


def _homog_map(k, b, device, use_kernel):
    """P = prod_m (I - beta_m k_m k_m^T) (alpha = 1, w = 0) computed by running the recurrence from S0 = I."""
    B, H, M, D = k.shape
    S0 = torch.eye(D, dtype=k.dtype, device=device).expand(B, H, D, D).contiguous()
    a = torch.ones(B, 1, H, D, dtype=k.dtype, device=device)
    z = torch.zeros(B, 1, H, M, dtype=k.dtype, device=device)
    v = torch.zeros(B, 1, H, M, D, dtype=k.dtype, device=device)
    if use_kernel:
        return G.wy4_states(k[:, None].float().contiguous(), v.float(), a.float(), b[:, None].float().contiguous(),
                            z.float(), S0.float())[:, 0].double()
    return G.wy4_states_reference(k[:, None], v, a, b[:, None], z, S0)[:, 0]


@pytest.mark.parametrize("use_kernel", [False, pytest.param(True, marks=gpu)])
def test_erasure_dilution_exact(use_kernel):
    """Orthonormal slots: WY4 applies the FULL beta_m Householder erasure on each slot direction (eigenvalue
    1 - beta_m), whereas v1's tr(G)=1 Gram over the same 4 keys (pi = 1/4) only reaches 1 - beta/4."""
    dev = "cuda" if use_kernel else "cpu"
    D, H = 64, 3
    g = torch.Generator().manual_seed(0)
    Qm = torch.linalg.qr(torch.randn(H, D, D, generator=g, dtype=torch.float64))[0]
    k = Qm[:, :, :4].transpose(-1, -2)[None].contiguous().to(dev)           # [1, H, 4, D] orthonormal
    b = torch.tensor([0.3, 0.9, 1.5, 2.0], dtype=torch.float64).expand(1, H, 4).contiguous().to(dev)
    P = _homog_map(k, b, dev, use_kernel)
    for m in range(4):
        km = k[0, :, m]
        Pk = torch.einsum("hde,he->hd", P[0].transpose(-1, -2), km)        # k_m^T P  (rows = key dim)
        assert torch.allclose(Pk, (1 - b[0, :, m:m + 1]) * km, atol=1e-6)
    # v1: G = sum_m (1/4) k_m k_m^T  ->  S <- S - beta G S : eigenvalue 1 - beta/4 on each k_m
    Gm = 0.25 * torch.einsum("hmd,hme->hde", k[0], k[0])
    for bb in (0.6, 2.0):
        P1 = torch.eye(D, dtype=torch.float64, device=dev) - bb * Gm
        for m in range(4):
            km = k[0, :, m]
            assert torch.allclose(torch.einsum("hde,he->hd", P1, km), (1 - bb / 4) * km, atol=1e-12)


@pytest.mark.parametrize("use_kernel", [False, pytest.param(True, marks=gpu)])
def test_homogeneous_spectral_norm_le_one_adversarial(use_kernel):
    dev = "cuda" if use_kernel else "cpu"
    g = torch.Generator().manual_seed(1)
    worst = 0.0
    for trial in range(6):
        D = 64 if trial % 2 == 0 else 128
        k = F.normalize(torch.randn(4, 8, 4, D, generator=g, dtype=torch.float64), dim=-1)
        if trial >= 2:                                                       # near-parallel adversarial keys
            k = F.normalize(k[:, :, :1] + 0.05 * torch.randn(k.shape, generator=g, dtype=torch.float64), dim=-1)
        b = torch.rand(4, 8, 4, generator=g, dtype=torch.float64) * 2
        b[0] = 2.0
        b[1] = 0.0
        b[2, :, ::2] = 2.0
        P = _homog_map(k.to(dev), b.to(dev), dev, use_kernel)
        worst = max(worst, float(torch.linalg.matrix_norm(P, ord=2).max()))
    assert worst <= 1.0 + (2e-6 if use_kernel else 1e-12), worst


def test_wy4_absolute_effective_rank_ge_20():
    r = G.rank_lift_protocol(D=64, H=1, T=128, sharpness=16.0, retention=0.99)
    assert r["eff_rank_wy4"] >= 20.0, r


@gpu
def test_ddp_static_graph_single_rank(tmp_path):
    import torch.distributed as dist

    if dist.is_initialized():
        pytest.skip("process group already initialised")
    dist.init_process_group("nccl", init_method=f"file://{tmp_path}/pg", rank=0, world_size=1)
    try:
        torch.manual_seed(4)
        blk = G.GStV2WY4Block(256, 4, ref_hw=(4, 4)).cuda()
        ref = G.GStV2WY4Block(256, 4, ref_hw=(4, 4)).cuda()
        ref.load_state_dict(blk.state_dict())

        class Wrap(nn.Module):
            def __init__(self, b):
                super().__init__()
                self.b = b

            def forward(self, x):
                return self.b.forward_clip(x)[0]

        ddp = nn.parallel.DistributedDataParallel(Wrap(blk), static_graph=True)
        for it in range(3):
            x = torch.randn(2, 4, 4, 4, 256, device="cuda", generator=torch.Generator(device="cuda").manual_seed(it))
            ddp.zero_grad(set_to_none=True)
            ref.zero_grad(set_to_none=True)
            ddp(x).square().mean().backward()
            ref.forward_clip(x)[0].square().mean().backward()
            for (n, a), b in zip(blk.named_parameters(), ref.parameters()):
                assert a.grad is not None and torch.allclose(a.grad, b.grad, rtol=1e-5, atol=1e-7), n
    finally:
        dist.destroy_process_group()
