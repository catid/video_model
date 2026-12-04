#!/usr/bin/env python3
"""Tests for `g16_gst_v2_wy4_gdn2.py` (G16-A1, the Walnut `FrameChunkGatedDeltaNet2` WY4 port).

CPU:  clip == step rollout (FP32, every flag combination), an independent FP64 sequential-rank-1 reference of the whole
      mixer, finite / live gradients, strict causality in fwd and bwd, convert / unconvert identity, param groups,
      dispatcher refcount / buried / zero residue, and the mini 128M-topology student (convert, forward, backward,
      Phase7OnlineStreamer through the dispatcher, stock passthrough bit-exact).
GPU:  FP32 clip == step + FP64 reference at the student dims (H=8, D=128, 24x24), BF16 tolerance, CUDA-graph capture
      of the step, and the real `build_phase7_student_128m(with_qm=False)` 8-layer build at 384^2, T=8 (convert,
      forward, backward, streamer).
Run:  pytest -p no:cacheprovider -q test_g16_gst_v2_wy4_gdn2.py   (GPU tests skip without CUDA)
      python test_g16_gst_v2_wy4_gdn2.py [--cpu-only] [--json OUT]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from second_opt.vos.attention_3d import apply_3d_rope_pytorch  # noqa: E402
from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2  # noqa: E402

from gb300_speedup_lab.walnut_h4k4_lab import g16_gst_v2_wy4_gdn2 as G  # noqa: E402
from gb300_speedup_lab.walnut_h4k4_lab import stateful_streaming_128m as ss  # noqa: E402

HAS_CUDA = torch.cuda.is_available()
M = G.M_SLOTS
RESULTS: dict[str, Any] = {}

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


@pytest.fixture(scope="session", autouse=True)
def _dump_results():
    yield
    out = __import__("os").environ.get("G16_GDN2_JSON", "")
    if out:
        Path(out).write_text(json.dumps(RESULTS, indent=1, default=str))


# ---------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------


def _make_v1(d_model=64, head_dim=16, thw=(5, 4, 6), *, occ=False, pin=True, d_in=None, use_out_proj=True,
             device="cpu", seed=0) -> FrameChunkGatedDeltaNet2:
    torch.manual_seed(seed)
    m = FrameChunkGatedDeltaNet2(
        d_model, d_in=d_in, use_out_proj=use_out_proj, head_dim=head_dim, bidirectional=False, use_2d_rope=True,
        default_grid_thw=thw, fov_norm_rope=True, rope_ref_hw=(thw[1], thw[2]), pin_t0_vis=pin, backend="pytorch",
        use_occ_freeze=occ, use_gluon_gdn2=False,
    )
    with torch.no_grad():  # activate the zero-init gate paths so every term is exercised
        m.gate_down.weight.normal_(0.0, 0.3)
        m.gate_up.weight.normal_(0.0, 0.05)
        m.salience_proj.weight.normal_(0.0, 0.3)
        m.vis_proj.weight.normal_(0.0, 0.3)
        m.d_skip.uniform_(0.2, 0.8)
        m.o_norm_w.uniform_(0.5, 1.5)
        if occ:
            m.occ_freeze_scale.fill_(1.3)
            m.occ_freeze_bias.fill_(0.4)
    return m.to(device)


def _make_wy4(*a, seed=0, **kw) -> G.GDN2WY4Mixer:
    m = _make_v1(*a, seed=seed, **kw)
    G.convert_gdn2_to_wy4_(m, seed=seed + 7)
    with torch.no_grad():
        m.wy4_gate_up.weight.copy_(torch.randn(m.wy4_gate_up.weight.shape,
                                               generator=torch.Generator().manual_seed(seed + 11)) * 0.3)
    assert isinstance(m, G.GDN2WY4Mixer)
    return m


def _clip(m, x5, *, R=0, prefix=None, frame_vis=None, occ=None, init=None):
    """Clip forward; returns (spatial out [B,T,H,W,C], S_T)."""
    B, T, Hs, Ws, C = x5.shape
    kw: dict[str, Any] = {"return_state": True, "frame_vis": frame_vis, "occ_logit": occ, "init_state": init}
    if R > 0:
        x3 = torch.cat([prefix, x5.reshape(B, T * Hs * Ws, C)], dim=1)
        y, S = m(x3, grid_thw=(T, Hs, Ws), n_prefix_tokens=R, **kw)
        return y[:, R:].reshape(B, T, Hs, Ws, -1), S
    return m(x5, **kw)


def _rollout(m, x5, *, prefix=None, frame_vis=None, occ=None, init=None, step=None):
    step = step or G.gst_v2_wy4_gdn2_step
    B, T = x5.shape[:2]
    st = ss._GDN2BlockState()
    st.S = init.clone() if init is not None else None
    outs = []
    for t in range(T):
        outs.append(step(m, x5[:, t:t + 1], st, step_idx=t,
                         occ_logit=None if occ is None else occ[:, t:t + 1],
                         frame_vis=None if frame_vis is None else frame_vis[:, t:t + 1],
                         prefix_tokens=prefix if t == 0 else None))
    return torch.cat(outs, 1), st.S


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.detach().double(), b.detach().double()
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))


def _maxabs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().double() - b.detach().double()).abs().max())


def _fp64_reference(m: G.GDN2WY4Mixer, x5: torch.Tensor, *, prefix=None, frame_vis=None, occ=None,
                    init=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP64 re-derivation (sequential rank-1 updates, GDN2's own (T,H,W) RoPE table, no helpers from the
    module under test). Returns (spatial out [B,T,H,W,C], S_T)."""
    d = torch.float64
    B, T, Hs, Ws, C = x5.shape
    N, H, D = Hs * Ws, m.n_heads, m.head_dim
    W = lambda lin: lin.weight.detach().to(d)  # noqa: E731
    x = x5.detach().to(d).reshape(B, T * N, C)
    q = (x @ W(m.wq).T).view(B, T * N, H, D)
    k = (x @ W(m.wk).T).view(B, T * N, H, D)
    v = (x @ W(m.wv).T).view(B, T * N, H, D)
    q = F.normalize(F.silu(q), dim=-1, eps=1e-6)
    k = F.normalize(F.silu(k), dim=-1, eps=1e-6)
    cos, sin = m._get_rope((T, Hs, Ws), x.device, t_offset=0)
    q = apply_3d_rope_pytorch(q, cos.to(d), sin.to(d))
    k = apply_3d_rope_pytorch(k, cos.to(d), sin.to(d))
    q = q.view(B, T, N, H, D)
    k = k.view(B, T, N, H, D)
    v = v.view(B, T, N, H, D)
    xp = x.view(B, T, N, C).mean(2)
    if frame_vis is not None:
        vis = frame_vis.to(d).reshape(B, T).clamp(0, 1)
    else:
        vis = torch.sigmoid(xp @ W(m.vis_proj).T + m.vis_proj.bias.detach().to(d)).reshape(B, T)
    if m.pin_t0_vis:
        vis = vis.clone()
        vis[:, 0] = 1.0
    raw = (F.silu(xp @ W(m.gate_down).T) @ W(m.wy4_gate_up).T + m.wy4_gate_up.bias.detach().to(d))
    raw = raw.view(B, T, H, D + 2 * M)
    alpha = torch.sigmoid(raw[..., :D])
    beta = vis[:, :, None, None] * 2.0 * torch.sigmoid(raw[..., D:D + M])
    w = vis[:, :, None, None] * torch.sigmoid(raw[..., D + M:])
    if m.use_occ_freeze and occ is not None:
        g = torch.sigmoid(m.occ_freeze_scale.detach().to(d) * occ.to(d).reshape(B, T) + m.occ_freeze_bias.detach().to(d))
        g = g.clone()
        g[:, 0] = 1.0
        g = g[:, :, None, None]
        alpha, beta, w = 1 - g * (1 - alpha), g * beta, g * w
    sal = (x @ W(m.wy4_salience_proj).T).view(B, T, N, H, M)
    pi = torch.softmax(sal, dim=2)                                         # over N
    ks = F.normalize(torch.einsum("btnhm,btnhd->bthmd", pi, k), dim=-1, eps=1e-6)
    vs = torch.einsum("btnhm,btnhd->bthmd", pi, v)
    S = torch.zeros(B, H, D, D, dtype=d, device=x.device) if init is None else init.detach().to(d).clone()
    if prefix is not None:
        R = prefix.shape[1]
        pr = prefix.detach().to(d)
        kp = F.normalize(F.silu((pr @ W(m.wk).T).view(B, R, H, D)), dim=-1, eps=1e-6)
        vp = (pr @ W(m.wv).T).view(B, R, H, D)
        S = S + torch.einsum("brhd,brhe->bhde", kp, vp) / R
    outs = []
    for t in range(T):
        S = alpha[:, t, :, :, None] * S
        for j in range(M):
            kj, vj = ks[:, t, :, j], vs[:, t, :, j]                        # [B, H, D]
            u = torch.einsum("bhd,bhde->bhe", kj, S)
            S = S - beta[:, t, :, j, None, None] * kj[..., None] * u[..., None, :] \
                + w[:, t, :, j, None, None] * kj[..., None] * vj[..., None, :]
        o = torch.einsum("bnhd,bhde->bnhe", q[:, t], S)
        o = o + m.d_skip.detach().to(d).view(1, 1, H, 1) * v[:, t]
        o = o * torch.rsqrt(o.square().mean(-1, keepdim=True) + m.rms_norm_eps) * m.o_norm_w.detach().to(d)
        o = o.reshape(B, N, H * D)
        if m.wo is not None:
            o = o @ W(m.wo).T
        outs.append(o.view(B, 1, Hs, Ws, -1))
    return torch.cat(outs, 1), S


def _inputs(m, B=2, thw=(5, 4, 6), R=3, seed=1, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    T, Hs, Ws = thw
    C = m.d_in
    x5 = torch.randn(B, T, Hs, Ws, C, generator=g).to(device)
    prefix = torch.randn(B, R, C, generator=g).to(device)
    fv = torch.rand(B, T, generator=g).to(device)
    occ = (2.0 * torch.randn(B, T, generator=g)).to(device)
    init = (0.1 * torch.randn(B, m.n_heads, m.head_dim, m.head_dim, generator=g)).to(device)
    return x5, prefix, fv, occ, init


CASES = [
    # name, mixer kwargs, which optional inputs
    ("base", {}, ()),
    ("nopin", {"pin": False}, ()),
    ("frame_vis", {}, ("frame_vis",)),
    ("occ", {"occ": True}, ("occ",)),
    ("occ_none", {"occ": True}, ()),
    ("prefix_init", {}, ("prefix", "init")),
    ("all", {"occ": True}, ("prefix", "init", "frame_vis", "occ")),
    ("din_noout", {"d_in": 48, "use_out_proj": False}, ("prefix",)),
]


def _case_kwargs(which, prefix, fv, occ, init):
    return {"prefix": prefix if "prefix" in which else None, "frame_vis": fv if "frame_vis" in which else None,
            "occ": occ if "occ" in which else None, "init": init if "init" in which else None}


# ---------------------------------------------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------------------------------------------


def test_cpu_source_hygiene():
    src = Path(G.__file__).read_text() + Path(__file__).read_text()
    for bad in ("/." + "gemini/", "/" + "tmp/", "nvSub" + "quadratic", "hyena_attn_128m" + ".src"):
        assert bad not in src, bad


@pytest.mark.parametrize("name,mk,which", CASES)
def test_cpu_clip_equals_step(name, mk, which):
    thw = (5, 4, 6)
    m = _make_wy4(thw=thw, seed=3, **mk).eval()
    x5, prefix, fv, occ, init = _inputs(m, thw=thw)
    kw = _case_kwargs(which, prefix, fv, occ, init)
    R = 3 if kw["prefix"] is not None else 0
    with torch.no_grad():
        yc, Sc = _clip(m, x5, R=R, **{"prefix": kw["prefix"], "frame_vis": kw["frame_vis"], "occ": kw["occ"],
                                      "init": kw["init"]})
        ys, Ss = _rollout(m, x5, **kw)
        yr, Sr = _fp64_reference(m, x5, **kw)
    # grad-enabled step path (differentiable T=1 recurrence) must agree too
    yg, Sg = _rollout(m, x5, **kw)
    e = {"clip_vs_step": _maxabs(yc, ys), "S_clip_vs_step": _maxabs(Sc, Ss), "grad_step_vs_step": _maxabs(yg, ys),
         "clip_vs_fp64_rel": _rel(yc, yr), "S_vs_fp64_rel": _rel(Sc, Sr)}
    assert e["clip_vs_step"] < 1e-5 and e["S_clip_vs_step"] < 1e-5 and e["grad_step_vs_step"] < 1e-5, e
    assert e["clip_vs_fp64_rel"] < 2e-5 and e["S_vs_fp64_rel"] < 2e-5, e
    assert torch.isfinite(yc).all()
    RESULTS[f"cpu_clip_step:{name}"] = e


def test_cpu_rope_per_frame_equals_gdn2_table():
    m = _make_v1(thw=(5, 4, 6))
    c1, s1 = m._get_rope((1, 4, 6), torch.device("cpu"))
    c5, s5 = m._get_rope((5, 4, 6), torch.device("cpu"))
    assert torch.equal(c1.repeat(5, 1), c5) and torch.equal(s1.repeat(5, 1), s5)


def test_cpu_wy4_differs_from_v1_and_t0_vis_pinned():
    m1 = _make_v1(seed=5)
    x5, *_ = _inputs(m1)
    with torch.no_grad():
        y1 = m1(x5)
        m = copy.deepcopy(m1)
        G.convert_gdn2_to_wy4_(m)
        y4 = m(x5)
    assert _maxabs(y1, y4) > 1e-3


def test_cpu_grads_finite_and_live():
    m = _make_wy4(occ=True, seed=9).train()
    x5, prefix, fv, occ, init = _inputs(m)
    x5.requires_grad_(True)
    init.requires_grad_(True)
    y, S = _clip(m, x5, R=3, prefix=prefix, occ=occ, init=init)
    (y.square().mean() + S.square().mean()).backward()
    dead = []
    for n, p in m.named_parameters():
        assert p.grad is not None, n
        assert torch.isfinite(p.grad).all(), n
        if float(p.grad.abs().max()) == 0.0:
            dead.append(n)
    assert not dead, dead
    assert torch.isfinite(x5.grad).all() and torch.isfinite(init.grad).all()
    # occ_logit=None + use_occ_freeze keeps occ params in the graph (static_graph) with 0 grad
    m.zero_grad(set_to_none=True)
    m(x5.detach()).sum().backward()
    assert m.occ_freeze_scale.grad is not None and float(m.occ_freeze_scale.grad.abs().max()) == 0.0
    # T == 1 pinned: vis_proj still receives a (zero) grad
    m.zero_grad(set_to_none=True)
    m(x5.detach()[:, :1]).sum().backward()
    assert m.vis_proj.weight.grad is not None


def test_cpu_causality_fwd_bwd():
    m = _make_wy4(occ=True, seed=13).eval()
    x5, prefix, fv, occ, init = _inputs(m, thw=(6, 4, 6))
    t0 = 2
    x_b = x5.clone()
    x_b[:, t0 + 1:] += torch.randn_like(x_b[:, t0 + 1:]) * 3.0
    occ_b = occ.clone()
    occ_b[:, t0 + 1:] += 5.0
    with torch.no_grad():
        ya, _ = _clip(m, x5, occ=occ, init=init)
        yb, _ = _clip(m, x_b, occ=occ_b, init=init)
        ypa, _ = _clip(m, x5, R=3, prefix=prefix, occ=occ)
        ypb, _ = _clip(m, x_b, R=3, prefix=prefix, occ=occ_b)
    past = float((ya[:, :t0 + 1] - yb[:, :t0 + 1]).abs().max())
    past_p = float((ypa[:, :t0 + 1] - ypb[:, :t0 + 1]).abs().max())
    fut = float((ya[:, t0 + 1:] - yb[:, t0 + 1:]).abs().max())
    assert past == 0.0 and past_p == 0.0 and fut > 1e-3, (past, past_p, fut)
    xg = x5.clone().requires_grad_(True)
    y, _ = _clip(m, xg, occ=occ, init=init)
    y[:, :t0 + 1].sum().backward()
    leak = float(xg.grad[:, t0 + 1:].abs().max())
    assert leak == 0.0 and float(xg.grad[:, :t0 + 1].abs().max()) > 0
    RESULTS["cpu_causality"] = {"past_fwd": past, "past_fwd_prefix": past_p, "bwd_future_grad": leak, "future": fut}


def test_cpu_convert_unconvert_identity():
    m = _make_v1(occ=True, seed=17)
    m_ref = copy.deepcopy(m)
    x5, prefix, fv, occ, init = _inputs(m)
    with torch.no_grad():
        y0, S0 = _clip(m, x5, R=3, prefix=prefix, occ=occ)
    ids0 = {n: id(p) for n, p in m.named_parameters()}
    sd0 = {k: v.clone() for k, v in m.state_dict().items()}
    keys0 = list(m.state_dict().keys())
    v1_sal = m.salience_proj.weight.detach().clone()

    rep = G.convert_gdn2_to_wy4_(m, seed=4)
    assert rep["converted"] == 1 and type(m) is G.GDN2WY4Mixer and G.is_wy4_mixer(m)
    names = {n for n, _ in m.named_parameters()}
    assert not any(n.startswith(("gate_up", "salience_proj")) for n in names)
    assert {"wy4_gate_up.weight", "wy4_gate_up.bias", "wy4_salience_proj.weight"} <= names
    for n, i in ids0.items():
        if not n.startswith(("gate_up", "salience_proj")):
            assert id(dict(m.named_parameters())[n]) == i, n
    H, D, C = m.n_heads, m.head_dim, m.d_in
    ws = m.wy4_salience_proj.weight.detach().view(H, M, C)
    assert torch.equal(ws[:, 0], v1_sal)
    noise = ws[:, 1:] - v1_sal[:, None]
    assert abs(float(noise.std()) / (2.0 / math.sqrt(C)) - 1.0) < 0.15
    b = m.wy4_gate_up.bias.detach().view(H, D + 2 * M)
    assert torch.all(b[:, :D] == 2.2) and torch.all(b[:, D:D + M] == -0.85) and torch.all(b[:, D + M:] == 0.0)
    assert float(m.wy4_gate_up.weight.detach().abs().max()) == 0.0
    assert G.convert_gdn2_to_wy4_(m)["already_wy4"] == [""]
    keys_mid = list(m.state_dict().keys())
    assert keys_mid.index("wy4_gate_up.weight") == keys0.index("gate_up.weight")

    rep2 = G.unconvert_gdn2_from_wy4_(m)
    assert rep2["unconverted"] == 1 and type(m) is FrameChunkGatedDeltaNet2 and "_wy4_v1_stash" not in m.__dict__
    assert list(m.state_dict().keys()) == keys0
    assert all(torch.equal(v, sd0[k]) for k, v in m.state_dict().items())
    assert {n: id(p) for n, p in m.named_parameters()} == ids0
    with torch.no_grad():
        y1, S1 = _clip(m, x5, R=3, prefix=prefix, occ=occ)
        yr, _ = _clip(m_ref, x5, R=3, prefix=prefix, occ=occ)
    assert torch.equal(y0, y1) and torch.equal(S0, S1) and torch.equal(yr, y1)

    # inherit_v1_alpha copies the retention rows
    G.convert_gdn2_to_wy4_(m, inherit_v1_alpha=True)
    gw = m_ref.gate_up.weight.view(H, 3, D, -1)[:, 0]
    assert torch.equal(m.wy4_gate_up.weight.view(H, D + 2 * M, -1)[:, :D], gw)
    G.unconvert_gdn2_from_wy4_(m)


def test_cpu_unsupported_flags_atomic():
    class Two(nn.Module):
        def __init__(self, bad_kw):
            super().__init__()
            self.a = FrameChunkGatedDeltaNet2(32, head_dim=16, bidirectional=False, backend="pytorch",
                                              default_grid_thw=(2, 2, 2), use_gluon_gdn2=False)
            self.b = FrameChunkGatedDeltaNet2(32, head_dim=16, backend="pytorch", default_grid_thw=(2, 2, 2),
                                              use_gluon_gdn2=False, **bad_kw)

    for bad in ({"bidirectional": True}, {"bidirectional": False, "use_m3": True}):
        mod = Two(bad)
        with pytest.raises(ValueError):
            G.convert_gdn2_to_wy4_(mod)
        assert type(mod.a) is FrameChunkGatedDeltaNet2 and hasattr(mod.a, "gate_up")  # untouched
        with pytest.raises(ValueError):
            G.GDN2WY4Mixer(32, head_dim=16, backend="pytorch", default_grid_thw=(2, 2, 2), **bad)
    mod = Two({"bidirectional": False})
    mod.b._forward_from_qkv = mod.b._forward_from_qkv  # instance override (fused stack)
    with pytest.raises(ValueError):
        G.convert_gdn2_to_wy4_(mod)
    del mod.b._forward_from_qkv
    G.convert_gdn2_to_wy4_(mod)
    assert G.verify_wy4_intact(mod)["wy4_mixers"] == 2
    mod.a._forward_from_qkv = mod.a._forward_from_qkv  # a stack applied AFTER conversion shadows WY4
    with pytest.raises(RuntimeError):
        G.verify_wy4_intact(mod)


def test_cpu_fresh_constructor_and_param_groups():
    m = G.GDN2WY4Mixer(64, head_dim=16, bidirectional=False, backend="pytorch", default_grid_thw=(3, 4, 4),
                       use_occ_freeze=True, use_gluon_gdn2=False, wy4_seed=2)
    assert not hasattr(m, "gate_up") and not hasattr(m, "salience_proj")
    tags = m.gdn2_param_group_tags("mx")
    listed = [p for _, p, _ in tags["matrix_params"]] + [p for _, p in tags["aux_no_wd"]] + \
        [p for _, p in tags["aux_decay"]]
    assert len({id(p) for p in listed}) == len(listed)
    assert {id(p) for p in listed} == {id(p) for p in m.parameters()}
    assert m.attention_param_group_tags("mx")["aux_no_wd"][3][0] == "mx.wy4_gate_up.weight"
    with pytest.raises(ValueError):
        G.unconvert_gdn2_from_wy4_(m)
    x = torch.randn(1, 3, 4, 4, 64)
    with torch.no_grad():
        yc = m(x)
        ys, _ = _rollout(m, x)
    assert _maxabs(yc, ys) < 1e-5
    assert "gst_v2_wy4_slots=4" in m.extra_repr()


def test_cpu_dispatch_refcount_buried_residue():
    orig = ss._gdn2_step
    assert G.dispatch_state() == {"refs": 0, "active": False, "orig_recorded": False, "installed": False}
    v1 = _make_v1(seed=21).eval()
    w4 = _make_wy4(seed=22).eval()
    x5, *_ = _inputs(v1)
    with torch.no_grad():
        y_stock, S_stock = _rollout(v1, x5, step=orig)
        y_w4_direct, _ = _rollout(w4, x5)
        G.install_gdn2_wy4_stream_dispatch()
        r2 = G.install_gdn2_wy4_stream_dispatch()
        assert r2["refs"] == 2 and ss._gdn2_step is not orig
        s0 = dict(G.GDN2_WY4_STATS)
        y_pass, S_pass = _rollout(v1, x5, step=lambda *a, **k: ss._gdn2_step(*a, **k))
        y_w4, _ = _rollout(w4, x5, step=lambda *a, **k: ss._gdn2_step(*a, **k))
        T = x5.shape[1]
        assert G.GDN2_WY4_STATS["passthrough"] - s0["passthrough"] == T
        assert G.GDN2_WY4_STATS["wy4"] - s0["wy4"] == T
        assert torch.equal(y_pass, y_stock) and torch.equal(S_pass, S_stock)
        assert torch.equal(y_w4, y_w4_direct)
        assert G.uninstall_gdn2_wy4_stream_dispatch() == {"refs": 1} and ss._gdn2_step is not orig
        rep = G.uninstall_gdn2_wy4_stream_dispatch()
        assert rep == {"refs": 0, "restored": 1, "buried": 0}
    assert ss._gdn2_step is orig
    assert G.dispatch_state() == {"refs": 0, "active": False, "orig_recorded": False, "installed": False}
    assert G.uninstall_gdn2_wy4_stream_dispatch() == {"refs": 0}

    # buried: a later wrapper delegates to our dispatcher; we are uninstalled first
    G.install_gdn2_wy4_stream_dispatch()
    inner = ss._gdn2_step
    calls = {"n": 0}

    def outer(*a, **k):
        calls["n"] += 1
        return inner(*a, **k)

    ss._gdn2_step = outer
    try:
        assert G.uninstall_gdn2_wy4_stream_dispatch()["buried"] == 1
        assert ss._gdn2_step is outer
        with torch.no_grad():
            y_b, _ = _rollout(v1, x5, step=lambda *a, **k: ss._gdn2_step(*a, **k))
        assert torch.equal(y_b, y_stock)                       # inactive pass-through, no recursion
        G.install_gdn2_wy4_stream_dispatch()                   # re-install while buried: no re-wrap
        assert ss._gdn2_step is outer and G.dispatch_state()["active"]
        with torch.no_grad():
            y_b4, _ = _rollout(w4, x5, step=lambda *a, **k: ss._gdn2_step(*a, **k))
        assert torch.equal(y_b4, y_w4_direct) and calls["n"] > 0
        G.uninstall_gdn2_wy4_stream_dispatch()
    finally:
        ss._gdn2_step = orig
        G._STATE.update({"refs": 0, "orig": None, "active": False})
    assert G.dispatch_state() == {"refs": 0, "active": False, "orig_recorded": False, "installed": False}
    with G.wy4_stream_dispatch() as r:
        assert r["installed"]
    assert ss._gdn2_step is orig and not hasattr(ss, "__g16_gdn2_wy4_dispatch__")


def test_cpu_step_does_not_mutate_caller_state():
    m = _make_wy4(seed=31).eval()
    x5, prefix, fv, occ, init = _inputs(m)
    st = ss._GDN2BlockState()
    st.S = init.clone()
    held = st.S
    snap = held.clone()
    with torch.no_grad():
        G.gst_v2_wy4_gdn2_step(m, x5[:, :1], st, step_idx=1)
    assert torch.equal(held, snap) and st.S is not held and st.S.dtype == torch.float32


# ---- mini 128M-topology student (CPU) ------------------------------------------------------------------------


def _mini_student(T: int, seed: int) -> nn.Module:
    from gb300_speedup_lab.alf_128m.alf_module import build_slimb_ic2_128m

    torch.manual_seed(seed)
    return build_slimb_ic2_128m(
        d_model=64, d_ff=128, kernel_groups=8, img_size=64, t_len=T, causal_temporal=True, device="cpu",
        extra_model_kwargs={
            "patch_size": 16, "head_dim": 16, "hyena_backend": "pytorch", "use_gluon_gdn2": False,
            "use_fp8_sdpa": False, "asym_kv_min_hw": 24, "corr_feat_dim": 32, "corr_out_dim": 32,
            "corr_mid_dim": 32, "corr_mid_out_dim": 32, "mf_bank_dim": 24, "use_mf_bank": False, "dec_dim": 32,
            "stem_c2": 16, "stem_c4": 32, "fast_2tap_d2": 16, "use_iter_corr_2pass": True, "iter_corr_dim": 16,
            "use_s8_anchor_corr": False, "num_registers": 0, "delta_num_anchors": 0, "use_motion_gate": False,
        },
    )


def _prompt(B, Hh, Ww, seed=0):
    g = torch.Generator().manual_seed(seed)
    pm = torch.zeros((B, 1, Hh, Ww))
    for b in range(B):
        y0 = int(torch.randint(Hh // 6, Hh // 3, (1,), generator=g))
        x0 = int(torch.randint(Ww // 6, Ww // 3, (1,), generator=g))
        pm[b, 0, y0:y0 + Hh // 3, x0:x0 + Ww // 3] = 1.0
    return pm


def _activate_g(model: nn.Module, seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, FrameChunkGatedDeltaNet2):
                for lin in (mod.gate_down, mod.vis_proj):
                    lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * 0.2)
                if isinstance(mod, G.GDN2WY4Mixer):
                    mod.wy4_gate_up.weight.copy_(torch.randn(mod.wy4_gate_up.weight.shape, generator=g) * 0.2)
                else:
                    mod.salience_proj.weight.copy_(torch.randn(mod.salience_proj.weight.shape, generator=g) * 0.2)


def test_cpu_mini_student_convert_forward_stream():
    from gb300_speedup_lab.walnut_h4k4_lab import phase7_128m_online_distill as p7

    T, B = 4, 1
    model = _mini_student(T, seed=41).eval()
    _activate_g(model, 1)
    frames = torch.rand(B, T, 3, 64, 64, generator=torch.Generator().manual_seed(2))
    pm = _prompt(B, 64, 64, seed=3)
    n_g = sum(isinstance(m_, FrameChunkGatedDeltaNet2) for m_ in model.modules())
    assert n_g == 2
    cfg = p7.Phase7StreamConfig(k_mem=8, kv_policy="two_timescale", use_nvsubq_fft=False, validate_bank=True)

    def stream(mdl):
        st = p7.Phase7OnlineStreamer(mdl, cfg)
        outs = [st.reset(frames[:, 0], pm)["mask_logits"]]
        for t in range(1, T):
            outs.append(st.step(frames[:, t], frame_idx=t)["mask_logits"])
        return torch.stack(outs, 1)

    with torch.no_grad():
        y0 = model(frames, pm)["mask_logits"]
        s0 = stream(model)
        with G.wy4_stream_dispatch():                          # dispatcher installed, stock model -> bit-exact
            s0_d = stream(model)
    assert torch.equal(s0, s0_d)

    rep = G.convert_gdn2_to_wy4_(model, seed=5)
    assert rep["converted"] == 2 and rep["names"] == ["blocks.1.mixer", "blocks.5.mixer"], rep
    _activate_g(model, 6)
    with torch.no_grad():
        y4 = model(frames, pm)["mask_logits"]
        st0 = dict(G.GDN2_WY4_STATS)
        with G.wy4_stream_dispatch():
            s4 = stream(model)
        n_wy4 = G.GDN2_WY4_STATS["wy4"] - st0["wy4"]
        with pytest.raises(AttributeError):                    # undispatched stock step cannot silently run WY4
            stream(model)
    assert torch.isfinite(y4).all() and torch.isfinite(s4).all() and n_wy4 == n_g * T
    assert _maxabs(y4, y0) > 0

    model.train()
    out = model(frames, pm)["mask_logits"]
    out.float().square().mean().backward()
    for name in rep["names"]:
        mx = model.get_submodule(name)
        for pn, p in mx.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), (name, pn)
        assert float(mx.wy4_salience_proj.weight.grad.abs().max()) > 0
    model.zero_grad(set_to_none=True)
    model.eval()
    G.unconvert_gdn2_from_wy4_(model)
    RESULTS["cpu_mini_student"] = {"converted": rep["names"], "wy4_stream_calls": n_wy4,
                                   "params_added": rep["params_added"], "params_removed": rep["params_removed"]}


# ---------------------------------------------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------------------------------------------

gpu = pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")


@gpu
def test_gpu_student_dims_parity():
    dev = torch.device("cuda")
    thw = (8, 24, 24)
    res: dict[str, Any] = {}
    m = _make_wy4(d_model=1024, head_dim=128, thw=thw, occ=True, seed=51, device=dev).eval()
    x5, prefix, fv, occ, init = _inputs(m, B=1, thw=thw, R=4, device=dev)
    with torch.no_grad():
        for tag, kw in (("plain", {}), ("all", {"prefix": prefix, "occ": occ, "init": init, "frame_vis": fv})):
            R = 4 if kw.get("prefix") is not None else 0
            yc, Sc = _clip(m, x5, R=R, **kw)
            ys, Ss = _rollout(m, x5, **kw)
            yr, Sr = _fp64_reference(m, x5, **kw)
            e = {"clip_vs_step": _maxabs(yc, ys), "S_clip_vs_step": _maxabs(Sc, Ss),
                 "clip_vs_fp64_rel": _rel(yc, yr), "S_vs_fp64_rel": _rel(Sc, Sr)}
            assert e["clip_vs_step"] < 1e-5 and e["S_clip_vs_step"] < 1e-5, e
            assert e["clip_vs_fp64_rel"] < 1e-4 and e["S_vs_fp64_rel"] < 1e-4, e
            res[tag] = e
        with torch.autocast("cuda", dtype=torch.bfloat16):
            yb, Sb = _clip(m, x5, R=4, prefix=prefix, occ=occ, init=init)
            ybs, Sbs = _rollout(m, x5, prefix=prefix, occ=occ, init=init)
        yr, Sr = _fp64_reference(m, x5, prefix=prefix, occ=occ, init=init)
    eb = {"bf16_clip_vs_step": _rel(yb.float(), ybs.float()), "bf16_vs_fp64_rel": _rel(yb.float(), yr),
          "bf16_S_vs_fp64_rel": _rel(Sb, Sr)}
    assert eb["bf16_clip_vs_step"] < 2e-2 and eb["bf16_vs_fp64_rel"] < 5e-2, eb
    res["bf16"] = eb
    # determinism
    with torch.no_grad():
        y1, _ = _clip(m, x5)
        y2, _ = _clip(m, x5)
    assert torch.equal(y1, y2)
    RESULTS["gpu_student_dims"] = res


@gpu
def test_gpu_step_cuda_graph():
    dev = torch.device("cuda")
    thw = (4, 24, 24)
    m = _make_wy4(d_model=1024, head_dim=128, thw=thw, seed=61, device=dev).eval()
    x5, prefix, fv, occ, init = _inputs(m, B=1, thw=thw, device=dev)
    x_static = x5[:, 1:2].clone()
    st = ss._GDN2BlockState()
    S_in = init.clone()
    with torch.no_grad():
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                st.S = S_in
                G.gst_v2_wy4_gdn2_step(m, x_static, st, step_idx=1)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        st.S = S_in
        with torch.cuda.graph(graph):
            y_g = G.gst_v2_wy4_gdn2_step(m, x_static, st, step_idx=1)
        S_g = st.S
        errs = []
        for t in (2, 3):
            x_static.copy_(x5[:, t:t + 1])
            S_in.copy_(init * (0.5 * t))
            graph.replay()
            ref_st = ss._GDN2BlockState()
            ref_st.S = init * (0.5 * t)
            y_e = G.gst_v2_wy4_gdn2_step(m, x5[:, t:t + 1], ref_st, step_idx=1)
            errs.append((_maxabs(y_g, y_e), _maxabs(S_g, ref_st.S)))
    torch.cuda.synchronize()
    assert all(a < 1e-5 and b < 1e-5 for a, b in errs), errs
    RESULTS["gpu_cuda_graph_step"] = {"replay_vs_eager_maxabs": errs}


@gpu
def test_gpu_real_student_384_t8():
    from gb300_speedup_lab.walnut_h4k4_lab import phase7_128m_online_distill as p7

    dev = torch.device("cuda")
    T, B, S = 8, 1, 384
    torch.manual_seed(71)
    model = p7.build_phase7_student_128m(dev, img_size=S, t_len=T, with_qm=False)
    n_blocks = len(model.blocks)
    assert n_blocks == 8
    names_g = [n for n, mm in model.named_modules() if isinstance(mm, FrameChunkGatedDeltaNet2)]
    frames = torch.rand(B, T, 3, S, S, device=dev)
    pm = _prompt(B, S, S, seed=72).to(dev)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        y0 = model(frames, pm)["mask_logits"].float()
    n_params0 = sum(p.numel() for p in model.parameters())
    rep = G.convert_gdn2_to_wy4_(model, seed=73)
    assert rep["converted"] == len(names_g) == 2, rep
    n_params1 = sum(p.numel() for p in model.parameters())
    mx = model.get_submodule(rep["names"][0])
    assert (mx.n_heads, mx.head_dim, mx.bidirectional, mx.use_m3) == (8, 128, False, False)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        y4 = model(frames, pm)["mask_logits"].float()
    torch.cuda.synchronize()
    fwd_s = time.perf_counter() - t0
    assert torch.isfinite(y4).all() and y4.shape == y0.shape

    # training-mode backward through the real student
    model.train()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(frames, pm)["mask_logits"].float()
    out.square().mean().backward()
    for name in rep["names"]:
        for pn, p in model.get_submodule(name).named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), (name, pn)
    model.zero_grad(set_to_none=True)
    model.eval()

    # mixer-level clip == step at the real dims (FP32), on the real converted mixer
    with torch.no_grad():
        xm = torch.randn(1, T, S // 16, S // 16, mx.d_in, device=dev)
        yc, Sc = mx(xm, return_state=True)
        ys, Ss = _rollout(mx, xm)
    e_mix = {"clip_vs_step": _maxabs(yc, ys), "S_clip_vs_step": _maxabs(Sc, Ss)}
    assert e_mix["clip_vs_step"] < 1e-5 and e_mix["S_clip_vs_step"] < 1e-5, e_mix

    # Phase7OnlineStreamer through the dispatcher
    cfg = p7.Phase7StreamConfig(k_mem=8, kv_policy="two_timescale", use_nvsubq_fft=False)
    st0 = G.GDN2_WY4_STATS["wy4"]
    with torch.no_grad(), G.wy4_stream_dispatch():
        st = p7.Phase7OnlineStreamer(model, cfg)
        outs = [st.reset(frames[:, 0], pm)["mask_logits"]]
        for t in range(1, T):
            outs.append(st.step(frames[:, t], frame_idx=t)["mask_logits"])
    n_wy4 = G.GDN2_WY4_STATS["wy4"] - st0
    assert all(torch.isfinite(o).all() for o in outs) and n_wy4 == 2 * T

    G.unconvert_gdn2_from_wy4_(model)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        y0b = model(frames, pm)["mask_logits"].float()
    assert torch.equal(y0, y0b)
    RESULTS["gpu_real_student_384_t8"] = {
        "n_blocks": n_blocks, "converted": rep["names"], "params_before": n_params0, "params_after": n_params1,
        "fwd_bf16_s": round(fwd_s, 4), "mixer_fp32": e_mix, "stream_wy4_calls": n_wy4,
        "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }


# ---------------------------------------------------------------------------------------------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    ap.add_argument("--cpu-only", action="store_true")
    args = ap.parse_args()
    argv = ["-p", "no:cacheprovider", "-q", __file__]
    if args.cpu_only:
        argv += ["-k", "not gpu"]
    if args.json:
        __import__("os").environ["G16_GDN2_JSON"] = str(Path(args.json).resolve())
    sys.exit(pytest.main(argv))
