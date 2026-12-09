#!/usr/bin/env python3
"""Tests + live gates for Task G24-A2 (fused score="sigmoid" GMoE router at 1024^2).

Modes:
  cpu    [--json OUT]   patch lifecycle (CPU model -> original forward), API guards, hygiene
  cpu    also: the kernel's torch mirror (`router_bwd_reference`, fed by the real forward's saves) vs autograd
                        through the upstream eager ops; the exact clamp boundary (RAW sum == fp32(1e-9) passes grad)
  gpu    --json OUT     router parity vs the eager upstream ops (bitwise forward, fused backward vs autograd incl.
                        the clamp branch, norm_topk off, z-loss off, BF16 logits), Triton kernel vs torch mirror (boundary
                        / NaN rows), counts + route meta == the experts' own counting sort, real GMoE layer at
                        t = 131,088 (patched vs unpatched: output / grads / aux, ms, peak memory), grouped-GEMM pilot
  ptxas  --json OUT     sm_103a ptxas gate (-O3 and RA2) on every G24 Triton kernel at its real launch configs
  ddp    --json OUT     ws=1 DDP(static_graph=True) + router patch + G23-B + regional compile smoke (1024:8)
  bench  --arm A --json OUT   Trainer23A 1024:{16,8} mbs=2 ga=2 BF16 step with / without the patch
  compare --json OUT
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch

_HERE = Path(__file__).resolve().parent
_LAB = _HERE.parent
_REPO = _LAB.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab import g24_1024_gmoe_decoder_opt_sm103 as G  # noqa: E402

RESULTS: dict[str, Any] = {}
AUX_GRAD_SCALE = 1e3                       # layer test: d(loss)/d(aux) so the 1e-3 z-loss router grad is not negligible
CACHE = Path(os.environ.get("G24A2_CACHE", "/home/catid/gb300_runs/alf_128m/cache/tmp_fp8k/g24"))


# ------------------------------------------------------------------------------------------------------------ CPU
def _tiny_moe() -> torch.nn.Module:
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    import inspect
    sig = inspect.signature(VideoGroupedMoE.__init__).parameters
    kw = {k: v for k, v in dict(d_model=64, groups=4, experts_per_group=8, top_k=2, score="sigmoid").items() if k in sig}
    return VideoGroupedMoE(**kw)


def test_cpu_patch_lifecycle_and_fallback() -> None:
    m = torch.nn.Sequential(_tiny_moe())
    x = torch.randn(2, 5, 64)
    m.train()
    torch.manual_seed(0)
    y0 = m(x)
    h = G.patch_gmoe_fused_sigmoid_router(m)
    assert h.report["n_gmoe_patched"] == 1
    torch.manual_seed(0)
    assert torch.equal(m(x), y0)                                               # CPU -> original forward
    try:
        G.patch_gmoe_fused_sigmoid_router(m)
    except RuntimeError:
        pass
    else:
        raise AssertionError("double patch accepted")
    h.uninstall()
    h.uninstall()
    assert "forward" not in m[0].__dict__ and "_g24_orig_forward" not in m[0].__dict__
    RESULTS["lifecycle"] = True


def test_cpu_hygiene() -> None:
    src = (_LAB / "g24_1024_gmoe_decoder_opt_sm103.py").read_text() + Path(__file__).read_text()
    forbidden = ["." + "gemini", "subquadratic_ops" + "_torch", "apache-tvm" + "-ffi", "warp" + "-lang", "import " + "quack",
                 "nvSub" + "quadratic", "sam" + "3"]
    assert not [f for f in forbidden if f in src]
    assert set(G.files_sha256()) == set(G.TOUCHED)


class _Ctx:
    """Minimal autograd ctx so `FusedSigmoidRouterFn.forward` (pure torch) can run on CPU and expose its saves."""

    def save_for_backward(self, *ts: torch.Tensor) -> None:
        self.saved_tensors = ts

    def mark_non_differentiable(self, *ts: torch.Tensor) -> None:
        pass

    def set_materialize_grads(self, v: bool) -> None:
        self.materialize = v


def _reference_dlogits(logits: torch.Tensor, bias: Any, k: int, norm: bool, zc: float, cen: float, dgate: torch.Tensor,
                       dz: float) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """d_logits from the module's saved tensors (real forward) through `router_bwd_reference` (the kernel's mirror)."""
    ctx = _Ctx()
    outs = G.FusedSigmoidRouterFn.forward(ctx, logits.detach(), bias, k, norm, zc, cen)
    lf, lse, idx_local, s_sel, gate, ssum = ctx.saved_tensors
    assert ctx.materialize is False
    t, g, n = logits.shape
    R = t * g
    has_z = bool(zc != 0.0)
    ref = G.router_bwd_reference(n, g, lf if has_z else None, lse, idx_local, s_sel, gate if norm else None,
                                 ssum if norm else None, dgate, torch.full((1,), dz) if has_z else None, 2.0 * zc / R, cen)
    return ref.view(t, g, n), outs


def test_cpu_router_bwd_reference_vs_autograd() -> None:
    """The kernel's pure-torch mirror (fed by the module's real saved tensors) == autograd through the upstream eager
    `grouped_topk_route(score="sigmoid")` + `router_z_loss`, on CPU (no GPU lock): norm/z variants + the clamp branch."""
    out = {}
    for name, t, g, n, k, norm, zc, center, shift in (("norm_z_centered", 257, 4, 64, 4, True, 1e-3, 64, 0.0),
                                                       ("norm_off", 131, 4, 64, 4, False, 1e-3, 64, 0.0),
                                                       ("z_off", 131, 4, 64, 4, True, 0.0, None, 0.0),
                                                       ("z_raw", 131, 4, 64, 4, True, 1e-3, None, 0.0),
                                                       ("clamp_branch", 67, 4, 64, 4, True, 1e-3, 64, 40.0),
                                                       ("G8_N128_k8", 61, 8, 128, 8, True, 1e-3, 128, 0.0)):
        gen = torch.Generator().manual_seed(t * 7 + n)
        base = (torch.randn(t, g, n, generator=gen, dtype=torch.float64) * 2.0 - shift).float()
        bias = (torch.randn(g, n, generator=gen) * 0.1)
        dgate = torch.randn(t * g, k, generator=gen)
        la = base.clone().requires_grad_(True)
        fa, ga_, za = _eager_route(la, bias, k, norm, zc, center)
        ((ga_ * dgate).sum() + 3.0 * za).backward()
        cen = math.log(float(center)) if center else 0.0
        ref, (fb, gb, zb, _lse) = _reference_dlogits(base, bias, k, norm, zc, cen, dgate, 3.0)
        assert torch.equal(fa, fb) and torch.equal(ga_, gb) and torch.equal(za, zb), name   # bitwise forward (CPU)
        rel = _rel(ref, la.grad)
        out[name] = rel
        assert rel <= 1e-5, (name, rel)
        if name == "clamp_branch":
            sl = torch.sigmoid(base).gather(-1, fb.view(t, g, k).long() - (torch.arange(g) * n).view(1, g, 1))
            assert int((sl.sum(-1) < G.CLAMP_MIN).sum()) > 0
    RESULTS["cpu_router_bwd_reference_rel_l2"] = out


def test_cpu_clamp_boundary_exact() -> None:
    """`gate = s / sum(s).clamp(min=1e-9)`: torch's clamp backward compares against the DOUBLE 1e-9, so an FP32 sum
    EQUAL to fp32(1e-9) (= 9.99999972e-10) gets NO denominator gradient (clamped) and the next FP32 value up passes it.
    Rows: sum == fp32(1e-9) (two ways), nextafter-up, nextafter-down, 0 and a normal row -> `gate_ds_reference` (kernel
    mirror, `sum <= fp32(1e-9)`) == autograd; a strict `sum < 1e-9` test would get the equality rows wrong."""
    m = torch.tensor(G.CLAMP_MIN, dtype=torch.float32)
    up, down = torch.nextafter(m, torch.tensor(1.0)), torch.nextafter(m, torch.tensor(0.0))
    z = torch.zeros(())
    rows = torch.stack([torch.stack([m, z, z, z]), torch.stack([m * 0.5, m * 0.5, z, z]), torch.stack([up, z, z, z]),
                        torch.stack([down, z, z, z]), torch.stack([z, z, z, z]), torch.tensor([0.3, 0.2, 0.1, 0.05])])
    s = rows.clone().requires_grad_(True)
    ssum = s.detach().sum(-1, keepdim=True)
    assert float(ssum[0]) == float(m) == float(ssum[1]) and float(ssum[2]) > float(m) > float(ssum[3])
    gate = s / s.sum(-1, keepdim=True).clamp(min=G.CLAMP_MIN)
    dg = torch.tensor([[1.0, -2.0, 0.5, 3.0]] * rows.shape[0])
    (gate * dg).sum().backward()
    ds = G.gate_ds_reference(dg, gate.detach(), ssum)
    rel = [float((ds[i] - s.grad[i]).norm() / s.grad[i].norm().clamp_min(1e-30)) for i in range(rows.shape[0])]
    assert max(rel) <= 1e-6, rel
    clamped_torch = [bool(torch.allclose(s.grad[i], dg[i] / G.CLAMP_MIN, rtol=1e-6)) for i in range(4)]
    assert clamped_torch == [True, True, False, True], clamped_torch                # equality rows ARE clamped in torch
    strict = (ssum < m)                                                             # the `<` variant (P3 #2925 proposal)
    assert not bool(strict[0]) and not bool(strict[1])                              # ... would mis-handle rows 0 / 1
    RESULTS["cpu_clamp_boundary_rel"] = rel


def test_cpu_router_guards() -> None:
    """Unsupported (N, k) / FP64 raise in FORWARD (never a late backward failure); `router_shape_supported` bounds."""
    ok = [(64, 4), (1024, 16), (1, 1), (8, 8)]
    bad = [(64, 3), (64, 6), (64, 32), (1025, 4), (0, 1), (4, 8)]
    assert all(G.router_shape_supported(n, k) for n, k in ok) and not any(G.router_shape_supported(n, k) for n, k in bad)
    for shape, k, dt in (((5, 4, 64), 3, torch.float32), ((5, 4, 1100), 4, torch.float32), ((5, 4, 64), 4, torch.float64)):
        try:
            G.FusedSigmoidRouterFn.forward(_Ctx(), torch.randn(shape, dtype=dt), None, k, True, 1e-3, 0.0)
        except ValueError:
            continue
        raise AssertionError(f"accepted {shape} k={k} {dt}")


def test_cpu_norm_off_inf_isolated() -> None:
    """norm_topk=False: d_s = d_gate exactly (no fake quotient) -> an inf d_gate entry poisons only its own logit
    (eager: same), never the whole row via inf * 0."""
    n, g, k, R = 16, 1, 4, 3
    lse = torch.zeros(R, 1)
    idx = torch.tensor([[0, 1, 2, 3]] * R, dtype=torch.int32).view(R, 1, k)
    s_sel = torch.full((R, 1, k), 0.3)
    dg = torch.ones(R, k)
    dg[1, 0] = float("inf")
    out = G.router_bwd_reference(n, g, None, lse, idx, s_sel, None, None, dg, None, 0.0, 0.0)
    assert torch.isinf(out[1, 0]) and bool(torch.isfinite(out[1, 1:]).all()) and bool(torch.isfinite(out[0]).all())


def test_cpu_uninstall_respects_overpatch() -> None:
    """A forward chained on top of ours after install is left intact by `uninstall` (and recorded)."""
    m = torch.nn.Sequential(_tiny_moe())
    h = G.patch_gmoe_fused_sigmoid_router(m)
    inner = m[0].forward

    def outer(x: torch.Tensor, **kw: Any) -> torch.Tensor:
        return inner(x, **kw)

    m[0].forward = outer
    h.uninstall()
    assert m[0].__dict__["forward"] is outer and "_g24_orig_forward" in m[0].__dict__
    assert h.report.get("uninstall_skipped_overpatched") == ["VideoGroupedMoE"]
    x = torch.randn(2, 3, 64)
    m.train()
    _ = m(x)                                                                      # chain still works (CPU fallback)
    del m[0].__dict__["forward"], m[0].__dict__["_g24_orig_forward"]


# ------------------------------------------------------------------------------------------------------------ GPU
def _eager_route(logits: torch.Tensor, bias: torch.Tensor | None, k: int, norm: bool, zc: float, center: int | None):
    from second_opt.vos.gmoe.routing import grouped_topk_route, router_z_loss

    fi, gate, _p = grouped_topk_route(logits, k, bias=bias, score="sigmoid", norm_topk=norm)
    z = router_z_loss(logits, zc, center_n=center) if zc > 0 else logits.new_zeros(())
    return fi, gate, z


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


def gpu_router_parity() -> dict[str, Any]:
    """Fused router vs autograd through the eager upstream ops.  `layout`: contiguous logits or the REAL upstream
    group-major einsum("tgd,gnd->tgn") logits (stride (N, T*N, 1), read in place by the kernel); `loss`: gate + z,
    z only (d_gate = None) or gate only (d_z = None)."""
    dev = torch.device("cuda", torch.cuda.current_device())
    out: dict[str, Any] = {}
    cases = [("t8193_norm_z_centered", 8193, 4, 64, 4, True, 1e-3, 64, torch.float32, 1.0, "contig", "gz"),
             ("t131088_norm_z_centered_einsum", 131088, 4, 64, 4, True, 1e-3, 64, torch.float32, 1.0, "einsum", "gz"),
             ("einsum_z_only", 8193, 4, 64, 4, True, 1e-3, 64, torch.float32, 1.0, "einsum", "z"),
             ("einsum_gate_only", 8193, 4, 64, 4, True, 1e-3, 64, torch.float32, 1.0, "einsum", "g"),
             ("norm_off", 4099, 4, 64, 4, False, 1e-3, 64, torch.float32, 1.0, "einsum", "gz"),
             ("z_off", 4099, 4, 64, 4, True, 0.0, None, torch.float32, 1.0, "contig", "g"),
             ("z_raw_uncentered", 4099, 4, 64, 4, True, 1e-3, None, torch.float32, 1.0, "contig", "gz"),
             ("clamp_branch", 2051, 4, 64, 4, True, 1e-3, 64, torch.float32, 40.0, "contig", "gz"),
             ("bf16_logits_einsum", 4099, 4, 64, 4, True, 1e-3, 64, torch.bfloat16, 1.0, "einsum", "gz"),
             ("G8_N128_k8", 3001, 8, 128, 8, True, 1e-3, 128, torch.float32, 1.0, "contig", "gz")]
    for name, t, g, n, k, norm, zc, center, dt, neg, layout, loss in cases:
        gen = torch.Generator(device=dev).manual_seed(t + g)
        if layout == "einsum":
            rin = torch.randn(t, g, 32, device=dev, generator=gen)
            rw = torch.randn(g, n, 32, device=dev, generator=gen) * (2.0 / math.sqrt(32))
        else:
            base0 = torch.randn(t, g, n, device=dev, generator=gen) * 2.0
        bias = torch.randn(g, n, device=dev, generator=gen) * 0.1
        dgate = torch.randn(t * g, k, device=dev, generator=gen)

        def mk() -> tuple[torch.Tensor, torch.Tensor]:
            if layout == "einsum":
                leaf = rw.clone().requires_grad_(True)                          # grad flows to rw through einsum
                lg = torch.einsum("tgd,gnd->tgn", rin, leaf)
            else:
                leaf = (base0 - neg if neg != 1.0 else base0).clone().requires_grad_(True)
                lg = leaf
            return leaf, (lg.to(dt) if dt != torch.float32 else lg)

        def lossf(gate_: torch.Tensor, z_: torch.Tensor) -> torch.Tensor:
            return ((gate_ * dgate).sum() if "g" in loss else 0.0) + (3.0 * z_ if "z" in loss else 0.0)

        la, lga = mk()
        fa, ga_, za = _eager_route(lga, bias, k, norm, zc, center)
        lossf(ga_, za).backward()
        lb, lgb = mk()
        strides = list(lgb.stride())
        cen = math.log(float(center)) if center else 0.0
        fb, gb, zb, _lse = G.FusedSigmoidRouterFn.apply(lgb, bias, k, norm, zc, cen)
        lossf(gb, zb).backward()
        res = {"t": t, "G": g, "N": n, "k": k, "dtype": str(dt).replace("torch.", ""), "layout": layout,
               "logits_stride": strides, "loss": loss,
               "flat_idx_equal": bool(torch.equal(fa, fb)), "gate_bitwise": bool(torch.equal(ga_, gb)),
               "z_bitwise": bool(torch.equal(za, zb)), "dleaf_rel_l2": _rel(lb.grad, la.grad),
               "dleaf_max_abs": float((lb.grad.float() - la.grad.float()).abs().max()),
               "dleaf_norm": float(la.grad.float().norm())}
        if name == "clamp_branch":
            s_ = torch.sigmoid(lga.detach().float()).gather(-1, fa.view(t, g, k).long() - (torch.arange(g, device=dev) * n).view(1, g, 1))
            res["rows_clamped"] = int((s_.sum(-1) <= G.CLAMP_MIN).sum())
        res["pass"] = bool(res["flat_idx_equal"] and res["gate_bitwise"] and res["z_bitwise"] and res["dleaf_norm"] > 0
                           and res["dleaf_rel_l2"] <= (1e-5 if dt == torch.float32 else 1e-2))
        out[name] = res
        del la, lb, lga, lgb
    out["einsum_layout_noncontiguous"] = out["t131088_norm_z_centered_einsum"]["logits_stride"] == [64, 131088 * 64, 1]
    out["pass"] = (all(v["pass"] for v in out.values() if isinstance(v, dict)) and out["clamp_branch"]["rows_clamped"] > 0
                   and out["einsum_layout_noncontiguous"])
    return out


def gpu_router_kernel_vs_reference() -> dict[str, Any]:
    """`router_bwd_launch` (Triton) vs `router_bwd_reference` (torch mirror) on synthetic saves with group-major
    (non-contiguous) logits, incl. rows whose RAW sum is exactly fp32(1e-9) (clamped, as torch), the next FP32 up (not
    clamped), below, 0, and a NaN d_gate row (must propagate like torch), for every HAS_Z / HAS_DG / NORM variant."""
    dev = torch.device("cuda", torch.cuda.current_device())
    out: dict[str, Any] = {}
    for n, k in ((64, 4), (128, 8)):
        t, g = 2049, 4
        R = t * g
        gen = torch.Generator(device=dev).manual_seed(n + k)
        lf = (torch.randn(g, t, n, device=dev, generator=gen) * 2.0).permute(1, 0, 2)      # stride (N, T*N, 1)
        lse = torch.logsumexp(lf, -1)
        idx = torch.argsort(torch.rand(t, g, n, device=dev, generator=gen), -1)[..., :k].to(torch.int32)
        s = torch.rand(t, g, k, device=dev, generator=gen)
        m = torch.tensor(G.CLAMP_MIN, device=dev)
        s[0, 0] = 0.0
        s[0, 0, 0] = m                                                           # sum == fp32(1e-9) (clamped, as torch)
        s[0, 1] = 0.0
        s[0, 1, 0] = torch.nextafter(m, torch.ones_like(m))                     # next FP32 up (NOT clamped)
        s[0, 2] = 0.0
        s[0, 2, 0] = torch.nextafter(m, torch.zeros_like(m))                    # below (clamped)
        s[1, 0] = 0.0                                                            # sum == 0 (clamped) -> row 4
        ssum = s.sum(-1, keepdim=True)
        gate = s / ssum.clamp(min=G.CLAMP_MIN)
        dg = torch.randn(R, k, device=dev, generator=gen)
        dg[3, 0] = float("nan")                                                  # NaN row
        dz = torch.full((1,), 3.0, device=dev)
        for hz, hd, nm in ((True, True, True), (False, True, True), (True, False, True), (True, True, False),
                           (False, True, False)):
            args = (n, g, lf if hz else None, lse, idx, s, gate if nm else None, ssum if nm else None,
                    dg if hd else None, dz if hz else None, 2e-3 / R, math.log(n))
            a, b = G.router_bwd_launch(*args), G.router_bwd_reference(*args)
            fin = torch.isfinite(b)
            res = {"nan_pattern_equal": bool(torch.equal(torch.isnan(a), torch.isnan(b))),
                   "rel_l2_finite": _rel(a[fin], b[fin]), "boundary_rows_rel": [_rel(a[i], b[i]) for i in (0, 1, 2, 4)]}
            res["pass"] = bool(res["nan_pattern_equal"] and res["rel_l2_finite"] <= 1e-6
                               and all(v <= 1e-6 for v in res["boundary_rows_rel"]))
            out[f"N{n}_K{k}_z{int(hz)}_dg{int(hd)}_norm{int(nm)}"] = res
    out["pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    return out


def gpu_route_meta_parity() -> dict[str, Any]:
    from gb300_speedup_lab.walnut_h4k4_lab import g8_gmoe_gather_opt as G8
    from second_opt.vos.gmoe.routing import expert_counts

    dev = torch.device("cuda", torch.cuda.current_device())
    t, g, n, k = 131088, 4, 64, 4
    lg = torch.randn(t, g, n, device=dev, generator=torch.Generator(device=dev).manual_seed(3))
    r = G.fused_sigmoid_route(lg, k, bias=None, norm_topk=True, z_coef=1e-3, z_center=math.log(64.0))
    cnt_ref = expert_counts(r["flat_idx"], g * n).view(g, n)
    src, slot, inv, offs = G8._route_full(r["flat_idx"].contiguous(), g * n, k)
    res = {"counts_equal": bool(torch.equal(r["counts"], cnt_ref)),
           "sorted_tok_equal": bool(torch.equal(r["sorted_tok"].to(torch.int32).reshape(-1), src.reshape(-1))),
           "sorted_slot_equal": bool(torch.equal(r["sorted_slot"].to(torch.int32).reshape(-1), slot.reshape(-1))),
           "inv_equal": bool(torch.equal(r["inv"].to(torch.int32).reshape(-1), inv.reshape(-1))),
           "offs_equal": bool(torch.equal(r["offs"][: g * n].to(torch.int32), offs[: g * n].to(torch.int32)))}
    res["pass"] = all(res.values())
    return res


def _real_moe() -> tuple[Any, Any]:
    from gb300_speedup_lab.walnut_h4k4_lab import g23_mxfp8_m_align_sm103 as G23

    dev = torch.device("cuda", torch.cuda.current_device())
    tr = G23.Trainer23A(G23.Trainer23ACfg(img=1024, T=16, mbs=2, ga=1, precision="bf16_fp8sdpa", compile_regions=False), dev)
    return tr, tr.model.blocks[4].mlp


def gpu_layer_parity_and_speed() -> dict[str, Any]:
    """Real Trainer23A `blocks[4].mlp` at t = 131,088: backward of y AND the aux (z-loss scaled x1e3 so its router
    gradient is visible), patched vs unpatched; counts the experts' own counting sorts (`g8._route_full`)."""
    from gb300_speedup_lab.walnut_h4k4_lab import g8_gmoe_gather_opt as G8
    from second_opt.vos.gmoe import gmoe_aux_z_loss_scope

    dev = torch.device("cuda", torch.cuda.current_device())
    tr, moe = _real_moe()
    try:
        t = 2 * 65544
        gx = torch.Generator(device=dev).manual_seed(5)
        x0 = (torch.randn(t, moe.d_model, device=dev, generator=gx) * 0.5).to(torch.bfloat16)
        dy = torch.randn(t, moe.d_model, device=dev, generator=gx).to(torch.bfloat16)
        params = [p for p in moe.parameters() if p.requires_grad]

        def run() -> tuple[torch.Tensor, ...]:
            moe.zero_grad(set_to_none=True)
            x = x0.clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as acc:
                y = moe(x)
                aux = acc.value(device=dev)
            torch.autograd.backward([y, aux], [dy, torch.full_like(aux, AUX_GRAD_SCALE)])
            return y.detach(), x.grad.detach(), aux.detach(), moe.last_counts.clone()

        sorts = {"n": 0}
        orig_rf = G8._route_full

        def counting_rf(*args: Any, **kw: Any) -> Any:
            sorts["n"] += 1
            return orig_rf(*args, **kw)


        def timed(n: int = 6) -> tuple[float, float]:
            for _ in range(2):
                run()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base_mem = torch.cuda.memory_allocated()
            ts = []
            for _ in range(n):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                run()
                e1.record()
                torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1))
            return float(sorted(ts)[len(ts) // 2]), (torch.cuda.max_memory_allocated() - base_mem) / 2**30

        G8._route_full = counting_rf
        try:
            a = run()
            sorts_a = sorts["n"]
            ga_ = [p.grad.detach().clone() if p.grad is not None else None for p in params]
            a2 = run()
            det = all(torch.equal(p, q) for p, q in zip(a, a2))
            ms_a, mem_a = timed()
            h = G.patch_gmoe_fused_sigmoid_router(tr.model)
            try:
                sorts["n"] = 0
                b = run()
                sorts_b = sorts["n"]
                gb = [p.grad.detach().clone() if p.grad is not None else None for p in params]
                calls = int(getattr(moe, "_g24_calls", 0))
                ms_b, mem_b = timed()
            finally:
                h.uninstall()
        finally:
            G8._route_full = orig_rf
        names = [n for n, p in moe.named_parameters() if p.requires_grad]
        grad_rel = {nm: (_rel(q, p) if p is not None and q is not None else None) for nm, p, q in zip(names, ga_, gb)}
        router_names = [nm for nm in names if "router_w" in nm]
        res = {"t": t, "patched_calls": calls, "unpatched_run_to_run_bitwise": det, "aux_grad_scale": AUX_GRAD_SCALE,
               "experts_forward": getattr(moe.experts.__dict__.get("forward"), "__name__", "class"),
               "expert_route_full_sorts_unpatched": sorts_a, "expert_route_full_sorts_patched": sorts_b,
               "grad_none_mask_equal": [q is None for q in ga_] == [q is None for q in gb],
               "router_w_grad_rel_l2": {nm: grad_rel[nm] for nm in router_names},
               "y_bitwise": bool(torch.equal(a[0], b[0])), "y_rel_l2": _rel(b[0], a[0]),
               "dx_rel_l2": _rel(b[1], a[1]), "dx_bitwise": bool(torch.equal(a[1], b[1])),
               "aux_bitwise": bool(torch.equal(a[2], b[2])), "counts_equal": bool(torch.equal(a[3], b[3])),
               "param_grad_rel_l2_max": max(v for v in grad_rel.values() if v is not None), "param_grad_rel_l2": grad_rel,
               "ms_fwd_bwd_unpatched": round(ms_a, 3), "ms_fwd_bwd_patched": round(ms_b, 3),
               "ms_saved_per_call": round(ms_a - ms_b, 3), "ms_saved_per_step_est_8calls": round(8 * (ms_a - ms_b), 2),
               "peak_extra_GiB_unpatched": round(mem_a, 3), "peak_extra_GiB_patched": round(mem_b, 3)}
        res["pass"] = bool(calls > 0 and res["y_bitwise"] and res["aux_bitwise"] and res["counts_equal"]
                           and res["grad_none_mask_equal"] and sorts_b == 0 and bool(router_names)
                           and res["dx_rel_l2"] <= 1e-3 and res["param_grad_rel_l2_max"] <= 5e-3)
        return res
    finally:
        tr.close()
        del tr
        torch.cuda.empty_cache()


def gpu_grouped_mm_pilot() -> dict[str, Any]:
    """Rule-2 pilot (b): `torch._grouped_mm` (cuBLASLt / CUTLASS tcgen05 BF16) on the 1024:16 GMoE expert GEMMs
    (t = 131,088, G = 4, top-4 -> R = 2,097,408 routed rows, 256 experts, d 512 / ff 768 (SwiGLU 2x384))."""
    dev = torch.device("cuda", torch.cuda.current_device())
    t, g4, k, e = 131088, 4, 4, 256
    R = t * g4 * k
    gen = torch.Generator(device=dev).manual_seed(0)
    ids = torch.randint(0, e, (R,), device=dev, generator=gen)
    offs = torch.cumsum(torch.bincount(ids, minlength=e), 0).to(torch.int32)

    def ms(fn: Any, n: int = 10) -> float:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(n):
            fn()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) / n

    out: dict[str, Any] = {"R": R, "experts": e}
    for name, din, dout, kind in (("fc1_fwd", 512, 768, "fwd"), ("fc2_fwd", 384, 512, "fwd"), ("fc2_dgrad", 512, 384, "fwd"),
                                  ("fc1_dgrad", 768, 512, "fwd"), ("fc1_wgrad", 512, 768, "wgrad"), ("fc2_wgrad", 384, 512, "wgrad")):
        if kind == "fwd":
            a = torch.randn(R, din, device=dev, generator=gen).to(torch.bfloat16)
            w = (torch.randn(e, dout, din, device=dev, generator=gen) * 0.05).to(torch.bfloat16)
            v = ms(lambda: torch._grouped_mm(a, w.transpose(1, 2), offs=offs))
            del a, w
        else:
            x = torch.randn(R, din, device=dev, generator=gen).to(torch.bfloat16)
            dy = torch.randn(R, dout, device=dev, generator=gen).to(torch.bfloat16)
            v = ms(lambda: torch._grouped_mm(dy.t(), x, offs=offs))
            del x, dy
        tf = 2.0 * R * din * dout / 1e12
        out[name] = {"ms": round(v, 3), "TFLOP": round(tf, 3), "PF_per_s": round(tf / v, 3)}
    # measured on the same build (pilot_gmoe, per GMoE call): g13_fc1 1.954, g8_rows 1.223, g14_dau32 1.056,
    # aten grouped_mm (fc1 dgrad) 1.092, g14_wgrad x2 1.977
    cur = {"fc1_fwd_g13_fused_gather_swiglu": 1.954, "fc2_fwd_g8_rows": 1.223, "fc2_dgrad_g14_dau32_fused_swiglu_bwd": 1.056,
           "fc1_dgrad_grouped_mm": 1.092, "wgrad_g14_x2": 1.977}
    out["current_kernels_ms_per_call"] = cur
    out["swap_candidates_ms_saved_per_call"] = {"fc2_fwd": round(cur["fc2_fwd_g8_rows"] - out["fc2_fwd"]["ms"], 3),
                                                "wgrad": round(cur["wgrad_g14_x2"] - out["fc1_wgrad"]["ms"] - out["fc2_wgrad"]["ms"], 3)}
    out["projected_ms_saved_per_step_8calls"] = round(8 * sum(max(0.0, v) for v in out["swap_candidates_ms_saved_per_call"].values()), 2)
    out["note"] = ("fc1 fwd / fc2 dgrad stay on the fused kernels: unfused grouped_mm needs an extra gather (~2.1 GB) and a "
                   "separate SwiGLU pass (~5 GB) per call, which costs more than the GEMM saving")
    out["pass"] = True
    return out


# --------------------------------------------------------------------------------------------------------- ptxas
PTXAS_FLAG_SETS = (("O3", ("-O3",)), ("RA2_lineinfo", ("-O3", "-lineinfo", "--regAllocOptLevel=2")))
SMEM_CAP = 99 * 1024


def ptxas_inner() -> None:
    """Launch every G24 Triton kernel at its REAL launch configs (fresh TRITON_CACHE_DIR set by `run_ptxas`)."""
    dev = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=dev).manual_seed(0)
    launched: list[str] = []
    # router: the real VideoGroupedMoE path (G=4, N=64, top-4, centred z-loss) + norm-off / z-off / BF16 / G8-N128-k8
    for t, g, n, k, norm, zc, dt in ((4099, 4, 64, 4, True, 1e-3, torch.float32), (4099, 4, 64, 4, False, 1e-3, torch.float32),
                                     (4099, 4, 64, 4, True, 0.0, torch.float32), (4099, 4, 64, 4, True, 1e-3, torch.bfloat16),
                                     (3001, 8, 128, 8, True, 1e-3, torch.float32)):
        lg = (torch.randn(t, g, n, device=dev, generator=gen) * 2).to(dt).requires_grad_(True)
        _fi, gate, z, _lse = G.FusedSigmoidRouterFn.apply(lg, None, k, norm, zc, math.log(n))
        (gate.sum() + z).backward()
        lg2 = lg.detach().clone().requires_grad_(True)
        _fi, _gate, z2, _lse = G.FusedSigmoidRouterFn.apply(lg2, None, k, norm, zc, math.log(n))
        if zc:
            z2.backward()                                                       # z only: d_gate = None -> HAS_DG=False
        launched.append(f"FusedSigmoidRouterFn t={t} G={g} N={n} k={k} norm={norm} zc={zc} {str(dt)[6:]}")
    # direct launches: every HAS_Z x HAS_DG variant, incl. the bounds N = 1024 / K = 16 (BLOCK_N 1024, 4 warps)
    for n, k in ((64, 4), (128, 8), (1024, 16)):
        R = 1031
        lf = torch.randn(4, R, n, device=dev, generator=gen).permute(1, 0, 2)          # [t, G, N] group-major
        lse = torch.logsumexp(lf, -1)
        idx = torch.argsort(torch.rand(R, 4, n, device=dev, generator=gen), -1)[..., :k].to(torch.int32)
        s_ = torch.rand(R, 4, k, device=dev, generator=gen)
        ss = s_.sum(-1, keepdim=True)
        dg = torch.randn(R * 4, k, device=dev, generator=gen)
        for hz, hd, nm in ((True, True, True), (False, True, True), (True, False, True), (True, True, False)):
            G.router_bwd_launch(n, 4, lf if hz else None, lse, idx, s_, s_ / ss if nm else None, ss if nm else None,
                                dg if hd else None, torch.ones(1, device=dev) if hz else None, 1e-3, math.log(n))
            launched.append(f"router_bwd_launch N={n} K={k} HAS_Z={hz} HAS_DG={hd} NORM={nm}")
    torch.cuda.synchronize()
    Path(os.environ["TRITON_CACHE_DIR"]).parent.joinpath("launched.json").write_text(json.dumps(launched, indent=1))


def run_ptxas(a: Any) -> int:
    """Mandatory G24 gate on ALL new Triton kernels: sm_103a ptxas -O3 and -O3 -lineinfo --regAllocOptLevel=2 ->
    0 B stack / spill stores / spill loads, 0 atomics (`atom.` / `red.`), 0 divergent barriers (`ptx_barrier_scan.scan`),
    SMEM <= 99 KiB."""
    import glob
    import re
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    root = CACHE / "ptx" / f"run_{os.getpid()}"
    tdir = root / "triton"
    tdir.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, TRITON_CACHE_DIR=str(tdir))
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "ptxas_inner"], env=env, check=True, timeout=1800,
                   stdin=subprocess.DEVNULL)
    atom = re.compile(r"\batom\.|\bred\.")

    def one(ptx: str) -> dict[str, Any] | None:
        txt = Path(ptx).read_text()
        name = re.search(r"\.entry\s+(\w+)", txt).group(1)
        if not name.startswith("_g24_"):
            return None
        st = {tag: list(ptxas_stats(ptx, flag_sets=(f,), arch="sm_103a", tmp_dir=str(root))) for tag, f in PTXAS_FLAG_SETS}
        meta = json.loads(Path(ptx).with_suffix(".json").read_text())
        static_smem = sum(int(v) for v in re.findall(r"\.shared\s+[^\n;]*?\.b8\s+\w+\[(\d+)\]", txt))
        return {"kernel": name, "cache_key": Path(ptx).parent.name[:16], "num_warps": meta.get("num_warps"),
                "num_stages": meta.get("num_stages"),
                "regs": max(v[0] for v in st.values()), "stack_spill_O3": st["O3"][1:], "stack_spill_RA2": st["RA2_lineinfo"][1:],
                "worst_bytes": max(max(v[1:]) for v in st.values()), "atomics": len(atom.findall(txt)),
                "divergent_barriers": len(scan(txt)), "smem_bytes": max(int(meta.get("shared", 0) or 0), static_smem)}

    ptxs = sorted(glob.glob(os.path.join(str(tdir), "**", "*.ptx"), recursive=True))
    with ThreadPoolExecutor(8) as ex:
        rows = [r for r in ex.map(one, ptxs) if r is not None]
    names = sorted({r["kernel"] for r in rows})
    want = {"_g24_sig_router_bwd_kernel"}                                     # the module's only Triton kernel
    res = {"flag_sets": {k: list(v) for k, v in PTXAS_FLAG_SETS}, "arch": "sm_103a", "n_variants": len(rows),
           "launched_configs": json.loads((root / "launched.json").read_text()),
           "kernels_covered": names, "all_kernels_covered": want <= set(names), "kernels": rows,
           "spill_free": all(r["worst_bytes"] == 0 for r in rows), "atomic_free": all(r["atomics"] == 0 for r in rows),
           "barrier_free": all(r["divergent_barriers"] == 0 for r in rows),
           "max_smem_bytes": max((r["smem_bytes"] for r in rows), default=0), "max_regs": max((r["regs"] for r in rows), default=0)}
    res["smem_ok"] = res["max_smem_bytes"] <= SMEM_CAP
    res["pass"] = bool(rows and res["all_kernels_covered"] and res["spill_free"] and res["atomic_free"]
                       and res["barrier_free"] and res["smem_ok"])
    for r in rows:
        print(f"[g24a2] ptxas {r['kernel']:32s} nw={r['num_warps']} ns={r['num_stages']} regs={r['regs']:3d} "
              f"O3={r['stack_spill_O3']} RA2={r['stack_spill_RA2']} atom={r['atomics']} bar={r['divergent_barriers']} "
              f"smem={r['smem_bytes']}", flush=True)
    print("[g24a2] ptxas", json.dumps({k: v for k, v in res.items() if k != "kernels"}), flush=True)
    if a.json:
        _write(a.json, "ptxas", res)
    return 0 if res["pass"] else 1


# ----------------------------------------------------------------------------------------------------------- ddp
def run_ddp(a: Any) -> int:
    """ws=1 `DDP(static_graph=True)` (ga=1) + G24 router patch + G23-B + regional `torch.compile(fullgraph=True)` at
    1024^2 T=8 mbs=2: 3 optimizer steps, 0 graph breaks, finite losses, every GMoE layer patched."""
    import torch._dynamo.utils as du
    import torch.distributed as dist

    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile
    from gb300_speedup_lab.walnut_h4k4_lab import g23_1024_hotspot_fusions_sm103 as G23B
    from gb300_speedup_lab.walnut_h4k4_lab import g23_mxfp8_m_align_sm103 as G23

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda", torch.cuda.current_device())
    tr = G23.Trainer23A(G23.Trainer23ACfg(img=1024, T=8, mbs=2, ga=1, precision=a.precision, compile_regions=False,
                                          ddp=True), dev)
    h = None
    try:
        h = G.patch_gmoe_fused_sigmoid_router(tr.model)
        G23B.install_g23b(tr.model, img=1024, T=8)
        apply_regional_compile(tr.model, None, mode="default", dynamic=False, fullgraph=True, compile_gdn2_prologue=True,
                               patch_1x1_channels_last=False)
        du.counters.clear()
        steps = [tr.step(seed=11 + i) for i in range(3)]
        gb = int(sum(du.counters["graph_break"].values()))
        losses = [x for st in steps for x in (st["loss"] if isinstance(st["loss"], list) else [st["loss"]])]
        gm = [m for m in tr.model.modules() if type(m).__name__ == "VideoGroupedMoE"]
        patched = sum(1 for m in gm if "_g24_orig_forward" in m.__dict__)
        rec = {"ddp_type": type(tr.fwd).__name__, "static_graph": bool(getattr(tr.fwd, "static_graph", False)),
               "world_size": dist.get_world_size() if dist.is_initialized() else None, "ga": 1, "T": 8, "mbs": 2,
               "precision": a.precision, "n_gmoe": len(gm), "n_gmoe_patched": patched, "losses": losses,
               "step_ms": [round(st["total_ms"], 1) for st in steps], "graph_breaks": gb,
               "dynamo_stats": {k: dict(du.counters[k]) for k in ("stats", "recompiles") if k in du.counters}}
        rec["pass"] = bool(rec["static_graph"] and rec["ddp_type"] == "DistributedDataParallel" and gb == 0
                           and patched == len(gm) > 0 and all(math.isfinite(float(x)) for x in losses))
        print("[g24a2] ddp", json.dumps({k: v for k, v in rec.items() if k != "dynamo_stats"}), flush=True)
        if a.json:
            _write(a.json, "ddp_static_graph_smoke", rec)
        return 0 if rec["pass"] else 1
    finally:
        if h is not None:
            h.uninstall()
        tr.close()
        if dist.is_initialized():
            dist.destroy_process_group()


# --------------------------------------------------------------------------------------------------------- bench
def run_bench(a: Any) -> int:
    from gb300_speedup_lab.walnut_h4k4_lab import g23_mxfp8_m_align_sm103 as G23

    dev = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.reset_peak_memory_stats()
    tr = G23.Trainer23A(G23.Trainer23ACfg(img=1024, T=a.T, mbs=2, ga=2, precision=a.precision, compile_regions=False), dev)
    hs = []
    if a.arm == "router":
        hs.append(G.patch_gmoe_fused_sigmoid_router(tr.model))
    if a.g23b:
        from gb300_speedup_lab.walnut_h4k4_lab import g23_1024_hotspot_fusions_sm103 as G23B

        G23B.install_g23b(tr.model, img=1024, T=a.T)
    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile

    apply_regional_compile(tr.model, None, mode="default", dynamic=False, fullgraph=True, compile_gdn2_prologue=True,
                           patch_1x1_channels_last=False)
    import torch._dynamo.utils as du

    du.counters.clear()
    h = hs[0] if hs else None
    try:
        r0 = tr.step(seed=0, do_opt=False)
        grads = {k: v.cpu() for k, v in tr.grads_by_group().items()}
        steps = [tr.step(seed=1 + i) for i in range(int(a.steps))]
        warm = steps[2:]
        med = {k: statistics.median(s[k] for s in warm) for k in ("total_ms", "fwd_ms", "bwd_ms", "opt_ms")}
        tag = f"{a.arm}_{a.precision}{'_g23b' if a.g23b else ''}_1024_{a.T}"
        gp = CACHE / f"grads_{tag}.pt"
        torch.save({"grads": grads}, gp)
        rec = {"arm": a.arm, "precision": a.precision, "T": a.T, "g23b": bool(a.g23b), "median_ms": med, "steps": steps,
               "loss0": r0["loss"], "loss_traj": [s["loss"] for s in steps],
               "peak_alloc_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
               "peak_reserved_GB": round(torch.cuda.max_memory_reserved() / 2**30, 2), "grads_file": str(gp),
               "patched": [x.report for x in hs], "graph_breaks": int(sum(du.counters["graph_break"].values())),
               "dynamo_stats": {k: dict(du.counters[k]) for k in ("stats", "recompiles") if k in du.counters}}
        print("[g24a2] result", json.dumps({k: rec[k] for k in ("median_ms", "peak_alloc_GB", "peak_reserved_GB")}), flush=True)
        if a.json:
            _write(a.json, f"bench_{tag}", rec)
    finally:
        for x in hs:
            x.uninstall()
        tr.close()
    return 0


def run_compare(a: Any) -> int:
    from gb300_speedup_lab.walnut_h4k4_lab import g23_mxfp8_m_align_sm103 as G23

    d = json.loads(Path(a.json).read_text())
    out: dict[str, Any] = {}
    for key in sorted(k for k in d if k.startswith("bench_router_")):
        arm_name = key.split("_")[1]
        base = d.get(key.replace(f"bench_{arm_name}_", "bench_base_"))
        arm = d[key]
        if base is None:
            continue
        ga_ = torch.load(arm["grads_file"], map_location="cpu", weights_only=True)["grads"]
        gb = torch.load(base["grads_file"], map_location="cpu", weights_only=True)["grads"]
        cos = G23.grad_cosines(ga_, gb)
        out[key.replace("bench_", "")] = {
            "ms_base": base["median_ms"]["total_ms"], "ms_g24": arm["median_ms"]["total_ms"],
            "change_pct": 100.0 * (arm["median_ms"]["total_ms"] / base["median_ms"]["total_ms"] - 1.0),
            "bwd_ms": [base["median_ms"]["bwd_ms"], arm["median_ms"]["bwd_ms"]],
            "fwd_ms": [base["median_ms"]["fwd_ms"], arm["median_ms"]["fwd_ms"]],
            "peak_alloc_GB": [base["peak_alloc_GB"], arm["peak_alloc_GB"]],
            "peak_reserved_GB": [base["peak_reserved_GB"], arm["peak_reserved_GB"]],
            "loss0_equal": base["loss0"] == arm["loss0"], "grad_cosine_min": min(cos.values()) if cos else None}
    out["dropped_pilots"] = G.DROPPED_PILOTS
    print(json.dumps(out, indent=1))
    _write(a.json, "compare", out)
    d = json.loads(Path(a.json).read_text())                                   # summary over every stamped section
    cur = G.files_sha256()
    secs = {k: v for k, v in d.items() if isinstance(v, dict) and k != "summary"}
    stale = sorted(k for k, v in secs.items() if v.get("files_sha256") != cur)
    passes = {"cpu": d.get("cpu", {}).get("fails") == 0, "gpu": d.get("gpu", {}).get("result", {}).get("fails") == [],
              "ptxas": bool(d.get("ptxas", {}).get("pass")), "ddp_static_graph_smoke": bool(d.get("ddp_static_graph_smoke", {}).get("pass")),
              "bench_graph_breaks_0": all(v.get("graph_breaks") == 0 for k, v in secs.items() if k.startswith("bench_")),
              "router_loss0_equal": all(v.get("loss0_equal") for k, v in out.items() if isinstance(v, dict) and "ms_base" in v)}
    summ = {"stale_sections": stale, "sections": sorted(secs), "checks": passes,
            "pass": bool(not stale and all(passes.values()))}
    print("[g24a2] summary", json.dumps(summ), flush=True)
    _write(a.json, "summary", summ)
    return 0 if summ["pass"] else 1


def _write(out_json: str, key: str, rec: dict[str, Any]) -> None:
    rec = {**rec, "files_sha256": G.files_sha256(), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "torch": torch.__version__,
           "host": os.uname().nodename, "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    p = Path(out_json)
    old = json.loads(p.read_text()) if p.exists() else {}
    old[key] = rec
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(old, indent=1, sort_keys=True, default=str))
    os.replace(tmp, p)


def run_cpu(out_json: str | None) -> int:
    names = [n for n in globals() if n.startswith("test_cpu_")]
    res, fails = {}, 0
    for n in names:
        t0 = time.perf_counter()
        try:
            globals()[n]()
            st = "pass"
        except BaseException:  # noqa: BLE001
            st, fails = "FAIL", fails + 1
            traceback.print_exc()
        res[n] = {"status": st, "sec": round(time.perf_counter() - t0, 2)}
        print(f"{st:5s} {res[n]['sec']:7.2f}s {n}", flush=True)
    print(f"{len(names) - fails}/{len(names)} ok")
    if out_json:
        _write(out_json, "cpu", {"results": res, "fails": fails, "metrics": RESULTS})
    return 1 if fails else 0


def run_gpu(a: Any) -> int:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    res: dict[str, Any] = {}
    for name, fn in (("router_parity", gpu_router_parity), ("router_kernel_vs_reference", gpu_router_kernel_vs_reference),
                     ("route_meta_parity", gpu_route_meta_parity), ("layer_parity_and_speed", gpu_layer_parity_and_speed),
                     ("grouped_mm_pilot", gpu_grouped_mm_pilot)):
        if a.only and name not in a.only.split(","):
            continue
        t0 = time.time()
        try:
            res[name] = fn()
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            res[name] = {"pass": False, "error": repr(e)[:500]}
        res[name]["sec"] = round(time.time() - t0, 1)
        print(f"[g24a2] {name} pass={res[name].get('pass')} ({res[name]['sec']} s)", flush=True)
    res["fails"] = [k for k, v in res.items() if isinstance(v, dict) and not v.get("pass")]
    if a.json:
        _write(a.json, "gpu" if not a.only else f"gpu_{a.only.replace(',', '_')}", {"result": res})
    print("[g24a2] fails", res["fails"])
    return 1 if res["fails"] else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("cpu", "gpu", "ptxas", "ptxas_inner", "ddp", "bench", "compare"))
    ap.add_argument("--json", default=None)
    ap.add_argument("--only", default="")
    ap.add_argument("--arm", default="router", choices=("base", "router"))
    ap.add_argument("--g23b", type=int, default=0, help="also install G23-B FP8-SDPA (1024^2 static-L unlock)")
    ap.add_argument("--precision", default="bf16_fp8sdpa")
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--steps", type=int, default=10)
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if a.mode == "cpu":
        return run_cpu(a.json)
    if a.mode == "gpu":
        return run_gpu(a)
    if a.mode == "ptxas":
        return run_ptxas(a)
    if a.mode == "ptxas_inner":
        ptxas_inner()
        return 0
    if a.mode == "ddp":
        return run_ddp(a)
    if a.mode == "bench":
        return run_bench(a)
    return run_compare(a)


if __name__ == "__main__":
    sys.exit(main())
