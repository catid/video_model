"""Tests for the G12-B increment `g12_hyena_prefft_gluon_sm103` (Gluon Hyena temporal QK conv backward shim)."""
from __future__ import annotations

import ast
import copy
import os
import socket
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from gb300_speedup_lab.walnut_h4k4_lab import g12_hyena_prefft_gluon_sm103 as g12h

CUDA = torch.cuda.is_available()
CACHE_TMP = Path(os.environ.get("TMPDIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_fp8k"))


def _so():
    from second_opt.vos.sm103_speedups import hyena_nvsubq_sm103 as so

    return so


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.detach(), b.detach()
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-300))


def test_source_hygiene() -> None:
    src = Path(g12h.__file__).read_text(encoding="utf-8")
    for bad in ("subquadratic_ops_torch", "tvm_ffi", "import warp", "from warp", "quack", "b300_400m_scratch/",
                ".gemini"):
        assert bad not in src, bad
    tree = ast.parse(src)
    n = 0
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and any("jit" in ast.unparse(d) for d in fn.decorator_list):
            n += 1
            assert "atomic" not in ast.unparse(fn), fn.name
            for node in ast.walk(fn):
                assert not isinstance(node, ast.While), fn.name
                if isinstance(node, ast.If):  # constexpr specialization only
                    assert ast.unparse(node.test) in ("T_SHIFT == 1", "T_SHIFT == 2"), (fn.name, ast.unparse(node.test))
    assert n == 2


def _inputs(B, T, S, C, dev, dt=torch.bfloat16, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    qs = torch.randn(B, T, S, C, device=dev, generator=g).to(dt)
    ks = torch.randn(B, T, S, C, device=dev, generator=g).to(dt)
    wt = torch.randn(3, 3, C, device=dev, generator=g) * 0.5
    inw = torch.randn(C, device=dev, generator=g)
    dz = torch.randn(B, T, C, S, device=dev, generator=g).to(dt)
    st = [torch.rand(B, T * S, device=dev, generator=g) + 0.5 for _ in range(4)]
    return qs, ks, wt, inw, dz, st


def _launch(kern, ins, t_shift, block_s=16, **extra):
    import triton

    qs, ks, wt, inw, dz, st = ins
    B, T, S, C = qs.shape
    n_s = triton.cdiv(S, block_s)
    dqs, dks = torch.empty_like(qs), torch.empty_like(ks)
    dwt = torch.full((B * n_s, 2, 3, C), float("nan"), device=qs.device)
    dinw = torch.full((B * n_s, C), float("nan"), device=qs.device)
    kern[(n_s, triton.cdiv(C, 32), B)](qs, ks, wt, inw, dz, *st, dqs, dks, dwt, dinw, T, S, C, n_s, T_SHIFT=t_shift,
                                       BLOCK_S=block_s, BLOCK_C=32, num_warps=2, **extra)
    return dqs, dks, dwt, dinw


SHAPES = [(2, 5, 1024, 256), (1, 3, 576, 192), (2, 1, 100, 64), (1, 2, 40, 96), (1, 16, 1024, 2048), (2, 4, 33, 100)]


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("t_shift", [1, 2])
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16])
def test_dw1d_qk_bwd_matches_upstream(shape, t_shift, dt) -> None:
    so = _so()
    dev = torch.device("cuda")
    ins = _inputs(*shape, dev, dt)
    orig = so._nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel
    ref = _launch(orig, ins, t_shift)
    g12h.patch_walnut_h4k4_g12_hyena_prefft()
    try:
        assert isinstance(so._nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel, g12h._G12HShim)
        g12h.G12H_STATS.clear()
        out = _launch(so._nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel, ins, t_shift)
        out2 = _launch(so._nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel, ins, t_shift)
        if shape[3] % 16:  # outside the audited spill-free set -> exactly the upstream kernel
            assert g12h.G12H_STATS == {"dw1d_qk_bwd_fallback": 2}, g12h.G12H_STATS
            assert all(torch.equal(a, b) for a, b in zip(out, ref))
            return
        assert g12h.G12H_STATS == {"dw1d_qk_bwd": 2}, g12h.G12H_STATS
    finally:
        g12h.unpatch_walnut_h4k4_g12_hyena_prefft()
    assert so._nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel is orig
    assert all(torch.equal(a, b) for a, b in zip(out, out2)), "fixed-order reductions: bitwise deterministic"
    ulp = 2 ** -7 if dt == torch.bfloat16 else 2 ** -10
    for a, b in ((out[0], ref[0]), (out[1], ref[1])):  # identical per-element math; FMA contraction may move 1 ulp
        assert a.dtype == b.dtype
        d = (a.float() - b.float()).abs()
        assert float((d > 0).float().mean()) < 2e-3
        assert bool((d <= 2 * ulp * b.float().abs() + 1e-6 * float(b.float().abs().max())).all())
    for a, b in ((out[2], ref[2]), (out[3], ref[3])):  # partial-row contract: every row written, same sum
        assert torch.isfinite(a).all()
        assert _rel(a.sum(0), b.sum(0)) < 1e-5, _rel(a.sum(0), b.sum(0))


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_shim_fallbacks_are_exactly_the_original() -> None:
    so = _so()
    dev = torch.device("cuda")
    ins = _inputs(1, 3, 64, 64, dev)
    orig = so._nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel
    ref32 = _launch(orig, ins, 2, block_s=32)
    g12h.patch_walnut_h4k4_g12_hyena_prefft()
    try:
        g12h.G12H_STATS.clear()
        shim = so._nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel
        o32 = _launch(shim, ins, 2, block_s=32)  # BLOCK_S != 16 (different partial-row contract)
        assert all(torch.equal(a, b) for a, b in zip(o32, ref32))
        qs, ks, wt, inw, dz, st = ins
        ins_nc = (qs.transpose(2, 3).contiguous().transpose(2, 3), ks, wt, inw, dz, st)
        o_nc = _launch(shim, ins_nc, 2)
        r_nc = _launch(orig, ins_nc, 2)
        assert all(torch.equal(a, b) for a, b in zip(o_nc, r_nc))  # non-contiguous qs -> original kernel
        o_f32 = _launch(shim, (qs.float(), ks.float(), wt, inw, dz.float(), st), 2)  # FP32 activations
        r_f32 = _launch(orig, (qs.float(), ks.float(), wt, inw, dz.float(), st), 2)
        assert all(torch.equal(a, b) for a, b in zip(o_f32, r_f32))
        ins_c = _inputs(1, 2, 48, 72, dev)  # C % 16 != 0 -> original kernel
        assert all(torch.equal(a, b) for a, b in zip(_launch(shim, ins_c, 1), _launch(orig, ins_c, 1)))
        assert g12h.G12H_STATS == {"dw1d_qk_bwd_fallback": 4}, g12h.G12H_STATS
        assert shim.fn is orig.fn  # introspection passthrough
    finally:
        g12h.unpatch_walnut_h4k4_g12_hyena_prefft()


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_patcher_refcount_and_buried() -> None:
    so = _so()
    dev = torch.device("cuda")
    orig = so._nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel
    assert g12h.patch_walnut_h4k4_g12_hyena_prefft()["refs"] == 1
    shim = so._nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel
    assert g12h.patch_walnut_h4k4_g12_hyena_prefft()["refs"] == 2
    assert so._nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel is shim
    assert g12h.unpatch_walnut_h4k4_g12_hyena_prefft()["refs"] == 1
    assert g12h.unpatch_walnut_h4k4_g12_hyena_prefft() == {"refs": 0, "restored": 1, "buried": 0}
    assert so._nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel is orig
    assert g12h.unpatch_walnut_h4k4_g12_hyena_prefft()["refs"] == 0
    # buried: a foreign wrapper on top of our shim at unpatch time
    g12h.patch_walnut_h4k4_g12_hyena_prefft()
    shim = so._nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel

    class Wrap:
        def __init__(self, inner):
            self.inner = inner

        def __getitem__(self, grid):
            return self.inner[grid]

    wrap = Wrap(shim)
    so._nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel = wrap
    ins = _inputs(1, 3, 64, 64, dev)
    try:
        assert g12h.unpatch_walnut_h4k4_g12_hyena_prefft() == {"refs": 0, "restored": 0, "buried": 1}
        assert so._nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel is wrap and not shim.active
        g12h.G12H_STATS.clear()
        out = _launch(wrap, ins, 2)
        assert all(torch.equal(a, b) for a, b in zip(out, _launch(orig, ins, 2)))
        assert g12h.G12H_STATS == {"dw1d_qk_bwd_fallback": 1}
        g12h.patch_walnut_h4k4_g12_hyena_prefft()  # re-activates in place, no re-wrap of the wrapper
        assert so._nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel is wrap and shim.active
        _launch(wrap, ins, 2)
        assert g12h.G12H_STATS.get("dw1d_qk_bwd") == 1
        g12h.unpatch_walnut_h4k4_g12_hyena_prefft()
        so._nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel = orig  # the wrapper goes away ...
        g12h.patch_walnut_h4k4_g12_hyena_prefft()  # ... so re-patch re-installs the kept shim
        assert so._nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel is shim and shim.active
        g12h.unpatch_walnut_h4k4_g12_hyena_prefft()
    finally:
        while g12h._STATE["refs"] > 0:
            g12h.unpatch_walnut_h4k4_g12_hyena_prefft()
        so._nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel = orig
        g12h._STATE["shims"].clear()
    assert so._nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel is orig


def _mini_model(dev):
    from gb300_speedup_lab.walnut_h4k4_lab.test_hyena_a_to_h_and_seam_fusions import _build_mini_corrgdn2

    return _build_mini_corrgdn2(tuple("HHAAHHAA"), device=dev, d_model=128, d_ff=256, with_gmoe=False,
                                fp8_and_nvfp4=False)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_e2e_mini_hyena_parity_compile_and_ddp_static_graph() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as g1

    dev = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    m_ref = _mini_model(dev)
    g1.patch_walnut_h4k4_g1_fusions(m_ref, save_qkv_spatial=True)
    m = copy.deepcopy(m_ref)
    frames = torch.randn(2, 4, 3, 256, 256, device=dev, dtype=torch.bfloat16)
    prompt = (torch.rand(2, 1, 256, 256, device=dev) > 0.7).float()

    def _loss(out):
        loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
        for key in ("pass1_mask_logits_s4", "unc_logits"):
            if out.get(key) is not None:
                loss = loss + 0.01 * out[key].float().square().mean()
        for aux_t in out.get("aux_mask_logits") or []:
            loss = loss + 0.01 * aux_t.float().square().mean()
        return loss

    def run(mm):
        mm.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = mm(frames, prompt, return_aux=True)
        _loss(out).backward()
        return out["mask_logits"].detach().float(), {n_: p.grad for n_, p in mm.named_parameters()}

    y0, g0 = run(m_ref)
    g12h.G12H_STATS.clear()
    g12h.patch_walnut_h4k4_g12_hyena_prefft()
    try:
        y1, g1_ = run(m)
        assert g12h.G12H_STATS.get("dw1d_qk_bwd", 0) >= 2, g12h.G12H_STATS  # every H block's backward
        assert torch.equal(y0, y1), "forward untouched"
        num = den0 = den1 = 0.0
        for n_, gr in g0.items():
            if gr is not None and float(gr.norm()) > 0:
                assert g1_[n_] is not None and torch.isfinite(g1_[n_]).all(), n_
                num += float((gr.double() * g1_[n_].double()).sum())
                den0 += float(gr.double().square().sum())
                den1 += float(g1_[n_].double().square().sum())
        cos = num / ((den0 * den1) ** 0.5)
        assert cos > 0.999, cos
        did_init = False
        if not dist.is_initialized():
            with socket.socket() as sk:
                sk.bind(("127.0.0.1", 0))
                port = sk.getsockname()[1]
            dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
            did_init = True
        try:
            ddp = nn.parallel.DistributedDataParallel(m, device_ids=[dev.index or 0], static_graph=True)
            opt = torch.optim.AdamW(ddp.parameters(), lr=1e-4)
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = ddp(frames, prompt, return_aux=True)
                loss = _loss(out)
                assert torch.isfinite(loss)
                loss.backward()
                opt.step()
        finally:
            if did_init and dist.is_initialized():
                dist.destroy_process_group()
    finally:
        g12h.unpatch_walnut_h4k4_g12_hyena_prefft()


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("causal", [False, True])
def test_fullgraph_compile_through_the_g1_custom_op(causal) -> None:
    """The shim runs inside G1's opaque pre-FFT backward custom op: a fullgraph-compiled caller of that op gives the
    same (bitwise) result as eager, and the shim is the kernel that ran."""
    from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions  # noqa: F401  (registers the ops)

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(3)
    B, T, H, W, C = 2, 4, 16, 16, 128
    q, k, v = (torch.randn(B, T, H, W, C, device=dev, generator=g).to(torch.bfloat16) for _ in range(3))
    w_2d = torch.randn(3 * C, 1, 3, 3, device=dev, generator=g) * 0.3
    w_t = torch.randn(3 * C, 1, 3, device=dev, generator=g) * 0.3
    inw = 1 + 0.1 * torch.randn(C, device=dev, generator=g)
    fwd = torch.ops.walnut_g1.pre_fft_btchw_saved_fwd_v1
    bwd = torch.ops.walnut_g1.pre_fft_btchw_saved_bwd_v1
    z, vb, iq, rs, qs, ks, vs = fwd(q, k, v, w_2d, w_t, inw, 1e-6, causal, True)
    dz = torch.randn_like(z)
    dv = torch.randn_like(vb)
    args = (q, k, v, w_2d, w_t, inw, z, iq, rs, qs, ks, vs, True, dz, dv, 1e-6, causal)
    ref = bwd(*args)
    g12h.patch_walnut_h4k4_g12_hyena_prefft()
    try:
        g12h.G12H_STATS.clear()
        eager = bwd(*args)
        torch._dynamo.reset()
        comp = torch.compile(lambda *a: bwd(*a), fullgraph=True)(*args)
        assert g12h.G12H_STATS.get("dw1d_qk_bwd") == 2, g12h.G12H_STATS
    finally:
        torch._dynamo.reset()
        g12h.unpatch_walnut_h4k4_g12_hyena_prefft()
    assert all(torch.equal(a, b) for a, b in zip(eager, comp))
    for a, b in zip(eager, ref):  # dq/dk/dv/dw_2d/dw_t/d_inw vs the upstream kernel
        assert a.shape == b.shape and a.dtype == b.dtype and torch.isfinite(a).all()
        assert _rel(a, b) < 2e-3, _rel(a, b)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_ptxas_sm103a_zero_spills_and_no_divergent_barriers() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    so = _so()
    dev = torch.device("cuda")
    g12h.patch_walnut_h4k4_g12_hyena_prefft()
    try:
        for ts in (1, 2):
            for dt in (torch.bfloat16, torch.float16):
                for shape in ((1, 3, 64, 64), (1, 16, 1024, 2048), (1, 1, 40, 96)):
                    _launch(so._nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel, _inputs(*shape, dev, dt), ts)
    finally:
        g12h.unpatch_walnut_h4k4_g12_hyena_prefft()
    torch.cuda.synchronize()
    ks = g12h.get_g12h_compiled_kernels()
    assert len(ks) >= 4, list(ks)
    out_dir = CACHE_TMP / "ptxas_audit_g12h"
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, ck in ks.items():
        assert int(ck.metadata.shared) <= 99 * 1024, key
        ptx = ck.asm["ptx"]
        assert "atom." not in ptx, key
        assert scan(ptx) == [], (key, "divergent barrier")
        assert tuple(ptxas_stats(ptx, tmp_dir=str(out_dir))[1:]) == (0, 0, 0), key
