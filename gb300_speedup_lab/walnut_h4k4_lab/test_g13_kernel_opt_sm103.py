"""Tests for Task G13-B (`g13_kernel_opt_sm103`): bit-exact faster NVFP4 fused fc1 Gluon kernel drop-in."""
from __future__ import annotations

import ast
import copy
import os
import socket
import struct
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from gb300_speedup_lab.walnut_h4k4_lab import g13_kernel_opt_sm103 as g13

CUDA = torch.cuda.is_available()
CACHE_TMP = Path(os.environ.get("TMPDIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_fp8k"))


def _orig():
    import second_opt.vos.nvfp4_mlp_gluon_sm103 as nvg

    return nvg


def test_source_hygiene() -> None:
    src = Path(g13.__file__).read_text(encoding="utf-8")
    for bad in ("subquadratic_ops_torch", "tvm_ffi", "import warp", "from warp", "quack", "b300_400m_scratch/",
                ".gemini"):
        assert bad not in src, bad
    tree = ast.parse(src)
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and any("jit" in ast.unparse(d) for d in fn.decorator_list):
            body = ast.unparse(fn)
            # the only atomic is the original kernel's integer amax tracking (`atomic_max` on an int32 view)
            assert "atomic_add" not in body and "atomic_xchg" not in body, fn.name


# ---------------------------------------------------------------------------------------------------------------------
# inputs (same construction as the original kernel's tests: random e2m1 payloads, e4m3 block scales, amax ring)
# ---------------------------------------------------------------------------------------------------------------------

def _f32_bits(x: float) -> int:
    return struct.unpack("<i", struct.pack("<f", float(x)))[0]


def _inputs(M_pad, N, K, seed, amax=3.0, dev="cuda"):
    from second_opt.vos.nvfp4_mlp import SITE_A, SITE_DH

    g = torch.Generator().manual_seed(seed)
    fp4 = lambda r, kh: torch.randint(0, 256, (r, kh), generator=g, dtype=torch.uint8).to(dev).view(  # noqa: E731
        torch.float4_e2m1fn_x2)
    scl = lambda nt: (torch.rand((nt * 128, K // 16), generator=g) * 1.75 + 0.25).to(dev).to(  # noqa: E731
        torch.float8_e4m3fn)
    x, w = fp4(M_pad, K // 2), fp4(N, K // 2)
    sx, sw = scl((M_pad + 127) // 128), scl((N + 127) // 128)
    ring = torch.zeros((8, 6), dtype=torch.int32, device=dev)
    ring[SITE_A, 4] = _f32_bits(amax)
    ring[SITE_DH, 4] = _f32_bits(amax / 6.0)
    hp = (torch.randn((M_pad, N), generator=g) * 1.0).to(dev)
    return (x, sx, torch.tensor([0.0123], device=dev), w, sw, torch.tensor([0.0456], device=dev), ring,
            {True: hp.to(torch.float8_e4m3fn), False: hp.to(torch.bfloat16)})


def _same(a, b) -> bool:
    if isinstance(a, torch.Tensor):
        if a.numel() == 0 and b.numel() == 0:
            return True
        av = a.contiguous().view(torch.uint8) if a.dtype != torch.float32 else a.view(torch.int32)
        bv = b.contiguous().view(torch.uint8) if b.dtype != torch.float32 else b.view(torch.int32)
        return av.shape == bv.shape and torch.equal(av, bv)
    return a == b


FWD_MODES = [dict(use_rht=r, use_sr_col=s, need_col=c, save_hpre_fp8=f, save_hpre=True, need_row=True,
                  return_padded_hpre=True, sr_seed=777)
             for r in (True, False) for s in (True, False) for c in (True, False) for f in (True, False)]
FWD_MODES += [dict(use_rht=True, use_sr_col=True, need_col=True, save_hpre=False, need_row=True, sr_seed=99),
              dict(use_rht=True, use_sr_col=False, need_col=True, save_hpre=True, save_hpre_fp8=True, need_row=True,
                   return_padded_hpre=False, track_next_amax=False)]
BWD_MODES = [dict(use_rht=r, use_sr=s, need_row=nr, need_col=nc, sr_seed=4242, _fp8=f)
             for r in (True, False) for s in (True, False) for nr, nc in ((True, True), (True, False), (False, True))
             for f in (True, False)]

SHAPES = [  # (M, M_pad, N, K, seed, amax, full_modes)
    (8000, 8064, 1024, 2048, 0, 3.0, True),
    (7900, 8000, 768, 2048, 1, 0.02, True),      # partial last M tile (M_pad % 128 == 64), small amax
    (4000, 4096, 512, 256, 2, 300.0, False),     # K = 256: one BK = 256 stage
    (4000, 4096, 512, 384, 3, 3.0, False),       # K % 256 != 0 -> BK = 128
    (4000, 4096, 512, 128, 4, 3.0, False),       # K = 128 -> BK = 128, 1 stage
    (4000, 4096, 512, 1024, 5, 1e-30, False),    # tiny amax: subnormal-scale path
    (131136, 131200, 7680, 2048, 6, 3.0, False),  # production shape
]


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"{s[1]}x{s[2]}x{s[3]}")
def test_bit_identical_to_original(shape) -> None:
    nvg = _orig()
    M, M_pad, N, K, seed, amax, full = shape
    x, sx, sxg, w, sw, swg, ring, hps = _inputs(M_pad, N, K, seed, amax)
    fwd_modes = FWD_MODES if full else FWD_MODES[:3] + FWD_MODES[-2:]
    bwd_modes = BWD_MODES if full else BWD_MODES[:3] + BWD_MODES[-2:]
    for kw in fwd_modes:
        r0, r1 = ring.clone(), ring.clone()
        a = list(nvg.nvfp4_gluon_w1_relu2_quant_fwd(x, sx, sxg, w, sw, swg, r0, M=M, **kw)) + [r0]
        b = list(g13.g13_nvfp4_gluon_w1_relu2_quant_fwd(x, sx, sxg, w, sw, swg, r1, M=M, **kw)) + [r1]
        assert all(_same(u, v) for u, v in zip(a, b)), ("fwd", kw)
    for kw in bwd_modes:
        kw = dict(kw)
        hp = hps[kw.pop("_fp8")]
        r0, r1 = ring.clone(), ring.clone()
        a = list(nvg.nvfp4_gluon_da_drelu2_quant_bwd(x, sx, sxg, w, sw, swg, hp, r0, M=M, **kw)) + [r0]
        b = list(g13.g13_nvfp4_gluon_da_drelu2_quant_bwd(x, sx, sxg, w, sw, swg, hp, r1, M=M, **kw)) + [r1]
        assert all(_same(u, v) for u, v in zip(a, b)), ("bwd", kw)
    if full:  # unpadded h_pre (M rows) in the backward
        kw = dict(use_rht=True, use_sr=True, need_row=True, need_col=True, sr_seed=11)
        r0, r1 = ring.clone(), ring.clone()
        a = list(nvg.nvfp4_gluon_da_drelu2_quant_bwd(x, sx, sxg, w, sw, swg, hps[True][:M], r0, M=M, **kw)) + [r0]
        b = list(g13.g13_nvfp4_gluon_da_drelu2_quant_bwd(x, sx, sxg, w, sw, swg, hps[True][:M], r1, M=M, **kw)) + [r1]
        assert all(_same(u, v) for u, v in zip(a, b))


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_patcher_refcount_passthrough_and_buried() -> None:
    nvg = _orig()
    of, ob = nvg.nvfp4_gluon_w1_relu2_quant_fwd, nvg.nvfp4_gluon_da_drelu2_quant_bwd
    assert g13.install_g13_kernel_opts()["nvfp4_fc1"]["refs"] == 1
    assert g13.install_g13_kernel_opts()["nvfp4_fc1"]["refs"] == 2
    assert nvg.nvfp4_gluon_w1_relu2_quant_fwd is g13._nv_fwd_dropin
    # callers probe the signature for optional kwargs (fwd column SR): it must be the exact wrapper signature
    import inspect
    from second_opt.vos import nvfp4_mlp as nv4m
    for name in ("nvfp4_gluon_w1_relu2_quant_fwd", "nvfp4_gluon_da_drelu2_quant_bwd"):
        assert inspect.signature(getattr(nvg, name)).parameters.keys() == inspect.signature(
            {"nvfp4_gluon_w1_relu2_quant_fwd": of, "nvfp4_gluon_da_drelu2_quant_bwd": ob}[name]).parameters.keys()
    nv4m._GLUON_SR_COL_SUPPORTED.pop(id(nvg.nvfp4_gluon_w1_relu2_quant_fwd), None)
    assert nv4m._gluon_sr_col_kw(nvg, True) == {"use_sr_col": True}
    assert g13.uninstall_g13_kernel_opts()["nvfp4_fc1"]["refs"] == 1
    assert g13.uninstall_g13_kernel_opts()["nvfp4_fc1"] == {"refs": 0, "restored": 2, "buried": 0}
    assert nvg.nvfp4_gluon_w1_relu2_quant_fwd is of and nvg.nvfp4_gluon_da_drelu2_quant_bwd is ob
    assert g13.uninstall_g13_kernel_opts()["nvfp4_fc1"]["refs"] == 0
    # buried: a later wrapper on top of our drop-in at uninstall time
    g13.install_g13_kernel_opts()
    ours = nvg.nvfp4_gluon_w1_relu2_quant_fwd
    wrap = lambda *a, **k: ours(*a, **k)  # noqa: E731
    nvg.nvfp4_gluon_w1_relu2_quant_fwd = wrap
    try:
        rep = g13.uninstall_g13_kernel_opts()["nvfp4_fc1"]
        assert rep["buried"] == 1 and rep["restored"] == 1 and nvg.nvfp4_gluon_w1_relu2_quant_fwd is wrap
        x, sx, sxg, w, sw, swg, ring, _ = _inputs(4096, 512, 256, 9)
        g13.G13_STATS.clear()
        r0, r1 = ring.clone(), ring.clone()
        a = wrap(x, sx, sxg, w, sw, swg, r0, M=4000)  # inactive -> pure pass-through to the recorded original
        b = of(x, sx, sxg, w, sw, swg, r1, M=4000)
        assert all(_same(u, v) for u, v in zip(list(a) + [r0], list(b) + [r1]))
        assert g13.G13_STATS == {"nvfp4_fwd_passthrough": 1}
        g13.install_g13_kernel_opts()  # re-activates in place (no re-wrap of the wrapper)
        assert nvg.nvfp4_gluon_w1_relu2_quant_fwd is wrap and nvg.nvfp4_gluon_da_drelu2_quant_bwd is g13._nv_bwd_dropin
        wrap(x, sx, sxg, w, sw, swg, ring.clone(), M=4000)
        assert g13.G13_STATS.get("nvfp4_fwd") == 1
        g13.uninstall_g13_kernel_opts()
    finally:
        while g13._STATE["nvfp4"]["refs"] > 0:
            g13.uninstall_g13_kernel_opts()
        nvg.nvfp4_gluon_w1_relu2_quant_fwd = of
        nvg.nvfp4_gluon_da_drelu2_quant_bwd = ob
        g13._STATE["nvfp4"]["orig"].clear()


def _mini_model(dev):
    from gb300_speedup_lab.walnut_h4k4_lab.test_hyena_a_to_h_and_seam_fusions import _build_mini_corrgdn2

    return _build_mini_corrgdn2(tuple("HHAAHHAA"), device=dev, d_model=256, d_ff=512, with_gmoe=False,
                                fp8_and_nvfp4=True)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_e2e_mini_model_bitwise_and_ddp_static_graph() -> None:
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    m_ref = _mini_model(dev)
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
        loss = _loss(out)
        loss.backward()
        return loss.detach(), {n_: (None if p.grad is None else p.grad.detach().clone()) for n_, p in mm.named_parameters()}

    l0, g0 = run(m_ref)
    g13.G13_STATS.clear()
    g13.install_g13_kernel_opts()
    try:
        l1, g1 = run(m)
        hits = g13.G13_STATS.get("nvfp4_fwd", 0) + g13.G13_STATS.get("nvfp4_bwd", 0)
        if hits:  # the kernels are bit-exact, so the whole step is too (given a deterministic model)
            assert torch.equal(l0, l1), (float(l0), float(l1))
        for n_, gr in g0.items():
            assert (gr is None) == (g1[n_] is None), n_
            if gr is not None:
                assert torch.isfinite(g1[n_]).all(), n_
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
        g13.uninstall_g13_kernel_opts()


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_ptxas_sm103a_zero_spills_and_scan() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    x, sx, sxg, w, sw, swg, ring, hps = _inputs(4096, 1024, 2048, 3)
    for kw in FWD_MODES:
        g13.g13_nvfp4_gluon_w1_relu2_quant_fwd(x, sx, sxg, w, sw, swg, ring.clone(), M=4000, **kw)
    for kw in BWD_MODES:
        kw = dict(kw)
        g13.g13_nvfp4_gluon_da_drelu2_quant_bwd(x, sx, sxg, w, sw, swg, hps[kw.pop("_fp8")], ring.clone(), M=4000,
                                                **kw)
    torch.cuda.synchronize()
    ks = g13.get_g13_compiled_kernels()
    assert len(ks) >= 8, list(ks)
    out_dir = CACHE_TMP / "ptxas_audit_g13"
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, ck in ks.items():
        assert int(ck.metadata.shared) <= 227 * 1024, key  # persistent 1-CTA/SM tcgen05 GEMM rule (#2392)
        ptx = ck.asm["ptx"]
        assert "atom.global.add.f32" not in ptx and "red.global.add.f32" not in ptx, key  # no float atomics
        # The only scanner finding (also present in every ORIGINAL kernel specialization) is the warp_specialize
        # partition dispatch skipping the default partition's NAMED barrier 1; never a CTA-wide barrier 0.
        found = scan(ptx)
        assert len(found) <= 1, (key, found)
        assert all(all(b.split()[-1].rstrip(";") == "1" for b in f[2]) for f in found), (key, found)
        assert tuple(ptxas_stats(ptx, tmp_dir=str(out_dir))[1:]) == (0, 0, 0), key
