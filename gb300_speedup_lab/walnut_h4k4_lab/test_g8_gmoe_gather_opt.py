"""Bug-gate test suite for Task G8 Part A (`g8_gmoe_gather_opt.py`).

1. Hygiene: no forbidden deps, atomic-free kernels, no data-dependent while loops, CPU-only patch roundtrip.
2. Op parity: forward bit-identical to production `expert_ffn_fwd` (out, H, routing metadata); backward dx / dgate /
   dW1 / dW2 bit-identical to G4 exact (4d453a2), across balanced / skewed /
   empty-expert / zero-expert-sentinel / zero-gate / odd-size routings; split dAu+dSwiGLU bit-identical (dH, Aw, dgate_r) to
   the fused production `gather_dau_dswiglu`; combine / fc2 bit-identical to production; non-finite dY on gate-0
   rows stays out of dW2 (production NaN-safety); FP32 / FP64 / ReLU^2 fall back to the exact upstream paths.
3. Module patcher over G4: reversible, idempotent, AutocastCUDA FP32 master weights, Gluon / fast-mode fallthrough.
4. `torch.compile(fullgraph=True)` and `DDP(static_graph=True)` multi-step on a mini GMoE CorrHyena (HHAA + HAHA).
5. Offline `ptxas-blackwell -arch=sm_103a` 0/0/0 B under -O3 and RA2 + 0 divergent barriers for every G8 kernel.
"""
from __future__ import annotations

import ast
import copy
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from second_opt.vos.gmoe import expert_ops as _so_eo
from second_opt.vos.gmoe import triton_grouped as _so_tg
from second_opt.vos.gmoe.layers import RoutedExperts

from gb300_speedup_lab.walnut_h4k4_lab import g8_gmoe_gather_opt as g8
from gb300_speedup_lab.walnut_h4k4_lab import gmoe_bf16_align128_bwd_dw as g4
from gb300_speedup_lab.walnut_h4k4_lab.test_gmoe_bf16_align128_bwd_dw import _cos, _rel, _routing

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_TMP = Path(os.environ.get("TMPDIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_fp8k"))
CUDA = torch.cuda.is_available()


def test_source_hygiene_and_no_divergent_atomics() -> None:
    src = Path(g8.__file__).read_text(encoding="utf-8")
    for bad in ("subquadratic_ops_torch", "tvm_ffi", "import warp", "from warp", "quack", "super().apply("):
        assert bad not in src, bad
    tree = ast.parse(src)
    n = 0
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and any("jit" in ast.unparse(d) for d in fn.decorator_list):
            n += 1
            body = ast.unparse(fn)
            assert "atomic_" not in body, fn.name
            for node in ast.walk(fn):
                assert not isinstance(node, ast.While), fn.name
                if isinstance(node, ast.If):  # only compile-time (constexpr) branches
                    assert ast.unparse(node.test) in ("NF > 1", "NF > 2", "NF > 3", "HAS_GATE"), (fn.name, ast.unparse(node.test))
                if isinstance(node, ast.Return):
                    assert fn.name in ("_g8_dswiglu_chunk", "_g8_load_dau"), f"{fn.name}: no early returns"
    assert n == 6


def test_cpu_only_subprocess_patch_roundtrip() -> None:
    CACHE_TMP.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(CACHE_TMP),
               PYTHONPATH=f"{REPO_ROOT}:{REPO_ROOT / 'b300_400m_scratch' / 'src'}")
    code = """
import torch, torch.nn as nn
from second_opt.vos.gmoe.layers import RoutedExperts
from gb300_speedup_lab.walnut_h4k4_lab import g8_gmoe_gather_opt as g8
m = nn.Sequential(RoutedExperts(8, 16, 12))
assert g8.patch_walnut_h4k4_g8_gmoe(m)["patched_routed_experts"] == 1
x = torch.randn(10, 16, requires_grad=True)
idx = torch.randint(0, 8, (10, 2), dtype=torch.int32)
y = m[0](x, idx, torch.rand(10, 2))
y.sum().backward()
assert x.grad is not None and m[0].w1.grad is not None
assert g8.unpatch_walnut_h4k4_g8_gmoe(m)["unpatched_routed_experts"] == 1
assert "forward" not in m[0].__dict__
print("CPU_OK")
"""
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=180)
    assert res.returncode == 0 and "CPU_OK" in res.stdout, res.stderr[-3000:]


CASES = [
    dict(s=8192, k=4, e=64, d=512, f=384, skew=0.0),
    dict(s=8192, k=4, e=64, d=512, f=384, skew=2.5),                       # heavy imbalance
    dict(s=3000, k=2, e=24, d=256, f=128, skew=1.0, empty_experts=5),      # empty groups
    dict(s=4096, k=4, e=16, d=512, f=256, skew=0.5, sentinel_frac=0.1),    # zero-expert sentinel idx == E
    dict(s=777, k=3, e=7, d=128, f=128, skew=0.0, zero_gate_frac=0.3),     # odd sizes, many zero gates
    dict(s=65536, k=4, e=256, d=512, f=384, skew=1.5),                     # H4-K4 GMoE layer shape (R = 262144)
]


def _make(case, dev, seed=1):
    s, k, e, d, f = case["s"], case["k"], case["e"], case["d"], case["f"]
    idx, gate = _routing(s, k, e, skew=case["skew"], dev=dev, zero_gate_frac=case.get("zero_gate_frac", 0.02),
                         sentinel_frac=case.get("sentinel_frac", 0.0), empty_experts=case.get("empty_experts", 0))
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(s, d, device=dev, generator=g).to(torch.bfloat16)
    w1 = (torch.randn(e, 2 * f, d, device=dev, generator=g) * 0.05).to(torch.bfloat16)
    w2 = (torch.randn(e, d, f, device=dev, generator=g) * 0.05).to(torch.bfloat16)
    dout = torch.randn(s, d, device=dev, generator=g).to(torch.bfloat16)
    return idx, gate, x, w1, w2, dout


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("case", CASES)
def test_fwd_bitexact_vs_production_and_bwd_vs_g4_exact(case) -> None:
    dev = torch.device("cuda")
    idx, gate, x, w1, w2, dout = _make(case, dev)
    k = case["k"]
    assert g8._fast_ok(x, w1, w2, 0, k)
    ref = _so_eo.expert_ffn_fwd(x, idx, gate, w1, w2, 0)
    new = g8.g8_expert_ffn_fwd(x, idx, gate, w1, w2, 0)
    nvalid = int(ref[4][-1])
    for i, (a, b) in enumerate(zip(new, ref)):
        if i == 1:  # H rows >= offs[-1] (sentinel slots) are never written by either path
            a, b = a[:nvalid], b[:nvalid]
        assert torch.equal(a, b), f"forward output {i} must be bit-identical to production"
    out, h, perm, inv, offs, te, ts = ref
    rb = g4.g4_expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, k, 0, False)
    nb = g8.g8_expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, k, 0)
    for name, a, b in zip(("dx", "dgate", "dw1", "dw2"), nb, rb):
        assert a.shape == b.shape and a.dtype == b.dtype and torch.isfinite(a).all(), name
        assert torch.equal(a, b), f"{name} must be bit-identical to G4 exact"
    counts = torch.diff(offs, prepend=offs.new_zeros(1))
    if bool((counts == 0).any()):
        assert nb[2][counts == 0].abs().max() == 0 and nb[3][counts == 0].abs().max() == 0


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("case", [CASES[1], CASES[3], CASES[5]])
def test_split_dau_dswiglu_bitexact_vs_fused_production(case) -> None:
    dev = torch.device("cuda")
    idx, gate, x, w1, w2, dout = _make(case, dev, seed=3)
    k = case["k"]
    _, h, perm, inv, offs, te, ts = _so_eo.expert_ffn_fwd(x, idx, gate, w1, w2, 0)
    src = perm // k
    gate_r = gate.reshape(-1).index_select(0, perm).contiguous()
    dog = dout.index_select(0, src)
    rd = _so_tg.gather_dau_dswiglu(dout, src, w2, offs, h, gate_r, tile_map=(te, ts), act=0)
    nd = g8.g8_dau_dswiglu(dog, w2, offs, (te, ts), h, gate_r)
    nvalid = int(offs[-1])
    assert torch.equal(nd[0][:nvalid], rd[0][:nvalid]), "dH"
    assert torch.equal(nd[1][:nvalid], rd[1][:nvalid]), "Aw"
    assert torch.equal(nd[2], rd[2]), "dgate_r: same 64-column partials + torch reduction as production"
    assert (nd[2][nvalid:] == 0).all(), "sentinel rows: dgate exactly 0"


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("has_gate", [True, False])
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float32])
def test_combine_and_rows_bitexact(has_gate: bool, dt) -> None:
    dev = torch.device("cuda")
    case = CASES[3]
    idx, gate, x, w1, w2, dout = _make(case, dev, seed=5)
    k = case["k"]
    _, h, perm, inv, offs, te, ts = _so_eo.expert_ffn_fwd(x, idx, gate, w1, w2, 0)
    o = torch.randn(perm.numel(), 384, device=dev).to(torch.bfloat16)
    gflat = gate.reshape(-1).contiguous() if has_gate else None
    assert torch.equal(g8.g8_combine(o, inv, gflat, case["s"], k, dt, offs),
                       _so_eo.combine(o, inv, gflat, case["s"], k, dt, offs))
    a = torch.randn(perm.numel(), w2.shape[2], device=dev).to(torch.bfloat16)
    nvalid = int(offs[-1])
    assert torch.equal(g8.g8_rows(a, w2, offs, (te, ts))[:nvalid], _so_tg.fc2_rows(a, w2, offs, tile_map=(te, ts))[:nvalid])


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_nonfinite_dy_on_zero_gate_rows_stays_out_of_dw2() -> None:
    dev = torch.device("cuda")
    case = dict(s=1024, k=2, e=8, d=128, f=128, skew=0.0, zero_gate_frac=0.0)
    idx, gate, x, w1, w2, dout = _make(case, dev)
    gate[:16, :] = 0.0
    dout[:16] = float("nan")
    out, h, perm, inv, offs, te, ts = g8.g8_expert_ffn_fwd(x, idx, gate, w1, w2, 0)
    rb = g4.g4_expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, 2, 0, False)
    nb = g8.g8_expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, 2, 0)
    assert torch.isfinite(nb[3]).all() and torch.equal(nb[3], rb[3]), "dW2 finite and identical to G4 exact"
    assert torch.equal(nb[2], rb[2]) and torch.equal(nb[0], rb[0])
    assert torch.equal(torch.isnan(nb[1]), torch.isnan(rb[1])), "dgate NaN pattern identical to production"


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_fallbacks_fp32_fp64_relu2_exact_upstream() -> None:
    dev = torch.device("cuda")
    s, k, e, d, f = 64, 2, 4, 16, 8
    idx, gate = _routing(s, k, e, skew=0.0, dev=dev)
    x = torch.randn(s, d, device=dev, dtype=torch.float64, requires_grad=True)
    gt = gate.double().requires_grad_(True)
    w1 = (torch.randn(e, 2 * f, d, device=dev, dtype=torch.float64) * 0.2).requires_grad_(True)
    w2 = (torch.randn(e, d, f, device=dev, dtype=torch.float64) * 0.2).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda a, b, c, dd: g8.g8_expert_ffn(a, idx, b, c, dd, "swiglu"),
                                    (x, gt, w1, w2), eps=1e-6, atol=1e-5)
    xf, w1f, w2f = (t.detach().float().requires_grad_() for t in (x, w1, w2))
    xr, w1r, w2r = (t.detach().clone().requires_grad_() for t in (xf, w1f, w2f))
    g8.g8_expert_ffn(xf, idx, gate, w1f, w2f).square().sum().backward()
    _so_eo.expert_ffn(xr, idx, gate, w1r, w2r).square().sum().backward()
    for a, b in ((xf.grad, xr.grad), (w1f.grad, w1r.grad), (w2f.grad, w2r.grad)):
        assert torch.equal(a, b)
    # ReLU^2 (act=1) BF16 routes through production
    xb = torch.randn(512, 64, device=dev).to(torch.bfloat16)
    idb, gb = _routing(512, 2, 8, skew=0.0, dev=dev)
    w1b = (torch.randn(8, 32, 64, device=dev) * 0.05).to(torch.bfloat16)
    w2b = (torch.randn(8, 64, 32, device=dev) * 0.05).to(torch.bfloat16)
    assert not g8._fast_ok(xb, w1b, w2b, 1, 2)
    assert torch.equal(g8.g8_expert_ffn(xb, idb, gb, w1b, w2b, "relu2"), _so_eo.expert_ffn(xb, idb, gb, w1b, w2b, 1))


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_module_patch_over_g4_autocast_reversible_idempotent() -> None:
    dev = torch.device("cuda")
    m_ref = RoutedExperts(64, 256, 128).to(dev)
    m = copy.deepcopy(m_ref)
    g4.patch_gmoe_bf16_bwd_dw(m_ref)
    g4.patch_gmoe_bf16_bwd_dw(m)
    g4_fwd = m.__dict__["forward"]
    assert g8.patch_walnut_h4k4_g8_gmoe(m)["patched_routed_experts"] == 1
    assert g8.patch_walnut_h4k4_g8_gmoe(m)["patched_routed_experts"] == 1  # idempotent
    assert m.__dict__[g8._TAG] is g4_fwd
    idx, gate = _routing(4096, 4, 64, skew=1.0, dev=dev)
    x = torch.randn(4096, 256, device=dev, requires_grad=True)
    xr = x.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y = m(x.to(torch.bfloat16), idx, gate)
        yr = m_ref(xr.to(torch.bfloat16), idx, gate)
    assert y.dtype == torch.bfloat16 and torch.equal(y, yr)
    (y.float() ** 2).mean().backward()
    (yr.float() ** 2).mean().backward()
    assert m.w1.grad.dtype == torch.float32
    for a, b in ((x.grad, xr.grad), (m.w1.grad, m_ref.w1.grad), (m.w2.grad, m_ref.w2.grad)):
        assert torch.equal(a, b)
    # fast-mode G4 instances and disabled flag fall through to the previous forward
    m._g4_dau_mode = "fast"
    with torch.no_grad():
        xb = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
        i2, g2 = _routing(256, 2, 64, skew=0.0, dev=dev)
        assert torch.equal(m(xb, i2, g2), g4_fwd(xb, i2, g2))
    m._g4_dau_mode = "exact"
    assert g8.unpatch_walnut_h4k4_g8_gmoe(m)["unpatched_routed_experts"] == 1
    assert m.__dict__["forward"] is g4_fwd and g8._TAG not in m.__dict__
    g4.unpatch_gmoe_bf16_bwd_dw(m)
    assert "forward" not in m.__dict__


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_torch_compile_fullgraph_g8_op() -> None:
    torch._dynamo.reset()
    dev = torch.device("cuda")
    e, d, f = 16, 256, 128
    idx, gate = _routing(2048, 4, e, skew=1.0, dev=dev)
    w1 = (torch.randn(e, 2 * f, d, device=dev) * 0.05).requires_grad_(True)
    w2 = (torch.randn(e, d, f, device=dev) * 0.05).requires_grad_(True)
    x = torch.randn(2048, d, device=dev, requires_grad=True)

    def fn(x_, w1_, w2_):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return g8.g8_expert_ffn(x_.to(torch.bfloat16), idx, gate, w1_.to(torch.bfloat16), w2_.to(torch.bfloat16))

    y = torch.compile(fn, fullgraph=True, dynamic=False)(x, w1, w2)
    y.float().square().mean().backward()
    xr, w1r, w2r = (t.detach().clone().requires_grad_(True) for t in (x, w1, w2))
    fn(xr, w1r, w2r).float().square().mean().backward()
    for a, b in ((x.grad, xr.grad), (w1.grad, w1r.grad), (w2.grad, w2r.grad)):
        assert torch.equal(a, b)
    torch._dynamo.reset()


def _mini_model(pattern, dev):
    from gb300_speedup_lab.walnut_h4k4_lab.test_hyena_a_to_h_and_seam_fusions import _build_mini_corrgdn2

    return _build_mini_corrgdn2(pattern, device=dev, d_model=128, d_ff=256, with_gmoe=True, fp8_and_nvfp4=False,
                                extra={"gmoe_preset": "debug_g12a", "gmoe_act": "swiglu"})


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("pattern", [tuple("HHAAHHAA"), tuple("HAHAHAHA")])
def test_e2e_mini_parity_and_ddp_static_graph(pattern) -> None:
    from second_opt.vos.gmoe import gmoe_aux_z_loss_scope

    dev = torch.device("cuda", torch.cuda.current_device())
    m_ref = _mini_model(pattern, dev)
    m_g8 = copy.deepcopy(m_ref)
    g4.patch_gmoe_bf16_bwd_dw(m_ref)
    g4.patch_gmoe_bf16_bwd_dw(m_g8)
    assert g8.patch_walnut_h4k4_g8_gmoe(m_g8)["patched_routed_experts"] >= 1
    frames = torch.randn(2, 4, 3, 128, 128, device=dev, dtype=torch.bfloat16)
    prompt = (torch.rand(2, 1, 128, 128, device=dev) > 0.7).float()

    def _loss(out, aux_acc):
        loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
        for key in ("pass1_mask_logits_s4", "unc_logits"):
            if out.get(key) is not None:
                loss = loss + 0.01 * out[key].float().square().mean()
        for aux_t in out.get("aux_mask_logits") or []:
            loss = loss + 0.01 * aux_t.float().square().mean()
        return loss + aux_acc.value(device=dev) / float(max(1, aux_acc.count))

    for m in (m_ref, m_g8):
        torch.manual_seed(5)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
            loss = _loss(m(frames, prompt, return_aux=True), aux_acc)
        loss.backward()
    g_max = max(float(p.grad.norm()) for p in m_ref.parameters() if p.grad is not None)
    n_moe = 0
    for (n0, p0), (n1, p1) in zip(m_ref.named_parameters(), m_g8.named_parameters()):
        assert n0 == n1 and (p0.grad is None) == (p1.grad is None), n0
        if p0.grad is not None and float(p0.grad.norm()) > 1e-5 * g_max:
            assert _cos(p1.grad, p0.grad) > 0.9999, (n0, _cos(p1.grad, p0.grad))
            n_moe += int(".experts." in n0)
    assert n_moe >= 2

    did_init = False
    if not dist.is_initialized():
        with socket.socket() as sk:
            sk.bind(("127.0.0.1", 0))
            port = sk.getsockname()[1]
        dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
        did_init = True
    try:
        ddp = nn.parallel.DistributedDataParallel(m_g8, device_ids=[dev.index or 0], static_graph=True)
        opt = torch.optim.AdamW(ddp.parameters(), lr=1e-4)
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
                loss = _loss(ddp(frames, prompt, return_aux=True), aux_acc)
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
    finally:
        if did_init and dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_ptxas_sm103a_zero_spills_and_no_divergent_barriers() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    dev = torch.device("cuda")
    for case in (CASES[3], CASES[5]):
        idx, gate, x, w1, w2, dout = _make(case, dev)
        out, h, perm, inv, offs, te, ts = g8.g8_expert_ffn_fwd(x, idx, gate, w1, w2, 0)
        g8.g8_expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, case["k"], 0)
        g8.g8_combine(torch.randn(perm.numel(), 384, device=dev), inv, None, case["s"], case["k"], torch.float32, offs)
    torch.cuda.synchronize()
    compiled = g8.get_g8_compiled_kernels()
    assert len(compiled) >= 5, list(compiled)
    out_dir = CACHE_TMP / "ptxas_audit_g8"
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, (key, ck) in enumerate(compiled.items()):
        assert int(getattr(ck, "n_spills", 0)) == 0, key
        assert int(ck.metadata.shared) <= 99 * 1024, key
        ptx = ck.asm["ptx"]
        assert "atom." not in ptx, key
        assert scan(ptx) == [], (key, "divergent barrier")
        stats = ptxas_stats(ptx, tmp_dir=str(out_dir))
        assert tuple(stats[1:]) == (0, 0, 0), (key, stats)
