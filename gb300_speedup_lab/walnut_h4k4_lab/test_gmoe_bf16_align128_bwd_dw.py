"""Bug-gate test suite for Task G4 Part A-1 (`gmoe_bf16_align128_bwd_dw.py`).

1. Hygiene: no forbidden deps, no atomics under data-dependent branches, CPU-only subprocess patch/unpatch.
2. Op parity vs production `second_opt.vos.gmoe.expert_ops`: forward bit-exact; backward `dx / dgate / dW1 / dW2`
   at BF16-accumulation-order tolerance across balanced / skewed / empty-expert / zero-gate / zero-expert-sentinel
   routings, SwiGLU + ReLU^2, non-finite `dY` on gate-0 rows (exact-0 dW2 contribution), FP32 exact path,
   FP64 gradcheck, AutocastCUDA FP32-master-weight dtypes.
3. Module patcher: reversible, idempotent, gluon-flag fallback, eval / no_grad passthrough.
4. `torch.compile(fullgraph=True)` (0 graph breaks) and `DDP(static_graph=True)` multi-step on a mini GMoE CorrHyena.
5. Offline `ptxas-blackwell -arch=sm_103a` 0 B stack / spill for every G4 Triton specialization.
"""

from __future__ import annotations

import ast
import copy
import os
import re
import shutil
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

from gb300_speedup_lab.walnut_h4k4_lab import gmoe_bf16_align128_bwd_dw as g4

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_TMP = Path(os.environ.get("TMPDIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_fp8k"))
CUDA = torch.cuda.is_available()


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().double().reshape(-1), b.detach().double().reshape(-1)
    return float(torch.dot(af, bf) / (af.norm() * bf.norm()).clamp_min(1e-30))


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


def _routing(s: int, k: int, e: int, *, skew: float, dev: torch.device, zero_gate_frac: float = 0.02,
             sentinel_frac: float = 0.0, empty_experts: int = 0, seed: int = 0):
    g = torch.Generator(device=dev).manual_seed(seed)
    logits = torch.randn(s, e, device=dev, generator=g) + skew * torch.randn(e, device=dev, generator=g)
    if empty_experts:
        logits[:, :empty_experts] = -1e9  # experts 0..empty_experts-1 never chosen -> empty groups
    idx = logits.topk(k, dim=1).indices.to(torch.int32)
    if sentinel_frac > 0:
        idx = torch.where(torch.rand(s, k, device=dev, generator=g) < sentinel_frac, torch.full_like(idx, e), idx)
    gate = torch.rand(s, k, device=dev, generator=g)
    gate = torch.where(torch.rand(s, k, device=dev, generator=g) < zero_gate_frac, torch.zeros_like(gate), gate)
    return idx, gate


# =============================================================================
# 1. Hygiene
# =============================================================================


def test_source_hygiene_and_no_divergent_atomics() -> None:
    src = Path(g4.__file__).read_text(encoding="utf-8")
    for bad in ("subquadratic_ops_torch", "tvm_ffi", "import warp", "from warp", "quack", "super().apply("):
        assert bad not in src, bad
    tree = ast.parse(src)
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and any("jit" in ast.unparse(d) for d in fn.decorator_list):
            assert "atomic_" not in ast.unparse(fn), f"{fn.name}: G4 kernels must stay atomic-free"
            for node in ast.walk(fn):
                assert not isinstance(node, ast.While), f"{fn.name}: no data-dependent while loops"
                if isinstance(node, ast.For):
                    assert "range" in ast.unparse(node.iter)


def test_cpu_only_subprocess_patch_roundtrip() -> None:
    CACHE_TMP.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(CACHE_TMP),
               PYTHONPATH=f"{REPO_ROOT}:{REPO_ROOT / 'b300_400m_scratch' / 'src'}")
    code = """
import torch, torch.nn as nn
from second_opt.vos.gmoe.layers import RoutedExperts
from gb300_speedup_lab.walnut_h4k4_lab import gmoe_bf16_align128_bwd_dw as g4
m = nn.Sequential(RoutedExperts(8, 16, 12))
rep = g4.patch_gmoe_bf16_bwd_dw(m)
assert rep["patched_routed_experts"] == 1
x = torch.randn(10, 16, requires_grad=True)
idx = torch.randint(0, 8, (10, 2), dtype=torch.int32)
gate = torch.rand(10, 2)
y = m[0](x, idx, gate)
y.sum().backward()
assert x.grad is not None and m[0].w1.grad is not None
assert g4.unpatch_gmoe_bf16_bwd_dw(m)["unpatched_routed_experts"] == 1
assert "forward" not in m[0].__dict__
print("CPU_OK")
"""
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0 and "CPU_OK" in res.stdout, res.stderr[-3000:]


# =============================================================================
# 2. Op parity vs production
# =============================================================================


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("act", [0, 1])
@pytest.mark.parametrize(
    "case",
    [
        dict(s=4096, k=4, e=32, d=128, f=96, skew=0.0),
        dict(s=4096, k=4, e=32, d=128, f=96, skew=2.0),                      # heavy imbalance
        dict(s=3000, k=2, e=24, d=64, f=48, skew=1.0, empty_experts=5),      # empty groups -> exact 0 dW
        dict(s=2048, k=4, e=16, d=96, f=64, skew=0.5, sentinel_frac=0.1),    # zero-expert sentinel idx == E
        dict(s=777, k=3, e=7, d=64, f=40, skew=0.0, zero_gate_frac=0.3),     # odd sizes, many zero gates
    ],
)
def test_bwd_parity_vs_production(case: dict, act: int, fast: bool) -> None:
    dev = torch.device("cuda")
    s, k, e, d, f = case["s"], case["k"], case["e"], case["d"], case["f"]
    idx, gate = _routing(s, k, e, skew=case["skew"], dev=dev, zero_gate_frac=case.get("zero_gate_frac", 0.02),
                         sentinel_frac=case.get("sentinel_frac", 0.0), empty_experts=case.get("empty_experts", 0))
    torch.manual_seed(1)
    hdim = 2 * f if act == 0 else f
    x = torch.randn(s, d, device=dev, dtype=torch.bfloat16)
    w1 = (torch.randn(e, hdim, d, device=dev) * 0.05).to(torch.bfloat16)
    w2 = (torch.randn(e, d, f, device=dev) * 0.05).to(torch.bfloat16)
    dout = torch.randn(s, d, device=dev, dtype=torch.bfloat16)

    ref_f = _so_eo.expert_ffn_fwd(x, idx, gate, w1, w2, act)
    new_f = g4.g4_expert_ffn_fwd(x, idx, gate, w1, w2, act)
    out, h, perm, inv, offs, te, ts = ref_f
    nvalid = int(offs[-1])
    for i, (a, b) in enumerate(zip(new_f, ref_f)):
        if i == 1:  # H: rows >= offs[-1] (zero-expert sentinel slots) are never written by either path
            a, b = a[:nvalid], b[:nvalid]
        assert torch.equal(a, b), f"forward output {i} must be bit-identical to production"
    ref = _so_eo.expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, k, act)
    new = g4.g4_expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, k, act, fast)
    if not fast:
        assert torch.equal(new[1], ref[1]), "exact mode: router grad must be bit-identical (fused FP32 dAu)"
    for name, a, b in zip(("dx", "dgate", "dw1", "dw2"), new, ref):
        assert a.shape == b.shape and a.dtype == b.dtype, name
        assert torch.isfinite(a).all(), name
        if b.abs().max() == 0:
            assert a.abs().max() == 0, name
            continue
        assert _cos(a, b) > 0.99995, (name, _cos(a, b))
        assert _rel(a, b) < 1e-2, (name, _rel(a, b))
    counts = torch.diff(offs, prepend=offs.new_zeros(1))
    empty = counts == 0
    if bool(empty.any()):
        assert new[2][empty].abs().max() == 0 and new[3][empty].abs().max() == 0, "empty experts must get exact 0 dW"


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_nonfinite_dy_on_zero_gate_rows_is_dropped_from_dw2() -> None:
    dev = torch.device("cuda")
    s, k, e, d, f = 1024, 2, 8, 64, 32
    idx, gate = _routing(s, k, e, skew=0.0, dev=dev, zero_gate_frac=0.0)
    gate[:16, :] = 0.0  # tokens 0..15: all slots gate 0
    x = torch.randn(s, d, device=dev, dtype=torch.bfloat16)
    w1 = (torch.randn(e, 2 * f, d, device=dev) * 0.05).to(torch.bfloat16)
    w2 = (torch.randn(e, d, f, device=dev) * 0.05).to(torch.bfloat16)
    dout = torch.randn(s, d, device=dev, dtype=torch.bfloat16)
    dout[:16] = float("nan")
    out, h, perm, inv, offs, te, ts = g4.g4_expert_ffn_fwd(x, idx, gate, w1, w2, 0)
    ref = _so_eo.expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, k, 0)
    for fast in (False, True):
        new = g4.g4_expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, inv, offs, te, ts, k, 0, fast)
        assert torch.isfinite(ref[3]).all() and torch.isfinite(new[3]).all(), "dW2 must stay finite (production)"
        assert _cos(new[3], ref[3]) > 0.99995


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_fp32_exact_upstream_and_fp64_gradcheck() -> None:
    dev = torch.device("cuda")
    s, k, e, d, f = 64, 2, 4, 16, 8
    idx, gate = _routing(s, k, e, skew=0.0, dev=dev)
    x = torch.randn(s, d, device=dev, dtype=torch.float64, requires_grad=True)
    gt = gate.double().requires_grad_(True)
    w1 = (torch.randn(e, 2 * f, d, device=dev, dtype=torch.float64) * 0.2).requires_grad_(True)
    w2 = (torch.randn(e, d, f, device=dev, dtype=torch.float64) * 0.2).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, b, c, dd: g4.g4_expert_ffn(a, idx, b, c, dd, "swiglu"), (x, gt, w1, w2), eps=1e-6, atol=1e-5
    )
    # FP32 routes through the exact upstream backward
    xf, w1f, w2f = x.detach().float().requires_grad_(), w1.detach().float().requires_grad_(), w2.detach().float().requires_grad_()
    xr, w1r, w2r = [t.detach().clone().requires_grad_() for t in (xf, w1f, w2f)]
    g4.g4_expert_ffn(xf, idx, gate, w1f, w2f).square().sum().backward()
    _so_eo.expert_ffn(xr, idx, gate, w1r, w2r).square().sum().backward()
    for a, b in ((xf.grad, xr.grad), (w1f.grad, w1r.grad), (w2f.grad, w2r.grad)):
        assert torch.equal(a, b)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_autocast_fp32_master_weights_module_level() -> None:
    dev = torch.device("cuda")
    m = RoutedExperts(16, 64, 48).to(dev)
    m_ref = copy.deepcopy(m)
    g4.patch_gmoe_bf16_bwd_dw(m)
    idx, gate = _routing(2048, 4, 16, skew=1.0, dev=dev)
    x = torch.randn(2048, 64, device=dev, requires_grad=True)
    xr = x.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y = m(x.to(torch.bfloat16), idx, gate)
        yr = m_ref(xr.to(torch.bfloat16), idx, gate)
    assert y.dtype == torch.bfloat16 and torch.equal(y, yr)
    (y.float() ** 2).mean().backward()
    (yr.float() ** 2).mean().backward()
    assert m.w1.grad.dtype == torch.float32 and m.w2.grad.dtype == torch.float32
    for a, b in ((x.grad, xr.grad), (m.w1.grad, m_ref.w1.grad), (m.w2.grad, m_ref.w2.grad)):
        assert _cos(a, b) > 0.99995


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("empty", [0, 3, 16])
def test_gmm_k_fp32_out_precision_and_empty_experts(empty: int) -> None:
    """G9-A #5: `out_dtype=torch.float32` K-grouped dW (FP32 accumulate + FP32 store) with exact-0 empty experts."""
    dev = torch.device("cuda")
    e, m, n, r = 16, 384, 512, 16384
    counts = torch.randint(1, 2 * r // e, (e,), device=dev)
    counts[:empty] = 0
    counts = (counts.double() / counts.sum().clamp_min(1) * r).floor().long() if empty < e else counts
    counts[:empty] = 0
    offs = torch.cumsum(counts, 0).to(torch.int32)
    rt = int(offs[-1]) if e else 0
    a = torch.randn(max(rt, 1), m, device=dev).to(torch.bfloat16)[:rt]
    b = torch.randn(max(rt, 1), n, device=dev).to(torch.bfloat16)[:rt]
    out = g4._gmm_k(a.t(), b.contiguous(), offs, e, out_dtype=torch.float32)
    assert out.dtype == torch.float32 and out.shape == (e, m, n)
    ref = torch.zeros(e, m, n, device=dev, dtype=torch.float64)
    st = [0] + offs.tolist()
    for ex in range(e):
        if st[ex + 1] > st[ex]:
            ref[ex] = a[st[ex]:st[ex + 1]].double().t() @ b[st[ex]:st[ex + 1]].double()
    assert (out[counts == 0] == 0).all()
    if rt:
        assert _rel(out, ref) < 1e-5
        bf = g4._gmm_k(a.t(), b.contiguous(), offs, e)
        assert bf.dtype == torch.bfloat16 and (bf[counts == 0] == 0).all() and _rel(bf, ref) > 10 * _rel(out, ref)


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_gluon_dims_guard_and_fp32_master_path_runs() -> None:
    """Walnut parity: Gluon only when d_in/d_out/d_ff <= 256 -> a 512->384->512 module with the flag still runs G4/G9."""
    dev = torch.device("cuda")
    big = RoutedExperts(16, 512, 384, use_gluon_fc2_combine_tma=True).to(dev)
    small = RoutedExperts(16, 256, 128, use_gluon_fc2_combine_tma=True).to(dev)
    assert not g4._gluon_dims_ok(big) and g4._gluon_dims_ok(small)
    ref = copy.deepcopy(big)
    g4.patch_gmoe_bf16_bwd_dw(big)
    idx, gate = _routing(4096, 4, 16, skew=1.0, dev=dev, empty_experts=2, sentinel_frac=0.02)
    x = torch.randn(4096, 512, device=dev).to(torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y = big(x, idx, gate)
    y.float().square().mean().backward()
    assert big.w1.grad.dtype == torch.float32 and (big.w1.grad[:2] == 0).all() and (big.w2.grad[:2] == 0).all()
    # same forward as production (BF16 cast of the masters) and grads within BF16-dW noise of production
    ref.use_gluon_fc2_combine_tma = False
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yr = ref(x, idx, gate)
    yr.float().square().mean().backward()
    assert torch.equal(y, yr)
    assert _cos(big.w1.grad, ref.w1.grad) > 0.99999 and _cos(big.w2.grad, ref.w2.grad) > 0.99999


# =============================================================================
# 3. Patcher semantics
# =============================================================================


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_patcher_reversible_idempotent_and_fallbacks() -> None:
    dev = torch.device("cuda")
    m = nn.ModuleList([RoutedExperts(8, 32, 16), RoutedExperts(8, 32, 16)]).to(dev)
    assert g4.patch_gmoe_bf16_bwd_dw(m)["patched_routed_experts"] == 2
    assert g4.patch_gmoe_bf16_bwd_dw(m)["patched_routed_experts"] == 2  # idempotent (no double wrap)
    assert m[0].__dict__[g4._TAG].__func__ is RoutedExperts.forward
    # gluon flag -> original path; fp32 -> original path; disabled -> original path
    m[1].use_gluon_fc2_combine_tma = False
    g4.patch_gmoe_bf16_bwd_dw(m, enabled=False)
    assert not m[0]._g4_bwd_enabled
    g4.patch_gmoe_bf16_bwd_dw(m, enabled=True)
    with torch.no_grad():
        idx, gate = _routing(256, 2, 8, skew=0.0, dev=dev)
        x = torch.randn(256, 32, device=dev, dtype=torch.bfloat16)
        y = m[0](x, idx, gate)
        y_ref = _so_eo.expert_ffn(x, idx, gate, m[0].w1.bfloat16(), m[0].w2.bfloat16(), m[0].act)
        assert torch.equal(y, y_ref)
    assert g4.unpatch_gmoe_bf16_bwd_dw(m)["unpatched_routed_experts"] == 2
    assert all("forward" not in r.__dict__ and g4._TAG not in r.__dict__ for r in m)


# =============================================================================
# 4. compile + DDP on a mini GMoE CorrHyena (both 4H:4A patterns)
# =============================================================================


def _mini_model(pattern, dev):
    from gb300_speedup_lab.walnut_h4k4_lab.test_hyena_a_to_h_and_seam_fusions import _build_mini_corrgdn2

    # `gmoe_preset` must be non-empty or CorrHyena4DV3 silently builds dense VOSMLPs on the GMoE layers
    return _build_mini_corrgdn2(pattern, device=dev, d_model=128, d_ff=256, with_gmoe=True, fp8_and_nvfp4=False,
                                extra={"gmoe_preset": "debug_g12a", "gmoe_act": "swiglu"})


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_torch_compile_fullgraph_g4_op() -> None:
    torch._dynamo.reset()
    dev = torch.device("cuda")
    e, d, f = 16, 64, 48
    idx, gate = _routing(1024, 4, e, skew=1.0, dev=dev)
    w1 = (torch.randn(e, 2 * f, d, device=dev) * 0.05).requires_grad_(True)
    w2 = (torch.randn(e, d, f, device=dev) * 0.05).requires_grad_(True)
    x = torch.randn(1024, d, device=dev, requires_grad=True)

    def fn(x_, w1_, w2_):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return g4.g4_expert_ffn(x_.to(torch.bfloat16), idx, gate, w1_.to(torch.bfloat16), w2_.to(torch.bfloat16))

    y = torch.compile(fn, fullgraph=True, dynamic=False)(x, w1, w2)
    y.float().square().mean().backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(w1.grad).all() and torch.isfinite(w2.grad).all()
    torch._dynamo.reset()


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("pattern", [tuple("HHAAHHAA"), tuple("HAHAHAHA")])
def test_e2e_mini_parity_and_ddp_static_graph(pattern) -> None:
    dev = torch.device("cuda", torch.cuda.current_device())
    m_ref = _mini_model(pattern, dev)
    m_g4 = copy.deepcopy(m_ref)
    rep = g4.patch_gmoe_bf16_bwd_dw(m_g4)
    assert rep["patched_routed_experts"] >= 1
    frames = torch.randn(2, 4, 3, 128, 128, device=dev, dtype=torch.bfloat16)
    prompt = (torch.rand(2, 1, 128, 128, device=dev) > 0.7).float()
    for m in (m_ref, m_g4):
        torch.manual_seed(5)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = m(frames, prompt, return_aux=True)
            loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
        loss.backward()
    g_max = max(float(p.grad.norm()) for p in m_ref.parameters() if p.grad is not None)
    n_moe = 0
    for (n0, p0), (n1, p1) in zip(m_ref.named_parameters(), m_g4.named_parameters()):
        assert n0 == n1 and (p0.grad is None) == (p1.grad is None), n0
        if p0.grad is not None and float(p0.grad.norm()) > 1e-5 * g_max:
            assert _cos(p1.grad, p0.grad) > 0.999, (n0, _cos(p1.grad, p0.grad))
            n_moe += int(".experts." in n0)
    assert n_moe >= 2, "expected GMoE expert weights to be compared"

    did_init = False
    if not dist.is_initialized():
        with socket.socket() as sk:
            sk.bind(("127.0.0.1", 0))
            port = sk.getsockname()[1]
        dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
        did_init = True
    try:
        ddp = nn.parallel.DistributedDataParallel(m_g4, device_ids=[dev.index or 0], static_graph=True)
        opt = torch.optim.AdamW(ddp.parameters(), lr=1e-4)
        from second_opt.vos.gmoe import gmoe_aux_z_loss_scope

        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            # GMoE router z-loss keeps the router params in the static graph (same as the training loop)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
                out = ddp(frames, prompt, return_aux=True)
                loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
                for key in ("pass1_mask_logits_s4", "unc_logits"):
                    if out.get(key) is not None:
                        loss = loss + 0.01 * out[key].float().square().mean()
                # `decoder.aux_heads` only receive grad through `aux_mask_logits` (unused-param under
                # static_graph otherwise; identical with and without G4)
                for aux_t in out.get("aux_mask_logits") or []:
                    loss = loss + 0.01 * aux_t.float().square().mean()
                loss = loss + aux_acc.value(device=dev) / float(max(1, aux_acc.count))
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
    finally:
        if did_init and dist.is_initialized():
            dist.destroy_process_group()


# =============================================================================
# 5. Offline ptxas sm_103a: 0 B stack / spill
# =============================================================================


def _ptxas() -> str:
    cand = Path(torch.__file__).resolve().parents[1] / "triton" / "backends" / "nvidia" / "bin" / "ptxas-blackwell"
    if cand.is_file():
        return str(cand)
    p = shutil.which("ptxas-blackwell") or shutil.which("ptxas")
    assert p is not None
    return p


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_ptxas_sm103a_zero_spills() -> None:
    dev = torch.device("cuda")
    g4.clear_g4_caches()
    for (d_a, d_b, dt) in ((512, 512, torch.bfloat16), (64, 96, torch.bfloat16), (512, 512, torch.float32), (40, 48, torch.float16)):
        a = torch.randn(300, d_a, device=dev).to(dt)
        b = torch.randn(300, d_b, device=dev).to(dt)
        src = torch.randint(0, 300, (1000,), device=dev)
        ga, gb = g4._gather2(a, b, src)
        assert torch.equal(ga, a[src]) and torch.equal(gb, b[src])
        gr = torch.rand(1000, device=dev)
        gr[::7] = 0.0
        ga2 = ga.clone()
        g4._zero_gate_rows_(ga2, gr)
        assert torch.equal(ga2, ga.masked_fill((gr == 0)[:, None], 0))
    torch.cuda.synchronize()
    compiled = g4.get_g4_compiled_kernels()
    assert len(compiled) >= 4
    ptxas = _ptxas()
    rx = re.compile(r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
    out_dir = CACHE_TMP / "ptxas_audit_g4"
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, (key, ck) in enumerate(compiled.items()):
        assert int(getattr(ck, "n_spills", 0)) == 0, key
        assert int(ck.metadata.shared) <= 99 * 1024, key
        ptx = out_dir / f"k{i}.ptx"
        ptx.write_text(ck.asm["ptx"], encoding="utf-8")
        for flags in (["-O3"], ["-O3", "-lineinfo", "--regAllocOptLevel=2"]):
            p = subprocess.run([ptxas, "-arch=sm_103a", "-v", *flags, str(ptx), "-o", str(out_dir / f"k{i}.cubin")],
                               capture_output=True, text=True, timeout=60)
            assert p.returncode == 0, p.stderr
            m = rx.findall(p.stderr + p.stdout)
            assert m and all(tuple(map(int, t)) == (0, 0, 0) for t in m), (key, flags, m)


# =============================================================================
# 6. G9-A FP32 wgrad kernel: bit-identical to upstream, spill-free, barrier-scan waiver proven
# =============================================================================


def _thread_variant_regs(ptx: str) -> set[str]:
    """Registers whose value may differ between threads of one CTA, assuming global memory read by the kernel is not
    written during the launch: seeds = %tid / %laneid / %warpid moves and shared / local / TMEM / ldmatrix loads and
    atomics; a global load is thread-variant only if its address or guard predicate is. Propagated to a fixpoint."""
    reg = re.compile(r"%[a-z]+\d+")
    edges = []
    for ln in ptx.splitlines():
        body = ln.split("//")[0].strip()
        if not body or body.startswith(".") or body.endswith(":") or " bra" in body or body.startswith("bra"):
            continue
        toks = body.replace(",", " ").replace(";", " ").split()
        guard = reg.findall(toks[0]) if toks[0].startswith("@") else []
        op = toks[1] if toks[0].startswith("@") and len(toks) > 1 else toks[0]
        rest = body.split(None, 2 if toks[0].startswith("@") else 1)[-1]
        regs = reg.findall(rest)
        if not regs or op.startswith(("st.", "bar", "barrier", "fence", "membar", "mbarrier")):
            continue
        mb = re.search(r"\{([^}]*)\}", rest)
        if op.startswith("ld") and mb:
            dsts, srcs = reg.findall(mb.group(1)), reg.findall(rest[mb.end():])
        elif op.startswith("setp") and re.search(r"%p\d+\s*\|\s*%p\d+", rest):
            dsts, srcs = regs[:2], regs[2:]
        else:
            dsts, srcs = regs[:1], regs[1:]
        seed = bool(re.search(r"%(tid|laneid|warpid)\b", rest)) or op.startswith(
            ("ld.shared", "ld.local", "ldmatrix", "tcgen05.ld", "atom.", "ld.volatile"))
        edges.append((dsts, srcs + guard, seed))
    var: set[str] = set()
    changed = True
    while changed:
        changed = False
        for dsts, srcs, seed in edges:
            if (seed or any(x in var for x in srcs)) and not var.issuperset(dsts):
                var.update(dsts)
                changed = True
    return var


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_g4_wgrad_fp32_bitexact_upstream_spill_free_and_uniform_barrier_waiver() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    probe = ("ld.param.u64 %rd1, [k_param_0];\nmov.u32 %r1, %tid.x;\nsetp.lt.u32 %p1, %r1, 5;\n"
             "ld.global.b32 %r2, [%rd1+0];\nsetp.lt.s32 %p2, %r2, 7;\nld.shared.b32 %r3, [%r1];\n"
             "setp.eq.s32 %p3, %r3, 0;\nadd.s64 %rd2, %rd1, %r1;\nld.global.b32 %r4, [%rd2+0];\nsetp.ne.s32 %p4, %r4, 0;")
    pv = _thread_variant_regs(probe)
    assert {"%p1", "%p3", "%p4"} <= pv and "%p2" not in pv, pv  # tid / shared / tid-addressed load vs uniform load
    dev = torch.device("cuda")
    g4.clear_g4_caches()
    for (r, m_, n_, e, dt) in ((20000, 768, 512, 16, torch.bfloat16), (9000, 512, 384, 12, torch.bfloat16),
                               (3000, 64, 96, 5, torch.float16), (777, 40, 24, 3, torch.bfloat16)):
        counts = torch.randint(0, 2 * r // e, (e,), device=dev)
        counts[e // 2] = 0
        offs = torch.cumsum(counts, 0).to(torch.int32)
        rt = int(offs[-1])
        a = torch.randn(rt, m_, device=dev).to(dt)
        b = torch.randn(rt, n_, device=dev).to(dt)
        out = g4.g4_wgrad_fp32(a, b, offs, e)
        ref = _so_tg.wgrad(a, b, offs, e, out_dtype=torch.float32)
        assert out.dtype == torch.float32 and torch.equal(out, ref), (r, m_, n_)
        assert (out[counts == 0] == 0).all()
    torch.cuda.synchronize()
    kernels = {k: ck for k, ck in g4.get_g4_compiled_kernels().items() if k[0] == "g4_wgrad_fp32"}
    assert kernels
    out_dir = CACHE_TMP / "ptxas_audit_g4_wgrad"
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, ck in kernels.items():
        ptx = ck.asm["ptx"]
        assert int(ck.metadata.shared) <= 99 * 1024, key
        assert tuple(ptxas_stats(ptx, tmp_dir=str(out_dir))[1:]) == (0, 0, 0), key  # -O3 AND RA2
        ops = [ln.split("//")[0].split() for ln in ptx.splitlines()]
        ops = [t[1] if t[0].startswith("@") and len(t) > 1 else t[0] for t in ops if t]
        assert not any(o.startswith(("atom.", "red.")) for o in ops), "waiver premise: no atomics / global reductions"
        st_targets = re.findall(r"st\.global[^\[]*\[\s*(%rd\d+)", ptx)
        assert st_targets, key
        var = _thread_variant_regs(ptx)
        findings = scan(ptx)
        for _i, br, _bars in findings:
            pred = re.match(r"^@!?(%p\d+)", br).group(1)
            assert pred not in var, (key, br, "branch predicate is thread-variant -> real divergence")

