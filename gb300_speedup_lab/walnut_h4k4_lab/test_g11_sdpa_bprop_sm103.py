"""Tests for Task G11-A: cuDNN FP8 SDPA bprop small-workspace / deterministic-dQ drop-in (`g11_sdpa_bprop_sm103`)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from gb300_speedup_lab.walnut_h4k4_lab import g11_sdpa_bprop_sm103 as g11s

CUDA = torch.cuda.is_available()
CACHE_TMP = Path(os.environ.get("TMPDIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_fp8k"))


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-300))


def test_source_hygiene() -> None:
    src = Path(g11s.__file__).read_text(encoding="utf-8")
    for bad in ("subquadratic_ops_torch", "tvm_ffi", "import warp", "from warp", "quack", "b300_400m_scratch/",
                ".gemini"):
        assert bad not in src, bad


# =============================================================================
# cuDNN FP8 SDPA bprop small-workspace drop-in
# =============================================================================


def _sdpa_inputs(B, Lq, Lkv, dev, H=16, D=128, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    mk = lambda L, s: (torch.randn(B, L, H, D, device=dev, generator=g) * s).to(torch.bfloat16).transpose(1, 2)  # noqa: E731
    q8, k8, v8, do8 = (t.to(torch.float8_e4m3fn) for t in (mk(Lq, 0.5), mk(Lkv, 0.5), mk(Lkv, 0.5), mk(Lq, 0.1)))
    return q8, k8, v8, do8


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("shape", [(1, 8200, 2824), (2, 1032, 360), (1, 4616, 1608), (1, 777, 333)])
def test_sdpa_bwd_small_workspace_bit_identical_attention3d(shape) -> None:
    from second_opt.vos import attention_3d as a3

    dev = torch.device("cuda")
    if not a3.is_cudnn_fp8_sdpa_available(dev):
        pytest.skip("cuDNN FP8 SDPA unavailable")
    B, Lq, Lkv = shape
    q8, k8, v8, do8 = _sdpa_inputs(B, Lq, Lkv, dev)
    sm = 128 ** -0.5
    qkv_sc = torch.tensor([0.9, 1.1, 1.05], device=dev)
    bwd_sc = torch.tensor([0.8, 2.0 ** 11, 1.2], device=dev)
    o, stats = a3._s15_cudnn_fp8_exec_fwd(q8, k8, v8, qkv_sc, sm, torch.bfloat16)
    a3._CUDNN_BWD_PLAN_CACHE.clear()
    ref = a3._s15_cudnn_fp8_exec_bwd(q8, k8, v8, o, do8, stats, qkv_sc, bwd_sc, sm, torch.bfloat16)
    (key, (_, ws_default, _)), = list(a3._CUDNN_BWD_PLAN_CACHE.items())
    n0 = len(g11s.g11_sdpa_bwd_plan_report())
    g11s.patch_walnut_h4k4_g11_sdpa_bwd_ws()
    try:
        out = a3._s15_cudnn_fp8_exec_bwd(q8, k8, v8, o, do8, stats, qkv_sc, bwd_sc, sm, torch.bfloat16)
        rep = [r for r in g11s.g11_sdpa_bwd_plan_report()[n0:] if r["builder"] == "attention_3d"]
        assert len(rep) == 1 and rep[0]["default_ws"] == ws_default
        assert rep[0]["knob_applied"] and rep[0]["plan_ws"] <= ws_default
        for a_, b_ in zip(out, ref):
            assert torch.equal(a_, b_), "STAGES=2 knob must be bit-identical to the default bprop plan"
        out2 = a3._s15_cudnn_fp8_exec_bwd(q8, k8, v8, o, do8, stats, qkv_sc, bwd_sc, sm, torch.bfloat16)
        assert all(torch.equal(a_, b_) for a_, b_ in zip(out2, ref))
        # forward plans are untouched
        o2, st2 = a3._s15_cudnn_fp8_exec_fwd(q8, k8, v8, qkv_sc, sm, torch.bfloat16)
        assert torch.equal(o2, o) and torch.equal(st2, stats)
    finally:
        g11s.unpatch_walnut_h4k4_g11_sdpa_bwd_ws()
    assert not hasattr(a3._cudnn_compile_first_valid_plan, "_g11_orig")


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("shape", [(1, 8200, 2824), (2, 1032, 360)])
def test_sdpa_bwd_small_workspace_bit_identical_fp8_trunk_probe(shape) -> None:
    """The dense-trunk stack's FP8 SDPA (the production 400M path) through its public autograd entry point."""
    from gb300_speedup_lab.fp8_trunk import cudnn_fp8_sdpa_probe as pr

    dev = torch.device("cuda")
    if not pr.is_cudnn_fp8_sdpa_available(dev):
        pytest.skip("cuDNN FP8 SDPA unavailable")
    B, Lq, Lkv = shape
    g = torch.Generator(device=dev).manual_seed(3)
    mk = lambda L: (torch.randn(B, L, 16, 128, device=dev, generator=g) * 0.5).to(torch.bfloat16).transpose(1, 2)  # noqa: E731
    q, k, v = mk(Lq), mk(Lkv), mk(Lkv)
    dout = (torch.randn(B, Lq, 16, 128, device=dev, generator=g) * 0.1).to(torch.bfloat16).transpose(1, 2)

    def run():
        qq, kk, vv = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
        y = pr.cudnn_fp8_sdpa(qq, kk, vv)
        y.backward(dout)
        return y.detach(), qq.grad, kk.grad, vv.grad

    pr.clear_cudnn_fp8_sdpa_cache()
    refs = [run() for _ in range(3)]
    n0 = len(g11s.g11_sdpa_bwd_plan_report())
    g11s.patch_walnut_h4k4_g11_sdpa_bwd_ws()
    try:
        outs = [run() for _ in range(3)]
        rep = [r for r in g11s.g11_sdpa_bwd_plan_report()[n0:] if r["builder"] == "fp8_trunk_probe"]
        assert len(rep) >= 1 and all(r["knob_applied"] and r["plan_ws"] <= r["default_ws"] for r in rep), rep
        out, ref = outs[0], refs[0]
        assert torch.equal(out[0], ref[0]), "forward untouched"
        # dK / dV: bit-identical to the default plan
        assert torch.equal(out[2], ref[2]) and torch.equal(out[3], ref[3])
        # dQ: the knob plan is run-to-run DETERMINISTIC; the default plan's dQ (FP32 atomic accumulation in its 64x
        # larger workspace) is not, and the knob result sits inside the default's own replay noise
        assert all(torch.equal(o[1], out[1]) for o in outs[1:]), "STAGES=2 dQ must be deterministic"
        # (production shape measured: default replay 1.3e-5 rel, knob-vs-default 1.8e-5 rel, ~4e-5 of elements differ)
        a32, b32 = out[1].float(), ref[1].float()
        assert _rel(a32, b32) < 5e-5, _rel(a32, b32)
        mx = float(b32.abs().max())
        ulp_max = 2.0 ** (int(torch.tensor(mx).log2().floor()) - 7)  # one BF16 ulp at the tensor's largest magnitude
        assert float((a32 - b32).abs().max()) <= 2.0 * ulp_max
        assert int((a32 != b32).sum()) <= max(64, out[1].numel() // 1000)
    finally:
        g11s.unpatch_walnut_h4k4_g11_sdpa_bwd_ws()
    assert not hasattr(pr._compile_first_valid_plan, "_g11_orig")


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_sdpa_patch_refcount() -> None:
    from second_opt.vos import attention_3d as a3

    o_c = a3._cudnn_compile_first_valid_plan
    r = g11s.patch_walnut_h4k4_g11_sdpa_bwd_ws()
    assert r["refs"] == 1 and "attention_3d" in r["builders"] and "fp8_trunk_probe" in r["builders"]
    g11s.patch_walnut_h4k4_g11_sdpa_bwd_ws()
    assert g11s.unpatch_walnut_h4k4_g11_sdpa_bwd_ws() == 1
    assert getattr(a3._cudnn_compile_first_valid_plan, "_g11_orig", None) is o_c
    assert g11s.unpatch_walnut_h4k4_g11_sdpa_bwd_ws() == 0
    assert a3._cudnn_compile_first_valid_plan is o_c
    assert g11s.unpatch_walnut_h4k4_g11_sdpa_bwd_ws() == 0


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_sdpa_patch_buried_passthrough() -> None:
    from second_opt.vos import attention_3d as a3

    o_c = a3._cudnn_compile_first_valid_plan
    g11s.patch_walnut_h4k4_g11_sdpa_bwd_ws()
    ours = a3._cudnn_compile_first_valid_plan

    def foreign(handle, ops):
        return ours(handle, ops)

    a3._cudnn_compile_first_valid_plan = foreign
    try:
        assert g11s.unpatch_walnut_h4k4_g11_sdpa_bwd_ws() == 0
        assert a3._cudnn_compile_first_valid_plan is foreign and "attention_3d" in g11s._STATE["orig"]
        dev = torch.device("cuda")
        q8, k8, v8, do8 = _sdpa_inputs(1, 777, 333, dev)
        sm = 128 ** -0.5
        qkv_sc = torch.ones(3, device=dev)
        bwd_sc = torch.tensor([1.0, 2.0 ** 11, 1.0], device=dev)
        o, stats = a3._s15_cudnn_fp8_exec_fwd(q8, k8, v8, qkv_sc, sm, torch.bfloat16)
        a3._CUDNN_BWD_PLAN_CACHE.clear()
        n0 = len(g11s.g11_sdpa_bwd_plan_report())
        a3._s15_cudnn_fp8_exec_bwd(q8, k8, v8, o, do8, stats, qkv_sc, bwd_sc, sm, torch.bfloat16)
        assert len(g11s.g11_sdpa_bwd_plan_report()) == n0, "buried + refs 0: pure pass-through"
        g11s.patch_walnut_h4k4_g11_sdpa_bwd_ws()  # re-activates in place
        assert a3._cudnn_compile_first_valid_plan is foreign
        a3._s15_cudnn_fp8_exec_bwd(q8, k8, v8, o, do8, stats, qkv_sc, bwd_sc, sm, torch.bfloat16)
        rep = g11s.g11_sdpa_bwd_plan_report()[n0:]
        assert len(rep) == 1 and rep[0]["knob_applied"]
        g11s.unpatch_walnut_h4k4_g11_sdpa_bwd_ws()
    finally:
        a3._cudnn_compile_first_valid_plan = ours
        g11s.patch_walnut_h4k4_g11_sdpa_bwd_ws()
        g11s.unpatch_walnut_h4k4_g11_sdpa_bwd_ws()
    assert a3._cudnn_compile_first_valid_plan is o_c and "attention_3d" not in g11s._STATE["orig"]
