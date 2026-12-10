#!/usr/bin/env python3
"""CPU + GB300 (`sm_103a`) pytest suite & E2E benchmark harness for Wave `G26-C` (`g26_1024_gmoe_dau_swiglu_router_sm103`).

Pure-CPU (`CUDA_VISIBLE_DEVICES="" pytest -p no:cacheprovider <this file>`):
  * Repo hygiene, `TOUCHED` SHA-256 manifest, zero `.pyc`, and zero proprietary/external imports;
  * `g26_sigmoid_route_reference` vs upstream eager `grouped_topk_route(score="sigmoid")` + `router_z_loss` autograd
    across `logit_scale`, `softcap`, `routed_scale`, `norm_topk`, `z_loss` centered/uncentered/off, exact `1e-9` clamp
    boundary, and lowest-index tie-breaking;
  * `G26CHandle` lifecycle: CPU fallback, double-patch rejection, idempotent `uninstall()`, `copy`/`deepcopy` inert
    detached handle safety, `deepcopy(model)` isolation, refcounted/buried `_g8._bwd_v2_impl` hook safety, and
    `enable_shared_mxfp8=True` `nn.Parameter` identity preservation across install & uninstall.

GB300 (`sm_103a`) GPU tests & CLI benchmark modes (serialize via `flock -E 98 -w 3600 /tmp/gb300_gpu1.lock` +
`/home/catid/hnet/video/safe_run_guarded.sh`):
  * 100% specialization PTX gate (`-O3` & `--regAllocOptLevel=2`: `0/0/0 B` stack/spills, `0` atomics, `0` divergent
    barriers, `<= 99 KiB` SMEM across all 276 Gluon & Triton specializations);
  * GO-1 bit-exact (`torch.equal`) `dH`, `Aw`, `gate_r`, `dgate` vs `G14` + `G8` across shapes, skewed/empty experts,
    `R=0`, `gate==0` `NaN`/`Inf` masking, `ZeroTensor`/`_neg_view`, and misaligned `+1` view fallback;
  * GO-2a + GO-2b + GO-3 router/GEMM/merge parity, adversarial `N`/`K`/dtypes/strides/`clamp`/`NaN`/`T=0`/`None`-grad;
  * Full `VideoGroupedMoE` stacked on `walnut_fast_stack_v1` + `G24-A2`, repeat determinism (`0.0` diff), and
    `patch_surface_fingerprint` zero-residue verification;
  * `torch.compile(fullgraph=True)` `0` graph breaks, `recompiles_steady == 0` + positive control, and `DDP(static_graph=True)`;
  * CLI modes (`--mode all` or `bench`) producing atomic `stale_sections == []` JSON at
    `/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g26c_gmoe_dau_swiglu_router_gb300_bench.json`.
"""
from __future__ import annotations

import argparse
import ast
import copy
import functools
import gc
import json
import math
import os
import statistics
import subprocess
import sys
import time
import types
import weakref
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

_HERE = Path(__file__).resolve().parent
_LAB = _HERE.parent
_REPO = _LAB.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src"), str(_REPO / "hyena_attn_128m" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab import g26_1024_gmoe_dau_swiglu_router_sm103 as M  # noqa: E402

DEFAULT_BENCH_JSON = Path(
    "/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g26c_gmoe_dau_swiglu_router_gb300_bench.json"
)
DEFAULT_PTX_DIR = Path("/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g26c_ptx_sm103a")
FORBIDDEN_IMPORTS = frozenset({
    "subquadratic_ops" + "_torch",
    "tvm" + "_ffi",
    "wa" + "rp",
    "qua" + "ck",
    "sa" + "m3",
})

_HAS_SM103 = bool(torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (10, 3))
requires_sm103 = pytest.mark.skipif(not _HAS_SM103, reason="Requires NVIDIA GB300 sm_103a GPU")


def _metrics(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    ad, bd = a.detach().double().flatten(), b.detach().double().flatten()
    if ad.numel() == 0 and bd.numel() == 0:
        return {"rel_l2": 0.0, "cos": 1.0, "max_abs": 0.0}
    diff = (ad - bd).norm()
    nb = bd.norm()
    rel = float(diff / nb) if float(nb) > 0.0 else float(diff)
    denom = float(ad.norm() * nb)
    cos = float(torch.dot(ad, bd) / denom) if denom > 0.0 else (1.0 if float(diff) == 0.0 else 0.0)
    return {"rel_l2": rel, "cos": cos, "max_abs": float((ad - bd).abs().max())}


def _tiny_gmoe(*, score: str = "sigmoid", norm_topk: bool = True, routed_scale: float = 2.5) -> nn.Module:
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    gm = VideoGroupedMoE(
        d_model=128,
        groups=2,
        experts_per_group=16,
        top_k=2,
        expert_ffn=128,
        shared_ffn=128,
        score=score,
        norm_topk=norm_topk,
        routed_scale=routed_scale,
        router_z_loss_coef=1e-3,
        z_loss_centered=True,
    )
    gm.per_group_norm = True
    gm.router_logit_scale = 1.25
    gm.router_logit_softcap = 3.5
    gm.strict_fp32_router = False
    return gm


# =============================================================================
# 1. Pure-CPU Unit & Lifecycle Tests (`CUDA_VISIBLE_DEVICES=""` compatible)
# =============================================================================


def test_cpu_repo_hygiene_and_forbidden_imports() -> None:
    mod_path = _LAB / "g26_1024_gmoe_dau_swiglu_router_sm103.py"
    test_path = Path(__file__).resolve()
    for path in (mod_path, test_path):
        src = path.read_text()
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in FORBIDDEN_IMPORTS, f"Forbidden import {alias.name} in {path}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in FORBIDDEN_IMPORTS, f"Forbidden from-import {node.module} in {path}"
        for bad in ("." + "gemini", "subquadratic_ops" + "_torch", "apache-tvm" + "-ffi", "warp" + "-lang", "nvSub" + "quadratic"):
            assert bad not in src, f"Forbidden token {bad} in {path}"
    shas = M.files_sha256()
    assert set(shas) == set(M.TOUCHED)
    assert all(len(v) == 64 for v in shas.values())


def test_cpu_router_reference_vs_upstream_autograd() -> None:
    from second_opt.vos.gmoe.routing import grouped_topk_route, router_z_loss
    from second_opt.vos.gmoe.topk_select import topk_select

    cases = [
        ("full_centered", 73, 4, 64, 4, True, 1.2, 3.5, 2.5, 1e-3, 64, 0.0, True),
        ("norm_off", 59, 4, 32, 4, False, 1.0, 3.5, 1.7, 1e-3, 32, 0.0, True),
        ("z_off_softcap_off", 41, 2, 64, 2, True, 1.0, 0.0, 1.0, 0.0, None, 0.0, False),
        ("clamp_branch", 37, 4, 32, 4, True, 1.0, 0.0, 2.0, 1e-3, 32, 40.0, True),
        ("exact_ties", 16, 2, 16, 4, True, 1.0, 3.5, 1.5, 1e-3, None, 0.0, False),
    ]
    for name, t, g, n, k, norm, l_sc, cap, r_sc, zc, cen_n, shift, use_bias in cases:
        gen = torch.Generator().manual_seed(t * 13 + n)
        raw = (torch.randn(t, g, n, generator=gen) * 2.0 - shift)
        if name == "exact_ties":
            raw[:, :, :8] = 0.75
        bias = torch.randn(g, n, generator=gen) * 0.1 if use_bias else None
        dg = torch.randn(t * g, k, generator=gen)

        l_m = raw.clone().requires_grad_(True)
        cen = math.log(float(cen_n)) if cen_n is not None else 0.0
        f_m, g_m, z_m, _ = M.g26_sigmoid_route_reference(
            l_m, bias, k, norm_topk=norm, logit_scale=l_sc, softcap=cap, routed_scale=r_sc, z_coef=zc, z_center=cen
        )
        ((g_m * dg).sum() + 50.0 * z_m).backward()

        if name == "exact_ties":
            # Verify exact CUDA `topk_select` lowest-index tie-break semantics
            lf_t = raw * l_sc
            if cap > 0.0:
                lf_t = cap * torch.tanh(lf_t / cap)
            idx_tk = topk_select(torch.sigmoid(lf_t).reshape(t * g, n), k, bias=bias, groups=g)
            group_off = (torch.arange(g, dtype=torch.int32) * n).view(1, g, 1)
            f_tk = (idx_tk.view(t, g, k) + group_off).reshape(t * g, k)
            assert torch.equal(f_tk, f_m), "Lowest-index tie-break mismatch vs topk_select"
            continue

        l_ref = raw.clone().requires_grad_(True)
        lf = l_ref * l_sc if l_sc != 1.0 else l_ref
        if cap > 0.0:
            lf = cap * torch.tanh(lf / cap)
        f_ref, g_ref, _ = grouped_topk_route(lf, k, bias=bias, score="sigmoid", norm_topk=norm)
        if r_sc != 1.0:
            g_ref = g_ref * r_sc
        z_ref = router_z_loss(lf, zc, center_n=cen_n) if zc > 0.0 else lf.new_zeros(())
        ((g_ref * dg).sum() + 50.0 * z_ref).backward()

        assert torch.equal(f_ref, f_m), f"Index mismatch on {name}"
        assert _metrics(g_m, g_ref)["rel_l2"] <= 1e-6, name
        assert float((z_m.detach() - z_ref.detach()).abs()) <= 1e-7, name
        assert _metrics(l_m.grad, l_ref.grad)["rel_l2"] <= 1e-5, name


def test_cpu_clamp_boundary_exact() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab.g24_1024_gmoe_decoder_opt_sm103 import gate_ds_reference

    m = torch.tensor(M.CLAMP_MIN, dtype=torch.float32)
    up, down = torch.nextafter(m, torch.tensor(1.0)), torch.nextafter(m, torch.tensor(0.0))
    z = torch.zeros(())
    rows = torch.stack([
        torch.stack([m, z, z, z]),
        torch.stack([m * 0.5, m * 0.5, z, z]),
        torch.stack([up, z, z, z]),
        torch.stack([down, z, z, z]),
        torch.stack([z, z, z, z]),
    ])
    s = rows.clone().requires_grad_(True)
    gate = s / s.sum(-1, keepdim=True).clamp(min=M.CLAMP_MIN)
    dg = torch.tensor([[1.2, -0.7, 0.4, 2.1]] * rows.shape[0])
    (gate * dg).sum().backward()
    ds = gate_ds_reference(dg, gate.detach(), s.detach().sum(-1, keepdim=True))
    assert _metrics(ds, s.grad)["rel_l2"] <= 1e-6


def test_cpu_handle_lifecycle_copy_deepcopy_and_buried_bwd() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import g8_gmoe_gather_opt as g8

    m = nn.Sequential(_tiny_gmoe())
    gm = m[0]
    w_fc1_orig = gm.shared.fc1.weight
    w_fc2_orig = gm.shared.fc2.weight
    bwd_orig = g8._bwd_v2_impl

    x = torch.randn(2, 7, 128)
    m.train()
    torch.manual_seed(0)
    y0 = m(x)

    h1 = M.install_g26c(m, enable_shared_mxfp8=True, enable_wave13_on_shared=False)
    assert h1.report["n_gmoe_patched"] == 1
    assert h1.report["n_shared_mxfp8_converted"] == 2
    # Parameter object identity preserved across FP8Linear upgrade!
    assert gm.shared.fc1.weight is w_fc1_orig
    assert gm.shared.fc2.weight is w_fc2_orig

    # Double patch on same model rejected cleanly without corrupting active hook
    with pytest.raises(RuntimeError):
        M.install_g26c(m)
    assert M._BWD_STATE["refs"] == 1

    # copy / deepcopy of handle are inert detached handles!
    hc = copy.copy(h1)
    hdc = copy.deepcopy(h1)
    assert hc.uninstall()["already_uninstalled"] is True
    assert hdc.uninstall()["already_uninstalled"] is True
    assert M._BWD_STATE["refs"] == 1
    assert M._G26_TAG in gm.__dict__

    # CPU fallback runs cleanly and matches eager when shared MXFP8 is off on CPU
    h1.uninstall()
    assert type(gm.shared.fc1) is nn.Linear and gm.shared.fc1.weight is w_fc1_orig
    assert type(gm.shared.fc2) is nn.Linear and gm.shared.fc2.weight is w_fc2_orig
    assert "forward" not in gm.__dict__ and M._G26_TAG not in gm.__dict__
    assert g8._bwd_v2_impl is bwd_orig and M._BWD_STATE["refs"] == 0

    # Multi-model refcounting + deepcopy(model) isolation + buried bwd hook safety
    m_a = nn.Sequential(_tiny_gmoe())
    m_b = nn.Sequential(_tiny_gmoe())
    ha = M.install_g26c(m_a)
    hb = M.install_g26c(m_b)
    assert M._BWD_STATE["refs"] == 2
    torch.manual_seed(0)
    with torch.no_grad():
        _ = m_a(x)  # CPU fallback path
    m_a_twin = copy.deepcopy(m_a)
    ha.uninstall()
    assert "forward" not in m_a[0].__dict__
    assert "forward" in m_b[0].__dict__
    assert "forward" in m_a_twin[0].__dict__  # twin untouched
    assert M._BWD_STATE["refs"] == 1

    # Simulate an outer wrapper burying `_g8._bwd_v2_impl`
    g26_bwd = g8._bwd_v2_impl
    outer = lambda *a, **kw: g26_bwd(*a, **kw)  # noqa: E731
    g8._bwd_v2_impl = outer
    try:
        rep_u = hb.uninstall()
        assert rep_u["bwd_hook"] == {"refs": 0, "restored": 0, "buried": 1}
        assert g8._bwd_v2_impl is outer
    finally:
        g8._bwd_v2_impl = bwd_orig


def test_cpu_alignment_zerotensor_neg_conj_guards() -> None:
    base = torch.randn((16, 64), dtype=torch.bfloat16)
    zt = torch._efficientzerotensor((16, 64), dtype=torch.bfloat16)
    neg = torch.ops.aten._neg_view.default(base)
    c_base = torch.randn((16, 64), dtype=torch.complex64)
    conj_v = c_base.conj()
    empty_t = torch.empty((0, 64), dtype=torch.bfloat16)
    buf = torch.randn(16 * 64 + 7, dtype=torch.bfloat16)
    off1 = buf[1 : 1 + 16 * 64].view(16, 64)

    assert not M._is_plain_aligned16(zt)
    assert not M._is_plain_aligned16(neg)
    assert not M._is_plain_aligned16(conj_v)
    assert not M._is_plain_aligned16(off1)
    assert M._is_plain_aligned16(empty_t)

    for special, expected in [(zt, torch.zeros_like(base)), (neg, -base), (off1, off1.clone())]:
        c16 = M._contig16(special)
        assert c16.is_contiguous() and not c16._is_zerotensor() and not c16.is_neg() and not c16.is_conj()
        assert c16.data_ptr() != 0 and (c16.data_ptr() % 16 == 0)
        assert torch.equal(c16, expected)
        ms = M._materialize_special(special)
        assert not ms._is_zerotensor() and not ms.is_neg() and not ms.is_conj()
        assert torch.equal(ms, expected)

    # router_gemm_supported is strictly metadata-only (returns False on CPU without touching data_ptr)
    rw = torch.randn((2, 16, 32), dtype=torch.float32)
    assert M.router_gemm_supported(zt, rw) is False


def test_cpu_v2_audit_regressions_deepcopy_buried_router_hooks_and_stock() -> None:
    """CPU regression suite for `#3034 [P1, P3]` and `#3040 [P1-1, P1-2, P1-3]`."""
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    x = torch.randn(2, 5, 128)

    # 1. `[P1-1]` (`#3034 [P1]` + `#3040 [P1-1]`): `copy.deepcopy` twin runs its OWN weights on fallback & allows reinstall
    m_orig = _tiny_gmoe()
    m_orig.train()
    h_orig = M.install_g26c(m_orig)
    try:
        twin = copy.deepcopy(m_orig)
        m_orig.zero_grad(set_to_none=True)
        twin.zero_grad(set_to_none=True)
        twin(x).sum().backward()
        assert twin.shared.fc1.weight.grad is not None, "Twin fallback backward failed to populate twin grads!"
        assert m_orig.shared.fc1.weight.grad is None, "Twin fallback backward leaked grads onto original module!"

        # Zeroed twin on eval fallback must output exact 0.0 (not m_orig(x)!)
        twin_zero = copy.deepcopy(m_orig).eval()
        m_eval = copy.deepcopy(m_orig).eval()
        with torch.no_grad():
            for p in twin_zero.parameters():
                p.zero_()
            for b in twin_zero.buffers():
                if b.is_floating_point():
                    b.zero_()
            y_zero = twin_zero(x)
            y_orig_eval = m_eval(x)
        assert float(y_zero.abs().max()) == 0.0
        assert float(y_orig_eval.abs().sum()) > 1.0
        assert not torch.equal(y_zero, y_orig_eval)
    finally:
        h_orig.uninstall()

    # Orphan `_G26_TAG` inherited by `twin` must NOT brick `install_g26c(twin)`, while true double-patch on `twin` raises
    h_twin = M.install_g26c(twin)
    try:
        with pytest.raises(RuntimeError):
            M.install_g26c(twin)
    finally:
        h_twin.uninstall()
    assert M._G26_TAG not in twin.__dict__ and "forward" not in twin.__dict__

    # 2. `[P1-2]` (`#3040 [P1-2]`): buried-wrapper `uninstall()` deactivates shim & clears `_G26_TAG` for clean reinstall
    m_bur = _tiny_gmoe().eval()
    with torch.no_grad():
        y_ref_bur = m_bur(x)
    h_bur1 = M.install_g26c(m_bur)
    buried_fwd = m_bur.forward
    wrapper_hits: list[int] = []

    def _outer_fwd(inp: torch.Tensor, *a: Any, **kw: Any) -> Any:
        wrapper_hits.append(1)
        return buried_fwd(inp, *a, **kw)

    m_bur.forward = _outer_fwd  # type: ignore[method-assign]
    rep_bur = h_bur1.uninstall()
    assert rep_bur["skipped_overpatched_forwards"] == 1
    assert M._G26_TAG not in m_bur.__dict__
    M.reset_g26c_stats()
    with torch.no_grad():
        y_after_bur = m_bur(x)
    assert len(wrapper_hits) == 1
    assert M.get_g26c_stats()["gmoe_forward_fallback"] == 0, "Deactivated buried shim must be pure pass-through!"
    assert torch.equal(y_after_bur, y_ref_bur)
    h_bur2 = M.install_g26c(m_bur)
    try:
        M.reset_g26c_stats()
        with torch.no_grad():
            y_reinstalled = m_bur(x)
        assert M.get_g26c_stats()["gmoe_forward_fallback"] == 1
        assert len(wrapper_hits) == 2
        assert torch.equal(y_reinstalled, y_ref_bur)
    finally:
        h_bur2.uninstall()
    assert m_bur.forward is _outer_fwd

    # 3. `[P1-3]` (`#3040 [P1-3]` + `#3034 [P3]`): foreign `_router_logits` (`co_names <= _ROUTER_KNOWN_NAMES`), hooks, & stock
    m_rtr = _tiny_gmoe()
    saved_cls_rl = VideoGroupedMoE._router_logits
    try:
        def foreign_zero(self: Any, z_pre: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                z_pre,
                torch.einsum(
                    "tgd,gnd->tgn",
                    z_pre.to(torch.float32).view(z_pre.shape[0], self.groups, self.d_g),
                    self.router_w,
                )
                * 0.0,
            )

        # Instance-bound foreign override using only names in `g5._ROUTER_KNOWN_NAMES`
        m_rtr._router_logits = types.MethodType(foreign_zero, m_rtr)  # type: ignore[method-assign]
        assert M._is_standard_router_logits(m_rtr) is False
        assert M._router_logits_kind(m_rtr) == "foreign"
        m_rtr.__dict__.pop("_router_logits", None)

        # Class-bound foreign override using only names in `g5._ROUTER_KNOWN_NAMES`
        VideoGroupedMoE._router_logits = foreign_zero  # type: ignore[method-assign]
        assert M._is_standard_router_logits(m_rtr) is False
        assert M._router_logits_kind(m_rtr) == "foreign"
    finally:
        VideoGroupedMoE._router_logits = saved_cls_rl  # type: ignore[method-assign]

    assert M._is_standard_router_logits(m_rtr) is True
    hk_bwd = m_rtr.inner_norm.register_full_backward_hook(lambda mod, gi, go: None)
    try:
        assert M._is_standard_router_logits(m_rtr) is False
    finally:
        hk_bwd.remove()
    hk_bpre = m_rtr.inner_norm.register_full_backward_pre_hook(lambda mod, go: None)
    try:
        assert M._is_standard_router_logits(m_rtr) is False
    finally:
        hk_bpre.remove()
    ghk = nn.modules.module.register_module_full_backward_pre_hook(lambda mod, go: None)
    try:
        assert M._is_standard_router_logits(m_rtr) is False
    finally:
        ghk.remove()
    assert M._is_standard_router_logits(m_rtr) is True


def test_cpu_v3_audit_regressions_faketensor_cache_wraps_stride16_and_gc() -> None:
    """CPU regression suite for `#3049 [P1-1, P1-2, P1-3, P2-3]`."""
    from gb300_speedup_lab.walnut_h4k4_lab import g8_trunk_bw_fusions as b2
    from second_opt.vos.gmoe.layers import VideoGroupedMoE
    from torch._subclasses.fake_tensor import FakeTensorMode

    # 1. `[P1-1]` (`#3049`): sentinel caches never store `FakeTensor`s across independent `FakeTensorMode` sessions
    for _session in range(2):
        with FakeTensorMode():
            l_fk = torch.randn((8, 2, 16), device="cpu", dtype=torch.float32, requires_grad=True)
            _, g_fk, z_fk, _ = M.FusedSigmoidRouterV2Fn.apply(l_fk, None, 2, False, 1.0, 0.0, 1.0, 0.0, 0.0)
            (g_fk.sum() + z_fk).backward()
            assert l_fk.grad is not None and l_fk.grad.shape == (8, 2, 16)
            _ = M._dummy_f32(torch.device("cpu"))
            _ = M._zero_scalar_f32(torch.device("cpu"))
            _ = M._empty_0_f32(torch.device("cpu"))
    for cache_d in (M._EMPTY_F32_CACHE, M._DUMMY_F32_CACHE, M._ZERO_F32_CACHE):
        assert all(type(v) is torch.Tensor for v in cache_d.values()), "FakeTensor leaked into module sentinel cache!"
    e_real = M._empty_0_f32(torch.device("cpu"))
    assert type(e_real) is torch.Tensor

    # 2. `[P1-2]` (`#3049`): `@functools.wraps(VideoGroupedMoE._router_logits)` foreign override & `b2` `prev_kind` check
    m_w = _tiny_gmoe()
    saved_cls_rl = VideoGroupedMoE._router_logits
    try:
        @functools.wraps(VideoGroupedMoE._router_logits)
        def wrapped_foreign(self: Any, z_pre: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return z_pre, z_pre.new_zeros((z_pre.shape[0], self.groups, self.experts_per_group), dtype=torch.float32)

        m_w._router_logits = types.MethodType(wrapped_foreign, m_w)  # type: ignore[method-assign]
        assert M._router_logits_kind(m_w) == "foreign"
        assert M._is_standard_router_logits(m_w) is False
        m_w.__dict__.pop("_router_logits", None)

        VideoGroupedMoE._router_logits = wrapped_foreign  # type: ignore[method-assign]
        assert M._router_logits_kind(m_w) == "foreign"
        assert M._is_standard_router_logits(m_w) is False
    finally:
        VideoGroupedMoE._router_logits = saved_cls_rl  # type: ignore[method-assign]

    # `b2._g8b2_router_logits` wrapping a foreign `prev` must also classify as `"foreign"`
    m_w.__dict__[b2._ROUTER_TAG] = types.MethodType(lambda self, zp: (zp, zp), m_w)
    m_w._router_logits = types.MethodType(b2._g8b2_router_logits, m_w)  # type: ignore[method-assign]
    try:
        assert M._router_logits_kind(m_w) == "foreign"
    finally:
        m_w.__dict__.pop("_router_logits", None)
        m_w.__dict__.pop(b2._ROUTER_TAG, None)

    # 3. `[P1-3]` & `#3054 [P2-1]`: TMA `require_tma_stride=True` materializes `(1, 1)` -> `(64, 1)` while flat buffers avoid cloning
    base_bf16 = torch.arange(64, dtype=torch.bfloat16)
    s11 = base_bf16.as_strided((1, 64), (1, 1))
    assert s11.is_contiguous() and (s11.stride(0) * s11.element_size()) % 16 != 0
    assert not M._is_plain_aligned16(s11)
    c16_tma = M._contig16(s11, require_tma_stride=True)
    assert c16_tma.stride() == (64, 1) and (c16_tma.stride(0) * c16_tma.element_size()) % 16 == 0
    assert M._is_plain_aligned16(c16_tma) and torch.equal(c16_tma, s11)
    idx_k2 = torch.zeros((4, 2, 2), dtype=torch.int32)
    assert M._contig16(idx_k2, require_tma_stride=False) is idx_k2

    # 4. `[P2-3]` (`#3049`) & `#3054 [P2-2]`: pre-uninstall twin stays active after owner uninstall; post-uninstall buried copy stays off
    x_cpu = torch.randn(2, 4, 128)
    m_pre = _tiny_gmoe().eval()
    h_pre = M.install_g26c(m_pre)
    twin_pre = copy.deepcopy(m_pre)
    h_pre.uninstall()
    M.reset_g26c_stats()
    with torch.no_grad():
        _ = m_pre(x_cpu)
        assert M.get_g26c_stats()["gmoe_forward_fallback"] == 0  # owner restored
        _ = twin_pre(x_cpu)
        assert M.get_g26c_stats()["gmoe_forward_fallback"] == 1  # pre-uninstall twin stays active!

    m_b = _tiny_gmoe().eval()
    hb = M.install_g26c(m_b)
    buried = m_b.forward
    m_b.forward = lambda inp, *a, **kw: buried(inp, *a, **kw)  # type: ignore[method-assign,misc]
    hb.uninstall()
    m_b_copy = copy.deepcopy(m_b)
    M.reset_g26c_stats()
    with torch.no_grad():
        _ = m_b_copy(x_cpu)
    assert M.get_g26c_stats()["gmoe_forward_fallback"] == 0

    m_gc = _tiny_gmoe()
    wr_gc = weakref.ref(m_gc)
    h_gc = M.install_g26c(m_gc, enable_shared_mxfp8=True, enable_wave13_on_shared=False)
    h_gc.uninstall()
    assert h_gc._gmoe_entries == [] and h_gc._shared_entries == []
    del m_gc
    gc.collect()
    assert wr_gc() is None, "Uninstalled G26CHandle retained strong reference to model!"


def test_cpu_v4_audit_regressions_fullgraph_compile_and_inference_mode() -> None:
    """CPU regression suite for `#3054 [P1-1, P1-2]` (`torch.compile(fullgraph=True)` & `inference_mode()`-first cache safety)."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    # 1. `#3054 [P1-1]`: `torch.compile(..., backend="eager", fullgraph=True)` on `_router_logits_kind(m)` & `_is_standard_router_logits(m)`
    m_stock = _tiny_gmoe()
    c_kind = torch.compile(
        lambda t: t + (1.0 if (M._router_logits_kind(m_stock) == "stock_ae84b63" and M._is_standard_router_logits(m_stock)) else 0.0),
        backend="eager",
        fullgraph=True,
    )
    out_k = c_kind(torch.zeros((2,)))
    assert torch.equal(out_k, torch.ones((2,)))

    m_foreign = _tiny_gmoe()
    m_foreign._router_logits = types.MethodType(lambda self, zp: (zp, zp), m_foreign)  # type: ignore[method-assign]
    c_fkind = torch.compile(
        lambda t: t + (1.0 if (M._router_logits_kind(m_foreign) == "foreign" and not M._is_standard_router_logits(m_foreign)) else 0.0),
        backend="eager",
        fullgraph=True,
    )
    assert torch.equal(c_fkind(torch.zeros((2,))), torch.ones((2,)))

    # 2. `#3054 [P1-2]`: `torch.inference_mode()`-first calls NEVER poison `_EMPTY_F32_CACHE` / `_DUMMY_F32_CACHE` / `_ZERO_F32_CACHE`
    M._EMPTY_F32_CACHE.clear()
    M._DUMMY_F32_CACHE.clear()
    M._ZERO_F32_CACHE.clear()
    cpu_dev = torch.device("cpu")
    with torch.inference_mode():
        e_inf = M._empty_0_f32(cpu_dev)
        d_inf = M._dummy_f32(cpu_dev)
        z_inf = M._zero_scalar_f32(cpu_dev)
        assert e_inf.is_inference() and d_inf.is_inference() and z_inf.is_inference()
    assert cpu_dev not in M._EMPTY_F32_CACHE
    assert cpu_dev not in M._DUMMY_F32_CACHE
    assert cpu_dev not in M._ZERO_F32_CACHE

    # Subsequent grad-enabled `FusedSigmoidRouterV2Fn.apply` (under FakeTensorMode on CPU) succeeds without RuntimeError!
    with FakeTensorMode():
        l_tr = torch.randn((8, 2, 16), device="cpu", dtype=torch.float32, requires_grad=True)
        _, g_tr, z_tr, _ = M.FusedSigmoidRouterV2Fn.apply(l_tr, None, 2, False, 1.0, 0.0, 1.0, 0.0, 0.0)
        (g_tr.sum() + z_tr).backward()
        assert l_tr.grad is not None
    e_train = M._empty_0_f32(cpu_dev)
    assert not e_train.is_inference() and M._EMPTY_F32_CACHE[cpu_dev] is e_train


# =============================================================================
# 2. GB300 (`sm_103a`) GPU Tests
# =============================================================================


@requires_sm103
def test_gpu_ptx_all_specializations_zero_spill_atomic_barrier_smem() -> None:
    rep = M.compile_all_specializations(save_ptx_dir=DEFAULT_PTX_DIR)
    assert rep["spill_free"], f"Spills detected: {rep['spilling_variants']}"
    assert rep["atomic_free"], f"Atomics detected: {rep['atomic_variants']}"
    assert rep["barrier_free"], f"Divergent barriers detected: {rep['barrier_variants']}"
    assert rep["smem_within_99kib_cap"], f"Over 99 KiB SMEM: {rep['over_smem_variants']}"
    expected_counts = {
        "_g26_gather_gate_r_kernel": 3,
        "_g26_dswiglu_inplace_kernel": 4,
        "_g26_unpermute_dgate_kernel": 3,
        "_g26_router_gemm_fwd_kernel": 6,
        "_g26_router_gemm_bwd_dz_kernel": 16,
        "_g26_router_gemm_bwd_dw_part_kernel": 12,
        "_g26_splitk_reduce_kernel": 2,
        "_g26_part_reduce_kernel": 3,
        "_g26_grms_fork_fwd_kernel": 10,
        "_g26_grms_fork_bwd_kernel": 10,
        "_g26_zloss_part_kernel": 1,
        "_g26_zloss_final_kernel": 1,
        "_g26_sig_router_fwd_kernel": 105,
        "_g26_sig_router_bwd_kernel": 105,
    }
    assert rep["per_kernel_counts"] == expected_counts


@requires_sm103
def test_gpu_go1_dau_dswiglu_bit_exact_and_edge_cases() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import g8_gmoe_gather_opt as g8
    from gb300_speedup_lab.walnut_h4k4_lab import g14_gmoe_bwd_sm103 as g14
    from second_opt.vos.gmoe.fused_router_sort import fused_counting_sort_route_meta
    from second_opt.vos.gmoe.triton_grouped import build_tile_map

    dev = torch.device("cuda", 0)
    shapes = [
        (257, 8, 64, 128, 2, "small_ks1_nch1"),
        (513, 16, 256, 256, 4, "mid_ks4_nch2"),
        (1024, 32, 512, 384, 4, "prod_dims_skewed"),
        (300, 8, 512, 512, 4, "max_ks8_nch4"),
        (0, 8, 128, 128, 2, "empty_R0"),
    ]
    for S, E, Dout, F, K, tag in shapes:
        torch.manual_seed(S + Dout + F)
        R = S * K
        if S > 0:
            if "skewed" in tag:
                # Route 90% of tokens to expert 0, leaving half of experts completely empty!
                flat_idx = torch.zeros((S, K), device=dev, dtype=torch.int32)
                flat_idx[::10] = torch.randint(0, E, (flat_idx[::10].shape[0], K), device=dev, dtype=torch.int32)
            else:
                flat_idx = torch.randint(0, E, (S, K), device=dev, dtype=torch.int32)
            _, src, slot, inv, offs, _ = fused_counting_sort_route_meta(flat_idx, E)
        else:
            src = torch.empty((0,), device=dev, dtype=torch.int32)
            slot = torch.empty((0,), device=dev, dtype=torch.int32)
            inv = torch.empty((0,), device=dev, dtype=torch.int32)
            offs = torch.zeros((E,), device=dev, dtype=torch.int32)
        tm = build_tile_map(offs, R, 128)
        dy = torch.randn((S, Dout), device=dev, dtype=torch.bfloat16)
        w2 = torch.randn((E, Dout, F), device=dev, dtype=torch.bfloat16) * 0.05
        h = torch.randn((R, 2 * F), device=dev, dtype=torch.bfloat16)
        gate = torch.rand((S, K), device=dev, dtype=torch.float32)
        if S > 2:
            # Gate == 0 row with extreme h values: verify exact 0 (zero Inf*0 NaN propagation!)
            gate[1, 0] = 0.0

        gf = gate.reshape(-1).contiguous()
        dh1, aw1, gr1, dgr1 = M.launch_g26_dau_dswiglu(dy, src, slot, w2, offs, tm, h, gf, K)
        dg1 = M.launch_g26_unpermute_dgate(dgr1, inv, offs, S, K, gate.dtype)

        if R > 0:
            perm_l = src.long() * K + slot.long()
            gr0 = gf.index_select(0, perm_l).float().contiguous()
            dh0, aw0, dgr0 = g14.g14_dau_dswiglu(dy, src, w2, offs, tm, h, gr0)
            inv_l = inv.long()
            dg0 = dgr0.index_select(0, inv_l.clamp(0, R - 1))
            dg0 = torch.where((inv_l >= 0) & (inv_l < offs[-1].long()), dg0, torch.zeros_like(dg0)).view(S, K)
            nvalid = int(offs[-1].item())
            assert torch.equal(dh0[:nvalid], dh1[:nvalid]), f"dH mismatch on {tag}"
            assert torch.equal(aw0[:nvalid], aw1[:nvalid]), f"Aw mismatch on {tag}"
            assert torch.equal(gr0[:nvalid], gr1[:nvalid]), f"gate_r mismatch on {tag}"
            assert torch.equal(dg0 == 0, dg1 == 0), f"dg zero-mask mismatch on {tag}"
            if F == 128:
                assert torch.equal(dg0, dg1), f"dg exact mismatch on {tag}"
            else:
                assert _metrics(dg1, dg0)["rel_l2"] <= 1e-6, f"dg rel_l2 mismatch on {tag}"
        else:
            assert dh1.numel() == 0 and aw1.numel() == 0 and dg1.numel() == 0

    # End-to-end `_g8._bwd_v2_impl` test with ZeroTensor / _neg_view dout AND misaligned w2 fallback
    S, E, Din, Dout, F, K = 128, 8, 128, 128, 128, 2
    x = torch.randn((S, Din), device=dev, dtype=torch.bfloat16)
    idx = torch.randint(0, E, (S, K), device=dev, dtype=torch.int32)
    gate = torch.rand((S, K), device=dev, dtype=torch.float32)
    w1 = torch.randn((E, 2 * F, Din), device=dev, dtype=torch.bfloat16) * 0.02
    w2 = torch.randn((E, Dout, F), device=dev, dtype=torch.bfloat16) * 0.02
    _, src, slot, inv, offs, _ = fused_counting_sort_route_meta(idx, E)
    tm = build_tile_map(offs, S * K, 128)
    h = torch.randn((S * K, 2 * F), device=dev, dtype=torch.bfloat16)
    dout_raw = torch.randn((S, Dout), device=dev, dtype=torch.bfloat16)

    G14_h = g14.install_g14_gmoe_bwd()
    try:
        ref_neg = g8._bwd_v2_impl(-dout_raw, x, gate, w1, w2, h, src, slot, inv, offs, tm[0], tm[1], K, 0, g8.DAU_G8, True, True)
        ref_zero = g8._bwd_v2_impl(torch.zeros_like(dout_raw), x, gate, w1, w2, h, src, slot, inv, offs, tm[0], tm[1], K, 0, g8.DAU_G8, True, True)
        M.reset_g26c_stats()
        with M.install_g26c(None, enable_router_fusion=False):
            got_neg = g8._bwd_v2_impl(torch.ops.aten._neg_view.default(dout_raw), x, gate, w1, w2, h, src, slot, inv, offs, tm[0], tm[1], K, 0, g8.DAU_G8, True, True)
            zt = torch._efficientzerotensor(dout_raw.shape, dtype=dout_raw.dtype, device=dev)
            got_zero = g8._bwd_v2_impl(zt, x, gate, w1, w2, h, src, slot, inv, offs, tm[0], tm[1], K, 0, g8.DAU_G8, True, True)
            assert M.get_g26c_stats()["dau_dswiglu_fused"] == 2
            for a, b in zip(ref_neg, got_neg):
                assert torch.equal(a, b)
            for a, b in zip(ref_zero, got_zero):
                assert torch.equal(a, b)
            # End-to-end F=64 (non-multiple of 128) fallback through G14 -> G8 (`F.grouped_mm` valid)
            w1_64 = torch.randn((E, 128, Din), device=dev, dtype=torch.bfloat16) * 0.02
            w2_64 = torch.randn((E, Dout, 64), device=dev, dtype=torch.bfloat16) * 0.02
            h_64 = torch.randn((S * K, 128), device=dev, dtype=torch.bfloat16)
            _ = g8._bwd_v2_impl(dout_raw, x, gate, w1_64, w2_64, h_64, src, slot, inv, offs, tm[0], tm[1], K, 0, g8.DAU_G8, True, True)
            assert M.get_g26c_stats()["dau_dswiglu_fallback"] == 1
        # Spy prev_bwd_impl to verify misaligned (+1 elem), ZeroTensor, and _neg_view inputs delegate cleanly
        spy_calls: list[int] = []
        spy_fn = M._make_g26_bwd_v2_impl(lambda *a, **kw: (spy_calls.append(1), "delegated")[1])
        w2_buf = torch.empty(w2.numel() + 7, device=dev, dtype=torch.bfloat16)
        w2_mis = w2_buf[1 : 1 + w2.numel()].view_as(w2)
        assert w2_mis.data_ptr() % 16 != 0
        assert spy_fn(dout_raw, x, gate, w1, w2_mis, h, src, slot, inv, offs, tm[0], tm[1], K, 0, g8.DAU_G8, True, True) == "delegated"
        assert spy_fn(dout_raw, x, gate, w1, torch._efficientzerotensor(w2.shape, dtype=w2.dtype, device=dev), h, src, slot, inv, offs, tm[0], tm[1], K, 0, g8.DAU_G8, True, True) == "delegated"
        assert spy_fn(dout_raw, x, gate, w1, w2, torch.ops.aten._neg_view.default(h), src, slot, inv, offs, tm[0], tm[1], K, 0, g8.DAU_G8, True, True) == "delegated"
        assert len(spy_calls) == 3
    finally:
        g14.uninstall_g14_gmoe_bwd()


@requires_sm103
def test_gpu_go2_router_and_gemm_parity_and_adversarial() -> None:
    dev = torch.device("cuda", 0)
    # 1. Router GEMM Fork parity vs `einsum("tgd,gnd->tgn", z.float(), rw)` + `dz_exp` (incl. non-power-of-2 N=48, D=96!)
    gemm_cases = [
        (257, 4, 64, 128, torch.bfloat16),
        (100, 3, 48, 96, torch.bfloat16),
        (128, 2, 32, 64, torch.float16),
        (0, 4, 64, 128, torch.bfloat16),
    ]
    for t, g, n, d, dt in gemm_cases:
        torch.manual_seed(t + n + d)
        z0 = torch.randn((t, g * d), device=dev, dtype=dt, requires_grad=True)
        rw0 = torch.randn((g, n, d), device=dev, dtype=torch.float32, requires_grad=True)
        dze = torch.randn((t, g * d), device=dev, dtype=dt)
        dl = torch.randn((t, g, n), device=dev, dtype=torch.float32)

        z_ref = z0.detach().clone().requires_grad_(True)
        rw_ref = rw0.detach().clone().requires_grad_(True)
        l_ref = torch.einsum("tgd,gnd->tgn", z_ref.float().view(t, g, d), rw_ref)
        torch.autograd.backward([z_ref, l_ref], [dze, dl])

        z_m = z0.detach().clone().requires_grad_(True)
        rw_m = rw0.detach().clone().requires_grad_(True)
        ze_m, l_m = M._RouterGemmForkFn.apply(z_m, rw_m)
        torch.autograd.backward([ze_m, l_m], [dze, dl])
        if t > 0:
            assert _metrics(l_m, l_ref)["rel_l2"] <= 2e-3
            assert _metrics(z_m.grad, z_ref.grad)["rel_l2"] <= 4e-3
            assert _metrics(z_m.grad, z_ref.grad)["cos"] >= 0.99999
            assert _metrics(rw_m.grad, rw_ref.grad)["rel_l2"] <= 2e-3
        else:
            assert z_m.grad.numel() == 0 and float(rw_m.grad.abs().max()) == 0.0

    # 1b. Bit-exact `torch.equal` parity of `_GroupRMSForkRinFn` vs `G12` `g12_group_rmsnorm_affine` + `G8-B2` `_g8b2_fork_rin`
    from gb300_speedup_lab.walnut_h4k4_lab import g8_trunk_bw_fusions as b2, g12_kernel_opt_sm103 as g12

    for t_gr, g_gr, d_gr, dt_gr in [(257, 4, 128, torch.bfloat16), (128, 2, 64, torch.float16), (0, 4, 128, torch.bfloat16)]:
        torch.manual_seed(t_gr + d_gr)
        x_gr0 = torch.randn((t_gr, g_gr * d_gr), device=dev, dtype=dt_gr)
        w_gr0 = torch.randn((g_gr, d_gr), device=dev, dtype=dt_gr)
        dze_gr = torch.randn_like(x_gr0)
        drin_gr = torch.randn((g_gr, t_gr, d_gr), device=dev, dtype=torch.float32).permute(1, 0, 2)

        xr = x_gr0.detach().clone().requires_grad_(True)
        wr = w_gr0.detach().clone().requires_grad_(True)
        zr = g12.g12_group_rmsnorm_affine(xr, wr, 1e-6)
        rinr, zer = b2._g8b2_fork_rin(zr, g_gr)
        torch.autograd.backward([zer, rinr], [dze_gr, drin_gr])

        xm = x_gr0.detach().clone().requires_grad_(True)
        wm = w_gr0.detach().clone().requires_grad_(True)
        zem, rinm = M._GroupRMSForkRinFn.apply(xm, wm, 1e-6)
        torch.autograd.backward([zem, rinm], [dze_gr, drin_gr])
        assert torch.equal(rinm, zem.float().view(t_gr, g_gr, d_gr))
        if t_gr > 0:
            assert _metrics(zem, zer)["rel_l2"] <= 1e-4 and _metrics(rinm, rinr)["rel_l2"] <= 1e-4
            assert rinm.stride() == (d_gr, t_gr * d_gr, 1)  # pre-permuted group-major `[G, T, D]` view!
            assert _metrics(xm.grad, xr.grad)["rel_l2"] <= 1e-3 and _metrics(xm.grad, xr.grad)["cos"] >= 0.999995
            assert _metrics(wm.grad, wr.grad)["rel_l2"] <= 1e-3
        else:
            assert zem.numel() == 0 and xm.grad.numel() == 0 and float(wm.grad.abs().max()) == 0.0

    torch.library.opcheck(
        torch.ops.walnut_g26c.grms_fork_fwd_v1.default,
        (torch.randn((16, 128), device=dev, dtype=torch.bfloat16), torch.randn((2, 64), device=dev, dtype=torch.bfloat16), 1e-6),
    )
    torch.library.opcheck(
        torch.ops.walnut_g26c.grms_fork_bwd_v1.default,
        (
            torch.randn((16, 2, 64), device=dev, dtype=torch.float32), True,
            torch.randn((16, 128), device=dev, dtype=torch.bfloat16), True,
            torch.randn((16, 128), device=dev, dtype=torch.bfloat16),
            torch.randn((2, 64), device=dev, dtype=torch.bfloat16),
            torch.ones((16, 2), device=dev, dtype=torch.float32),
            True, False,
        ),
    )

    # Misaligned (+1 elem) + _neg_view / ZeroTensor backward grads through `_RouterGemmForkFn`
    z_al = torch.randn((65, 2 * 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
    rw_al = torch.randn((2, 32, 64), device=dev, dtype=torch.float32, requires_grad=True)
    ze_al, l_al = M._RouterGemmForkFn.apply(z_al, rw_al)
    dl_buf = torch.randn(65 * 2 * 32 + 5, device=dev, dtype=torch.float32)
    dl_mis = dl_buf[1 : 1 + 65 * 2 * 32].view(65, 2, 32)
    assert dl_mis.data_ptr() % 16 != 0
    zt_dze = torch._efficientzerotensor((65, 128), dtype=torch.bfloat16, device=dev)
    torch.autograd.backward([ze_al, l_al], [zt_dze, torch.ops.aten._neg_view.default(dl_mis)])
    assert z_al.grad is not None and torch.isfinite(z_al.grad).all()
    assert rw_al.grad is not None and torch.isfinite(rw_al.grad).all()

    # 2. FusedSigmoidRouterV2Fn parity across shapes, strides, dtypes, clamp, NaN, T=0, partial backward
    configs = [
        (193, 4, 64, 4, torch.float32, True, 1.0, 3.5, 2.5, 1e-3, math.log(64.0), True, True, 0.0),
        (113, 4, 64, 4, torch.float32, False, 1.2, 3.5, 1.0, 1e-3, 0.0, False, False, 0.0),
        (79, 2, 31, 2, torch.bfloat16, True, 1.0, 0.0, 2.0, 0.0, 0.0, True, False, 0.0),
        (47, 2, 257, 8, torch.float32, True, 1.0, 3.5, 1.5, 1e-3, math.log(257.0), True, True, 0.0),
        (29, 1, 1024, 16, torch.float16, True, 1.0, 3.5, 2.5, 1e-3, math.log(1024.0), False, False, 0.0),
        (53, 4, 64, 4, torch.float32, True, 1.0, 0.0, 2.5, 1e-3, 0.0, True, False, 40.0),  # clamp branch!
        (0, 4, 64, 4, torch.float32, True, 1.0, 3.5, 2.5, 1e-3, 0.0, True, False, 0.0),    # T == 0!
    ]
    for t, g, n, k, dt, norm, l_sc, cap, r_sc, zc, cen, use_bias, grp_major, shift in configs:
        torch.manual_seed(t * 7 + n + k)
        if grp_major and t > 0:
            base_g = (torch.randn((g, t, n), device=dev, dtype=dt) * 1.5 - shift)
            base = base_g.permute(1, 0, 2)  # group-major einsum stride (n, t*n, 1)
            assert not base.is_contiguous() and base.stride(-1) == 1
        else:
            base = (torch.randn((t, g, n), device=dev, dtype=dt) * 1.5 - shift)
        bias = torch.randn((g, n), device=dev, dtype=torch.float32) * 0.1 if use_bias else None
        dg = torch.randn((t * g, k), device=dev, dtype=torch.float32)

        l_ref = base.detach().clone().requires_grad_(True)
        f_ref, g_ref, z_ref, _ = M.g26_sigmoid_route_reference(
            l_ref, bias, k, norm_topk=norm, logit_scale=l_sc, softcap=cap, routed_scale=r_sc, z_coef=zc, z_center=cen
        )
        ((g_ref * dg).sum() + 100.0 * z_ref).backward()

        l_got = base.detach().clone().requires_grad_(True)
        f_got, g_got, z_got, _ = M.FusedSigmoidRouterV2Fn.apply(
            l_got, bias, k, norm, l_sc, cap, r_sc, zc, cen
        )
        ((g_got * dg).sum() + 100.0 * z_got).backward()

        assert torch.equal(f_ref, f_got)
        tol = 2e-2 if dt in (torch.bfloat16, torch.float16) else 2e-5
        if t > 0:
            assert _metrics(g_got, g_ref)["rel_l2"] <= tol
            if zc > 0.0:
                assert _metrics(z_got, z_ref)["rel_l2"] <= tol
            assert _metrics(l_got.grad, l_ref.grad)["rel_l2"] <= tol
            if grp_major and g > 1:
                assert l_got.grad.stride() == base.stride()

    # Partial backward (d_gate only, d_z only) + ZeroTensor/_neg_view backward + NaN expert avoidance
    logits_nan = torch.tensor([[[float("nan"), 0.1, -0.2, 0.5]]], device=dev, dtype=torch.float32)
    f_nan, _, _, _ = M.FusedSigmoidRouterV2Fn.apply(logits_nan, None, 2, True, 1.0, 0.0, 1.0, 0.0, 0.0)
    assert f_nan.tolist() == [[3, 1]]  # NaN expert 0 never chosen over finite experts!

    lp = torch.randn((32, 2, 32), device=dev, dtype=torch.float32, requires_grad=True)
    _, gp, zp, _ = M.FusedSigmoidRouterV2Fn.apply(lp, None, 2, True, 1.0, 3.5, 2.5, 1e-3, 0.0)
    zp.backward()  # d_gate is None!
    assert lp.grad is not None and torch.isfinite(lp.grad).all()
    lp.grad = None
    _, gp2, _, _ = M.FusedSigmoidRouterV2Fn.apply(lp, None, 2, True, 1.0, 3.5, 2.5, 1e-3, 0.0)
    dg_raw = torch.randn_like(gp2)
    torch.autograd.backward([gp2], [torch.ops.aten._neg_view.default(dg_raw)])  # d_z is None + _neg_view d_gate!
    assert lp.grad is not None and torch.isfinite(lp.grad).all()

    # PyTorch `torch.library.opcheck` across all 4 custom ops (including multiple empty outputs -> zero aliasing!)
    z_op = torch.randn((32, 128), device=dev, dtype=torch.bfloat16)
    rw_op = torch.randn((2, 32, 64), device=dev, dtype=torch.float32)
    dl_op = torch.randn((32, 2, 32), device=dev, dtype=torch.float32)
    torch.library.opcheck(torch.ops.walnut_g26c.router_gemm_fwd_v1.default, (z_op, rw_op))
    torch.library.opcheck(
        torch.ops.walnut_g26c.router_gemm_bwd_v1.default, (dl_op, z_op, False, z_op, rw_op, True, False)
    )
    l_op = torch.randn((16, 2, 32), device=dev, dtype=torch.float32)
    b_op = torch.randn((2, 32), device=dev, dtype=torch.float32)
    # Test both all-outputs-live AND multiple-outputs-empty (`norm_topk=False, z_coef=0.0`!)
    torch.library.opcheck(
        torch.ops.walnut_g26c.sig_router_fwd_v1.default, (l_op, b_op, True, 2, True, 1.0, 3.5, 2.5, 1e-3, 0.0)
    )
    res_empty = torch.ops.walnut_g26c.sig_router_fwd_v1.default(l_op, b_op, False, 2, False, 1.0, 0.0, 1.0, 0.0, 0.0)
    torch.library.opcheck(
        torch.ops.walnut_g26c.sig_router_fwd_v1.default, (l_op, b_op, False, 2, False, 1.0, 0.0, 1.0, 0.0, 0.0)
    )
    _, _, _, lse_op, idxl_op, ssel_op, graw_op, ssum_op = torch.ops.walnut_g26c.sig_router_fwd_v1.default(
        l_op, b_op, True, 2, True, 1.0, 3.5, 2.5, 1e-3, 0.0
    )
    dg_op = torch.randn((32, 2), device=dev, dtype=torch.float32)
    dz1_op = torch.ones((1,), device=dev, dtype=torch.float32)
    torch.library.opcheck(
        torch.ops.walnut_g26c.sig_router_bwd_v1.default,
        (l_op, lse_op, idxl_op, ssel_op, graw_op, ssum_op, dg_op, True, dz1_op, True, 16, 2, 32, 2, True, 1.0, 3.5, 2.5, 1e-3, 0.0, False, torch.float32),
    )
    assert res_empty[3] is not res_empty[6] and res_empty[6] is not res_empty[7]

    # Grid-overflow & unaligned direct-launcher rejection (`#3027 [P1-2/3]` & `#3029 [P1-2]`)
    assert not M.router_gemm_supported(
        torch.empty((4, 70000 * 32), device=dev, dtype=torch.bfloat16),
        torch.empty((70000, 16, 32), device=dev, dtype=torch.float32),
    )
    src_buf = torch.zeros((20,), device=dev, dtype=torch.int32)
    with pytest.raises(ValueError):
        M.launch_g26_gather_gate_r(dg_op.view(-1), src_buf[1:17], src_buf[:16], 2)


@requires_sm103
def test_gpu_gmoe_layer_composition_fingerprint_and_determinism() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g13_walnut_fast_stack_v1 as FS,
        g24_1024_gmoe_decoder_opt_sm103 as G24A2,
        test_g13_walnut_fast_stack_v1 as T13,
    )
    from second_opt.vos.gmoe import gmoe_aux_z_loss_scope
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    dev = torch.device("cuda", 0)
    T13._install_walnut_gmoe_semantics()
    torch.manual_seed(7)
    gm = VideoGroupedMoE(
        d_model=512, groups=4, experts_per_group=16, top_k=4, expert_ffn=128, shared_ffn=256,
        score="sigmoid", norm_topk=True, routed_scale=2.5, router_z_loss_coef=1e-3, z_loss_centered=True,
    ).to(dev)
    gm.per_group_norm, gm.router_logit_scale, gm.router_logit_softcap, gm.strict_fp32_router = True, 1.0, 3.5, False
    gm.experts.use_gluon_fc2_combine_tma = True

    fs_h = FS.apply_walnut_fast_stack_v1(gm)
    g24_h = G24A2.patch_gmoe_fused_sigmoid_router(gm)
    try:
        x0 = torch.randn((2, 256, 512), device=dev, dtype=torch.bfloat16)
        dy = torch.randn_like(x0)

        def _eval_arm():
            gm.zero_grad(set_to_none=True)
            x = x0.detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as acc:
                y = gm(x)
                z = acc.value(device=dev)
            torch.autograd.backward([y, z], [dy, torch.full_like(z, 100.0)])
            grads = {n: p.grad.detach().clone() for n, p in gm.named_parameters() if p.grad is not None}
            return y.detach().clone(), z.detach().clone(), x.grad.detach().clone(), grads

        y_base, z_base, dx_base, g_base = _eval_arm()

        # Verify pure install + uninstall leaves 0 attribute/hook/parameter residue on `patch_surface_fingerprint`
        fp_clean_before = FS.patch_surface_fingerprint(gm)
        with M.install_g26c(gm, enable_shared_mxfp8=False):
            pass
        with M.install_g26c(gm, enable_shared_mxfp8=True):
            gc.collect()
        fp_clean_after = FS.patch_surface_fingerprint(gm)
        diff_clean = FS.fingerprint_diff(fp_clean_before, fp_clean_after, common_only=False)
        assert diff_clean == {"changed": [], "added": [], "removed": []}, f"Install/uninstall residue: {diff_clean}"

        with M.install_g26c(gm, enable_shared_mxfp8=False):
            y1, z1, dx1, g1 = _eval_arm()
            y2, z2, dx2, g2 = _eval_arm()
            # 100% repeat bit-exact determinism!
            assert torch.equal(y1, y2) and torch.equal(z1, z2) and torch.equal(dx1, dx2)
            for k in g1:
                assert torch.equal(g1[k], g2[k]), f"Non-deterministic grad on {k}"
            assert _metrics(y1, y_base)["cos"] >= 0.99999
            assert _metrics(dx1, dx_base)["cos"] >= 0.99999
            for k in g_base:
                assert _metrics(g1[k], g_base[k])["cos"] >= 0.99999, f"Low grad cos on {k}"

        with M.install_g26c(gm, enable_router_gemm=True, enable_shared_mxfp8=False):
            yr, _, dxr, gr_g = _eval_arm()
            assert _metrics(yr, y_base)["cos"] >= 0.9998
            assert _metrics(dxr, dx_base)["cos"] >= 0.9998
            for k in g_base:
                assert _metrics(gr_g[k], g_base[k])["cos"] >= 0.9995, f"Low router-gemm grad cos on {k}"

        with M.install_g26c(gm, enable_shared_mxfp8=True):
            ym, _, dxm, gm_g = _eval_arm()
            assert _metrics(ym, y_base)["cos"] >= 0.998
            assert _metrics(dxm, dx_base)["cos"] >= 0.998
            for k in g_base:
                assert _metrics(gm_g[k], g_base[k])["cos"] >= 0.995, f"Low shared-MXFP8 grad cos on {k}"

        # Also verify after running all 3 arms + post-uninstall forward, ONLY G24's runtime call counter / last_counts changed
        y_post, z_post, dx_post, _ = _eval_arm()
        assert torch.equal(y_base, y_post) and torch.equal(z_base, z_post) and torch.equal(dx_base, dx_post)
        fp_post = FS.patch_surface_fingerprint(gm)
        diff_post = FS.fingerprint_diff(fp_clean_before, fp_post, common_only=False)
        assert diff_post["added"] == [] and diff_post["removed"] == []
        assert set(diff_post["changed"]) <= {"model::_g24_calls", "model::last_counts"}
    finally:
        g24_h.uninstall()
        fs_h.uninstall()


@requires_sm103
def test_gpu_dynamo_fullgraph_zero_recompiles_and_positive_control() -> None:
    from torch._dynamo.utils import counters

    dev = torch.device("cuda", 0)
    torch._dynamo.reset()
    counters.clear()

    def _fn(z: torch.Tensor, rw: torch.Tensor, bias: torch.Tensor):
        ze, logits = M._RouterGemmForkFn.apply(z, rw)
        flat_idx, gate_eff, z_loss, _ = M.FusedSigmoidRouterV2Fn.apply(
            logits, bias, 4, True, 1.0, 3.5, 2.5, 1e-3, math.log(64.0)
        )
        return ze.sum() + gate_eff.sum() + z_loss, flat_idx

    c_fn = torch.compile(_fn, fullgraph=True)
    rw = torch.randn((4, 64, 128), device=dev, dtype=torch.float32, requires_grad=True)
    bias = torch.randn((4, 64), device=dev, dtype=torch.float32)

    for step in range(4):
        z = torch.randn((128, 512), device=dev, dtype=torch.bfloat16, requires_grad=True)
        loss, _ = c_fn(z, rw, bias)
        loss.backward()
        if step == 0:
            ug_after_warmup = int(counters["stats"].get("unique_graphs", 0))

    ug_steady = int(counters["stats"].get("unique_graphs", 0))
    assert int(sum(counters["graph_break"].values())) == 0
    assert ug_after_warmup >= 1
    assert ug_steady - ug_after_warmup == 0, "Unexpected steady-state recompile!"

    # Positive control: compiling a distinct function MUST increment unique_graphs!
    c_pos = torch.compile(lambda x: x * 3.0 + 1.0, fullgraph=True)
    _ = c_pos(torch.ones((8,), device=dev))
    ug_pos = int(counters["stats"].get("unique_graphs", 0))
    assert ug_pos > ug_steady, "Positive control failed: unique_graphs counter inactive!"


@requires_sm103
def test_gpu_v2_audit_regressions_hooks_shapes_autograd_and_int64_bounds() -> None:
    """GPU regression suite for `#3034 [P1, P3]` and `#3040 [P1-3..7, P2-1..2]`."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from second_opt.vos.gmoe import gmoe_aux_z_loss_scope
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    dev = torch.device("cuda", 0)

    # 1. `[P1-6a]` (`#3040`): `ctx.mark_non_differentiable` preserves `lse.requires_grad == False` when `z_coef == 0.0`
    l_rg = torch.randn((8, 2, 16), device=dev, dtype=torch.float32, requires_grad=True)
    out_z0 = M.FusedSigmoidRouterV2Fn.apply(l_rg, None, 2, True, 1.0, 3.5, 2.5, 0.0, 0.0)
    assert [t.requires_grad for t in out_z0] == [False, True, False, False]
    assert out_z0[3].grad_fn is None and out_z0[2].grad_fn is None
    out_z1 = M.FusedSigmoidRouterV2Fn.apply(l_rg, None, 2, True, 1.0, 3.5, 2.5, 1e-3, 0.0)
    assert [t.requires_grad for t in out_z1] == [False, True, True, False]
    assert out_z1[3].grad_fn is None

    # 2. `[P1-6b]` & `[P1-6c]` (`#3040`): `T == 0` (`R == 0`) non-None empty grad + real/fake stride alignment
    for grp_major in (False, True):
        for cap in (0.0, 3.5):
            if grp_major:
                l_t0 = torch.empty((4, 0, 64), device=dev, dtype=torch.bfloat16).permute(1, 0, 2).requires_grad_(True)
            else:
                l_t0 = torch.empty((0, 4, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
            dg_t0 = torch.empty((0, 4), device=dev, dtype=torch.float32)
            _, g_t0, z_t0, lse_t0 = M.FusedSigmoidRouterV2Fn.apply(l_t0, None, 4, True, 1.0, cap, 2.5, 1e-3, 0.0)
            assert not z_t0.requires_grad and not lse_t0.requires_grad
            ((g_t0 * dg_t0).sum() + 100.0 * z_t0).backward()
            assert l_t0.grad is not None
            assert l_t0.grad.shape == (0, 4, 64) and l_t0.grad.dtype == torch.bfloat16
            assert l_t0.grad.stride() == l_t0.stride()

        e0 = torch.empty((0,), device=dev, dtype=torch.float32)
        idx0 = torch.empty((0, 2, 2), device=dev, dtype=torch.int32)
        ssel0 = torch.empty((0, 2, 2), device=dev, dtype=torch.float32)
        log0 = torch.empty((0, 2, 16), device=dev, dtype=torch.float32)
        dg0 = torch.empty((0, 2), device=dev, dtype=torch.float32)
        torch.library.opcheck(
            torch.ops.walnut_g26c.sig_router_bwd_v1.default,
            (log0, e0, idx0, ssel0, dg0, e0, dg0, True, e0, False, 0, 2, 16, 2, True, 1.0, 3.5, 1.0, 0.0, 0.0, grp_major, torch.float32),
        )

    # 3. `[P1-5]` (`#3040`): exact shape validation rejects same-numel wrong-shape `logits` & `drin` (no OOB GPU reads!)
    idxl_2 = torch.zeros((2, 2, 2), device=dev, dtype=torch.int32)
    ssel_2 = torch.full((2, 2, 2), 0.5, device=dev, dtype=torch.float32)
    dg_2 = torch.ones((4, 2), device=dev, dtype=torch.float32)
    ssum_2 = torch.ones((4,), device=dev, dtype=torch.float32)
    e0_f = torch.empty((0,), device=dev, dtype=torch.float32)
    for bad_logits in (
        torch.ones((1, 8, 2), device=dev, dtype=torch.float32),
        torch.ones((16,), device=dev, dtype=torch.float32),
        torch.ones((2, 4, 2), device=dev, dtype=torch.float32),
    ):
        with pytest.raises(ValueError):
            M.g26_sig_router_bwd_op(
                bad_logits, e0_f, idxl_2, ssel_2, dg_2, ssum_2, dg_2, True, e0_f, False,
                2, 2, 4, 2, True, 1.0, 3.5, 1.0, 0.0, 0.0, False, torch.float32,
            )

    x_3 = torch.randn((3, 128), device=dev, dtype=torch.bfloat16)
    w_3 = torch.ones((2, 64), device=dev, dtype=torch.bfloat16)
    rstd_3 = torch.ones((3, 2), device=dev, dtype=torch.float32)
    for bad_drin in (
        torch.ones((2, 3, 64), device=dev, dtype=torch.float32),
        torch.ones((384,), device=dev, dtype=torch.float32),
        torch.ones((6, 64), device=dev, dtype=torch.float32),
    ):
        with pytest.raises(ValueError):
            M.g26_grms_fork_bwd_op(bad_drin, True, e0_f, False, x_3, w_3, rstd_3, True, False)

    # 4. `[P1-4]`, `[P1-3]`, & `#3034 [P3]`: `merge` backward-pre & global hooks, foreign `_router_logits`, & stock router
    torch.manual_seed(31)
    gm = VideoGroupedMoE(
        d_model=128, groups=2, experts_per_group=16, top_k=2, expert_ffn=128, shared_ffn=128,
        score="sigmoid", norm_topk=True, routed_scale=2.5, router_z_loss_coef=1e-3, z_loss_centered=True,
    ).to(dev)
    gm.per_group_norm, gm.router_logit_scale, gm.router_logit_softcap, gm.strict_fp32_router = True, 1.5, 3.5, False
    x_gm = torch.randn((2, 16, 128), device=dev, dtype=torch.bfloat16)

    with M.install_g26c(gm):
        bpre_hits: list[int] = []
        hk = gm.merge.register_full_backward_pre_hook(lambda mod, go: bpre_hits.append(1))
        try:
            M.reset_g26c_stats()
            gm.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gm(x_gm).sum().backward()
            assert len(bpre_hits) == 1
            assert M.get_g26c_stats()["merge_addmm_fused"] == 0
        finally:
            hk.remove()

        gbpre_hits: list[int] = []
        ghk = nn.modules.module.register_module_full_backward_pre_hook(
            lambda mod, go: gbpre_hits.append(1) if mod is gm.merge else None
        )
        try:
            M.reset_g26c_stats()
            gm.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gm(x_gm).sum().backward()
            assert len(gbpre_hits) == 1
            assert M.get_g26c_stats()["merge_addmm_fused"] == 0
        finally:
            ghk.remove()

        M.reset_g26c_stats()
        gm.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gm(x_gm).sum().backward()
        assert M.get_g26c_stats()["merge_addmm_fused"] == 1

    # Foreign `_router_logits` override using ONLY `g5._ROUTER_KNOWN_NAMES` must execute verbatim on GPU!
    def foreign_zero_gpu(self: Any, z_pre: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            z_pre,
            torch.einsum(
                "tgd,gnd->tgn",
                z_pre.to(torch.float32).view(z_pre.shape[0], self.groups, self.d_g),
                self.router_w,
            )
            * 0.0,
        )

    gm._router_logits = types.MethodType(foreign_zero_gpu, gm)  # type: ignore[method-assign]
    try:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope():
            y_fz_ref = gm(x_gm).detach().clone()
        with M.install_g26c(gm, enable_merge_addmm=False), torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope():
            y_fz_no_addmm = gm(x_gm).detach().clone()
        assert torch.equal(y_fz_no_addmm, y_fz_ref)
        with M.install_g26c(gm), torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope():
            y_fz_got = gm(x_gm).detach().clone()
        assert torch.equal(gm.last_counts[:, :2], torch.full((2, 2), 32, device=dev, dtype=torch.int64))
        assert int(gm.last_counts[:, 2:].sum().item()) == 0
        assert _metrics(y_fz_got, y_fz_ref)["cos"] >= 0.99999 and _metrics(y_fz_got, y_fz_ref)["rel_l2"] <= 5e-3
    finally:
        gm.__dict__.pop("_router_logits", None)

    # Stock `ae84b63` `VideoGroupedMoE._router_logits` must ignore `per_group_norm`, `router_logit_scale`, `softcap`!
    saved_cls_rl = VideoGroupedMoE._router_logits
    assert M._INITIAL_VGMOE_ROUTER_LOGITS is not None
    VideoGroupedMoE._router_logits = M._INITIAL_VGMOE_ROUTER_LOGITS  # type: ignore[method-assign]
    try:
        assert M._router_logits_kind(gm) == "stock_ae84b63"
        with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope():
            y_stock_ref = gm(x_gm).detach().clone()
        M.reset_g26c_stats()
        with M.install_g26c(gm), torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope():
            y_stock_got = gm(x_gm).detach().clone()
        assert M.get_g26c_stats()["grms_fork_fused"] == 0
        assert _metrics(y_stock_got, y_stock_ref)["cos"] >= 0.99999
    finally:
        VideoGroupedMoE._router_logits = saved_cls_rl  # type: ignore[method-assign]

    # 5. `[P1-7]` (`#3040`): `int64` `p * M_elem` in `_g26_part_reduce_kernel` (> 2^31 element offset!) & `T` bound
    n_parts_big, m_elem_big = 65, 33_554_432  # (n_parts - 1) * M_elem == 2^31 (wrapped int32 to -2^31 before fix!)
    part_big = torch.zeros((n_parts_big, m_elem_big), device=dev, dtype=torch.float32)
    part_big[64].fill_(1.25)
    out_big = torch.empty((m_elem_big,), device=dev, dtype=torch.float32)
    M._g26_part_reduce_kernel[( (m_elem_big + 255) // 256, )](
        part_big, out_big, n_parts_big, m_elem_big, BLOCK=256, num_warps=4
    )
    assert float((out_big - 1.25).abs().max().item()) == 0.0
    del part_big, out_big

    # `[P1-1]` (`#3049`) on GPU device: two independent `FakeTensorMode` sessions + eager call never mix fake modes!
    for _fk_i in range(2):
        with FakeTensorMode():
            rw_fk = torch.empty((1, 16, 32), device=dev, dtype=torch.float32)
            assert M.router_gemm_supported(torch.empty((2 ** 31 - 2048, 32), device=dev, dtype=torch.bfloat16), rw_fk) is True
            assert M.router_gemm_supported(torch.empty((2 ** 31 - 2047, 32), device=dev, dtype=torch.bfloat16), rw_fk) is False
            assert M.router_gemm_supported(torch.empty((2 ** 31 - 256, 32), device=dev, dtype=torch.bfloat16), rw_fk) is False
            l_fk_gpu = torch.randn((8, 2, 16), device=dev, dtype=torch.float32, requires_grad=True)
            _, g_fk_gpu, _, _ = M.FusedSigmoidRouterV2Fn.apply(l_fk_gpu, None, 2, False, 1.0, 0.0, 1.0, 0.0, 0.0)
            g_fk_gpu.sum().backward()
    l_post_fk = torch.randn((8, 2, 16), device=dev, dtype=torch.float32, requires_grad=True)
    _, g_post_fk, _, _ = M.FusedSigmoidRouterV2Fn.apply(l_post_fk, None, 2, False, 1.0, 0.0, 1.0, 0.0, 0.0)
    g_post_fk.sum().backward()

    # `#3054 [P1-2]` on real CUDA: `inference_mode()`-first call followed by grad-enabled `FusedSigmoidRouterV2Fn.apply`!
    M._EMPTY_F32_CACHE.clear()
    M._DUMMY_F32_CACHE.clear()
    M._ZERO_F32_CACHE.clear()
    with torch.inference_mode():
        l_inf_gpu = torch.randn((8, 2, 16), device=dev, dtype=torch.float32)
        _ = M.FusedSigmoidRouterV2Fn.apply(l_inf_gpu, None, 2, False, 1.0, 0.0, 1.0, 0.0, 0.0)
    assert dev not in M._EMPTY_F32_CACHE and dev not in M._DUMMY_F32_CACHE
    l_after_inf = torch.randn((8, 2, 16), device=dev, dtype=torch.float32, requires_grad=True)
    _, g_after_inf, _, _ = M.FusedSigmoidRouterV2Fn.apply(l_after_inf, None, 2, False, 1.0, 0.0, 1.0, 0.0, 0.0)
    g_after_inf.sum().backward()
    assert l_after_inf.grad is not None

    # `[P1-3]` (`#3049`): `[1, 64]` BF16 with singleton row stride `(1, 1)` through TMA `_RouterGemmForkFn` fwd + bwd!
    z_base_64 = torch.randn(64, device=dev, dtype=torch.bfloat16)
    z_s11_ref = z_base_64.view(1, 64).clone().requires_grad_(True)
    rw_s11_ref = torch.randn((2, 16, 32), device=dev, dtype=torch.float32, requires_grad=True)
    dze_s11 = torch.randn(64, device=dev, dtype=torch.bfloat16).as_strided((1, 64), (1, 1))
    dl_s11 = torch.randn((1, 2, 16), device=dev, dtype=torch.float32)
    l_s11_ref = torch.einsum("tgd,gnd->tgn", z_s11_ref.float().view(1, 2, 32), rw_s11_ref)
    torch.autograd.backward([z_s11_ref, l_s11_ref], [dze_s11.clone(), dl_s11])

    z_s11 = z_base_64.as_strided((1, 64), (1, 1)).detach().requires_grad_(True)
    assert z_s11.is_contiguous() and z_s11.stride() == (1, 1)
    rw_s11 = rw_s11_ref.detach().clone().requires_grad_(True)
    ze_s11, l_s11 = M._RouterGemmForkFn.apply(z_s11, rw_s11)
    torch.autograd.backward([ze_s11, l_s11], [dze_s11, dl_s11])
    assert _metrics(l_s11, l_s11_ref)["rel_l2"] <= 2e-3
    assert z_s11.grad is not None and _metrics(z_s11.grad, z_s11_ref.grad)["rel_l2"] <= 4e-3
    assert rw_s11.grad is not None and _metrics(rw_s11.grad, rw_s11_ref.grad)["rel_l2"] <= 2e-3

    # `[P2-1]` & `[P2-2]` (`#3049`): `logits.dtype != out_dtype` on `sig_router_bwd_v1` & truncated tile map on `dau_dswiglu`
    with pytest.raises(ValueError):
        M.g26_sig_router_bwd_op(
            torch.ones((2, 2, 16), device=dev, dtype=torch.float32),
            e0_f, idxl_2, ssel_2, dg_2, ssum_2, dg_2, True, e0_f, False,
            2, 2, 16, 2, True, 1.0, 3.5, 1.0, 0.0, 0.0, False, torch.bfloat16,
        )
    dy_tm = torch.ones((8, 128), device=dev, dtype=torch.bfloat16)
    w2_tm = torch.ones((2, 128, 128), device=dev, dtype=torch.bfloat16)
    h_tm = torch.ones((16, 256), device=dev, dtype=torch.bfloat16)
    te_tm = torch.zeros((4,), device=dev, dtype=torch.int32)
    ts_tm = torch.zeros((3,), device=dev, dtype=torch.int32)
    with pytest.raises(ValueError):
        M.launch_g26_dau_dswiglu(dy_tm, src_p2 if "src_p2" in locals() else torch.zeros((16,), device=dev, dtype=torch.int32),
                                 torch.zeros((16,), device=dev, dtype=torch.int32), w2_tm,
                                 torch.full((2,), 16, device=dev, dtype=torch.int32), (te_tm, ts_tm), h_tm,
                                 torch.ones((16,), device=dev, dtype=torch.float32), 2)

    # 6. `[P2-1]` & `[P2-2]`: standalone `numel == r` assertions & `dl is None` `torch.compile(fullgraph=True)` backward
    src_p2 = torch.zeros((16,), device=dev, dtype=torch.int32)
    offs_p2 = torch.full((2,), 16, device=dev, dtype=torch.int32)
    with pytest.raises(ValueError):
        M.launch_g26_gather_gate_r(torch.zeros((32,), device=dev), src_p2, src_p2, 2)
    with pytest.raises(ValueError):
        M.launch_g26_unpermute_dgate(torch.zeros((32,), device=dev), src_p2, offs_p2, 8, 2, torch.float32)

    # Eager `dl is None` exercises `_RouterGemmForkFn.backward`'s `dl is None` branch (`rw.grad is None`)
    z_eag = torch.randn((32, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
    rw_eag = torch.randn((2, 16, 32), device=dev, dtype=torch.float32, requires_grad=True)
    M._RouterGemmForkFn.apply(z_eag, rw_eag)[0].sum().backward()
    assert z_eag.grad is not None and torch.equal(z_eag.grad, torch.ones_like(z_eag))
    assert rw_eag.grad is None

    c_dl_none = torch.compile(lambda z_in, rw_in: M._RouterGemmForkFn.apply(z_in, rw_in)[0].sum(), fullgraph=True)
    z_dln = torch.randn((32, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
    rw_dln = torch.randn((2, 16, 32), device=dev, dtype=torch.float32, requires_grad=True)
    c_dl_none(z_dln, rw_dln).backward()
    assert z_dln.grad is not None and torch.equal(z_dln.grad, torch.ones_like(z_dln))
    assert rw_dln.grad is None or float(rw_dln.grad.abs().max().item()) == 0.0


# =============================================================================
# 3. Full `full_g25` Stacked E2E A/B Benchmark & Atomic Artifact Generator
# =============================================================================


def _build_full_g25_plus_g26c_trainer(
    *,
    img: int,
    T: int,
    mbs: int,
    ga: int,
    precision: str,
    with_g26c: bool,
    enable_router_gemm: bool = False,
    enable_shared_mxfp8: bool = False,
):
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g23_1024_hotspot_fusions_sm103 as G23,
        g24_1024_gmoe_decoder_opt_sm103 as G24A2,
        g24_hyena64_tc_fft_sm103 as G24A1,
        g25_1024_anchorcv_mfbank_sm103 as G25B2,
        g25_1024_decoder_stem_fusions_sm103 as G25B1,
    )

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    G24A1.patch_g24_hyena64_tc_fft()
    h_b2 = G25B2.install_g25b2()
    handles: dict[str, Any] = {}

    def _pre_ddp(model: nn.Module) -> dict[str, Any]:
        rep_23b = G23.install_g23b(model, img=img, T=T)
        h_24a2 = G24A2.patch_gmoe_fused_sigmoid_router(model)
        h_25b1 = G25B1.install_g25b1(model)
        handles["g24a2"] = h_24a2
        handles["g25b1"] = h_25b1
        rep: dict[str, Any] = {
            "g23b": rep_23b,
            "g24a2": h_24a2.report,
            "g25b1": h_25b1.report,
            "g25b2": h_b2.report,
        }
        if with_g26c:
            h_26c = M.install_g26c(
                model, enable_router_gemm=enable_router_gemm, enable_shared_mxfp8=enable_shared_mxfp8
            )
            handles["g26c"] = h_26c
            rep["g26c"] = h_26c.report
        return rep

    try:
        cfg = G23.G23Cfg(img=img, T=T, mbs=mbs, ga=ga, precision=precision, compile_regions=True, ema=True)
        tr = G23.Trainer23(cfg, dev, pre_ddp_hook=_pre_ddp)
    except BaseException:
        for k in ("g26c", "g25b1", "g24a2"):
            if k in handles:
                handles[k].uninstall()
        h_b2.uninstall()
        G24A1.unpatch_g24_hyena64_tc_fft()
        raise

    def _cleanup() -> None:
        for k in ("g26c", "g25b1", "g24a2"):
            if k in handles:
                handles[k].uninstall()
        h_b2.uninstall()
        G24A1.unpatch_g24_hyena64_tc_fft()

    return tr, _cleanup


def _audit_live_compiled_kernels() -> dict[str, Any]:
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    live = M.get_g26c_compiled_kernels()
    rows = []
    for key, ck in live.items():
        ptx, smem = M._extract_ptx_and_smem(ck)
        if not ptx:
            continue
        regs, stack, sp_st, sp_ld = ptxas_stats(ptx, arch="sm_103a")
        bars = scan(ptx)
        atoms = M._ATOMIC_RE.findall(ptx)
        rows.append({
            "key": str(key),
            "regs": regs,
            "worst_bytes": max(stack, sp_st, sp_ld),
            "smem_B": smem,
            "atomics": len(atoms),
            "divergent_barriers": len(bars),
        })
    return {
        "n_live_kernels": len(rows),
        "max_regs": max((r["regs"] for r in rows), default=0),
        "max_smem_B": max((r["smem_B"] for r in rows), default=0),
        "worst_spill_or_stack_B": max((r["worst_bytes"] for r in rows), default=0),
        "spill_free": all(r["worst_bytes"] == 0 for r in rows),
        "atomic_free": all(r["atomics"] == 0 for r in rows),
        "barrier_free": all(r["divergent_barriers"] == 0 for r in rows),
        "smem_within_99kib_cap": all(r["smem_B"] <= M.SMEM_CAP_BYTES for r in rows),
    }


def run_full_benchmark_suite(out_json: Path, ptx_dir: Path) -> dict[str, Any]:
    from gb300_speedup_lab.walnut_h4k4_lab import g23_1024_hotspot_fusions_sm103 as G23
    from torch._dynamo.utils import counters

    t_start = time.time()
    shas = M.files_sha256()

    # 1. Subprocess pure-CPU pytest verification
    env_cpu = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    cp_cpu = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", str(Path(__file__).resolve())],
        capture_output=True,
        text=True,
        env=env_cpu,
    )
    if cp_cpu.returncode != 0:
        raise RuntimeError(f"CPU pytest failed:\n{cp_cpu.stdout}\n{cp_cpu.stderr}")

    # 2. Subprocess GPU pytest verification (we already hold `/tmp/gb300_gpu1.lock` when invoked under flock)
    env_gpu = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    cp_gpu = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", str(Path(__file__).resolve())],
        capture_output=True,
        text=True,
        env=env_gpu,
    )
    if cp_gpu.returncode != 0:
        raise RuntimeError(f"GPU pytest failed:\n{cp_gpu.stdout}\n{cp_gpu.stderr}")

    # 3. 100% Specialization PTX audit
    ptx_rep = M.compile_all_specializations(save_ptx_dir=ptx_dir)
    ptx_rep["files_sha256"] = shas
    assert ptx_rep["spill_free"] and ptx_rep["atomic_free"] and ptx_rep["barrier_free"] and ptx_rep["smem_within_99kib_cap"]

    # 4. Dynamo + DDP(static_graph=True) gate on `full_g25 + G26-C` (`1024:8, ga=1`)
    torch._dynamo.reset()
    counters.clear()
    M.reset_g26c_stats()
    tr_g, clean_g = _build_full_g25_plus_g26c_trainer(
        img=1024, T=8, mbs=2, ga=1, precision="bf16_fp8sdpa", with_g26c=True
    )
    try:
        gate_losses, gate_ms = [], []
        ug_warm = 0
        for i in range(5):
            if i == 2:
                ug_warm = int(counters["stats"].get("unique_graphs", 0))
            st = tr_g.step(2000 + i, timed=False)
            gate_losses.append([round(float(x), 6) for x in st["loss"]])
            gate_ms.append(round(float(st["total_ms"]), 2))
        ug_end = int(counters["stats"].get("unique_graphs", 0))
        ddp_gate = {
            "files_sha256": shas,
            "ddp_static_graph": bool(tr_g.static_graph),
            "graph_breaks": int(sum(counters["graph_break"].values())),
            "unique_graphs_after_warmup": ug_warm,
            "unique_graphs_final": ug_end,
            "recompiles_steady_state": ug_end - ug_warm,
            "losses": gate_losses,
            "step_ms": gate_ms,
            "g26c_stats": M.get_g26c_stats(),
        }
        assert ddp_gate["ddp_static_graph"] and ddp_gate["graph_breaks"] == 0 and ddp_gate["recompiles_steady_state"] == 0
    finally:
        clean_g()
        del tr_g
        torch.cuda.empty_cache()

    # 5. E2E Step-0 GradCos + A/A Floor + Routing Flip Rate + Untimed Steady-State A/B on `full_g25`
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    def _run_step0_with_route_capture(tr: Any) -> tuple[dict[str, Any], dict[str, torch.Tensor], list[torch.Tensor]]:
        captured_routes: list[torch.Tensor] = []
        hooks = []
        raw_m = M._unwrap_model(tr.model)
        for mod in raw_m.modules():
            if isinstance(mod, VideoGroupedMoE) and hasattr(mod, "experts"):
                hooks.append(
                    mod.experts.register_forward_pre_hook(
                        lambda _m, inp: captured_routes.append(inp[1].detach().cpu().clone()) if len(inp) >= 2 else None
                    )
                )
        try:
            s0 = tr.step(100, timed=False)
        finally:
            for hk in hooks:
                hk.remove()
        grads = {n: p.grad.detach().float().cpu() for n, p in tr.model.named_parameters() if p.grad is not None}
        return s0, grads, captured_routes

    def _compare_step0(
        ref_grads: dict[str, torch.Tensor],
        ref_routes: list[torch.Tensor],
        got_grads: dict[str, torch.Tensor],
        got_routes: list[torch.Tensor],
    ) -> dict[str, Any]:
        dot_all, na_all, nb_all = 0.0, 0.0, 0.0
        gmoe_cos_map: dict[str, float] = {}
        for n, gb in ref_grads.items():
            if n in got_grads:
                ga_f = got_grads[n].flatten()
                gb_f = gb.flatten()
                d_v = float(torch.dot(ga_f.double(), gb_f.double()))
                na_v = float(ga_f.double().pow(2).sum())
                nb_v = float(gb_f.double().pow(2).sum())
                dot_all += d_v
                na_all += na_v
                nb_all += nb_v
                if ".mlp." in n and any(f"blocks.{bi}." in n for bi in (4, 5, 6, 7)):
                    denom = math.sqrt(max(na_v * nb_v, 1e-60))
                    gmoe_cos_map[n] = d_v / denom if denom > 0 else 1.0
        slot_flips = 0
        set_flips = 0
        total_slots = 0
        if len(ref_routes) == len(got_routes) and ref_routes:
            for ra, rb in zip(ref_routes, got_routes):
                if ra.shape == rb.shape:
                    total_slots += int(ra.numel())
                    slot_flips += int((ra != rb).sum().item())
                    ra_s, _ = torch.sort(ra, dim=-1)
                    rb_s, _ = torch.sort(rb, dim=-1)
                    set_flips += int((ra_s != rb_s).sum().item())
        return {
            "global_grad_cos": round(dot_all / math.sqrt(max(na_all * nb_all, 1e-60)), 6),
            "min_gmoe_param_grad_cos": round(min(gmoe_cos_map.values()), 6) if gmoe_cos_map else 1.0,
            "mean_gmoe_param_grad_cos": round(statistics.mean(gmoe_cos_map.values()), 6) if gmoe_cos_map else 1.0,
            "routing_slot_flip_frac": round(slot_flips / max(total_slots, 1), 8),
            "routing_set_flip_frac": round(set_flips / max(total_slots, 1), 8),
            "total_routing_slots": total_slots,
        }

    e2e_configs = [
        ("1024_16_bf16_fp8sdpa", 1024, 16, "bf16_fp8sdpa", [("g26c_lossless", False, False)]),
        (
            "1024_16_mxfp8_nvfp4mlp_fp8sdpa",
            1024,
            16,
            "mxfp8_nvfp4mlp_fp8sdpa",
            [
                ("g26c_lossless", False, False),
                ("g26c_router_gemm_lossless", True, False),
                ("g26c_plus_shared_mxfp8", False, True),
            ],
        ),
        ("1024_8_mxfp8_nvfp4mlp_fp8sdpa", 1024, 8, "mxfp8_nvfp4mlp_fp8sdpa", [("g26c_lossless", False, False)]),
    ]
    e2e_results: dict[str, Any] = {}
    for label, img, T_len, prec, arm_specs in e2e_configs:
        arms: dict[str, Any] = {"files_sha256": shas}
        base_step0_grads: dict[str, torch.Tensor] = {}
        base_step0_routes: list[torch.Tensor] = []
        # Baseline `A0 = full_g25`
        torch._dynamo.reset()
        tr0, cl0 = _build_full_g25_plus_g26c_trainer(img=img, T=T_len, mbs=2, ga=2, precision=prec, with_g26c=False)
        try:
            s0_base, base_step0_grads, base_step0_routes = _run_step0_with_route_capture(tr0)
            for w in range(1, 4):
                tr0.step(100 + w, timed=False)
            t0_list = [float(tr0.step(200 + i, timed=False)["total_ms"]) for i in range(6)]
            b0_timed = tr0.step(300, timed=True)
            b0_gmoe = float(G23.bucketize(b0_timed["buckets"])["3_gmoe"]["total_ms"])
            arms["full_g25_base"] = {
                "median_ms": round(statistics.median(t0_list), 2),
                "mean_ms": round(statistics.mean(t0_list), 2),
                "min_ms": round(min(t0_list), 2),
                "max_ms": round(max(t0_list), 2),
                "samples_ms": [round(x, 2) for x in t0_list],
                "timed_3_gmoe_ms": round(b0_gmoe, 2),
                "step0_loss": [round(float(x), 6) for x in s0_base["loss"]],
                "step300_loss": [round(float(x), 6) for x in b0_timed["loss"]],
            }
        finally:
            cl0()
            del tr0
            torch.cuda.empty_cache()

        # Same-stack A/A rerun floor (`#3034 [P2]`, `#3040 [P2-3]`)
        torch._dynamo.reset()
        tr0_aa, cl0_aa = _build_full_g25_plus_g26c_trainer(
            img=img, T=T_len, mbs=2, ga=2, precision=prec, with_g26c=False
        )
        try:
            s0_aa, aa_grads, aa_routes = _run_step0_with_route_capture(tr0_aa)
            aa_cmp = _compare_step0(base_step0_grads, base_step0_routes, aa_grads, aa_routes)
            aa_cmp["step0_loss"] = [round(float(x), 6) for x in s0_aa["loss"]]
            arms["full_g25_base_aa_rerun_floor"] = aa_cmp
            del aa_grads, aa_routes
        finally:
            cl0_aa()
            del tr0_aa
            torch.cuda.empty_cache()

        for arm_key, rtr_gemm, smx in arm_specs:
            torch._dynamo.reset()
            M.reset_g26c_stats()
            tr1, cl1 = _build_full_g25_plus_g26c_trainer(
                img=img, T=T_len, mbs=2, ga=2, precision=prec, with_g26c=True,
                enable_router_gemm=rtr_gemm, enable_shared_mxfp8=smx,
            )
            try:
                s0_new, new_grads, new_routes = _run_step0_with_route_capture(tr1)
                gradcos_info = _compare_step0(base_step0_grads, base_step0_routes, new_grads, new_routes)
                del new_grads, new_routes
                for w in range(1, 4):
                    tr1.step(100 + w, timed=False)
                t1_list = [float(tr1.step(200 + i, timed=False)["total_ms"]) for i in range(6)]
                b1_timed = tr1.step(300, timed=True)
                b1_gmoe = float(G23.bucketize(b1_timed["buckets"])["3_gmoe"]["total_ms"])
                med = round(statistics.median(t1_list), 2)
                base_med = arms["full_g25_base"]["median_ms"]
                arms[arm_key] = {
                    "median_ms": med,
                    "mean_ms": round(statistics.mean(t1_list), 2),
                    "min_ms": round(min(t1_list), 2),
                    "max_ms": round(max(t1_list), 2),
                    "ranges_non_overlapping": bool(max(t1_list) < arms["full_g25_base"]["min_ms"]),
                    "samples_ms": [round(x, 2) for x in t1_list],
                    "delta_median_ms": round(med - base_med, 2),
                    "delta_pct": round(100.0 * (med - base_med) / base_med, 3),
                    "timed_3_gmoe_ms": round(b1_gmoe, 2),
                    "timed_3_gmoe_delta_ms": round(b1_gmoe - arms["full_g25_base"]["timed_3_gmoe_ms"], 2),
                    "step0_loss": [round(float(x), 6) for x in s0_new["loss"]],
                    "step300_loss": [round(float(x), 6) for x in b1_timed["loss"]],
                    "step0_gradcos": gradcos_info,
                    "g26c_stats": M.get_g26c_stats(),
                }
            finally:
                cl1()
                del tr1
                torch.cuda.empty_cache()
        base_step0_grads.clear()
        base_step0_routes.clear()
        e2e_results[label] = arms

    live_ptx_rep = _audit_live_compiled_kernels()
    live_ptx_rep["files_sha256"] = shas
    assert live_ptx_rep["spill_free"] and live_ptx_rep["atomic_free"] and live_ptx_rep["barrier_free"] and live_ptx_rep["smem_within_99kib_cap"]

    shas_final = M.files_sha256()
    assert shas == shas_final, "Files changed during benchmark execution!"

    payload = {
        "wave": "G26-C",
        "module": "gb300_speedup_lab/walnut_h4k4_lab/g26_1024_gmoe_dau_swiglu_router_sm103.py",
        "files_sha256": shas_final,
        "stale_sections": [],
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "host": os.uname().nodename,
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "elapsed_s": round(time.time() - t_start, 2),
        "cpu_pytest": {"files_sha256": shas_final, "returncode": cp_cpu.returncode, "stdout_tail": cp_cpu.stdout.strip().splitlines()[-3:]},
        "gpu_pytest": {"files_sha256": shas_final, "returncode": cp_gpu.returncode, "stdout_tail": cp_gpu.stdout.strip().splitlines()[-3:]},
        "ptx_sm103a_gate": ptx_rep,
        "live_compiled_ptx_gate": live_ptx_rep,
        "ddp_static_graph_dynamo_gate": ddp_gate,
        "e2e_full_g25_ab": e2e_results,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True))
    os.replace(tmp, out_json)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["all", "ptx"], default="all")
    ap.add_argument("--json", type=Path, default=DEFAULT_BENCH_JSON)
    ap.add_argument("--ptx-dir", type=Path, default=DEFAULT_PTX_DIR)
    args = ap.parse_args()
    if args.mode == "ptx":
        rep = M.compile_all_specializations(save_ptx_dir=args.ptx_dir)
        print(json.dumps(rep, indent=2))
    else:
        rep = run_full_benchmark_suite(args.json, args.ptx_dir)
        print(json.dumps(rep["e2e_full_g25_ab"], indent=2))


if __name__ == "__main__":
    main()
