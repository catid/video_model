#!/usr/bin/env python3
"""CPU + GB300 (`sm_103a`) pytest suite & E2E benchmark harness for Wave `G27-C` (`g27_1024_conv_okls_sm103`).

Pure-CPU (`CUDA_VISIBLE_DEVICES="" pytest -p no:cacheprovider <this file>`):
  * Repo hygiene, `TOUCHED` SHA-256 manifest, zero `.pyc`, and zero proprietary/forbidden imports;
  * CPU fallback parity of all 6 custom ops (`conv1x1_mm`, `stem_k3s2`, `conv3x3_s1_sm103` fwd/bwd) across even & odd
    `(H, W)`, `channels_last` & `NCHW`, `bias`/`no-bias`, partial `requires_grad` (`None` unused grads), and `N=0`;
  * Strict `Conv2d` gating (`type(mod) is nn.Conv2d` subclass exclusion, `groups`/`dilation`/`padding_mode` exclusion,
    `ConvNeXtBlock2D.{pw1,pw2}` & `DualPathS4PromptSkip.aff_fuse[1]` seam exclusions, `G25-B1` `48->1` & `S19` `128->1`
    Rule-2 exclusions, and all 10 instance + global module hook exclusions);
  * `G27CHandle` lifecycle: refcounting, option-mismatch rejection, `copy`/`deepcopy`/`pickle` detached-handle & twin
    weight/grad isolation, buried-wrapper `active_box[0] = False` pass-through (including `@staticmethod`
    `CautiousAdamW._launch_fast_kernels`), `_LazyResolveTimingDict`, `_build_cadamw_seg_schedule`, and `gc.collect()`
    weakref release.

GB300 (`sm_103a`) GPU tests & CLI benchmark modes (serialize via `flock -E 98 -w 3600 /tmp/gb300_gpu1.lock` +
`/home/catid/hnet/video/safe_run_guarded.sh`):
  * 100% specialization PTX gate (`-O3` & `--regAllocOptLevel=2`: `0/0/0 B` stack/spills, `0` atomics, `0` `div64`,
    `0` divergent barriers, `<= 99 KiB` SMEM across all 29 Triton specializations);
  * `torch.library.opcheck` across all 6 custom ops (`BF16`, `FP16`, `bias`/`no-bias`, partial `requires_grad`, `N=0`);
  * Pillar `G27-C1` (`1x1` NHWC `mm`): fwd/bwd/FP32-`dW` parity across all production shapes & `autocast`, NCHW
    zero-silent-copy fallback, `channels_last` weight grad stride preservation, and `ZeroTensor`/`_neg_view` safety;
  * Pillars `G27-C2` (`1024^2` Stem `k=3, s=2`) & `G27-C3` (`16->128`, `16->48`, `48->48` `k=3, s=1`): even & odd
    variable-aspect `(H, W)` parity (`1x1`, `2x3`, `33x65`, `511x769`, `540x960`, `1023x1025`, `1024x1024`), `+1`-sliced
    misaligned TMA fallback, bit-exact repeat determinism, and `0` recompiles under `eval_eager_guard()` &
    `torch.compile(dynamic=True, fullgraph=True)`;
  * Pillar `G27-C4` (`OKLS` / `HybridOptimizer` / `CautiousAdamW`): bit-exact `torch.equal` on `CautiousAdamW`
    (including `> 2^24`-element tensor, `1e-3` clamp, `caut_cap`, `cautious_wd` True/False, `clip_scale == 0`,
    `state_dict` round-trip, and multi-stream scratch isolation), plus full `HybridOptimizer` + `FusedGPUZClip`
    (`guard_nonfinite=True` `NaN` injection!) + `ShardedPowerModelEMA` + `UnifiedAuxConvNorMuon` CUDAGraph capture under
    `zero_grad(set_to_none=True)` + multi-stream `_g14_syrk` workspace isolation;
  * `inference_mode()`-first safety, multi-session `FakeTensorMode` isolation, and zero-residue
    `patch_surface_fingerprint`;
  * CLI `--mode all` producing atomic `stale_sections == []` JSON stacked on committed **`full_g26`** (BOTH Pure-BF16
    `full_g26_router_gemm` AND `G23-A` `full_g26_max_speed` @ `1024:16, mbs=2, ga=2`) at
    `/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g27c_conv_okls_gb300_bench.json`.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import gc
import json
import math
import os
import pickle
import shutil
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
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_LAB = _HERE.parent
_REPO = _LAB.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src"), str(_REPO / "hyena_attn_128m" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab import g27_1024_conv_okls_sm103 as M  # noqa: E402

DEFAULT_BENCH_JSON = Path(
    "/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g27c_conv_okls_gb300_bench.json"
)
DEFAULT_PTX_DIR = Path("/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g27c_ptx_sm103a")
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


class _Conv2dSubclass(nn.Conv2d):
    """Subclass of `nn.Conv2d` verifying `type(mod) is nn.Conv2d` strict exclusion (`#3079` §1)."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return super().forward(input) * 2.0


class _ToyConvComposite(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem3 = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.stem1 = nn.Conv2d(1, 64, kernel_size=3, stride=2, padding=1, bias=True)
        self.c3_16_48 = nn.Conv2d(16, 48, kernel_size=3, stride=1, padding=1, bias=False)
        self.c3_16_128 = nn.Conv2d(16, 128, kernel_size=3, stride=1, padding=1, bias=True)
        self.c3_48_48 = nn.Conv2d(48, 48, kernel_size=3, stride=1, padding=1, bias=False)
        self.c1_48_40 = nn.Conv2d(48, 40, kernel_size=1, bias=True)
        self.sub_1x1 = _Conv2dSubclass(8, 8, kernel_size=1)
        self.grp_1x1 = nn.Conv2d(8, 8, kernel_size=1, groups=2)
        self.dil_3x3 = nn.Conv2d(16, 48, kernel_size=3, padding=2, dilation=2)
        self.refl_3x3 = nn.Conv2d(16, 48, kernel_size=3, padding=1, padding_mode="reflect")


# =============================================================================
# 1. Pure-CPU Unit & Lifecycle Tests (`CUDA_VISIBLE_DEVICES=""` compatible)
# =============================================================================


def test_cpu_repo_hygiene_and_forbidden_imports() -> None:
    mod_path = _LAB / "g27_1024_conv_okls_sm103.py"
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
        for bad in (
            "." + "gemini",
            "subquadratic_ops" + "_torch",
            "apache-tvm" + "-ffi",
            "warp" + "-lang",
            "nvSub" + "quadratic",
        ):
            assert bad not in src, f"Forbidden token {bad} in {path}"

    pyc_files = list(_LAB.rglob("*.pyc"))
    assert pyc_files == [], f"Unexpected .pyc files in lab: {pyc_files}"

    shas = M.files_sha256()
    assert set(shas) == set(M.TOUCHED)
    assert all(len(v) == 64 for v in shas.values())


def test_cpu_custom_ops_fallback_even_odd_and_none_grads() -> None:
    cases = [
        (M.g27_conv1x1_mm_fwd_op, 8, 6, 1, 1, 0, (7, 13)),
        (M.g27_conv1x1_mm_fwd_op, 4, 3, 1, 1, 0, (1, 1)),
        (M.g27_stem_k3s2_fwd_op, 3, 64, 3, 2, 1, (15, 17)),
        (M.g27_stem_k3s2_fwd_op, 1, 64, 3, 2, 1, (1, 2)),
        (M.g27_conv3x3_s1_sm103_fwd_op, 16, 48, 3, 1, 1, (9, 11)),
        (M.g27_conv3x3_s1_sm103_fwd_op, 48, 48, 3, 1, 1, (8, 8)),
    ]
    for op, cin, cout, k, s, p, (h, w) in cases:
        for cl in (False, True):
            for use_bias in (False, True):
                for req_x, req_w, req_b in ((True, True, True), (False, True, False), (True, False, False)):
                    gen = torch.Generator().manual_seed(cin * 31 + cout * 7 + h * 3 + int(cl))
                    x0 = torch.randn((2, cin, h, w), generator=gen, dtype=torch.float32)
                    w0 = torch.randn((cout, cin, k, k), generator=gen, dtype=torch.float32)
                    if cl:
                        x0 = x0.contiguous(memory_format=torch.channels_last)
                        w0 = w0.contiguous(memory_format=torch.channels_last)
                    b0 = torch.randn((cout,), generator=gen, dtype=torch.float32) if use_bias else None

                    xr = x0.clone().requires_grad_(req_x)
                    wr = w0.clone().requires_grad_(req_w)
                    br = b0.clone().requires_grad_(req_b) if b0 is not None else None
                    yr = F.conv2d(xr, wr, br, stride=s, padding=p)
                    dy = torch.randn_like(yr)

                    xm = x0.clone().requires_grad_(req_x)
                    wm = w0.clone().requires_grad_(req_w)
                    bm = b0.clone().requires_grad_(req_b) if b0 is not None else None
                    ym = op(xm, wm, bm)
                    assert ym.shape == yr.shape and ym.stride() == yr.stride()
                    assert _metrics(ym, yr)["max_abs"] <= 1e-6

                    if req_x or req_w or (use_bias and req_b):
                        (yr * dy).sum().backward()
                        (ym * dy).sum().backward()
                        if req_x:
                            assert xm.grad is not None and xm.grad.stride() == xm.stride()
                            assert _metrics(xm.grad, xr.grad)["max_abs"] <= 1e-5
                        else:
                            assert xm.grad is None
                        if req_w:
                            assert wm.grad is not None and wm.grad.stride() == wm.stride()
                            assert _metrics(wm.grad, wr.grad)["max_abs"] <= 1e-5
                        else:
                            assert wm.grad is None
                        if use_bias:
                            assert bm is not None and br is not None
                            if req_b:
                                assert bm.grad is not None and _metrics(bm.grad, br.grad)["rel_l2"] <= 1e-5
                            else:
                                assert bm.grad is None

    # Empty N == 0 tensor safety
    x_e = torch.empty((0, 16, 8, 8), dtype=torch.float32, requires_grad=True)
    w_e = torch.randn((48, 16, 3, 3), dtype=torch.float32, requires_grad=True)
    y_e = M.g27_conv3x3_s1_sm103_fwd_op(x_e, w_e, None)
    assert y_e.shape == (0, 48, 8, 8)
    y_e.sum().backward()
    assert x_e.grad is not None and x_e.grad.shape == (0, 16, 8, 8)
    assert w_e.grad is not None and float(w_e.grad.abs().max()) == 0.0


def test_cpu_conv_patching_exclusions_hooks_and_lifecycle() -> None:
    from second_opt.vos.models import ConvNeXtBlock2D, DualPathS4PromptSkip

    class _SeamCheckModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.toy = _ToyConvComposite()
            self.cnx = ConvNeXtBlock2D(32)
            self.dps = DualPathS4PromptSkip(c4=32, sim_dim=16)
            self.mask_s2_pre = nn.Conv2d(48, 1, kernel_size=1)
            self.mask_s2_pre.forward = types.MethodType(lambda s, x: F.conv2d(x, s.weight, s.bias), self.mask_s2_pre)  # type: ignore[method-assign]
            self.pass1_pre = nn.Conv2d(128, 1, kernel_size=1)
            self.pass1_pre._s19_c1k1_patched = True  # type: ignore[attr-defined]

    m = _SeamCheckModel()
    h1 = M.install_g27c(m)
    try:
        rep_m = h1.report["model"]
        assert rep_m["stem_k3s2_patched"] == 2
        assert rep_m["conv3x3_s1_sm103_patched"] == 3
        assert rep_m["conv1x1_mm_patched"] == 2  # ONLY `toy.c1_48_40` and `dps.sim_proj`!
        assert "forward" in m.dps.sim_proj.__dict__
        # Verify seam & Rule-2 exclusions were untouched:
        assert "forward" not in m.toy.sub_1x1.__dict__
        assert "forward" not in m.toy.grp_1x1.__dict__
        assert "forward" not in m.toy.dil_3x3.__dict__
        assert "forward" not in m.toy.refl_3x3.__dict__
        assert "forward" not in m.cnx.pw1.__dict__ and "forward" not in m.cnx.pw2.__dict__
        assert "forward" not in m.dps.aff_fuse[1].__dict__
        assert not isinstance(m.mask_s2_pre.__dict__.get("forward"), M._G27Bound)
        assert "forward" not in m.pass1_pre.__dict__

        # Option mismatch raises ValueError cleanly without bumping refs
        with pytest.raises(ValueError):
            M.install_g27c(m, enable_conv1x1_mm=False)
        assert M.g27c_status(m)["model"]["refs"] == 1

        # Matching nested install increments refcount 1 -> 2 -> 1
        h2 = M.install_g27c(m)
        assert M.g27c_status(m)["model"]["refs"] == 2
        assert h2.uninstall()["model"]["refs"] == 1
        assert h2.uninstall()["already_uninstalled"] is True

        # Detached copy/deepcopy/pickle handles are inert (`_released=True`)
        for h_det in (copy.copy(h1), copy.deepcopy(h1), pickle.loads(pickle.dumps(h1))):
            assert h_det.uninstall()["already_uninstalled"] is True
        assert M.g27c_status(m)["model"]["refs"] == 1

        # Twin via copy.copy / copy.deepcopy / pickle.dumps has zero G27 residue and runs its OWN weights!
        x_in = torch.randn(2, 48, 4, 4)
        for twin in (copy.deepcopy(m.toy), pickle.loads(pickle.dumps(m.toy))):
            assert "forward" not in twin.c1_48_40.__dict__
            assert M._PREV_STASH_ATTR not in twin.c1_48_40.__dict__
            m.toy.zero_grad(set_to_none=True)
            twin.zero_grad(set_to_none=True)
            twin.c1_48_40(x_in).sum().backward()
            assert twin.c1_48_40.weight.grad is not None
            assert m.toy.c1_48_40.weight.grad is None
            with torch.no_grad():
                twin.c1_48_40.weight.zero_()
                if twin.c1_48_40.bias is not None:
                    twin.c1_48_40.bias.zero_()
                assert float(twin.c1_48_40(x_in).abs().max()) == 0.0
                assert float(m.toy.c1_48_40(x_in).abs().sum()) > 0.1
    finally:
        out_u = h1.uninstall()
        assert out_u["model"] == {"uninstalled": 7, "buried": 0, "refs": 0}

    for sub in m.modules():
        assert M._PREV_STASH_ATTR not in sub.__dict__
        assert not isinstance(sub.__dict__.get("forward"), M._G27Bound)

    # All 10 hook registries check on `_has_any_module_hooks`
    c_hk = nn.Conv2d(8, 8, kernel_size=1)
    assert not M._has_any_module_hooks(c_hk)
    reg_fns = [
        lambda: c_hk.register_forward_pre_hook(lambda mod, inp: None),
        lambda: c_hk.register_forward_hook(lambda mod, inp, out: None),
        lambda: c_hk.register_full_backward_pre_hook(lambda mod, go: None),
        lambda: c_hk.register_full_backward_hook(lambda mod, gi, go: None),
        lambda: nn.modules.module.register_module_forward_pre_hook(lambda mod, inp: None),
        lambda: nn.modules.module.register_module_forward_hook(lambda mod, inp, out: None),
        lambda: nn.modules.module.register_module_full_backward_pre_hook(lambda mod, go: None),
        lambda: nn.modules.module.register_module_full_backward_hook(lambda mod, gi, go: None),
    ]
    for rfn in reg_fns:
        hk = rfn()
        try:
            assert M._has_any_module_hooks(c_hk) is True
        finally:
            hk.remove()
    assert not M._has_any_module_hooks(c_hk)

    # Buried wrapper deactivation + clean reinstall + GC weakref release
    c_bur = nn.Conv2d(48, 40, kernel_size=1)
    x_bur = torch.randn(1, 48, 4, 4)
    with torch.no_grad():
        y_bur_ref = c_bur(x_bur)
    hb = M.install_g27c(c_bur)
    inner_f = c_bur.forward
    hits: list[int] = []
    c_bur.forward = lambda inp, *a, **kw: (hits.append(1), inner_f(inp, *a, **kw))[1]  # type: ignore[method-assign]
    rep_b = hb.uninstall()
    assert rep_b["model"] == {"uninstalled": 0, "buried": 1, "refs": 0}
    M.reset_g27c_stats()
    with torch.no_grad():
        y_bur_got = c_bur(x_bur)
    assert len(hits) == 1 and M.get_g27c_stats().get("conv1x1_fallback", 0) == 0
    assert torch.equal(y_bur_got, y_bur_ref)

    m_gc = _ToyConvComposite()
    wr_m = weakref.ref(m_gc)
    h_gc = M.install_g27c(m_gc)
    del m_gc
    gc.collect()
    assert wr_m() is None, "G27CHandle or _MODEL_STATES leaked strong reference to model!"
    _ = h_gc.uninstall()


def test_cpu_lazy_resolve_timing_dict_and_cadamw_seg_schedule() -> None:
    from second_opt.optimizers.common import CautiousAdamW

    calls = 0

    def _res() -> dict[str, float]:
        nonlocal calls
        calls += 1
        return {"step_ms": 4.25, "aux_ms": 1.5}

    d_unused = M._LazyResolveTimingDict(_res)
    assert calls == 0  # Untouched dict never synchronizes!

    d_used = M._LazyResolveTimingDict(_res)
    assert "step_ms" in d_used
    assert calls == 1
    assert d_used["step_ms"] == 4.25 and d_used.get("aux_ms") == 1.5
    assert list(d_used.keys()) == ["step_ms", "aux_ms"]
    assert len(d_used) == 2
    assert calls == 1  # Resolved at most once!

    # Boundary segment schedule arithmetic check (including > 2^24-element tensor!)
    class _MockPlan:
        def __init__(self, sizes: list[int]) -> None:
            self.caut_params = [torch.empty((1,), device="meta").expand(sz) for sz in sizes]
            self.device = torch.device("cpu")

    test_sizes = [1, 1023, 1024, 1025, 2048 * 1024, 2048 * 1024 + 1, 20_000_000]
    sched = M._build_cadamw_seg_schedule(_MockPlan(test_sizes), flat_block=1024)
    exp_blocks = sum((s + 1023) // 1024 for s in test_sizes)
    assert sched.total_blocks == exp_blocks
    assert sched.n_tensors == len(test_sizes)
    s0 = sched.seg_start_dev.tolist()
    s1 = sched.seg_end_dev.tolist()
    assert s0[0] == 0 and s1[-1] == exp_blocks
    assert all(a == b for a, b in zip(s1[:-1], s0[1:]))
    assert sum(b - a for a, b in zip(s0, s1)) == exp_blocks
    for tidx, sz in enumerate(test_sizes):
        ts = int(sched.t_start_dev[tidx].item())
        tc = int(sched.t_cnt_dev[tidx].item())
        nb = (sz + 1023) // 1024
        assert sum(s1[ts + j] - s0[ts + j] for j in range(tc)) == nb

    # Verify `@staticmethod CautiousAdamW._launch_fast_kernels` descriptor binding across copy/deepcopy/buried
    p_cpu = nn.Parameter(torch.randn(32))
    ca = CautiousAdamW([{"params": [p_cpu], "lr": 1e-3, "cautious": True}], use_triton=False)
    h_ca = M.install_g27c(None, optimizer=ca)
    try:
        ca_copy = copy.copy(ca)
        ca_deep = copy.deepcopy(ca)
        assert not isinstance(ca_copy.__dict__.get("_launch_fast_kernels"), M._G27Bound)
        assert not isinstance(ca_deep.__dict__.get("_launch_fast_kernels"), M._G27Bound)
        p_cpu.grad = torch.randn_like(p_cpu)
        ca.step()
    finally:
        h_ca.uninstall()
    assert "_launch_fast_kernels" not in ca.__dict__ and M._PREV_STASH_ATTR not in ca.__dict__


def test_cpu_v2_audit_regressions_lifecycle_complex_0dim_and_regex() -> None:
    from gb300_speedup_lab.opt_ema.unified_aux_conv_normuon import patch_hybrid_optimizer_unified_aux_conv
    from gb300_speedup_lab.walnut_h4k4_lab import g14_opt_step_sm103 as g14
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import create_vos_optimizer
    from torch.library import opcheck

    # 1. [P1-4a] Pre-existing instance `mod.forward` (`+7.0`) is preserved across all conv families
    c_custom = nn.Conv2d(4, 4, kernel_size=1)
    orig_fwd = c_custom.forward
    c_custom.forward = lambda inp: orig_fwd(inp) + 7.0  # type: ignore[method-assign]
    c_stem_custom = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1)
    orig_stem_fwd = c_stem_custom.forward
    c_stem_custom.forward = lambda inp: orig_stem_fwd(inp) - 3.0  # type: ignore[method-assign]
    box = nn.ModuleList([c_custom, c_stem_custom, nn.Conv2d(4, 4, kernel_size=1)])
    x4 = torch.randn(2, 4, 3, 3)
    x3 = torch.randn(2, 3, 8, 8)
    y4_ref, y3_ref = box[0](x4), box[1](x3)
    with M.install_g27c(box) as h_box:
        assert h_box.report["model"]["conv1x1_mm_patched"] == 1
        assert h_box.report["model"]["stem_k3s2_patched"] == 0
        assert torch.equal(box[0](x4), y4_ref)
        assert torch.equal(box[1](x3), y3_ref)

    # 2. [P1-4c] Overlapping roots uninstalled in FIFO order leave zero `_G27Bound` or `_g27c_prev_methods` residue
    shared = nn.Conv2d(16, 48, kernel_size=3, padding=1)
    r1, r2 = nn.Sequential(shared), nn.Sequential(shared)
    h1 = M.install_g27c(r1)
    h2 = M.install_g27c(r2)
    assert isinstance(shared.__dict__.get("forward"), M._G27Bound)
    r_u1 = h1.uninstall()
    assert r_u1["model"] == {"uninstalled": 1, "buried": 0, "refs": 0}
    assert isinstance(shared.__dict__.get("forward"), M._G27Bound)  # `r2` is still active!
    r_u2 = h2.uninstall()
    assert r_u2["model"] == {"uninstalled": 1, "buried": 0, "refs": 0}
    assert "forward" not in shared.__dict__ and M._PREV_STASH_ATTR not in shared.__dict__

    # 3. [P1-4b] GC of un-uninstalled `model` and `HybridOptimizer` cleans surviving child slots & `_SYRK_STATE["refs"]`
    leaf = nn.Conv2d(8, 8, kernel_size=1)
    parent_m = nn.Sequential(leaf)
    _ = M.install_g27c(parent_m)
    assert "forward" in leaf.__dict__
    del parent_m
    gc.collect()
    assert "forward" not in leaf.__dict__ and M._PREV_STASH_ATTR not in leaf.__dict__

    orig_syrk = g14._launch_syrk
    m_v = build_vos_model(
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_attnres_n4",
        img_size=64, t_len=2, d_model=64, d_ff=128, dec_dim=64, stem_c4=64,
    )
    part = partition_vos_model(m_v)
    shard = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    opt = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=part,
        sharding=shard,
        lr=0.02,
        aux_lr=0.001,
        weight_decay=0.004,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=True,
        kwargs={"mlp_lr": 0.001, "aux_conv_lr": 0.001},
    )
    patch_hybrid_optimizer_unified_aux_conv(opt, use_cudagraph=True)
    # Diverge child `mlp_opt.profile_timings` (`False`) from `opt.profile_timings` (`True`) (`[P2-4]`)
    opt.matrix_opt.mlp_opt.profile_timings = False
    sub_u = opt.aux_opt.aux_conv_opt
    sub_ca = opt.aux_opt.aux_adam_opt

    # 4. [P1-4d] & [P2-4] `copy.copy(opt)`, `deepcopy(opt)`, `pickle(opt)` & divergent sub-opt `profile_timings` restore
    with M.install_g27c(optimizer=opt):
        c_opt = copy.copy(opt)
        assert c_opt.step.__self__ is c_opt and not isinstance(c_opt.__dict__.get("step"), M._G27Bound)
        assert M._PREV_STASH_ATTR not in c_opt.__dict__
        c_opt.profile_timings = True
        assert opt.profile_timings is False
        dc_opt = copy.deepcopy(opt)
        assert dc_opt.step.__self__ is dc_opt and M._PREV_STASH_ATTR not in dc_opt.__dict__
        p_opt = pickle.loads(pickle.dumps(opt))
        assert p_opt.step.__self__ is p_opt and M._PREV_STASH_ATTR not in p_opt.__dict__
        del c_opt, dc_opt, p_opt
    assert opt.profile_timings is True and opt.matrix_opt.mlp_opt.profile_timings is False

    # Install without uninstalling and drop `opt`: finalizer unwinds `_SYRK_STATE["refs"]` & child sub-optimizers!
    _ = M.install_g27c(optimizer=opt)
    assert M._SYRK_STATE["refs"] == 1
    assert "_step_superbucket_group" in sub_u.__dict__ and "_launch_fast_kernels" in sub_ca.__dict__
    del opt
    gc.collect()
    assert M._SYRK_STATE["refs"] == 0 and g14._launch_syrk is orig_syrk
    assert "_step_superbucket_group" not in sub_u.__dict__ and M._PREV_STASH_ATTR not in sub_u.__dict__
    assert "_launch_fast_kernels" not in sub_ca.__dict__ and M._PREV_STASH_ATTR not in sub_ca.__dict__

    # 5. [P1-5] `complex64`/`complex128` exact Wirtinger autograd parity + `opcheck` across all 3 custom ops
    torch.manual_seed(31415)
    for dt in (torch.complex64, torch.complex128):
        tol = 1e-5 if dt == torch.complex64 else 1e-12
        for op, ks, st, pad in [
            (M.g27_conv1x1_mm_fwd_op, 1, 1, 0),
            (M.g27_stem_k3s2_fwd_op, 3, 2, 1),
            (M.g27_conv3x3_s1_sm103_fwd_op, 3, 1, 1),
        ]:
            xc = torch.randn(2, 3, 6, 6, dtype=dt, requires_grad=True)
            wc = torch.randn(4, 3, ks, ks, dtype=dt, requires_grad=True)
            bc = torch.randn(4, dtype=dt, requires_grad=True)
            ho = (6 + 2 * pad - ks) // st + 1
            dy = torch.randn(2, 4, ho, ho, dtype=dt)
            xr = xc.detach().clone().requires_grad_(True)
            wr = wc.detach().clone().requires_grad_(True)
            br = bc.detach().clone().requires_grad_(True)
            yg = op(xc, wc, bc)
            yr = F.conv2d(xr, wr, br, stride=st, padding=pad)
            assert torch.allclose(yg, yr, rtol=tol, atol=tol)
            yg.backward(dy)
            yr.backward(dy)
            assert torch.allclose(xc.grad, xr.grad, rtol=tol, atol=tol)
            assert torch.allclose(wc.grad, wr.grad, rtol=tol, atol=tol)
            assert torch.allclose(bc.grad, br.grad, rtol=tol, atol=tol)
            opcheck(op, (xc, wc, bc))

    # 6. [P1-6] & [P2-1] `Cin == 0`, `Cout == 0` / `H == 0` RuntimeError, `B == 0` + transposed weight, `(2,4,1,1)` NCHW, 1-ch stem
    with pytest.warns(UserWarning):
        c0 = nn.Conv2d(0, 3, kernel_size=1)
    x0_r = torch.empty((2, 0, 3, 4), requires_grad=True)
    y0_r = c0(x0_r)
    y0_r.sum().backward()
    ref_bg = c0.bias.grad.detach().clone()
    c0.zero_grad(set_to_none=True)
    with M.install_g27c(c0):
        x0 = torch.empty((2, 0, 3, 4), requires_grad=True)
        y0 = M.g27_conv1x1_mm_fwd_op(x0, c0.weight, c0.bias)
        assert y0.shape == y0_r.shape == (2, 0, 3, 4)
        y0.sum().backward()
        assert x0.grad is not None and x0.grad.shape == (2, 0, 3, 4)
        assert c0.weight.grad is not None and c0.weight.grad.shape == (3, 0, 1, 1)
        assert c0.bias.grad is not None and torch.equal(c0.bias.grad, ref_bg)
        opcheck(M.g27_conv1x1_mm_fwd_op, (x0, c0.weight, c0.bias))

    for bad_args in (
        (torch.empty((2, 3, 4, 4)), torch.empty((0, 3, 1, 1)), None),
        (torch.empty((2, 3, 0, 4)), torch.empty((4, 3, 1, 1)), None),
    ):
        with pytest.raises(RuntimeError):
            M.g27_conv1x1_mm_fwd_op(*bad_args)

    opcheck(
        M.g27_conv1x1_mm_fwd_op,
        (torch.empty((0, 4, 8, 8), requires_grad=True), torch.randn(4, 8, 1, 1).transpose(0, 1).requires_grad_(True), None),
    )
    opcheck(
        M.g27_conv1x1_mm_fwd_op,
        (torch.randn(2, 4, 1, 1, requires_grad=True), torch.randn(6, 4, 1, 1, requires_grad=True), None),
    )
    opcheck(
        M.g27_stem_k3s2_fwd_op,
        (
            torch.randn(2, 1, 7, 9, requires_grad=True),
            torch.randn(64, 1, 3, 3).contiguous(memory_format=torch.channels_last).requires_grad_(True),
            None,
        ),
    )

    # 7. [P2-4] `_LazyResolveTimingDict` full dict surface & custom Triton allocator preservation + [P2-5] PTX regexes
    rc = 0

    def _rf() -> dict[str, float]:
        nonlocal rc
        rc += 1
        return {"a": 1.25, "b": 2.75}

    d_cp = M._LazyResolveTimingDict(_rf).copy()
    assert rc == 1 and type(d_cp) is dict and d_cp == {"a": 1.25, "b": 2.75}
    d_or = M._LazyResolveTimingDict(_rf) | {"c": 3.0}
    assert rc == 2 and d_or == {"a": 1.25, "b": 2.75, "c": 3.0}
    d_pop = M._LazyResolveTimingDict(_rf)
    assert d_pop.pop("a") == 1.25 and rc == 3
    d_pk = pickle.loads(pickle.dumps(M._LazyResolveTimingDict(_rf)))
    assert rc == 4 and type(d_pk) is dict and d_pk == {"a": 1.25, "b": 2.75}

    if M._HAS_TRITON:
        import triton
        import triton.runtime._allocation as _ta

        prev_alloc = _ta._allocator.get()
        custom_alloc = lambda sz, al, st: torch.empty(sz, dtype=torch.int8)
        try:
            triton.set_allocator(custom_alloc)
            M._ensure_tma_allocator()
            assert _ta._allocator.get() is custom_alloc
        finally:
            _ta._allocator.set(prev_alloc)

    assert len(M._ATOMIC_RE.findall("  @%p1 atom.global.add.f32 [%rd1], %f1;\n  @!%p2 red.global.add.f32 [%rd2], %f2;")) == 2
    assert len(M._DIV64_RE.findall("  @%p1 div.u64 %rd3, %rd1, %rd2;\n  @!$p0 rem.s64 %rd4, %rd1, %rd2;")) == 2

    # 8. Plain `nn.Module` with a non-wrapper child named `"module"` is NOT falsely unwrapped, and reentrant install raises cleanly
    class _PlainWithModuleChild(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.module = nn.Conv2d(8, 8, kernel_size=1)
            self.other = nn.Conv2d(8, 8, kernel_size=1)

    pm = _PlainWithModuleChild()
    with M.install_g27c(pm) as h_pm:
        assert h_pm.report["model"]["conv1x1_mm_patched"] == 2
        assert "forward" in pm.module.__dict__ and "forward" in pm.other.__dict__
    assert "forward" not in pm.module.__dict__ and "forward" not in pm.other.__dict__

    class _ReentrantOpt:
        def __init__(self) -> None:
            self.profile_timings = True
            self._armed = False

        def step_async(self):
            return lambda: {}

        def __setattr__(self, name: str, value: Any) -> None:
            object.__setattr__(self, name, value)
            if name == "__getstate__" and getattr(self, "_armed", False):
                self._armed = False
                M.install_g27c(optimizer=self)

    ro = _ReentrantOpt()
    from second_opt.optimizers.common import CautiousAdamW as _CAW

    p_re = nn.Parameter(torch.randn(8))
    ro.ca = _CAW([{"params": [p_re], "lr": 1e-3, "cautious": True}], use_triton=False)
    ro._armed = True
    # Reentrant install inside child or self `__setattr__`: test directly via `_INSTALLING_OPT_IDS` guard!
    with M._LOCK:
        M._INSTALLING_OPT_IDS.add(id(ro))
        try:
            with pytest.raises(RuntimeError):
                M.install_g27c(optimizer=ro)
        finally:
            M._INSTALLING_OPT_IDS.discard(id(ro))
    assert M.g27c_status(optimizer=ro)["optimizer"]["installed"] is False


# =============================================================================
# 2. GB300 (`sm_103a`) GPU Tests
# =============================================================================


@requires_sm103
def test_gpu_ptx_all_specializations_zero_spill_atomic_div64_barrier_smem() -> None:
    rep = M.compile_all_specializations(save_ptx_dir=DEFAULT_PTX_DIR)
    assert rep["spill_free"], f"Spills detected: {rep['spilling_variants']}"
    assert rep["atomic_free"], f"Atomics detected: {rep['atomic_variants']}"
    assert rep["div64_free"], f"64-bit div/rem detected: {rep['div64_variants']}"
    assert rep["barrier_free"], f"Divergent barriers detected: {rep['barrier_variants']}"
    assert rep["smem_within_99kib_cap"], f"Over 99 KiB SMEM: {rep['over_smem_variants']}"
    expected_counts = {
        "_g27_stem_k3s2_fwd_kernel": 8,
        "_g27_stem_k3s2_wgrad_kernel": 4,
        "_g27_tma_conv3x3_s1_fprop_kernel": 8,
        "_g27_nhwc_pad_cin_kernel": 2,
        "_g27_part_reduce_kernel": 3,
        "_g27_cadamw_caut_pass1_partial_kernel": 1,
        "_g27_segsum_s1_kernel": 1,
        "_g27_segsum_s2_kernel": 1,
        "_g27_cadamw_caut_pass2_kernel": 1,
    }
    assert rep["per_kernel_counts"] == expected_counts
    assert rep["total_variants"] == 29


@requires_sm103
def test_gpu_opcheck_all_6_custom_ops() -> None:
    from torch.library import opcheck

    dev = torch.device("cuda", 0)
    for dt in (torch.bfloat16, torch.float16):
        # 1. `conv1x1_mm`
        x1 = torch.randn(2, 48, 12, 16, device=dev, dtype=dt).contiguous(memory_format=torch.channels_last).requires_grad_(True)
        w1 = torch.randn(40, 48, 1, 1, device=dev, dtype=dt).contiguous(memory_format=torch.channels_last).requires_grad_(True)
        b1 = torch.randn(40, device=dev, dtype=dt, requires_grad=True)
        opcheck(M.g27_conv1x1_mm_fwd_op, (x1, w1, b1))
        opcheck(M.g27_conv1x1_mm_fwd_op, (x1, w1.detach(), None))

        # 2. `stem_k3s2` (`Cin in {1, 3}`, odd spatial shape)
        for cin in (1, 3):
            xs = torch.randn(2, cin, 31, 35, device=dev, dtype=dt).contiguous(memory_format=torch.channels_last).requires_grad_(True)
            ws = torch.randn(64, cin, 3, 3, device=dev, dtype=dt).contiguous(memory_format=torch.channels_last).requires_grad_(True)
            bs = torch.randn(64, device=dev, dtype=dt, requires_grad=True)
            opcheck(M.g27_stem_k3s2_fwd_op, (xs, ws, bs))
            opcheck(M.g27_stem_k3s2_fwd_op, (xs, ws, None))

        # 3. `conv3x3_s1_sm103` (`16->48` & `16->128` TMA + sm100 bwd across NHWC & NCHW `tail_16`, `48->48` sm100 + pad64 wgrad)
        for cin, cout, h, w in [(16, 48, 17, 21), (16, 128, 16, 16), (48, 48, 256, 256)]:
            xc = torch.randn(1, cin, h, w, device=dev, dtype=dt).contiguous(memory_format=torch.channels_last).requires_grad_(True)
            wc = torch.randn(cout, cin, 3, 3, device=dev, dtype=dt).contiguous(memory_format=torch.channels_last).requires_grad_(True)
            bc = torch.randn(cout, device=dev, dtype=dt, requires_grad=True)
            opcheck(M.g27_conv3x3_s1_sm103_fwd_op, (xc, wc, bc))
        xc_nchw = torch.randn(2, 16, 17, 21, device=dev, dtype=dt, requires_grad=True)
        wc_128 = torch.randn(128, 16, 3, 3, device=dev, dtype=dt).contiguous(memory_format=torch.channels_last).requires_grad_(True)
        opcheck(M.g27_conv3x3_s1_sm103_fwd_op, (xc_nchw, wc_128, None))

    # Empty `N == 0` opcheck
    x0 = torch.empty((0, 16, 16, 16), device=dev, dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last).requires_grad_(True)
    w0 = torch.randn(48, 16, 3, 3, device=dev, dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last).requires_grad_(True)
    opcheck(M.g27_conv3x3_s1_sm103_fwd_op, (x0, w0, None))


@requires_sm103
def test_gpu_pillar_c1_conv1x1_mm_parity_strides_nchw_no_copy_and_edge_cases() -> None:
    dev = torch.device("cuda", 0)
    shapes = [
        (4, 48, 40, 32, 32, True),
        (4, 128, 2, 32, 32, False),
        (4, 64, 1, 33, 31, True),
        (2, 256, 1, 16, 16, True),
        (2, 64, 32, 24, 28, False),
        (2, 512, 256, 16, 16, False),
    ]
    for n, cin, cout, h, w, use_bias in shapes:
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            torch.manual_seed(n + cin + cout + h)
            mod = nn.Conv2d(cin, cout, kernel_size=1, bias=use_bias).to(device=dev, dtype=dt, memory_format=torch.channels_last)
            x0 = torch.randn((n, cin, h, w), device=dev, dtype=dt).contiguous(memory_format=torch.channels_last)
            dy0 = torch.randn((n, cout, h, w), device=dev, dtype=dt).contiguous(memory_format=torch.channels_last)

            # High-precision FP64 ground truth
            xr64 = x0.double().requires_grad_(True)
            wr64 = mod.weight.detach().double().requires_grad_(True)
            br64 = mod.bias.detach().double().requires_grad_(True) if mod.bias is not None else None
            yr64 = F.conv2d(xr64, wr64, br64)
            (yr64 * dy0.double()).sum().backward()

            with M.install_g27c(mod):
                M.reset_g27c_stats()
                mod.zero_grad(set_to_none=True)
                xm = x0.detach().clone().requires_grad_(True)
                ym = mod(xm)
                (ym * dy0).sum().backward()
                assert M.get_g27c_stats()["conv1x1_mm_hits"] == 1
                assert ym.is_contiguous(memory_format=torch.channels_last)
                assert xm.grad is not None and xm.grad.stride() == xm.stride()
                assert mod.weight.grad is not None and mod.weight.grad.stride() == mod.weight.stride()
                tol = 6e-3 if dt == torch.bfloat16 else (2e-3 if dt == torch.float16 else 2e-4)
                assert _metrics(ym, yr64)["rel_l2"] <= tol
                assert _metrics(xm.grad, xr64.grad)["rel_l2"] <= tol
                assert _metrics(mod.weight.grad, wr64.grad)["rel_l2"] <= tol
                if mod.bias is not None and br64 is not None:
                    assert mod.bias.grad is not None
                    assert _metrics(mod.bias.grad, br64.grad)["rel_l2"] <= tol

    # Autocast (`FP32` master weights + `BF16` activation -> FP32 `weight.grad` via `out_dtype=float32`!)
    mod_amp = nn.Conv2d(48, 40, kernel_size=1, bias=True).to(device=dev, dtype=torch.float32, memory_format=torch.channels_last)
    x_amp = torch.randn((2, 48, 32, 32), device=dev, dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last)
    dy_amp = torch.randn((2, 40, 32, 32), device=dev, dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last)
    xr_a = x_amp.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yr_a = mod_amp(xr_a)
    (yr_a * dy_amp).sum().backward()
    gw_ref_amp = mod_amp.weight.grad.detach().clone()
    gb_ref_amp = mod_amp.bias.grad.detach().clone()
    gx_ref_amp = xr_a.grad.detach().clone()
    yr64_amp = F.conv2d(x_amp.double(), mod_amp.weight.detach().to(torch.bfloat16).double(), mod_amp.bias.detach().to(torch.bfloat16).double())

    with M.install_g27c(mod_amp):
        mod_amp.zero_grad(set_to_none=True)
        xm_a = x_amp.detach().clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ym_a = mod_amp(xm_a)
        (ym_a * dy_amp).sum().backward()
        assert mod_amp.weight.grad.dtype == torch.float32 and mod_amp.weight.grad.stride() == mod_amp.weight.stride()
        assert _metrics(ym_a, yr64_amp)["rel_l2"] <= 3e-3
        assert _metrics(ym_a, yr_a)["rel_l2"] <= 4e-3
        assert _metrics(xm_a.grad, gx_ref_amp)["rel_l2"] <= 4e-3
        # Native `out_dtype=float32` avoids BF16 dW quantization!
        assert _metrics(mod_amp.weight.grad, gw_ref_amp)["rel_l2"] <= 1e-4
        assert _metrics(mod_amp.bias.grad, gb_ref_amp)["rel_l2"] <= 1e-4

    # Non-`channels_last` NCHW input (`#3079` §1): MUST delegate to `F.conv2d` without silent NHWC copy!
    with M.install_g27c(mod_amp):
        M.reset_g27c_stats()
        x_nchw = torch.randn((2, 48, 16, 16), device=dev, dtype=torch.float32, requires_grad=True)
        assert not M._is_true_nhwc_4d(x_nchw)
        y_nchw = mod_amp(x_nchw)
        y_nchw_ref = F.conv2d(x_nchw.detach(), mod_amp.weight.detach(), mod_amp.bias.detach())
        assert M.get_g27c_stats().get("conv1x1_mm_hits", 0) == 0
        assert M.get_g27c_stats()["conv1x1_fallback"] == 1
        assert y_nchw.stride() == y_nchw_ref.stride() and torch.equal(y_nchw, y_nchw_ref)

    # `ZeroTensor` & `_neg_view` inputs / `dy` + `torch.compile(fullgraph=True)` with `None` unused grad
    zt_x = torch._efficientzerotensor((2, 48, 8, 8), dtype=torch.bfloat16, device=dev)
    w_zt = torch.randn((40, 48, 1, 1), device=dev, dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last)
    y_zt = M.g27_conv1x1_mm_fwd_op(zt_x, w_zt, None)
    assert float(y_zt.abs().max()) == 0.0

    x_nv_base = torch.randn((2, 48, 8, 8), device=dev, dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last)
    y_nv = M.g27_conv1x1_mm_fwd_op(torch.ops.aten._neg_view.default(x_nv_base), w_zt, None)
    y_nv_ref = F.conv2d(-x_nv_base, w_zt, None)
    assert _metrics(y_nv, y_nv_ref)["rel_l2"] <= 2e-3

    c_mod = nn.Conv2d(16, 8, kernel_size=1, bias=True).to(device=dev, dtype=torch.bfloat16, memory_format=torch.channels_last)
    c_mod.bias.requires_grad_(False)
    with M.install_g27c(c_mod):
        comp_fn = torch.compile(lambda inp: c_mod(inp).sum(), fullgraph=True)
        xc_in = torch.randn((2, 16, 8, 8), device=dev, dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last)
        comp_fn(xc_in).backward()
        assert c_mod.weight.grad is not None and c_mod.bias.grad is None


@requires_sm103
def test_gpu_pillars_c2_c3_stem_and_conv3x3_sm103_even_odd_aspect_and_dynamo_dynamic() -> None:
    from gb300_speedup_lab.compile_stem.regional_compile import eval_eager_guard
    from torch._dynamo.utils import counters

    dev = torch.device("cuda", 0)

    # 1. Pillar `G27-C2` (`1->64` & `3->64, k=3, s=2, p=1`) across even & odd variable-aspect shapes (`#3079` §2)
    stem_shapes = [(1, 1), (2, 3), (33, 65), (511, 769), (540, 960), (1023, 1025), (1024, 1024)]
    for cin, use_bias in ((1, True), (3, False)):
        mod_s = nn.Conv2d(cin, 64, kernel_size=3, stride=2, padding=1, bias=use_bias).to(
            device=dev, dtype=torch.bfloat16, memory_format=torch.channels_last
        )
        with M.install_g27c(mod_s):
            for h, w in stem_shapes:
                n = 2 if (h * w <= 600_000) else 1
                torch.manual_seed(cin * 97 + h * 7 + w)
                x0 = torch.randn((n, cin, h, w), device=dev, dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last)
                exp_ho = (h + 2 * 1 - 3) // 2 + 1
                exp_wo = (w + 2 * 1 - 3) // 2 + 1
                dy0 = torch.randn((n, 64, exp_ho, exp_wo), device=dev, dtype=torch.bfloat16).contiguous(
                    memory_format=torch.channels_last
                )

                xr = x0.double().requires_grad_(True)
                wr = mod_s.weight.detach().double().requires_grad_(True)
                br = mod_s.bias.detach().double().requires_grad_(True) if mod_s.bias is not None else None
                yr = F.conv2d(xr, wr, br, stride=2, padding=1)
                assert yr.shape == (n, 64, exp_ho, exp_wo)
                (yr * dy0.double()).sum().backward()

                mod_s.zero_grad(set_to_none=True)
                xm = x0.detach().clone().requires_grad_(True)
                ym = mod_s(xm)
                assert ym.shape == (n, 64, exp_ho, exp_wo)
                (ym * dy0).sum().backward()
                assert _metrics(ym, yr)["rel_l2"] <= 5e-3
                assert xm.grad is not None and _metrics(xm.grad, xr.grad)["rel_l2"] <= 5e-3
                assert mod_s.weight.grad is not None and mod_s.weight.grad.stride() == mod_s.weight.stride()
                assert _metrics(mod_s.weight.grad, wr.grad)["rel_l2"] <= 5e-3

    # 2. Pillar `G27-C3` (`16->48`, `16->128`, `48->48`, `k=3, s=1, p=1`) across odd/even & `N*H*W >= 65536` +Determinism
    c3_specs = [
        (16, 48, False, [(1, 1), (2, 3), (33, 65), (257, 385), (512, 512)]),
        (16, 128, True, [(2, 3), (33, 65), (256, 256), (270, 480)]),
        (48, 48, False, [(17, 19), (257, 259), (512, 512)]),  # 257*259=66563 & 512*512=262144 hit `48->64` pad sm100!
    ]
    for cin, cout, use_bias, sh_list in c3_specs:
        mod_c = nn.Conv2d(cin, cout, kernel_size=3, stride=1, padding=1, bias=use_bias).to(
            device=dev, dtype=torch.bfloat16, memory_format=torch.channels_last
        )
        with M.install_g27c(mod_c):
            for h, w in sh_list:
                torch.manual_seed(cin * 13 + cout + h + w)
                x0 = torch.randn((2, cin, h, w), device=dev, dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last)
                dy0 = torch.randn((2, cout, h, w), device=dev, dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last)

                xr = x0.double().requires_grad_(True)
                wr = mod_c.weight.detach().double().requires_grad_(True)
                br = mod_c.bias.detach().double().requires_grad_(True) if mod_c.bias is not None else None
                yr = F.conv2d(xr, wr, br, stride=1, padding=1)
                (yr * dy0.double()).sum().backward()

                mod_c.zero_grad(set_to_none=True)
                xm1 = x0.detach().clone().requires_grad_(True)
                ym1 = mod_c(xm1)
                (ym1 * dy0).sum().backward()
                gw1 = mod_c.weight.grad.detach().clone()

                # Repeat determinism check (`0.0` bitwise diff!)
                mod_c.zero_grad(set_to_none=True)
                xm2 = x0.detach().clone().requires_grad_(True)
                ym2 = mod_c(xm2)
                (ym2 * dy0).sum().backward()
                assert torch.equal(ym1, ym2) and torch.equal(xm1.grad, xm2.grad) and torch.equal(gw1, mod_c.weight.grad)

                assert _metrics(ym1, yr)["rel_l2"] <= 5e-3
                assert xm1.grad is not None and _metrics(xm1.grad, xr.grad)["rel_l2"] <= 5e-3
                assert _metrics(gw1, wr.grad)["rel_l2"] <= 5e-3

    # NCHW `tail_16` input + `channels_last` weight seam (`G25-B1` -> `decoder.iter_corr.iter_fb_s4.0.conv_b`, `16->128`)
    for cout_nchw, h_n, w_n in ((128, 65, 97), (48, 64, 64)):
        mod_nchw = nn.Conv2d(16, cout_nchw, kernel_size=3, stride=1, padding=1, bias=False).to(
            device=dev, dtype=torch.bfloat16, memory_format=torch.channels_last
        )
        x_tail = torch.randn((2, 16, h_n, w_n), device=dev, dtype=torch.bfloat16)
        assert x_tail.is_contiguous() and not M._is_true_nhwc_4d(x_tail)
        dy_tail = torch.randn((2, cout_nchw, h_n, w_n), device=dev, dtype=torch.bfloat16).contiguous(
            memory_format=torch.channels_last
        )
        xr_t = x_tail.detach().clone().requires_grad_(True)
        yr_t = F.conv2d(xr_t, mod_nchw.weight, None, stride=1, padding=1)
        (yr_t * dy_tail).sum().backward()
        assert xr_t.grad is not None and mod_nchw.weight.grad is not None
        gx_t_ref = xr_t.grad.detach().clone()
        gw_t_ref = mod_nchw.weight.grad.detach().clone()

        with M.install_g27c(mod_nchw):
            M.reset_g27c_stats()
            mod_nchw.zero_grad(set_to_none=True)
            xm_t = x_tail.detach().clone().requires_grad_(True)
            ym_t = mod_nchw(xm_t)
            assert M.get_g27c_stats().get("conv3x3_s1_hits", 0) == 1
            assert ym_t.stride() == yr_t.stride()
            assert _metrics(ym_t, yr_t)["rel_l2"] <= 2e-3
            (ym_t * dy_tail).sum().backward()
            assert xm_t.grad is not None and xm_t.grad.stride() == xm_t.stride()
            assert mod_nchw.weight.grad is not None and mod_nchw.weight.grad.stride() == mod_nchw.weight.stride()
            assert _metrics(xm_t.grad, gx_t_ref)["rel_l2"] <= 2e-3
            assert _metrics(mod_nchw.weight.grad, gw_t_ref)["rel_l2"] <= 3e-3

    # Misaligned `+1`-sliced NHWC buffer fallback on 2D-TMA `16->48`
    raw_buf = torch.randn(2 * 32 * 32 * 16 + 7, device=dev, dtype=torch.bfloat16)
    x_mis = raw_buf[1 : 1 + 2 * 32 * 32 * 16].view(2, 32, 32, 16).permute(0, 3, 1, 2).requires_grad_(True)
    assert x_mis.data_ptr() % 16 != 0 and M._is_true_nhwc_4d(x_mis)
    w_mis = torch.randn(48, 16, 3, 3, device=dev, dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last).requires_grad_(True)
    y_mis = M.g27_conv3x3_s1_sm103_fwd_op(x_mis, w_mis, None)
    y_mis_ref = F.conv2d(x_mis.detach(), w_mis.detach(), None, stride=1, padding=1)
    assert torch.equal(y_mis, y_mis_ref)
    y_mis.sum().backward()
    assert x_mis.grad is not None and w_mis.grad is not None

    # 3. `torch.compile(dynamic=True, fullgraph=True)` + `eval_eager_guard()` variable-aspect val: 0 recompiles!
    torch._dynamo.reset()
    counters.clear()

    class _MiniPipe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.s = nn.Conv2d(3, 64, 3, stride=2, padding=1, bias=False)
            self.p = nn.Conv2d(64, 16, 1, bias=True)
            self.c = nn.Conv2d(16, 48, 3, stride=1, padding=1, bias=False)
            self.h = nn.Conv2d(48, 8, 1, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.h(F.silu(self.c(F.silu(self.p(F.silu(self.s(x)))))))

    pipe = _MiniPipe().to(device=dev, dtype=torch.bfloat16, memory_format=torch.channels_last)
    with M.install_g27c(pipe):
        c_pipe = torch.compile(pipe, dynamic=True, fullgraph=True)
        aspect_shapes = [(127, 193), (128, 128), (135, 240), (180, 320), (111, 149)]
        ug_after_first = 0
        for idx, (ah, aw) in enumerate(aspect_shapes):
            xa = torch.randn((2, 3, ah, aw), device=dev, dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last)
            xa.requires_grad_(True)
            c_pipe(xa).sum().backward()
            if idx == 0:
                ug_after_first = int(counters["stats"].get("unique_graphs", 0))
                with eval_eager_guard(), torch.no_grad():
                    xv = torch.randn((1, 3, 213, 377), device=dev, dtype=torch.bfloat16).contiguous(
                        memory_format=torch.channels_last
                    )
                    _ = c_pipe(xv)
        ug_final = int(counters["stats"].get("unique_graphs", 0))
        assert int(sum(counters["graph_break"].values())) == 0
        assert ug_after_first >= 1
        assert ug_final - ug_after_first == 0, f"Unexpected dynamic/val recompile: {ug_after_first} -> {ug_final}"
        # Positive control: distinct compiled function MUST increment unique_graphs!
        _ = torch.compile(lambda z: z * 2.0 + 1.0, fullgraph=True)(torch.ones((4,), device=dev))
        assert int(counters["stats"].get("unique_graphs", 0)) > ug_final


@requires_sm103
def test_gpu_pillar_c4_cadamw_bit_exact_state_dict_and_multi_stream() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import g13_det_muon_zclip_sm103 as g13
    from second_opt.optimizers.common import CautiousAdamW

    dev = torch.device("cuda", 0)
    g13.install_g13_det_muon_zclip()
    try:
        # Include > 2^24-element 2D matrix (`16,777,259 x 1` elems!), boundary sizes, plain 1D + cautious 2D, CWD True & False!
        raw_shapes = [
            ("caut_cwd_big24m", (16_777_259, 1), True, True, 0.02),
            ("caut_cwd_tail", (32, 33), True, True, 0.01),
            ("caut_nocwd", (257, 255), True, False, 0.03),
            ("caut_nowd_clamp", (64, 65), True, True, 0.0),
            ("plain_wd", (12_345,), False, False, 0.02),
        ]

        def _make_pair(seed: int = 123):
            torch.manual_seed(seed)
            ps_ref, ps_got = [], []
            grps_ref, grps_got = [], []
            for name, shp, is_caut, is_cwd, wd in raw_shapes:
                t0 = torch.randn(shp, device=dev, dtype=torch.float32) * 0.2
                pr = nn.Parameter(t0.clone())
                pg = nn.Parameter(t0.clone())
                ps_ref.append((name, pr))
                ps_got.append((name, pg))
                spec = dict(lr=1.5e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=wd, cautious=is_caut, cautious_wd=is_cwd, cautious_max_rescale=2.5)
                grps_ref.append({"params": [pr], **spec})
                grps_got.append({"params": [pg], **spec})
            opt_r = CautiousAdamW(grps_ref, use_triton=True, use_cudagraph=True)
            opt_g = CautiousAdamW(grps_got, use_triton=True, use_cudagraph=True)
            return ps_ref, opt_r, ps_got, opt_g

        ps_r, opt_r, ps_g, opt_g = _make_pair()
        cs_buf = torch.tensor(0.85, device=dev, dtype=torch.float32)
        opt_r._fused_clip_scale = cs_buf
        opt_g._fused_clip_scale = cs_buf

        with M.install_g27c(None, optimizer=opt_g):
            M.reset_g27c_stats()
            for step in range(5):
                # Step 2 tests `clip_scale == 0.0` (nonfinite gradient zeroing); Step 3 tests anti-aligned `1e-3` clamp!
                cs_buf.fill_(0.0 if step == 2 else (0.65 + 0.1 * step))
                torch.manual_seed(900 + step)
                for idx, ((nm, pr), (_, pg)) in enumerate(zip(ps_r, ps_g)):
                    if step == 3 and nm == "caut_nowd_clamp":
                        # Force opposite sign to previous exp_avg -> 0 aligned elements -> hits `max(frac, 1e-3)` & `caut_cap`!
                        m_prev = opt_r.state[pr]["exp_avg"]
                        g_t = -m_prev.sign() * (torch.rand_like(pr) + 0.1)
                    else:
                        g_t = torch.randn_like(pr) * (0.05 if idx == 0 else 0.3)
                    pr.grad = g_t.clone()
                    pg.grad = g_t.clone()
                opt_r.step()
                opt_g.step()

                for (nm, pr), (_, pg) in zip(ps_r, ps_g):
                    assert torch.equal(pr.data, pg.data), f"Param bit-exact mismatch on {nm} at step {step}"
                    assert torch.equal(opt_r.state[pr]["exp_avg"], opt_g.state[pg]["exp_avg"]), f"m mismatch on {nm}"
                    assert torch.equal(opt_r.state[pr]["exp_avg_sq"], opt_g.state[pg]["exp_avg_sq"]), f"v mismatch on {nm}"
                assert torch.equal(opt_r._fast_plan.caut_cnt_buf, opt_g._fast_plan.caut_cnt_buf)
            assert M.get_g27c_stats()["cadamw_i32_segsum_launches"] >= 2  # warmup + capture (then CUDAGraph replays!)

            # `state_dict()` / `load_state_dict()` cross-compatibility round-trip!
            sd_g = opt_g.state_dict()
            sd_r = opt_r.state_dict()
            assert list(sd_g.keys()) == list(sd_r.keys())

            _, opt_r_loaded, ps_g_from_r, opt_g_loaded = _make_pair(seed=777)
            opt_r_loaded.load_state_dict(copy.deepcopy(sd_g))
            opt_g_loaded.load_state_dict(copy.deepcopy(sd_r))
            with M.install_g27c(None, optimizer=opt_g_loaded):
                for pr_l, (_, pg_l) in zip([g["params"][0] for g in opt_r_loaded.param_groups], ps_g_from_r):
                    g_next = torch.randn_like(pr_l) * 0.1
                    pr_l.grad = g_next.clone()
                    pg_l.grad = g_next.clone()
                opt_r_loaded.step()
                opt_g_loaded.step()
                for pr_l, (_, pg_l) in zip([g["params"][0] for g in opt_r_loaded.param_groups], ps_g_from_r):
                    assert torch.equal(pr_l.data, pg_l.data)

            # Multi-stream scratch isolation check (`#3079` §3)
            plan_g = opt_g._fast_plan
            sched_g = M._OPT_STATES[id(opt_g)].sched_cache.get(plan_g)
            assert sched_g is not None
            s_a, s_b = torch.cuda.Stream(device=dev), torch.cuda.Stream(device=dev)
            b_a = sched_g.get_scratch(plan_g.device, int(s_a.cuda_stream))
            b_b = sched_g.get_scratch(plan_g.device, int(s_b.cuda_stream))
            assert b_a[0].data_ptr() != b_b[0].data_ptr() and b_a[1].data_ptr() != b_b[1].data_ptr()
    finally:
        g13.uninstall_g13_det_muon_zclip()
        torch.cuda.empty_cache()


@requires_sm103
def test_gpu_pillar_c4_okls_hybrid_zclip_nan_ema_and_unified_aux_cg() -> None:
    from gb300_speedup_lab.opt_ema.unified_aux_conv_normuon import patch_hybrid_optimizer_unified_aux_conv
    from gb300_speedup_lab.walnut_h4k4_lab import g13_walnut_fast_stack_v1 as fs
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos import ema_clip as ec
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import create_vos_optimizer

    dev = torch.device("cuda", 0)

    def _build_compact_rig():
        torch.manual_seed(42)
        m = build_vos_model(
            "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_attnres_n4",
            img_size=128,
            t_len=2,
            d_model=128,
            d_ff=256,
            dec_dim=128,
            stem_c4=128,
        ).to(device=dev)
        part = partition_vos_model(m)
        shard = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
        kw = {
            "mlp_lr": 0.001,
            "mlp_wd": 0.04,
            "mlp_ns_precond": "aol",
            "mlp_syrk_ns_mode": "auto",
            "aux_conv_lr": 0.001,
            "aux_conv_wd": 0.02,
            "aux_conv_ns_precond": "aol",
            "nesterov_alpha": 0.5,
            "sketch_seed": 42,
            "use_tma_syrk": True,
            "exact_cov_every": 1,
            "staggered_refresh": True,
            "refresh_freq": 3,
            "stag_max_chunks": 2,
            "schur_min_block": 64,
            "split_pole_streams": True,
            "max_refresh_streams": 2,
            "bg_staggered_refresh": True,
        }
        opt = create_vos_optimizer(
            name="hyb_norokls_normuon_v3",
            partition=part,
            sharding=shard,
            lr=0.02,
            aux_lr=0.001,
            weight_decay=0.004,
            embed_weight_decay=0.02,
            betas=(0.9, 0.95),
            eps=1e-8,
            shard_optimizer=True,
            kwargs=kw,
        )
        assert patch_hybrid_optimizer_unified_aux_conv(opt, use_cudagraph=True) is not None
        h_fs = fs.apply_walnut_fast_stack_v1(m, opt)
        zc = ec.FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
        assert ec.attach_clip_scale_to_optimizer(opt, zc)
        ema = ec.ShardedPowerModelEMA(m, [0.05], update_every=1, sharding=shard, shard_ema=True)
        params = [p for p in m.parameters() if p.requires_grad]
        return m, opt, zc, ema, params, h_fs

    m_ref, opt_ref, zc_ref, ema_ref, ps_ref, hfs_ref = _build_compact_rig()
    m_got, opt_got, zc_got, ema_got, ps_got, hfs_got = _build_compact_rig()
    try:
        assert opt_got.profile_timings is True
        h_g27 = M.install_g27c(m_got, optimizer=opt_got)
        try:
            assert opt_got.profile_timings is False
            M.reset_g27c_stats()
            # Steps 0..4 cover warmup, CUDAGraph capture & replay under `set_to_none=True`, staggered refresh (step 3),
            # AND injected NaN gradient at step 2 (`guard_nonfinite=True`)!
            for step in range(5):
                opt_ref.zero_grad(set_to_none=True)
                opt_got.zero_grad(set_to_none=True)
                torch.manual_seed(500 + step)
                frames = torch.randn((1, 2, 3, 128, 128), device=dev, dtype=torch.bfloat16)
                prompt = torch.zeros((1, 1, 128, 128), device=dev, dtype=torch.bfloat16)
                prompt[:, :, 32:96, 32:96] = 1.0

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss_r = m_ref(frames, prompt)["mask_logits"].float().pow(2).mean()
                    loss_g = m_got(frames, prompt)["mask_logits"].float().pow(2).mean()
                loss_r.backward()
                loss_g.backward()

                if step == 2:
                    # Inject NaN into first trainable gradient -> FusedGPUZClip sets `clip_scale == 0.0` on GPU!
                    ps_ref[0].grad.view(-1)[0] = float("nan")
                    ps_got[0].grad.view(-1)[0] = float("nan")
                    snap_params = [p.detach().clone() for p in ps_got]

                zc_ref.clip(ps_ref)
                zc_got.clip(ps_got)
                t_dict = opt_got.step()
                _ = opt_ref.step()
                ema_ref.update(step + 1, progress=0.1 * step)
                ema_got.update(step + 1, progress=0.1 * step)

                if step == 2:
                    assert float(zc_got.clip_scale.item()) == 0.0
                    assert math.isnan(float(zc_got.last_total_norm.item()))
                    # Every parameter & EMA tensor remains 100% finite (`NaN` gradient masked to `0.0` on GPU while
                    # prior momentum + weight decay advance identically to `opt_ref`!).
                    for p_before, p_after, p_ref_after in zip(snap_params, ps_got, ps_ref):
                        assert torch.isfinite(p_after).all()
                        assert torch.isfinite(p_after - p_before).all()
                        assert _metrics(p_after, p_ref_after)["cos"] >= 0.9999
                else:
                    assert isinstance(t_dict, dict)

            from gb300_speedup_lab.walnut_h4k4_lab import g14_opt_step_sm103 as g14

            # Also verify multi-stream `g14_batched_syrk_bf16` (`K*nc*(nc+1) >= 152`) persistent workspace isolation & bit-exactness!
            x_syrk_a = torch.randn((2, 1536, 1536), device=dev, dtype=torch.bfloat16) * 0.05
            x_syrk_b = torch.randn((2, 1536, 1536), device=dev, dtype=torch.bfloat16) * 0.05
            s_side, s_aux = torch.cuda.Stream(device=dev), torch.cuda.Stream(device=dev)
            with torch.cuda.stream(s_side):
                out_a_got = g14.g14_batched_syrk_bf16(x_syrk_a)
            with torch.cuda.stream(s_aux):
                out_b_got = g14.g14_batched_syrk_bf16(x_syrk_b)
            s_side.synchronize()
            s_aux.synchronize()

            st = M.get_g27c_stats()
            assert st.get("hybrid_zero_sync_steps", 0) == 5
            assert st.get("unified_aux_cg_captures", 0) >= 1
            assert st.get("unified_aux_cg_replays", 0) >= 1
            assert st.get("syrk_persistent_ws_launches", 0) >= 2
            # Multi-stream `_g14_syrk` workspace map holds non-aliasing buffers per `(dev_idx, stream_id)`!
            ws_ptrs = [buf.data_ptr() for buf in M._SYRK_STATE["ws_by_dev_stream"].values()]
            assert len(ws_ptrs) == len(set(ws_ptrs)) and len(ws_ptrs) >= 2

            for pr, pg in zip(ps_ref, ps_got):
                assert torch.isfinite(pg).all()
                assert _metrics(pg, pr)["cos"] >= 0.9999

            # Explicit `opt.set_profile_timings(True)` returns `_LazyResolveTimingDict` resolving positive GPU timings!
            opt_got.set_profile_timings(True)
            opt_got.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                m_got(frames, prompt)["mask_logits"].float().pow(2).mean().backward()
            zc_got.clip(ps_got)
            lazy_td = opt_got.step()
            assert isinstance(lazy_td, M._LazyResolveTimingDict) and not lazy_td._resolved
            assert float(lazy_td["aux_ms"]) > 0.0 and float(lazy_td["stats_ms"]) > 0.0 and lazy_td._resolved
        finally:
            h_g27.uninstall()

        # Verify clean restoration of `prev_profile_timings`, zero SYRK refs, persistent process-lifetime SYRK workspace
        # (preventing CUDAGraph UAF per `#3096 P2` & `#3098 P1-3`), and bit-exact SYRK parity!
        assert opt_got.profile_timings is True
        assert M._SYRK_STATE["refs"] == 0 and len(M._SYRK_STATE["ws_by_dev_stream"]) >= 2
        assert torch.equal(out_a_got, g14.g14_batched_syrk_bf16(x_syrk_a))
        assert torch.equal(out_b_got, g14.g14_batched_syrk_bf16(x_syrk_b))
    finally:
        hfs_got.uninstall()
        hfs_ref.uninstall()
        del m_ref, opt_ref, m_got, opt_got
        gc.collect()
        torch.cuda.empty_cache()


@requires_sm103
def test_gpu_lifecycle_faketensor_inference_mode_and_patch_surface_fingerprint() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import g13_walnut_fast_stack_v1 as FS
    from torch._subclasses.fake_tensor import FakeTensorMode

    dev = torch.device("cuda", 0)
    toy = _ToyConvComposite().to(device=dev, dtype=torch.bfloat16, memory_format=torch.channels_last)

    # 1. `patch_surface_fingerprint` before install vs after uninstall: zero residue!
    fp_before = FS.patch_surface_fingerprint(toy)
    with M.install_g27c(toy):
        # 2. `torch.inference_mode()`-first forward before autograd step: zero `is_inference()` leaks!
        with torch.inference_mode():
            xi = torch.randn((2, 3, 32, 32), device=dev, dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last)
            _ = toy.stem3(xi)
            xc = torch.randn((2, 16, 32, 32), device=dev, dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last)
            _ = toy.c1_48_40(toy.c3_16_48(xc))
        # Subsequent autograd step succeeds cleanly
        toy.zero_grad(set_to_none=True)
        xt = torch.randn((2, 16, 32, 32), device=dev, dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last)
        xt.requires_grad_(True)
        toy.c1_48_40(toy.c3_16_48(xt)).sum().backward()
        assert xt.grad is not None and toy.c1_48_40.weight.grad is not None

    fp_after = FS.patch_surface_fingerprint(toy)
    diff = FS.fingerprint_diff(fp_before, fp_after, common_only=False)
    assert diff == {"changed": [], "added": [], "removed": []}, f"Install/uninstall residue: {diff}"

    # 3. Two independent `FakeTensorMode` sessions never leak cross-mode fake tensors!
    for _sess in range(2):
        with FakeTensorMode():
            xf = torch.randn((2, 16, 32, 32), device=dev, dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last)
            xf.requires_grad_(True)
            wf = torch.randn((48, 16, 3, 3), device=dev, dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last)
            wf.requires_grad_(True)
            yf = M.g27_conv3x3_s1_sm103_fwd_op(xf, wf, None)
            yf.sum().backward()
            assert xf.grad is not None and wf.grad is not None


@requires_sm103
def test_gpu_v2_audit_regressions_autocast_f64_complex_0dim_and_opt_recapture() -> None:
    from gb300_speedup_lab.opt_ema.unified_aux_conv_normuon import patch_hybrid_optimizer_unified_aux_conv
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import create_vos_optimizer
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.library import opcheck

    dev = torch.device("cuda", 0)

    # 1. [P1-5] CUDA `complex64`/`complex128` on patched `nn.Conv2d(k=1)` AND direct `g27_conv1x1_mm_fwd_op`
    saved_tf32 = torch.backends.cuda.matmul.allow_tf32
    saved_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    saved_prec = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(271828)
        for dt in (torch.complex64, torch.complex128):
            tol = 1e-5 if dt == torch.complex64 else 1e-12
            c_cx = nn.Conv2d(4, 6, kernel_size=1, dtype=dt, device=dev)
            xc = torch.randn(2, 4, 5, 5, device=dev, dtype=dt).contiguous(memory_format=torch.channels_last).requires_grad_(True)
            dy = torch.randn(2, 6, 5, 5, device=dev, dtype=dt)

            # IEEE `complex128` ground truth (immune to any global cuDNN/cuBLAS TF32 backend overrides)
            xr_gt = xc.detach().to(torch.complex128).requires_grad_(True)
            wr_gt = c_cx.weight.detach().to(torch.complex128).requires_grad_(True)
            br_gt = c_cx.bias.detach().to(torch.complex128).requires_grad_(True)
            yr_gt = F.conv2d(xr_gt, wr_gt, br_gt)
            yr_gt.backward(dy.to(torch.complex128))
            gx_gt = xr_gt.grad.to(dt)
            gw_gt = wr_gt.grad.to(dt)
            gb_gt = br_gt.grad.to(dt)

            xr = xc.detach().clone().requires_grad_(True)
            wr_ref = c_cx.weight.detach().clone().requires_grad_(True)
            br_ref = c_cx.bias.detach().clone().requires_grad_(True)
            yr = F.conv2d(xr, wr_ref, br_ref)
            yr.backward(dy)

            with M.install_g27c(c_cx):
                c_cx.zero_grad(set_to_none=True)
                yg = c_cx(xc)
                assert torch.equal(yg, yr)
                yg.backward(dy)
                assert xc.grad is not None and torch.equal(xc.grad, xr.grad)
                assert c_cx.weight.grad is not None and torch.equal(c_cx.weight.grad, wr_ref.grad)
                assert c_cx.bias.grad is not None and torch.equal(c_cx.bias.grad, br_ref.grad)

            xc2 = xc.detach().clone().requires_grad_(True)
            wc2 = wr_ref.detach().clone().requires_grad_(True)
            bc2 = br_ref.detach().clone().requires_grad_(True)
            yd = M.g27_conv1x1_mm_fwd_op(xc2, wc2, bc2)
            yd.backward(dy)
            assert torch.allclose(xc2.grad, gx_gt, rtol=tol, atol=tol)
            assert torch.allclose(wc2.grad, gw_gt, rtol=tol, atol=tol)
            assert torch.allclose(bc2.grad, gb_gt, rtol=tol, atol=tol)
            opcheck(M.g27_conv1x1_mm_fwd_op, (xc2, wc2, bc2))
    finally:
        torch.set_float32_matmul_precision(saved_prec)
        torch.backends.cuda.matmul.allow_tf32 = saved_tf32
        torch.backends.cudnn.allow_tf32 = saved_cudnn_tf32

    # 2. [P1-6] & [P2-1] CUDA `Cin == 0`, `Cout == 0` / `H == 0` RuntimeError, `B == 0` + transposed weight, `(2,4,1,1)` NCHW, 1-ch stem
    with pytest.warns(UserWarning):
        c0 = nn.Conv2d(0, 3, kernel_size=1, device=dev, dtype=torch.bfloat16)
    with M.install_g27c(c0):
        x0 = torch.empty((2, 0, 3, 4), device=dev, dtype=torch.bfloat16, requires_grad=True)
        y0 = c0(x0)
        assert y0.shape == (2, 0, 3, 4)
        y0.sum().backward()
        assert x0.grad is not None and x0.grad.shape == (2, 0, 3, 4)
        assert c0.bias.grad is not None and float(c0.bias.grad.abs().max()) == 0.0
        opcheck(M.g27_conv1x1_mm_fwd_op, (x0, c0.weight, c0.bias))

    for bad_args in (
        (torch.empty((2, 3, 4, 4), device=dev, dtype=torch.bfloat16), torch.empty((0, 3, 1, 1), device=dev, dtype=torch.bfloat16), None),
        (torch.empty((2, 3, 0, 4), device=dev, dtype=torch.bfloat16), torch.empty((4, 3, 1, 1), device=dev, dtype=torch.bfloat16), None),
    ):
        with pytest.raises(RuntimeError):
            M.g27_conv1x1_mm_fwd_op(*bad_args)

    opcheck(
        M.g27_conv1x1_mm_fwd_op,
        (
            torch.empty((0, 4, 8, 8), device=dev, dtype=torch.bfloat16, requires_grad=True),
            torch.randn(4, 8, 1, 1, device=dev, dtype=torch.bfloat16).transpose(0, 1).requires_grad_(True),
            None,
        ),
    )
    opcheck(
        M.g27_conv1x1_mm_fwd_op,
        (
            torch.randn(2, 4, 1, 1, device=dev, dtype=torch.bfloat16, requires_grad=True),
            torch.randn(6, 4, 1, 1, device=dev, dtype=torch.bfloat16, requires_grad=True),
            None,
        ),
    )
    opcheck(
        M.g27_stem_k3s2_fwd_op,
        (
            torch.randn(2, 1, 7, 9, device=dev, dtype=torch.bfloat16, requires_grad=True),
            torch.randn(64, 1, 3, 3, device=dev, dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last).requires_grad_(True),
            None,
        ),
    )

    # 3. [P2-2] `grid.y > 65535` guard under `FakeTensorMode` (`W_out / 128 > 65535`)
    with FakeTensorMode():
        xw_wide = torch.empty((1, 16, 2, 65536 * 128), device=dev, dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last)
        ww_wide = torch.empty((48, 16, 3, 3), device=dev, dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last)
        assert not M._tma_conv3x3_s1_fprop_supported(xw_wide, ww_wide, None, 16, 48, 1, 2, 65536 * 128)
        yw_wide = M.g27_conv3x3_s1_sm103_fwd_op(xw_wide, ww_wide, None)
        assert yw_wide.shape == (1, 48, 2, 65536 * 128)

    # 4. [P2-3] `AutocastCUDA` never narrows `float64` bias/weight/input, and `float64` `db` preserves exact sum
    xf32 = torch.randn(2, 4, 4, 4, device=dev, dtype=torch.float32).contiguous(memory_format=torch.channels_last)
    wf32 = torch.randn(6, 4, 1, 1, device=dev, dtype=torch.float32).contiguous(memory_format=torch.channels_last)
    bf64 = torch.randn(6, device=dev, dtype=torch.float64)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError):
            M.g27_conv1x1_mm_fwd_op(xf32, wf32, bf64)

    xf64 = torch.zeros((1, 1, 1, 3), device=dev, dtype=torch.float64, requires_grad=True)
    wf64 = torch.ones((1, 1, 1, 1), device=dev, dtype=torch.float64, requires_grad=True)
    bf64_1 = torch.zeros((1,), device=dev, dtype=torch.float64, requires_grad=True)
    dy64 = torch.tensor([[[[float(2**30), 1.0, -float(2**30)]]]], device=dev, dtype=torch.float64)
    yf64 = M.g27_conv1x1_mm_fwd_op(xf64, wf64, bf64_1)
    yf64.backward(dy64)
    assert bf64_1.grad is not None and bf64_1.grad.dtype == torch.float64 and float(bf64_1.grad.item()) == 1.0

    # 5. [P1-2], [P1-3], [P2-4] `> 6` repeated opt install/uninstall CUDAGraph re-captures, `ca._fast_plan` preservation,
    # `beta2`/`normuon_eps` `cur_key` invalidation, and legacy 64-slot `cg_scalars_cpu` event ring
    torch.manual_seed(77)
    m_small = build_vos_model(
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_attnres_n4",
        img_size=64, t_len=2, d_model=64, d_ff=128, dec_dim=64, stem_c4=64,
    ).to(device=dev)
    part = partition_vos_model(m_small)
    shard = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    opt = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=part,
        sharding=shard,
        lr=0.02,
        aux_lr=0.001,
        weight_decay=0.004,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=True,
        kwargs={"mlp_lr": 0.001, "aux_conv_lr": 0.001, "use_tma_syrk": True},
    )
    u_opt = patch_hybrid_optimizer_unified_aux_conv(opt, use_cudagraph=True)
    assert u_opt is not None
    ca_opt = opt.aux_opt.aux_adam_opt

    fr = torch.randn((1, 2, 3, 64, 64), device=dev, dtype=torch.bfloat16)
    pr = torch.zeros((1, 1, 64, 64), device=dev, dtype=torch.bfloat16)

    def _step_once() -> None:
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_d = m_small(fr, pr)
            loss_all = sum(v.float().pow(2).mean() for v in out_d.values() if isinstance(v, torch.Tensor))
        assert isinstance(loss_all, torch.Tensor)
        loss_all.backward()
        for p in m_small.parameters():
            if p.requires_grad and p.grad is None:
                p.grad = torch.zeros_like(p)
        opt.step()

    _step_once()
    fast_plan_0 = ca_opt._fast_plan
    assert fast_plan_0 is not None

    for cyc in range(8):
        M.reset_g27c_stats()
        with M.install_g27c(optimizer=opt):
            assert ca_opt._fast_plan is fast_plan_0
            _step_once()  # warmup
            _step_once()  # capture
            _step_once()  # replay
            st_c = M.get_g27c_stats()
            assert st_c.get("unified_aux_cg_captures", 0) >= 1, f"Failed to re-capture on cycle {cyc}"
            assert st_c.get("unified_aux_cg_replays", 0) >= 1, f"Failed to replay on cycle {cyc}"
            assert st_c.get("cadamw_i32_segsum_launches", 0) >= 2, f"Failed CAdamW warmup+capture on cycle {cyc}"
            if cyc == 7:
                # Mutate `beta2` (`[P1-2]`): `cur_key` changes -> invalidates old graph and re-captures cleanly!
                caps_before = st_c["unified_aux_cg_captures"]
                u_opt.beta2 = 0.93
                _step_once()
                _step_once()
                assert M.get_g27c_stats()["unified_aux_cg_captures"] > caps_before
                # Exercise legacy 64-slot `cg_scalars_cpu` event-guarded path (`scalar_ring = None`)
                for pl in u_opt._group_plans.values():
                    saved_ring = getattr(pl, "cg_scalar_ring", None)
                    try:
                        pl.cg_scalar_ring = None
                        _step_once()
                        if pl.cg_scalars_cpu is not None and pl.cg_scalars_cpu.is_pinned():
                            evs = getattr(pl, "_g27_legacy_ring_events", None)
                            assert isinstance(evs, list) and any(e is not None for e in evs)
                    finally:
                        pl.cg_scalar_ring = saved_ring
        assert ca_opt._fast_plan is fast_plan_0

    del m_small, opt, u_opt, ca_opt, fast_plan_0
    gc.collect()
    torch.cuda.empty_cache()


# =============================================================================
# 3. Committed `full_g26` Stacked E2E A/B Benchmark & Atomic Artifact Generator
# =============================================================================


def _build_full_g26_plus_g27c_trainer(
    *,
    img: int,
    T: int,
    mbs: int,
    ga: int,
    precision: str,
    with_g27c_model: bool,
    with_g27c_opt: bool,
):
    """Assemble committed `full_g26` (`d1075f4`: `G23-B + G24-A1 + G24-A2 + G25-B1 + G25-B2 + G26-A + G26-B + G26-C`) +/- `G27-C`."""
    import torch.distributed as dist

    from gb300_speedup_lab.walnut_h4k4_lab import (
        g23_1024_hotspot_fusions_sm103 as G23,
        g23_mxfp8_m_align_sm103 as G23A,
        g24_1024_gmoe_decoder_opt_sm103 as G24A2,
        g24_hyena64_tc_fft_sm103 as G24A1,
        g25_1024_anchorcv_mfbank_sm103 as G25B2,
        g25_1024_decoder_stem_fusions_sm103 as G25B1,
        g26_1024_fp8sdpa_bwd_pad128_sm103 as G26A,
        g26_1024_gmoe_dau_swiglu_router_sm103 as G26C,
        g26_1024_hyena_prefft_bwd_sm103 as G26B,
    )

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    is_mx = precision.startswith("mxfp8")
    rel_relax = G23A.install_g23_geometry_relax() if is_mx else None
    G24A1.patch_g24_hyena64_tc_fft()
    h_25b2 = G25B2.install_g25b2()
    h_26b = G26B.install_g26b()
    handles: list[Any] = [h_25b2, h_26b]
    tr: Any = None

    def _pre_ddp(model: nn.Module) -> dict[str, Any]:
        rep_23b = G23.install_g23b(model, img=img, T=T)
        h_24a2 = G24A2.patch_gmoe_fused_sigmoid_router(model)
        h_25b1 = G25B1.install_g25b1(model)
        h_26a = G26A.install_g26a(model)
        h_26c = G26C.install_g26c(model, enable_router_gemm=True, enable_shared_mxfp8=is_mx)
        handles.extend([h_24a2, h_25b1, h_26a, h_26c])
        rep: dict[str, Any] = {
            "g23b": rep_23b,
            "g24a2": h_24a2.report,
            "g25b1": h_25b1.report,
            "g25b2": h_25b2.report,
            "g26a": h_26a.report,
            "g26c": h_26c.report,
        }
        if with_g27c_model:
            h_27m = M.install_g27c(model, optimizer=None)
            handles.append(h_27m)
            rep["g27c_model"] = h_27m.report["model"]
        return rep

    def _cleanup() -> None:
        for h in reversed(handles):
            with contextlib.suppress(Exception):
                h.uninstall()
        if tr is not None:
            with contextlib.suppress(Exception):
                G23.uninstall_g23b(tr.model)
            h_tr = getattr(tr, "h", None)
            if h_tr is not None and hasattr(h_tr, "uninstall"):
                with contextlib.suppress(Exception):
                    h_tr.uninstall()
        with contextlib.suppress(Exception):
            G24A1.unpatch_g24_hyena64_tc_fft()
        if rel_relax is not None:
            with contextlib.suppress(Exception):
                rel_relax()
        if dist.is_initialized():
            with contextlib.suppress(Exception):
                dist.destroy_process_group()

    try:
        cfg = G23.G23Cfg(img=img, T=T, mbs=mbs, ga=ga, precision=precision, compile_regions=True, ema=True)
        tr = G23.Trainer23(cfg, dev, pre_ddp_hook=_pre_ddp)
        if with_g27c_opt:
            h_27o = M.install_g27c(None, optimizer=tr.opt)
            handles.append(h_27o)
            if isinstance(getattr(tr, "patch_report", None), dict):
                tr.patch_report["g27c_opt"] = h_27o.report["optimizer"]
    except BaseException:
        _cleanup()
        raise

    return tr, _cleanup


def _audit_live_compiled_kernels() -> dict[str, Any]:
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    live = M.get_g27c_compiled_kernels()
    rows = []
    for key, ck in live.items():
        ptx, smem = M._extract_ptx_and_smem(ck)
        if not ptx:
            continue
        regs, stack, sp_st, sp_ld = ptxas_stats(ptx, arch="sm_103a")
        bars = scan(ptx)
        atoms = M._ATOMIC_RE.findall(ptx)
        div64s = M._DIV64_RE.findall(ptx)
        rows.append({
            "key": str(key),
            "regs": regs,
            "worst_bytes": max(stack, sp_st, sp_ld),
            "smem_B": smem,
            "atomics": len(atoms),
            "div64_ops": len(div64s),
            "divergent_barriers": len(bars),
        })
    return {
        "n_live_kernels": len(rows),
        "max_regs": max((r["regs"] for r in rows), default=0),
        "max_smem_B": max((r["smem_B"] for r in rows), default=0),
        "worst_spill_or_stack_B": max((r["worst_bytes"] for r in rows), default=0),
        "spill_free": all(r["worst_bytes"] == 0 for r in rows),
        "atomic_free": all(r["atomics"] == 0 for r in rows),
        "div64_free": all(r["div64_ops"] == 0 for r in rows),
        "barrier_free": all(r["divergent_barriers"] == 0 for r in rows),
        "smem_within_99kib_cap": all(r["smem_B"] <= M.SMEM_CAP_BYTES for r in rows),
    }


def _run_step0_with_route_capture(tr: Any) -> tuple[dict[str, Any], dict[str, torch.Tensor], list[torch.Tensor]]:
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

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
    assert set(ref_grads.keys()) == set(got_grads.keys()), (
        f"Gradient parameter key mismatch: missing={set(ref_grads) - set(got_grads)}, extra={set(got_grads) - set(ref_grads)}"
    )
    assert len(ref_routes) == len(got_routes) and len(ref_routes) > 0, (
        f"Routing capture count mismatch: {len(ref_routes)} vs {len(got_routes)}"
    )

    nontrivial_eps = 1e-8
    dot_all, na_all, nb_all = 0.0, 0.0, 0.0
    nontrivial_all_cos: dict[str, float] = {}
    nontrivial_stem_dec_cos: dict[str, float] = {}
    raw_stem_dec_cos: dict[str, float] = {}
    n_exact_zero = 0
    n_analytical_zero = 0
    max_analytical_zero_abs_diff = 0.0
    worst_nontrivial: dict[str, Any] | None = None
    worst_raw: dict[str, Any] | None = None

    for n, gb in ref_grads.items():
        ga = got_grads[n]
        assert ga.shape == gb.shape, f"Gradient shape mismatch for {n}: {ga.shape} != {gb.shape}"
        ga_d = ga.flatten().double()
        gb_d = gb.flatten().double()
        d_v = float(torch.dot(ga_d, gb_d))
        na_sq = float(ga_d.pow(2).sum())
        nb_sq = float(gb_d.pow(2).sum())
        na_norm = math.sqrt(na_sq)
        nb_norm = math.sqrt(nb_sq)
        max_abs = float((ga_d - gb_d).abs().max().item()) if ga_d.numel() > 0 else 0.0

        dot_all += d_v
        na_all += na_sq
        nb_all += nb_sq

        if na_sq == 0.0 and nb_sq == 0.0:
            raw_cos = 1.0
            n_exact_zero += 1
        elif na_sq == 0.0 or nb_sq == 0.0:
            raw_cos = 0.0
        else:
            raw_cos = d_v / math.sqrt(na_sq * nb_sq)

        rec = {
            "name": n,
            "cos": round(raw_cos, 6),
            "ref_norm": float(f"{nb_norm:.4e}"),
            "got_norm": float(f"{na_norm:.4e}"),
            "max_abs_diff": float(f"{max_abs:.4e}"),
        }
        if worst_raw is None or raw_cos < worst_raw["cos"]:
            worst_raw = rec

        is_stem_dec = any(k in n for k in ("stem.", "decoder.", "corr_enc.", "anchor_tok."))
        if is_stem_dec:
            raw_stem_dec_cos[n] = raw_cos

        if max(na_norm, nb_norm) < nontrivial_eps:
            if not (na_sq == 0.0 and nb_sq == 0.0):
                n_analytical_zero += 1
                max_analytical_zero_abs_diff = max(max_analytical_zero_abs_diff, max_abs)
        else:
            nontrivial_all_cos[n] = raw_cos
            if is_stem_dec:
                nontrivial_stem_dec_cos[n] = raw_cos
            if worst_nontrivial is None or raw_cos < worst_nontrivial["cos"]:
                worst_nontrivial = rec

    slot_flips, set_flips, total_slots = 0, 0, 0
    for ra, rb in zip(ref_routes, got_routes):
        assert ra.shape == rb.shape, f"Route tensor shape mismatch: {ra.shape} != {rb.shape}"
        total_slots += int(ra.numel())
        slot_flips += int((ra != rb).sum().item())
        ra_s, _ = torch.sort(ra, dim=-1)
        rb_s, _ = torch.sort(rb, dim=-1)
        set_flips += int((ra_s != rb_s).sum().item())

    min_nt_sd = round(min(nontrivial_stem_dec_cos.values()), 6) if nontrivial_stem_dec_cos else 1.0
    mean_nt_sd = round(statistics.mean(nontrivial_stem_dec_cos.values()), 6) if nontrivial_stem_dec_cos else 1.0
    return {
        "n_params_compared": len(ref_grads),
        "n_nontrivial_params": len(nontrivial_all_cos),
        "n_exact_zero_params": n_exact_zero,
        "n_analytical_zero_noise_params": n_analytical_zero,
        "max_analytical_zero_abs_diff": float(f"{max_analytical_zero_abs_diff:.4e}"),
        "global_grad_cos": round(dot_all / math.sqrt(max(na_all * nb_all, 1e-60)), 6),
        "min_nontrivial_param_grad_cos": round(min(nontrivial_all_cos.values()), 6) if nontrivial_all_cos else 1.0,
        "min_stem_dec_param_grad_cos": min_nt_sd,
        "mean_stem_dec_param_grad_cos": mean_nt_sd,
        "min_raw_unfiltered_stem_dec_param_grad_cos": round(min(raw_stem_dec_cos.values()), 6) if raw_stem_dec_cos else 1.0,
        "worst_nontrivial_param": worst_nontrivial,
        "worst_raw_param": worst_raw,
        "routing_slot_flip_frac": round(slot_flips / max(total_slots, 1), 8),
        "routing_set_flip_frac": round(set_flips / max(total_slots, 1), 8),
        "total_routing_slots": total_slots,
    }


def _worker_ptx(ptx_dir: Path, out_file: Path) -> None:
    shas = M.files_sha256()
    ptx_rep = M.compile_all_specializations(save_ptx_dir=ptx_dir)
    ptx_rep["files_sha256"] = shas
    ptx_rep["device_name"] = torch.cuda.get_device_name(0)
    assert (
        ptx_rep["spill_free"]
        and ptx_rep["atomic_free"]
        and ptx_rep["div64_free"]
        and ptx_rep["barrier_free"]
        and ptx_rep["smem_within_99kib_cap"]
    )
    out_file.write_text(json.dumps(ptx_rep, indent=2))


def _worker_ddp_gate(out_file: Path) -> None:
    from gb300_speedup_lab.compile_stem.regional_compile import eval_eager_guard
    from torch._dynamo.utils import counters

    shas = M.files_sha256()
    torch._dynamo.reset()
    counters.clear()
    M.reset_g27c_stats()
    tr_g, clean_g = _build_full_g26_plus_g27c_trainer(
        img=1024, T=8, mbs=2, ga=1, precision="bf16_fp8sdpa", with_g27c_model=True, with_g27c_opt=True
    )
    try:
        gate_losses, gate_ms, gate_opt_ms = [], [], []
        ug_warm = 0
        for i in range(6):
            if i == 2:
                ug_warm = int(counters["stats"].get("unique_graphs", 0))
                with eval_eager_guard(), torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    fr_val = torch.randn((1, 4, 3, 544, 960), device=tr_g.dev, dtype=torch.bfloat16)
                    pr_val = torch.zeros((1, 1, 544, 960), device=tr_g.dev, dtype=torch.bfloat16)
                    _ = tr_g.model(fr_val, pr_val, return_aux=False)
            st = tr_g.step(2000 + i, timed=False)
            gate_losses.append([round(float(x), 6) for x in st["loss"]])
            gate_ms.append(round(float(st["total_ms"]), 2))
            gate_opt_ms.append(round(float(st["opt_ms"]), 2))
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
            "opt_ms": gate_opt_ms,
            "patch_report": tr_g.patch_report,
            "g27c_stats": M.get_g27c_stats(),
        }
        assert ddp_gate["ddp_static_graph"] and ddp_gate["graph_breaks"] == 0 and ddp_gate["recompiles_steady_state"] == 0
        out_file.write_text(json.dumps(ddp_gate, indent=2))
    finally:
        clean_g()


def _worker_e2e_arm(
    *,
    img: int,
    T_len: int,
    prec: str,
    role: str,
    with_g27c_model: bool,
    with_g27c_opt: bool,
    ref_pt: Path,
    out_file: Path,
) -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import g23_1024_hotspot_fusions_sm103 as G23

    torch._dynamo.reset()
    M.reset_g27c_stats()
    tr, cleanup = _build_full_g26_plus_g27c_trainer(
        img=img,
        T=T_len,
        mbs=2,
        ga=2,
        precision=prec,
        with_g27c_model=with_g27c_model,
        with_g27c_opt=with_g27c_opt,
    )
    try:
        s0, grads, routes = _run_step0_with_route_capture(tr)
        if role == "base":
            torch.save({"grads": grads, "routes": routes}, ref_pt)
            del grads, routes
            gradcos_info = None
        else:
            ref_blob = torch.load(ref_pt, map_location="cpu", weights_only=True)
            gradcos_info = _compare_step0(ref_blob["grads"], ref_blob["routes"], grads, routes)
            del ref_blob, grads, routes

        if role == "aa_floor":
            assert gradcos_info is not None
            gradcos_info["step0_loss"] = [round(float(x), 6) for x in s0["loss"]]
            out_file.write_text(json.dumps(gradcos_info, indent=2))
            return

        for w in range(1, 4):
            tr.step(100 + w, timed=False)
        samples = [tr.step(200 + i, timed=False) for i in range(6)]
        t_list = [float(s["total_ms"]) for s in samples]
        opt_list = [float(s["opt_ms"]) for s in samples]
        fwd_list = [float(s["fwd_ms"]) for s in samples]
        bwd_list = [float(s["bwd_ms"]) for s in samples]
        if hasattr(tr.opt, "request_refresh"):
            tr.opt.request_refresh()
        s_ref_step = tr.step(250, timed=False)
        b_timed = tr.step(300, timed=True)
        bk = G23.bucketize(b_timed["buckets"])
        res: dict[str, Any] = {
            "median_ms": round(statistics.median(t_list), 2),
            "mean_ms": round(statistics.mean(t_list), 2),
            "min_ms": round(min(t_list), 2),
            "max_ms": round(max(t_list), 2),
            "samples_ms": [round(x, 2) for x in t_list],
            "median_opt_ms": round(statistics.median(opt_list), 2),
            "samples_opt_ms": [round(x, 2) for x in opt_list],
            "refresh_total_ms": round(float(s_ref_step["total_ms"]), 2),
            "refresh_opt_ms": round(float(s_ref_step["opt_ms"]), 2),
            "median_fwd_ms": round(statistics.median(fwd_list), 2),
            "median_bwd_ms": round(statistics.median(bwd_list), 2),
            "timed_1_stem_ms": round(float(bk["1_stem"]["total_ms"]), 2),
            "timed_4c_decoder_ms": round(float(bk["4c_decoder"]["total_ms"]), 2),
            "step0_loss": [round(float(x), 6) for x in s0["loss"]],
            "step300_loss": [round(float(x), 6) for x in b_timed["loss"]],
        }
        if gradcos_info is not None:
            assert gradcos_info["global_grad_cos"] >= 0.999, f"Low global_grad_cos: {gradcos_info}"
            assert gradcos_info["max_analytical_zero_abs_diff"] <= 1e-6, f"Analytical-zero drift: {gradcos_info}"
            if prec == "bf16_fp8sdpa":
                assert gradcos_info["min_nontrivial_param_grad_cos"] >= 0.999, f"Low BF16 param grad cos: {gradcos_info}"
                assert gradcos_info["min_stem_dec_param_grad_cos"] >= 0.999, f"Low BF16 stem/dec grad cos: {gradcos_info}"
            else:
                assert gradcos_info["min_stem_dec_param_grad_cos"] >= 0.99, f"Low G23-A stem/dec grad cos: {gradcos_info}"
            res["step0_gradcos"] = gradcos_info
            res["patch_report"] = tr.patch_report
            res["g27c_stats"] = M.get_g27c_stats()
            if with_g27c_model and with_g27c_opt:
                res["live_ptx"] = _audit_live_compiled_kernels()
        out_file.write_text(json.dumps(res, indent=2))
    finally:
        cleanup()


def _run_subworker(test_path: Path, args_list: list[str], out_file: Path) -> dict[str, Any]:
    env_gpu = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    cp = subprocess.run(
        [sys.executable, "-B", str(test_path), *args_list, "--worker-out", str(out_file)],
        capture_output=True,
        text=True,
        env=env_gpu,
    )
    if cp.returncode != 0:
        raise RuntimeError(f"Subworker {args_list} failed (rc={cp.returncode}):\n{cp.stdout}\n{cp.stderr}")
    return json.loads(out_file.read_text())


def run_full_benchmark_suite(out_json: Path, ptx_dir: Path) -> dict[str, Any]:
    t_start = time.time()
    mod_path = _LAB / "g27_1024_conv_okls_sm103.py"
    test_path = Path(__file__).resolve()
    assert mod_path.stat().st_mtime <= test_path.stat().st_mtime, (
        f"Require MOD_mtime <= TEST_mtime ({mod_path.stat().st_mtime} vs {test_path.stat().st_mtime})"
    )
    shas = M.files_sha256()

    # Keep parent orchestrator at 0 MiB CUDA footprint so every child arm owns 100% of GB300 250 GiB HBM!
    scratch_dir = Path("/home/catid/gb300_runs/alf_128m/cache/g27c_bench_scratch")
    if scratch_dir.exists():
        shutil.rmtree(scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Subprocess pure-CPU pytest verification
        env_cpu = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
        cp_cpu = subprocess.run(
            [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", str(test_path)],
            capture_output=True,
            text=True,
            env=env_cpu,
        )
        if cp_cpu.returncode != 0:
            raise RuntimeError(f"CPU pytest failed:\n{cp_cpu.stdout}\n{cp_cpu.stderr}")

        # 2. Subprocess GB300 GPU pytest verification (caller holds `/tmp/gb300_gpu1.lock`)
        env_gpu = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        cp_gpu = subprocess.run(
            [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", str(test_path)],
            capture_output=True,
            text=True,
            env=env_gpu,
        )
        if cp_gpu.returncode != 0:
            raise RuntimeError(f"GPU pytest failed:\n{cp_gpu.stdout}\n{cp_gpu.stderr}")

        # 3. 100% Specialization PTX audit (isolated subprocess)
        ptx_rep = _run_subworker(test_path, ["--mode", "_worker_ptx", "--ptx-dir", str(ptx_dir)], scratch_dir / "ptx.json")
        dev_name = str(ptx_rep.pop("device_name", "NVIDIA GB300"))
        ptx_rep["files_sha256"] = shas

        # 4. Dynamo + DDP(static_graph=True) + variable-aspect `eval_eager_guard()` gate (`1024:8, ga=1`)
        ddp_gate = _run_subworker(test_path, ["--mode", "_worker_ddp_gate"], scratch_dir / "ddp_gate.json")

        # 5. Full `1024:16, mbs=2, ga=2` E2E A/B + A/A Rerun Floor + Step-0 GradCos + Routing Flip Rate on `full_g26`
        e2e_configs = [
            ("1024_16_bf16_fp8sdpa", 1024, 16, "bf16_fp8sdpa"),
            ("1024_16_mxfp8_nvfp4mlp_fp8sdpa", 1024, 16, "mxfp8_nvfp4mlp_fp8sdpa"),
        ]
        e2e_results: dict[str, Any] = {}
        live_ptx_rep: dict[str, Any] = {}

        for label, img, T_len, prec in e2e_configs:
            arms: dict[str, Any] = {"files_sha256": shas}
            ref_pt = scratch_dir / f"step0_ref_{label}.pt"

            # Baseline `A0 = committed full_g26`
            base_res = _run_subworker(
                test_path,
                [
                    "--mode", "_worker_e2e_arm",
                    "--img", str(img), "--T", str(T_len), "--prec", prec,
                    "--role", "base", "--g27-model", "0", "--g27-opt", "0",
                    "--ref-pt", str(ref_pt),
                ],
                scratch_dir / f"{label}_base.json",
            )
            arms["full_g26_base"] = base_res

            # Same-stack A/A rerun floor
            aa_res = _run_subworker(
                test_path,
                [
                    "--mode", "_worker_e2e_arm",
                    "--img", str(img), "--T", str(T_len), "--prec", prec,
                    "--role", "aa_floor", "--g27-model", "0", "--g27-opt", "0",
                    "--ref-pt", str(ref_pt),
                ],
                scratch_dir / f"{label}_aa.json",
            )
            arms["full_g26_base_aa_rerun_floor"] = aa_res

            for arm_key, en_m, en_o in [
                ("g27c_conv_only", True, False),
                ("g27c_full", True, True),
            ]:
                if arm_key == "g27c_conv_only" and prec != "mxfp8_nvfp4mlp_fp8sdpa":
                    continue
                cand_res = _run_subworker(
                    test_path,
                    [
                        "--mode", "_worker_e2e_arm",
                        "--img", str(img), "--T", str(T_len), "--prec", prec,
                        "--role", "candidate",
                        "--g27-model", "1" if en_m else "0",
                        "--g27-opt", "1" if en_o else "0",
                        "--ref-pt", str(ref_pt),
                    ],
                    scratch_dir / f"{label}_{arm_key}.json",
                )
                sub_live = cand_res.pop("live_ptx", None)
                if isinstance(sub_live, dict) and sub_live.get("n_live_kernels", 0) >= live_ptx_rep.get("n_live_kernels", 0):
                    live_ptx_rep = sub_live

                base_med = base_res["median_ms"]
                med = cand_res["median_ms"]
                cand_res["ranges_non_overlapping"] = bool(cand_res["max_ms"] < base_res["min_ms"])
                cand_res["delta_median_ms"] = round(med - base_med, 2)
                cand_res["delta_pct"] = round(100.0 * (med - base_med) / base_med, 3)
                cand_res["delta_opt_ms"] = round(cand_res["median_opt_ms"] - base_res["median_opt_ms"], 2)
                cand_res["delta_refresh_total_ms"] = round(
                    cand_res["refresh_total_ms"] - base_res["refresh_total_ms"], 2
                )
                cand_res["delta_refresh_opt_ms"] = round(
                    cand_res["refresh_opt_ms"] - base_res["refresh_opt_ms"], 2
                )
                cand_res["timed_1_stem_delta_ms"] = round(
                    cand_res["timed_1_stem_ms"] - base_res["timed_1_stem_ms"], 2
                )
                cand_res["timed_4c_decoder_delta_ms"] = round(
                    cand_res["timed_4c_decoder_ms"] - base_res["timed_4c_decoder_ms"], 2
                )
                arms[arm_key] = cand_res

            if ref_pt.exists():
                ref_pt.unlink()
            e2e_results[label] = arms
    finally:
        if scratch_dir.exists():
            shutil.rmtree(scratch_dir, ignore_errors=True)

    live_ptx_rep["files_sha256"] = shas
    assert (
        live_ptx_rep.get("n_live_kernels", 0) > 0
        and live_ptx_rep["spill_free"]
        and live_ptx_rep["atomic_free"]
        and live_ptx_rep["div64_free"]
        and live_ptx_rep["barrier_free"]
        and live_ptx_rep["smem_within_99kib_cap"]
    )

    shas_final = M.files_sha256()
    assert shas == shas_final, "Files changed during benchmark execution!"

    bf16_full = e2e_results["1024_16_bf16_fp8sdpa"]["g27c_full"]
    g23a_full = e2e_results["1024_16_mxfp8_nvfp4mlp_fp8sdpa"]["g27c_full"]
    summary = {
        "pass": bool(
            cp_cpu.returncode == 0
            and cp_gpu.returncode == 0
            and ptx_rep["spill_free"]
            and ptx_rep["atomic_free"]
            and ptx_rep["div64_free"]
            and ptx_rep["barrier_free"]
            and ptx_rep["smem_within_99kib_cap"]
            and live_ptx_rep["spill_free"]
            and ddp_gate["ddp_static_graph"]
            and ddp_gate["graph_breaks"] == 0
            and ddp_gate["recompiles_steady_state"] == 0
            and bf16_full["delta_median_ms"] < 0.0
            and g23a_full["delta_median_ms"] < 0.0
            and bf16_full["step0_gradcos"]["global_grad_cos"] >= 0.9999
            and bf16_full["step0_gradcos"]["min_nontrivial_param_grad_cos"] >= 0.999
            and g23a_full["step0_gradcos"]["global_grad_cos"] >= 0.999
        ),
        "bf16_delta_median_ms": bf16_full["delta_median_ms"],
        "g23a_delta_median_ms": g23a_full["delta_median_ms"],
        "bf16_global_grad_cos": bf16_full["step0_gradcos"]["global_grad_cos"],
        "bf16_min_nontrivial_param_grad_cos": bf16_full["step0_gradcos"]["min_nontrivial_param_grad_cos"],
        "g23a_global_grad_cos": g23a_full["step0_gradcos"]["global_grad_cos"],
        "g23a_min_stem_dec_param_grad_cos": g23a_full["step0_gradcos"]["min_stem_dec_param_grad_cos"],
        "ptx_variants_audited": ptx_rep["total_variants"],
        "ptx_worst_spill_B": ptx_rep["worst_spill_or_stack_B"],
    }
    assert summary["pass"], f"G27-C summary gate failed: {summary}"

    payload = {
        "wave": "G27-C",
        "module": "gb300_speedup_lab/walnut_h4k4_lab/g27_1024_conv_okls_sm103.py",
        "files_sha256": shas_final,
        "stale_sections": [],
        "summary": summary,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "host": os.uname().nodename,
        "device": dev_name,
        "torch_version": torch.__version__,
        "elapsed_s": round(time.time() - t_start, 2),
        "pilot_ablations": M.PILOT_ABLATIONS,
        "cpu_pytest": {
            "files_sha256": shas_final,
            "returncode": cp_cpu.returncode,
            "stdout_tail": cp_cpu.stdout.strip().splitlines()[-3:],
        },
        "gpu_pytest": {
            "files_sha256": shas_final,
            "returncode": cp_gpu.returncode,
            "stdout_tail": cp_gpu.stdout.strip().splitlines()[-3:],
        },
        "ptx_sm103a_gate": ptx_rep,
        "live_compiled_ptx_gate": live_ptx_rep,
        "ddp_static_graph_dynamo_gate": ddp_gate,
        "e2e_full_g26_ab": e2e_results,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True))
    os.replace(tmp, out_json)
    assert mod_path.stat().st_mtime <= test_path.stat().st_mtime <= out_json.stat().st_mtime
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["all", "ptx", "_worker_ptx", "_worker_ddp_gate", "_worker_e2e_arm"],
        default="all",
    )
    ap.add_argument("--json", type=Path, default=DEFAULT_BENCH_JSON)
    ap.add_argument("--ptx-dir", type=Path, default=DEFAULT_PTX_DIR)
    ap.add_argument("--worker-out", type=Path, default=None)
    ap.add_argument("--img", type=int, default=1024)
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--prec", type=str, default="bf16_fp8sdpa")
    ap.add_argument("--role", choices=["base", "aa_floor", "candidate"], default="base")
    ap.add_argument("--g27-model", type=int, default=0)
    ap.add_argument("--g27-opt", type=int, default=0)
    ap.add_argument("--ref-pt", type=Path, default=None)
    args = ap.parse_args()
    if args.mode == "ptx":
        rep = M.compile_all_specializations(save_ptx_dir=args.ptx_dir)
        print(json.dumps(rep, indent=2))
    elif args.mode == "_worker_ptx":
        assert args.worker_out is not None
        _worker_ptx(args.ptx_dir, args.worker_out)
    elif args.mode == "_worker_ddp_gate":
        assert args.worker_out is not None
        _worker_ddp_gate(args.worker_out)
    elif args.mode == "_worker_e2e_arm":
        assert args.worker_out is not None and args.ref_pt is not None
        _worker_e2e_arm(
            img=args.img,
            T_len=args.T,
            prec=args.prec,
            role=args.role,
            with_g27c_model=bool(args.g27_model),
            with_g27c_opt=bool(args.g27_opt),
            ref_pt=args.ref_pt,
            out_file=args.worker_out,
        )
    else:
        rep = run_full_benchmark_suite(args.json, args.ptx_dir)
        print(json.dumps(rep["e2e_full_g26_ab"], indent=2))


if __name__ == "__main__":
    main()
