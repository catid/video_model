#!/usr/bin/env python3
"""Tests + GB300 live gates & stacked `full_g25` E2E A/B benchmarks for Track `G26-A` (`sm_103a`).

Modes:
  cpu     [--json OUT]   hygiene, per-model-isolated refcounted/deepcopy/generation/buried-safe lifecycle, hook opt-out,
                         FP64 autograd gradcheck & adjoint parity (incl. odd non-divisible spatial boundary windows),
                         FakeTensor exact shape/dtype/stride/non-aliasing across all 5 `g26_sm103::*` custom ops,
                         ZeroTensor / `_neg_view` / AutocastCPU (`float64`-preserving), `opcheck`, Dynamo `fullgraph=True`
                         `unique_graphs` `recompiles_steady == 0` + positive recompile control, and stamped JSON check
  ptxas   --json OUT     100% eligible specialization `sm_103a` ptxas gate (`-O3` and `-O3 -lineinfo --regAllocOptLevel=2`)
                         across all 13 `_g26_*` Triton kernels (`0/0/0 B` stack/spills, `0` atomics, `0` `div64`,
                         `0` divergent barriers, `SMEM <= 99 KiB`), preserving saved PTX under `/home`
  gpu     --json OUT     CUDA `opcheck` (`test_aot_dispatch_dynamic`), `ZeroTensor`/`_neg_view`/`AutocastCUDA` (`float64`
                         `1e12 + 1.0` preserved), cold Step-0 + warm Step-1 bitwise parity (`BLHD` & `BHLD`, `return_kv`,
                         `v0_resid`, 3D K-RoPE), `#3017` `s_max < 0, LSE > 1` + extreme `LSE` (`-85`) + `min(LSE) < 1`
                         guards, BF16 cooldown toggle, zero steady throwaway leak, and 4-attention-block `1024:16` A/B
  ddp     --json OUT     `ws=1 DDP(static_graph=True)` (`1024:8, mbs=2, ga=1`) stacked on `full_g25 + g26a`
  bench   --json OUT     Stacked `full_g25` (`G23-B + G25-A/G24-A1 + G24-A2 + G25-B1 + G25-B2`) vs `full_g25_g26a`
                         Trainer23 `1024:{16,8}` `mbs=2, ga=2` untimed steady-state E2E step (`bf16_fp8sdpa` & `G23-A`)
  compare --json OUT     A/B medians, bucket deltas, grad cosines, SHA-256 stamp audit, and summary gate
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import copy
import glob
import inspect
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_LAB = _HERE.parent
_REPO = _LAB.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab import g26_1024_fp8sdpa_bwd_pad128_sm103 as G  # noqa: E402

RESULTS: dict[str, Any] = {}
CACHE = Path(os.environ.get("G26A_CACHE", "/home/catid/gb300_runs/alf_128m/cache/tmp_fp8k/g26_gate"))
SAVED_PTX_DIR = CACHE / "ptx" / "saved_sm103a_triton"
DEFAULT_BENCH_JSON = Path("/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g26a_fp8sdpa_bwd_pad128_gb300_bench.json")

PTXAS_FLAG_SETS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("O3", ("-O3",)),
    ("RA2_lineinfo", ("-O3", "-lineinfo", "--regAllocOptLevel=2")),
)
SMEM_CAP: int = 99 * 1024

WANT_KERNELS: set[str] = {
    "_g26_do_quant_kvpad_partials_kernel",
    "_g26_exact_guard_and_kvpad_partials_kernel",
    "_g26_finalize_do_scales_and_guard_kernel",
    "_g26_fixup_sub88_dq_rows_kernel",
    "_g26_ds_observe_guarded_kernel",
    "_g26_fa3d_q_prep_bwd_kernel",
    "_g26_fa3d_kv_prep_bwd_kernel",
    "_g26_reduce_bwd_parts_kernel",
    "_g26_add_rmsnorm_fwd_kernel",
    "_g26_asymkv_pool_fwd_kernel",
    "_g26_rmsnorm_asymkv_unpool_dsum_bwd_kernel",
    "_g26_reduce_dw_parts_kernel",
    "_g26_asymkv_unpool_add3_bwd_kernel",
}


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().double(), b.detach().double()
    if not (torch.isfinite(af).all() and torch.isfinite(bf).all()):
        return float("inf")
    return float((af - bf).norm() / bf.norm().clamp_min(1e-30))


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().double().reshape(-1), b.detach().double().reshape(-1)
    if not (torch.isfinite(af).all() and torch.isfinite(bf).all()):
        return -1.0
    na, nb = float(af.norm()), float(bf.norm())
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float((af @ bf) / (na * nb))


def _unique_graphs(du: Any) -> int:
    return int(du.counters["stats"].get("unique_graphs", 0))


# =============================================================================
# 1. CPU / Pytest Suite ($0.00 Rule-1 Gate)
# =============================================================================


class _TinyAttnCompositeCPU(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        from second_opt.vos.attention_3d import FlashAttention3D
        from second_opt.vos.models import VOSHybridBlock

        self.blk_a = VOSHybridBlock(
            d_model=256,
            d_ff=512,
            kind="A",
            l_cache=(4, 8, 8),
            head_dim=128,
            film_mode="none",
            asym_kv_pool=True,
            asym_kv_min_hw=2,
        )
        self.blk_h = VOSHybridBlock(
            d_model=256,
            d_ff=512,
            kind="A",
            l_cache=(4, 8, 8),
            head_dim=128,
            film_mode="none",
            asym_kv_pool=False,
        )
        self.fa_standalone = FlashAttention3D(
            d_model=256,
            n_heads=2,
            head_dim=128,
            asym_kv_pool=True,
            asym_kv_stride=2,
            asym_kv_min_hw=2,
        )

    def forward(self, x: torch.Tensor, thw: tuple[int, int, int], n_pre: int) -> tuple[torch.Tensor, torch.Tensor]:
        y1 = self.blk_a.forward_flat_registers_pending(x, None, grid_thw=thw, n_prefix_tokens=n_pre)
        y2 = self.fa_standalone(y1, grid_thw=thw, n_prefix_tokens=n_pre)
        return y1, y2


def test_cpu_hygiene() -> None:
    src = (_LAB / "g26_1024_fp8sdpa_bwd_pad128_sm103.py").read_text() + Path(__file__).read_text()
    forbidden = [
        "." + "gemini",
        "subquadratic_ops" + "_torch",
        "apache-tvm" + "-ffi",
        "warp" + "-lang",
        "import " + "quack",
        "nvSub" + "quadratic",
        "sam" + "3",
        "gpt-6-" + "astra",
    ]
    assert not [f for f in forbidden if f in src]
    assert set(G.files_sha256()) == set(G.TOUCHED)
    for fn in (
        G._make_g26_fa3d_forward_from_qkv,
        G._make_g26_asym_fa3d_forward_from_qkv,
        G._make_g26_standalone_fa3d_forward,
        G._make_g26_blk_run_norm1_qkv_pending,
    ):
        assert "data_ptr" not in inspect.getsource(fn)
    RESULTS["hygiene"] = True


def test_cpu_lifecycle_isolation_refcount_deepcopy_buried_and_hooks() -> None:
    torch.manual_seed(11)
    m1 = _TinyAttnCompositeCPU().eval()
    m2 = copy.deepcopy(m1).eval()
    thw = (2, 4, 4)
    n_pre = 2
    x = torch.randn(2, n_pre + 2 * 4 * 4, 256)

    y1_ref, y2_ref = m1(x, thw, n_pre)
    assert G.g26a_status(m1) == {"installed": False, "refs": 0}
    assert G.g26a_status(m2) == {"installed": False, "refs": 0}

    # 1. Per-model isolation: installing on m1 leaves m2 completely untouched
    h1 = G.install_g26a(m1)
    assert G.g26a_status(m1)["installed"] is True and G.g26a_status(m1)["refs"] == 1
    assert G.g26a_status(m2) == {"installed": False, "refs": 0}
    for sub2 in m2.modules():
        assert "_forward_from_qkv" not in sub2.__dict__
        assert "_run_norm1_qkv_pending" not in sub2.__dict__

    # CPU execution matches reference
    y1_p, y2_p = m1(x, thw, n_pre)
    assert _rel(y1_p, y1_ref) <= 1e-6 and _rel(y2_p, y2_ref) <= 1e-6

    # 2. Refcount increment + mismatched options ValueError + copy/deepcopy token sharing
    h2 = G.install_g26a(m1)
    assert G.g26a_status(m1)["refs"] == 2
    try:
        G.install_g26a(m1, enable_kv_pad128=False)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError on mismatched install_g26a options")

    h2_copy = copy.copy(h2)
    h2_deep = copy.deepcopy(h2)
    r_copy = h2_copy.uninstall()
    assert r_copy["refs"] == 1 and G.g26a_status(m1)["refs"] == 1
    # Calling uninstall on deep-copied or original h2 must be a no-op (shared _release_token!)
    assert h2_deep.uninstall()["already_released"] is True
    assert h2.uninstall()["already_released"] is True
    assert G.g26a_status(m1)["refs"] == 1

    # 3. Final uninstall leaves zero __dict__ residue; stale generation handle cannot touch re-installed generation
    exp_tot = h1.report["total_patched"]
    r_fin = G.uninstall_g26a(m1)
    assert r_fin == {"uninstalled": exp_tot, "buried": 0, "refs": 0}
    assert G.g26a_status(m1) == {"installed": False, "refs": 0}
    for sub1 in m1.modules():
        assert "_forward_from_qkv" not in sub1.__dict__
        assert "_run_norm1_qkv_pending" not in sub1.__dict__
        assert "forward" not in sub1.__dict__

    h_gen2 = G.install_g26a(m1)
    assert G.g26a_status(m1)["refs"] == 1
    # h1 was from gen 1 (not yet called via h1.uninstall()) -> stale_handle guard must protect gen 2!
    r_stale = h1.uninstall()
    assert r_stale.get("stale_handle") is True and G.g26a_status(m1)["refs"] == 1
    assert h_gen2.uninstall()["refs"] == 0
    assert G.g26a_status(m1)["installed"] is False

    # 4. Buried foreign wrapper pass-through + forward/backward hook opt-out
    counts = {"outer": 0, "pre_hook": 0, "bwd_hook": 0}
    with G.install_g26a(m1):
        inner_fn = m1.fa_standalone.forward

        def outer_fwd(*a: Any, **kw: Any) -> Any:
            counts["outer"] += 1
            return inner_fn(*a, **kw)

        m1.fa_standalone.forward = outer_fwd  # type: ignore[method-assign]
        hk_pre = m1.fa_standalone.wq.register_forward_pre_hook(
            lambda _m, _inp: counts.__setitem__("pre_hook", counts["pre_hook"] + 1)
        )
        hk_bwd = m1.blk_a.norm1.register_full_backward_hook(
            lambda _m, _gi, _go: counts.__setitem__("bwd_hook", counts["bwd_hook"] + 1)
        )
        try:
            xg = x.detach().clone().requires_grad_(True)
            ya, yb = m1(xg, thw, n_pre)
            (ya.sum() + yb.sum()).backward()
            assert counts["outer"] == 1 and counts["pre_hook"] == 1 and counts["bwd_hook"] == 1
        finally:
            hk_pre.remove()
            hk_bwd.remove()

    # Exiting `with` kept outer_fwd intact and deactivated our buried wrapper cleanly
    assert m1.fa_standalone.__dict__.get("forward") is outer_fwd
    ya2, yb2 = m1(x, thw, n_pre)
    assert counts["outer"] == 2
    assert _rel(ya2, y1_ref) <= 1e-6 and _rel(yb2, y2_ref) <= 1e-6
    del m1.fa_standalone.__dict__["forward"]
    RESULTS["lifecycle"] = True


def test_cpu_fp64_gradcheck_and_analytical_parity() -> None:
    gen = torch.Generator().manual_seed(2026)

    # 1. Exact adjoint dot-product identity <P(x), y> == <x, P^T(y)> in float64 across s in {2, 3, 4} & odd (H, W)
    for B, R, T, H, W, s, C in ((2, 3, 3, 5, 7, 2, 16), (1, 0, 2, 7, 5, 3, 12), (2, 2, 3, 6, 9, 4, 8)):
        L_q = R + T * H * W
        L_kv, _, _, _ = G._validate_asymkv_geom(B, L_q, R, T, H, W, s)
        x = torch.randn(B * L_q, C, dtype=torch.float64, generator=gen)
        y = torch.randn(B * L_kv, C, dtype=torch.float64, generator=gen)
        px = torch.ops.g26_sm103.asymkv_pool_fwd.default(x, B, L_q, R, T, H, W, s)
        pty = torch.ops.g26_sm103.asymkv_unpool_add3_bwd.default(y, y, y, B, L_q, R, T, H, W, s, C, False, True, False)
        lhs = float((px * y).sum().item())
        rhs = float((x * pty).sum().item())
        assert abs(lhs - rhs) / max(abs(lhs), 1e-12) <= 1e-13, (lhs, rhs)

    # 2. FP64 autograd.gradcheck on _G26BF16Norm1AsymKVQKVFn (with & without pending_res, odd spatial boundary windows)
    for has_res, H, W, s in ((True, 4, 4, 2), (False, 5, 7, 2), (True, 5, 4, 3)):
        B, R, T, C, Cout = 1, 2, 2, 8, 8
        L_q = R + T * H * W
        x = (torch.randn(B * L_q, C, dtype=torch.float64, generator=gen) * 0.5).requires_grad_(True)
        res = (torch.randn(B * L_q, C, dtype=torch.float64, generator=gen) * 0.5).requires_grad_(True) if has_res else None
        nw = (torch.ones(C, dtype=torch.float64) + 0.1 * torch.randn(C, dtype=torch.float64, generator=gen)).requires_grad_(True)
        wq = (torch.randn(Cout, C, dtype=torch.float64, generator=gen) * 0.3).requires_grad_(True)
        wk = (torch.randn(Cout, C, dtype=torch.float64, generator=gen) * 0.3).requires_grad_(True)
        wv = (torch.randn(Cout, C, dtype=torch.float64, generator=gen) * 0.3).requires_grad_(True)
        if has_res:
            assert torch.autograd.gradcheck(
                lambda xx, rr, w_n, a, b, c: G._G26BF16Norm1AsymKVQKVFn.apply(
                    xx, rr, w_n, a, b, c, B, L_q, R, T, H, W, s, 1e-5
                ),
                (x, res, nw, wq, wk, wv),
                eps=1e-6,
                atol=1e-4,
            )
        else:
            assert torch.autograd.gradcheck(
                lambda xx, w_n, a, b, c: G._G26BF16Norm1AsymKVQKVFn.apply(
                    xx, None, w_n, a, b, c, B, L_q, R, T, H, W, s, 1e-5
                )[1:],
                (x, nw, wq, wk, wv),
                eps=1e-6,
                atol=1e-4,
            )

    # 3. FP64 autograd.gradcheck on _G26StandaloneFA3DAsymKVQKVFn
    for H, W, s in ((4, 6, 2), (5, 7, 3)):
        B, R, T, C, Cout = 1, 1, 2, 8, 8
        L_q = R + T * H * W
        x = (torch.randn(B * L_q, C, dtype=torch.float64, generator=gen) * 0.5).requires_grad_(True)
        wq = (torch.randn(Cout, C, dtype=torch.float64, generator=gen) * 0.3).requires_grad_(True)
        wk = (torch.randn(Cout, C, dtype=torch.float64, generator=gen) * 0.3).requires_grad_(True)
        wv = (torch.randn(Cout, C, dtype=torch.float64, generator=gen) * 0.3).requires_grad_(True)
        assert torch.autograd.gradcheck(
            lambda xx, a, b, c: G._G26StandaloneFA3DAsymKVQKVFn.apply(xx, a, b, c, B, L_q, R, T, H, W, s, False),
            (x, wq, wk, wv),
            eps=1e-6,
            atol=1e-4,
        )
    RESULTS["gradcheck_fp64"] = True


def _assert_fake_matches_real(op: Any, args: tuple[Any, ...]) -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    real = op(*args)
    with FakeTensorMode(allow_non_fake_inputs=True) as mode:
        fake_args = tuple(mode.from_tensor(t) if isinstance(t, torch.Tensor) else t for t in args)
        fake = op(*fake_args)
    reals = real if isinstance(real, tuple) else (real,)
    fakes = fake if isinstance(fake, tuple) else (fake,)
    assert len(reals) == len(fakes)
    in_ptrs = {t.data_ptr() for t in args if isinstance(t, torch.Tensor) and t.numel() > 0}
    out_ptrs: set[int] = set()
    for r, f in zip(reals, fakes):
        assert r.shape == f.shape and r.dtype == f.dtype and r.stride() == f.stride(), (
            op,
            r.shape,
            f.shape,
            r.stride(),
            f.stride(),
        )
        if r.numel() > 0:
            assert r.data_ptr() not in in_ptrs, f"Output aliases input in {op}"
            assert r.data_ptr() not in out_ptrs, f"Outputs alias each other in {op}"
            out_ptrs.add(r.data_ptr())


def test_cpu_faketensor_compile_opcheck_zerotensor_autocast() -> None:
    import torch._dynamo as dynamo
    import torch._dynamo.utils as du

    # 1. Exact FakeTensor parity across all 5 `g26_sm103::*` custom ops (normal & 0-sized dims)
    for B, R, T, H, W, s, C, has_res in ((2, 2, 2, 4, 4, 2, 128, True), (1, 0, 2, 3, 5, 2, 128, False), (0, 2, 2, 4, 4, 2, 128, True)):
        L_q = R + T * H * W
        L_kv, _, _, _ = G._validate_asymkv_geom(B, L_q, R, T, H, W, s)
        M_q, M_kv = B * L_q, B * L_kv
        x = torch.randn(M_q, C, dtype=torch.bfloat16)
        res = torch.randn(M_q, C, dtype=torch.bfloat16) if has_res else torch.empty(0, dtype=torch.bfloat16)
        nw = torch.ones(C, dtype=torch.float32)
        wq = torch.randn(C, C, dtype=torch.bfloat16)
        wk = torch.randn(C, C, dtype=torch.bfloat16)
        wv = torch.randn(C, C, dtype=torch.bfloat16)
        _assert_fake_matches_real(
            torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_fwd.default,
            (x, res, nw, wq, wk, wv, B, L_q, R, T, H, W, s, 1e-6, has_res),
        )
        rstd = torch.ones(M_q, dtype=torch.float32)
        hq = torch.randn(M_q, C, dtype=torch.bfloat16)
        hkv = torch.randn(M_kv, C, dtype=torch.bfloat16)
        gq = torch.randn(M_q, C, dtype=torch.bfloat16)
        gk = torch.randn(M_kv, C, dtype=torch.bfloat16)
        gv = torch.randn(M_kv, C, dtype=torch.bfloat16)
        for ndh, ndnw, ndwq in ((True, True, True), (False, True, False), (False, False, False)):
            _assert_fake_matches_real(
                torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_bwd.default,
                (
                    x, nw, rstd, hq, hkv, wq, wk, wv, x, gq, gk, gv,
                    B, L_q, R, T, H, W, s, 1e-6,
                    has_res, True, True, True, ndh, ndnw, ndwq, ndwq, ndwq,
                ),
            )
        _assert_fake_matches_real(torch.ops.g26_sm103.asymkv_pool_fwd.default, (x, B, L_q, R, T, H, W, s))
        _assert_fake_matches_real(
            torch.ops.g26_sm103.asymkv_unpool_add3_bwd.default,
            (gq, gk, gv, B, L_q, R, T, H, W, s, C, True, True, True),
        )

    # FakeTensor parity on `s15_exec_bwd_kvpad128` (including 0-batch & v0 broadcast shape)
    for B_s, has_v0 in ((1, True), (0, False)):
        Lq_s, Lkv_s, H_s, D_s, R_s = 18, 10, 2, 128, 2
        q_s = torch.randn(B_s, Lq_s, H_s, D_s, dtype=torch.bfloat16)
        k_s = torch.randn(B_s, Lkv_s, H_s, D_s, dtype=torch.bfloat16)
        v_s = torch.randn(B_s, Lkv_s, H_s, D_s, dtype=torch.bfloat16)
        v0_s = torch.randn(1 if B_s > 0 else 0, Lkv_s, 1, D_s, dtype=torch.bfloat16) if has_v0 else torch.empty(0, dtype=torch.bfloat16)
        qw_s = torch.ones(D_s, dtype=torch.float32)
        kw_s = torch.ones(D_s, dtype=torch.float32)
        vl_s = torch.zeros(H_s, dtype=torch.float32)
        rq_s = torch.ones(B_s * Lq_s, H_s, dtype=torch.float32)
        rk_s = torch.ones(B_s * Lkv_s, H_s, dtype=torch.float32)
        cq_s = torch.ones(Lq_s - R_s, D_s // 2, dtype=torch.float32)
        sq_s = torch.zeros(Lq_s - R_s, D_s // 2, dtype=torch.float32)
        ck_s = torch.ones(Lkv_s - R_s, D_s // 2, dtype=torch.float32)
        sk_s = torch.zeros(Lkv_s - R_s, D_s // 2, dtype=torch.float32)
        qf8 = torch.zeros(B_s, H_s, Lq_s, D_s, dtype=torch.float8_e4m3fn)
        kf8 = torch.zeros(B_s, H_s, Lkv_s, D_s, dtype=torch.float8_e4m3fn)
        vf8 = torch.zeros(B_s, H_s, Lkv_s, D_s, dtype=torch.float8_e4m3fn)
        o_s = torch.randn(B_s, H_s, Lq_s, D_s, dtype=torch.bfloat16)
        do_s = torch.randn(B_s, H_s, Lq_s, D_s, dtype=torch.bfloat16)
        emp_bf = torch.empty(0, dtype=torch.bfloat16)
        st_s = torch.ones(B_s, H_s, Lq_s, 1, dtype=torch.float32) * 3.0
        sc_s = torch.ones(4, dtype=torch.float32)
        ring_e = torch.empty(0, dtype=torch.int32)
        pm_s = torch.zeros(7, dtype=torch.int64)
        _assert_fake_matches_real(
            torch.ops.g26_sm103.s15_exec_bwd_kvpad128.default,
            (
                q_s, k_s, v_s, v0_s, qw_s, kw_s, vl_s, rq_s, rk_s, cq_s, sq_s, ck_s, sk_s,
                qf8, kf8, vf8, o_s, do_s, emp_bf, emp_bf, st_s, sc_s, ring_e, ring_e, pm_s,
                0.0883883476, 0.25, 1.0, R_s, True, True, True, has_v0, has_v0, False, False, True,
            ),
        )

    # 2. CPU opcheck + ZeroTensor + _neg_view + AutocastCPU (preserving float64 `1e12 + 1.0`)
    B, R, T, H, W, s, C = 1, 2, 2, 4, 4, 2, 128
    L_q = R + T * H * W
    M_q = B * L_q
    x_op = torch.randn(M_q, C, dtype=torch.float32)
    r_op = torch.randn(M_q, C, dtype=torch.float32)
    nw_op = torch.ones(C, dtype=torch.float32)
    w_op = torch.randn(C, C, dtype=torch.float32)
    torch.library.opcheck(
        torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_fwd.default,
        (x_op, r_op, nw_op, w_op, w_op, w_op, B, L_q, R, T, H, W, s, 1e-6, True),
        test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
    )
    torch.library.opcheck(
        torch.ops.g26_sm103.asymkv_pool_fwd.default,
        (x_op, B, L_q, R, T, H, W, s),
        test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
    )

    zt = torch.ops.aten._efficientzerotensor.default((M_q, C), dtype=torch.float32, device=torch.device("cpu"))
    neg_v = -x_op
    ys_zt, _, _, _, q_zt, _, _ = torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_fwd.default(
        neg_v, zt, nw_op, w_op, w_op, w_op, B, L_q, R, T, H, W, s, 1e-6, True
    )
    assert torch.isfinite(ys_zt).all() and torch.isfinite(q_zt).all()

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        _, _, _, _, q_ac16, _, _ = torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_fwd.default(
            x_op, r_op, nw_op, w_op, w_op, w_op, B, L_q, R, T, H, W, s, 1e-6, True
        )
        assert q_ac16.dtype == torch.bfloat16
        # Float64 precision must NOT be silently downcast under autocast (`1e12 + 1.0` exact check!)
        x64 = torch.full((M_q, C), 1e12, dtype=torch.float64)
        r64 = torch.ones((M_q, C), dtype=torch.float64)
        nw64 = torch.ones((C,), dtype=torch.float64)
        w64 = torch.eye(C, dtype=torch.float64)
        xs64, _, _, _, q64, _, _ = torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_fwd.default(
            x64, r64, nw64, w64, w64, w64, B, L_q, R, T, H, W, s, 1e-12, True
        )
        assert xs64.dtype == torch.float64 and q64.dtype == torch.float64
        assert bool((xs64 - 1e12 == 1.0).all())

    # 3. Dynamo `fullgraph=True` `unique_graphs` delta (`recompiles_steady == 0`) + positive recompile control!
    dynamo.reset()
    du.counters.clear()

    def _fn_compile(xx: torch.Tensor, rr: torch.Tensor, flag_scale: int = 1) -> torch.Tensor:
        xs, qq, kk, vv = G.g26_bf16_norm1_asymkv_qkv(
            xx, rr, nw_op, w_op, w_op, w_op, B, L_q, R, T, H, W, s, 1e-6
        )
        return (xs.sum() + qq.sum() + kk.sum() + vv.sum()) * flag_scale

    c_fn = torch.compile(_fn_compile, backend="aot_eager", fullgraph=True)
    for step_i in range(3):
        xi = torch.randn(M_q, C, requires_grad=True)
        ri = torch.randn(M_q, C, requires_grad=True)
        c_fn(xi, ri, 1).backward()
        if step_i == 0:
            ug_after_warm = _unique_graphs(du)
    ug_after_steady = _unique_graphs(du)
    assert ug_after_warm >= 1
    assert (ug_after_steady - ug_after_warm) == 0, f"Unexpected steady recompile: {ug_after_steady} vs {ug_after_warm}"
    assert int(sum(du.counters["graph_break"].values())) == 0
    # Positive recompile control: changing integer specialization arg `flag_scale` MUST increment `unique_graphs`!
    c_fn(torch.randn(M_q, C, requires_grad=True), torch.randn(M_q, C, requires_grad=True), 2).backward()
    ug_pos_ctrl = _unique_graphs(du)
    assert ug_pos_ctrl > ug_after_steady, f"Positive recompile control failed to increment unique_graphs: {ug_pos_ctrl}"
    dynamo.reset()

    # 4. `#3027`/`#3029` Invalid dtype / shape validation parity (eager AND FakeTensorMode must both raise ValueError!)
    from torch._subclasses.fake_tensor import FakeTensorMode

    L_kv_v, _, _, _ = G._validate_asymkv_geom(B, L_q, R, T, H, W, s)
    M_kv_v = B * L_kv_v
    bad_calls = [
        (
            torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_fwd.default,
            (x_op, r_op, torch.ones(C + 1), w_op, w_op, w_op, B, L_q, R, T, H, W, s, 1e-6, True),
        ),
        (
            torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_fwd.default,
            (x_op, r_op, nw_op, torch.ones((C, C), dtype=torch.complex64), w_op, w_op, B, L_q, R, T, H, W, s, 1e-6, True),
        ),
        (
            torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_bwd.default,
            (
                x_op, nw_op, torch.ones(M_q, dtype=torch.bfloat16), x_op, torch.ones(M_kv_v, C),
                w_op, w_op, w_op, x_op, x_op, torch.ones(M_kv_v, C), torch.ones(M_kv_v, C),
                B, L_q, R, T, H, W, s, 1e-6, True, True, True, True, True, True, True, True, True,
            ),
        ),
        (
            torch.ops.g26_sm103.asymkv_pool_fwd.default,
            (torch.ones((M_q, C), dtype=torch.complex64), B, L_q, R, T, H, W, s),
        ),
        (
            torch.ops.g26_sm103.asymkv_unpool_add3_bwd.default,
            (x_op, torch.ones((M_kv_v + 1, C)), torch.ones((M_kv_v, C)), B, L_q, R, T, H, W, s, C, True, True, True),
        ),
        (
            torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_bwd.default,
            (
                x_op, nw_op, torch.ones(M_q, dtype=torch.float32), x_op.to(torch.bfloat16), torch.ones(M_kv_v, C, dtype=torch.float32),
                w_op, w_op, w_op, x_op, x_op, torch.ones(M_kv_v, C), torch.ones(M_kv_v, C),
                B, L_q, R, T, H, W, s, 1e-6, True, True, True, True, True, True, True, True, True,
            ),
        ),
        (
            torch.ops.g26_sm103.s15_exec_bwd_kvpad128.default,
            (
                torch.randn(1, 18, 2, 128, dtype=torch.bfloat16),
                torch.randn(1, 10, 2, 128, dtype=torch.bfloat16),
                torch.randn(1, 10, 2, 128, dtype=torch.bfloat16),
                torch.empty(0, dtype=torch.bfloat16),
                torch.ones(128, dtype=torch.float32),
                torch.ones(128, dtype=torch.float32),
                torch.zeros(2, dtype=torch.float32),
                torch.ones(18, 2, dtype=torch.float32),
                torch.ones(10, 2, dtype=torch.float32),
                torch.ones(16, 64, dtype=torch.float32),
                torch.zeros(16, 64, dtype=torch.float32),
                torch.ones(8, 64, dtype=torch.float32),
                torch.zeros(8, 64, dtype=torch.float32),
                torch.zeros(1, 2, 18, 128, dtype=torch.float8_e4m3fn),
                torch.zeros(1, 2, 10, 128, dtype=torch.float8_e4m3fn),
                torch.zeros(1, 2, 10, 128, dtype=torch.float8_e4m3fn),
                torch.randn(1, 2, 18, 128, dtype=torch.bfloat16),
                torch.randn(1, 2, 18, 128, dtype=torch.bfloat16),
                torch.empty(0, dtype=torch.bfloat16),
                torch.empty(0, dtype=torch.bfloat16),
                torch.ones(1, 2, 18, 1, dtype=torch.float32),
                torch.ones(4, dtype=torch.float32),
                torch.empty(0, dtype=torch.int32),
                torch.empty(0, dtype=torch.int32),
                torch.zeros(3, dtype=torch.int64),  # invalid plan_meta (< 7 elements) -> ValueError!
                0.0883883476, 0.25, 1.0, 2, True, True, True, False, False, False, False, True,
            ),
        ),
    ]
    for bad_op, bad_args in bad_calls:
        for use_fake in (False, True):
            try:
                if use_fake:
                    with FakeTensorMode(allow_non_fake_inputs=True) as fmode:
                        f_args = tuple(fmode.from_tensor(t) if isinstance(t, torch.Tensor) else t for t in bad_args)
                        bad_op(*f_args)
                else:
                    bad_op(*bad_args)
            except ValueError:
                pass
            else:
                raise AssertionError(f"Expected ValueError for {bad_op} (fake={use_fake})")

    RESULTS["faketensor_compile_opcheck"] = True


def test_cpu_v2_p1_p2_regressions() -> None:
    """Dedicated CPU regression suite covering `#3044` P1-2..P1-8 & P2-3 contracts."""
    import gc
    import types
    import weakref

    from second_opt.vos.attention_3d import FlashAttention3D
    from second_opt.vos.fp8_linear import FP8Config, FP8Linear
    from gb300_speedup_lab.fp8_trunk import fa3d_fused_fp8_sdpa as s15

    # [P1-2] opcheck on bf16_norm1_asymkv_qkv_bwd with BF16 activations + FP32 & transposed master weights (B=2 and B=0)
    for B_v in (2, 0):
        Lq_v, Lkv_v, C_v = 12, 6, 64
        Mq_v, Mkv_v = B_v * Lq_v, B_v * Lkv_v
        x_eff = torch.randn(Mq_v, C_v, dtype=torch.bfloat16)
        nw = torch.ones(C_v, dtype=torch.float32)
        rstd = torch.ones(Mq_v, dtype=torch.float32)
        hq = torch.randn(Mq_v, C_v, dtype=torch.bfloat16)
        hkv = torch.randn(Mkv_v, C_v, dtype=torch.bfloat16)
        wq_t = torch.randn(C_v, C_v, dtype=torch.float32).t()  # non-contiguous FP32 master weight!
        wk_f = torch.randn(C_v, C_v, dtype=torch.float32)
        wv_b = torch.randn(C_v, C_v, dtype=torch.bfloat16)
        dsum = torch.randn(Mq_v, C_v, dtype=torch.bfloat16)
        gq = torch.randn(Mq_v, C_v, dtype=torch.bfloat16)
        gk = torch.randn(Mkv_v, C_v, dtype=torch.bfloat16)
        gv = torch.randn(Mkv_v, C_v, dtype=torch.bfloat16)
        _assert_fake_matches_real(
            torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_bwd.default,
            (
                x_eff, nw, rstd, hq, hkv, wq_t, wk_f, wv_b, dsum, gq, gk, gv,
                B_v, Lq_v, 0, 3, 2, 2, 2, 1e-6,
                True, True, True, True, True, True, True, True, True,
            ),
        )
        torch.library.opcheck(
            torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_bwd.default,
            (
                x_eff, nw, rstd, hq, hkv, wq_t, wk_f, wv_b, dsum, gq, gk, gv,
                B_v, Lq_v, 0, 3, 2, 2, 2, 1e-6,
                True, True, True, True, True, True, True, True, True,
            ),
        )

    # [P1-3] torch.compile(backend="aot_eager", fullgraph=True) fwd+bwd on standalone AsymKV QKV & patched FA3D
    x3 = torch.randn(24, 64, requires_grad=True)
    wq3 = torch.randn(64, 64, requires_grad=True)
    wk3 = torch.randn(64, 64, requires_grad=True)
    wv3 = torch.randn(64, 64, requires_grad=True)
    c_qkv = torch.compile(
        lambda a, b, c, d: sum(t.sum() for t in G.g26_standalone_fa3d_asymkv_qkv(a, b, c, d, 2, 12, 0, 3, 2, 2, 2, False)),
        backend="aot_eager",
        fullgraph=True,
    )
    c_qkv(x3, wq3, wk3, wv3).backward()
    assert x3.grad is not None and wq3.grad is not None and wk3.grad is not None and wv3.grad is not None

    fa3 = FlashAttention3D(
        d_model=256, n_heads=2, head_dim=128, asym_kv_pool=True, asym_kv_stride=2, asym_kv_min_hw=2, use_3d_rope=False
    )
    with G.install_g26a(fa3):
        xf3 = torch.randn(1, 2, 4, 4, 256, requires_grad=True)
        yf3 = torch.compile(fa3, backend="aot_eager", fullgraph=True)(xf3)
        yf3.sum().backward()
        assert xf3.grad is not None and torch.isfinite(xf3.grad).all()

    # [P1-4] T=1 & stride=1 non-aliasing + C=0 NaN-free zero outputs
    for T_id, s_id in ((1, 2), (2, 1)):
        Lq_id = T_id * 4
        x_id = torch.randn(2 * Lq_id, 64)
        r_id = torch.randn(2 * Lq_id, 64)
        nw_id = torch.ones(64)
        w_id = torch.randn(64, 64)
        _assert_fake_matches_real(torch.ops.g26_sm103.asymkv_pool_fwd.default, (x_id, 2, Lq_id, 0, T_id, 2, 2, s_id))
        _assert_fake_matches_real(
            torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_fwd.default,
            (x_id, r_id, nw_id, w_id, w_id, w_id, 2, Lq_id, 0, T_id, 2, 2, s_id, 1e-6, True),
        )
        torch.library.opcheck(torch.ops.g26_sm103.asymkv_pool_fwd.default, (x_id, 2, Lq_id, 0, T_id, 2, 2, s_id))
        torch.library.opcheck(
            torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_fwd.default,
            (x_id, r_id, nw_id, w_id, w_id, w_id, 2, Lq_id, 0, T_id, 2, 2, s_id, 1e-6, True),
        )
    _, _, _, _, q_c0, k_c0, v_c0 = torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_fwd.default(
        torch.empty(8, 0), torch.empty(0), torch.empty(0),
        torch.empty(16, 0), torch.empty(16, 0), torch.empty(16, 0),
        2, 4, 0, 1, 2, 2, 2, 1e-6, False,
    )
    assert torch.isfinite(q_c0).all() and (q_c0 == 0).all() and (k_c0 == 0).all() and (v_c0 == 0).all()

    # [P1-5] & [P2-3] Partial backward leaves unused grads as None (`0` AdamW decay!) + non-diff x_sum when res=None
    x5 = torch.randn(24, 64, requires_grad=True)
    r5 = torch.randn(24, 64, requires_grad=True)
    nw5 = nn.Parameter(torch.ones(64))
    wq5 = nn.Parameter(torch.randn(64, 64))
    wk5 = nn.Parameter(torch.randn(64, 64))
    wv5 = nn.Parameter(torch.randn(64, 64))
    nw5_snap = nw5.detach().clone()
    wq5_snap = wq5.detach().clone()
    wk5_snap = wk5.detach().clone()
    wv5_snap = wv5.detach().clone()
    opt5 = torch.optim.AdamW([nw5, wq5, wk5, wv5], lr=1e-2, weight_decay=0.1)

    xs_nores, q5_a, _, _ = G.g26_bf16_norm1_asymkv_qkv(x5, None, nw5, wq5, wk5, wv5, 2, 12, 0, 3, 2, 2, 2, 1e-6)
    assert not xs_nores.requires_grad
    q5_a.sum().backward()
    assert wq5.grad is not None and wk5.grad is None and wv5.grad is None
    opt5.step()
    assert torch.equal(wk5.detach(), wk5_snap) and torch.equal(wv5.detach(), wv5_snap)

    opt5.zero_grad(set_to_none=True)
    wq5_after_step1 = wq5.detach().clone()
    nw5_after_step1 = nw5.detach().clone()
    xs_res, _, _, _ = G.g26_bf16_norm1_asymkv_qkv(x5, r5, nw5, wq5, wk5, wv5, 2, 12, 0, 3, 2, 2, 2, 1e-6)
    xs_res.sum().backward()
    assert nw5.grad is None and wq5.grad is None and wk5.grad is None and wv5.grad is None
    opt5.step()
    assert torch.equal(nw5.detach(), nw5_after_step1) and torch.equal(wq5.detach(), wq5_after_step1)
    _ = (nw5_snap, wq5_snap)

    # [P1-6] Autocast FP32 residual sum precision (`257 + -256 == 1.0`) + FP64 dnw precision (< 1e-12)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        xa = torch.full((12, 64), 257.0, dtype=torch.float32, requires_grad=True)
        ra = torch.full((12, 64), -256.0, dtype=torch.float32, requires_grad=True)
        nwa = torch.ones(64, dtype=torch.float32, requires_grad=True)
        wqa = torch.full((64, 64), 1.0 / 64.0, dtype=torch.float32, requires_grad=True)
        wza = torch.zeros(64, 64, dtype=torch.float32)
        xsa, qa, _, _ = G.g26_bf16_norm1_asymkv_qkv(xa, ra, nwa, wqa, wza, wza, 1, 12, 0, 3, 2, 2, 2, 0.0)
        assert xsa.dtype == torch.float32 and bool((xsa == 1.0).all())
        assert qa.dtype == torch.bfloat16 and bool((qa == 1.0).all())

    x64 = torch.randn(12, 16, dtype=torch.float64, requires_grad=True)
    r64 = torch.randn(12, 16, dtype=torch.float64, requires_grad=True)
    nw64 = (torch.ones(16, dtype=torch.float64) + 1e-9 * torch.arange(16, dtype=torch.float64)).requires_grad_(True)
    wq64 = torch.randn(16, 16, dtype=torch.float64, requires_grad=True)
    wk64 = torch.randn(16, 16, dtype=torch.float64, requires_grad=True)
    wv64 = torch.randn(16, 16, dtype=torch.float64, requires_grad=True)
    _, q64_g, k64_g, v64_g = G.g26_bf16_norm1_asymkv_qkv(x64, r64, nw64, wq64, wk64, wv64, 1, 12, 0, 3, 2, 2, 2, 1e-12)
    (q64_g.square().sum() + k64_g.square().sum() + v64_g.square().sum()).backward()
    dnw_g = nw64.grad.detach().clone()
    nw64_r = nw64.detach().clone().requires_grad_(True)
    xe_r = x64.detach() + r64.detach()
    hq_r = xe_r * torch.rsqrt(xe_r.square().mean(dim=-1, keepdim=True) + 1e-12) * nw64_r
    hkv_r = G._asymkv_pool_py(hq_r.view(1, 12, 16), 0, 3, 2, 2, 2).reshape(-1, 16)
    (F.linear(hq_r, wq64.detach()).square().sum() + F.linear(hkv_r, wk64.detach()).square().sum() + F.linear(hkv_r, wv64.detach()).square().sum()).backward()
    assert dnw_g.dtype == torch.float64 and _rel(dnw_g, nw64_r.grad) < 1e-12

    # [P1-7] Subclass AND instance override of `_pool_asym_kv_tokens` respected
    class _CustomPoolFA(FlashAttention3D):
        def __init__(self) -> None:
            super().__init__(d_model=256, n_heads=2, head_dim=128, asym_kv_pool=True, asym_kv_stride=2, asym_kv_min_hw=2)
            self.calls = 0

        def _pool_asym_kv_tokens(self, x_flat: torch.Tensor, B: int, thw: tuple[int, int, int], n_pre: int, stride: int) -> torch.Tensor:
            self.calls += 1
            return super()._pool_asym_kv_tokens(x_flat, B, thw, n_pre, stride) * 0.25

    cfa = _CustomPoolFA().eval()
    x_cfa = torch.randn(1, 2, 4, 4, 256)
    y_cfa_ref = cfa(x_cfa)
    assert cfa.calls == 1
    with G.install_g26a(cfa):
        y_cfa_pat = cfa(x_cfa)
    assert cfa.calls == 2 and torch.equal(y_cfa_ref, y_cfa_pat)

    ifa = FlashAttention3D(d_model=256, n_heads=2, head_dim=128, asym_kv_pool=True, asym_kv_stride=2, asym_kv_min_hw=2).eval()
    inst_calls = [0]
    orig_pool = FlashAttention3D._pool_asym_kv_tokens
    ifa._pool_asym_kv_tokens = types.MethodType(  # type: ignore[method-assign]
        lambda _self, xf, B, thw, np_, st: (inst_calls.__setitem__(0, inst_calls[0] + 1) or orig_pool(xf, B, thw, np_, st) * 0.5),
        ifa,
    )
    y_ifa_ref = ifa(x_cfa)
    with G.install_g26a(ifa):
        y_ifa_pat = ifa(x_cfa)
    assert inst_calls[0] == 2 and torch.equal(y_ifa_ref, y_ifa_pat)

    # [P1-8a/b] WeakKeyDictionary GC collection + copy.copy / copy.deepcopy complete isolation + buried re-install
    fa_gc = FlashAttention3D(d_model=256, n_heads=2, head_dim=128, asym_kv_pool=True, asym_kv_stride=2, asym_kv_min_hw=2).eval()
    s15.patch_fa3d_fused_fp8_sdpa(fa_gc)
    wr_fa = weakref.ref(fa_gc)
    h_fa_gc = G.install_g26a(fa_gc)
    c_fa = copy.copy(fa_gc)
    dc_fa = copy.deepcopy(fa_gc)
    assert c_fa.forward.__self__ is c_fa and G.g26a_status(c_fa) == {"installed": False, "refs": 0}
    assert dc_fa.forward.__self__ is dc_fa and G.g26a_status(dc_fa) == {"installed": False, "refs": 0}
    with torch.no_grad():
        for p in dc_fa.parameters():
            p.zero_()
    assert float(dc_fa(x_cfa).abs().max().item()) == 0.0 and float(fa_gc(x_cfa).abs().max().item()) > 0.0
    del c_fa, dc_fa, fa_gc, h_fa_gc
    gc.collect()
    assert wr_fa() is None, "Patched FlashAttention3D leaked via _MODEL_STATES!"

    comp_gc = _TinyAttnCompositeCPU().eval()
    wr_comp = weakref.ref(comp_gc)
    h_comp = G.install_g26a(comp_gc)
    dc_comp = copy.deepcopy(comp_gc)
    assert G.g26a_status(dc_comp) == {"installed": False, "refs": 0}
    for sub_dc in dc_comp.modules():
        assert G._PREV_STASH_ATTR not in sub_dc.__dict__
        assert "forward" not in sub_dc.__dict__
        assert "_run_norm1_qkv_pending" not in sub_dc.__dict__
    h_dc = G.install_g26a(dc_comp)
    assert h_dc.uninstall()["refs"] == 0
    h_comp.uninstall()
    # Buried re-install (`install -> outer wrap -> uninstall -> install again`) must never recurse!
    h_b1 = G.install_g26a(comp_gc)
    prev_f = comp_gc.fa_standalone.forward
    comp_gc.fa_standalone.forward = lambda *a, **kw: prev_f(*a, **kw)  # type: ignore[method-assign]
    h_b1.uninstall()
    with G.install_g26a(comp_gc):
        _ = comp_gc(torch.randn(1, 34, 256), (2, 4, 4), 2)
    del dc_comp, h_dc, prev_f, comp_gc, h_b1, h_comp
    gc.collect()
    assert wr_comp() is None, "Patched composite model leaked via _MODEL_STATES!"

    # [P1-8c] `'A'`-block predecessor `_run_norm1_qkv_pending` invoked AT MOST ONCE (never twice!)
    m_cnt = _TinyAttnCompositeCPU().eval()
    blk = m_cnt.blk_a
    cfg_mx = FP8Config(enabled=True, recipe="mxfp8", min_m=16, min_dim=64)
    blk.mixer.wq = FP8Linear.from_linear(blk.mixer.wq, cfg_mx)
    blk.mixer.wk = FP8Linear.from_linear(blk.mixer.wk, cfg_mx)
    blk.mixer.wv = FP8Linear.from_linear(blk.mixer.wv, cfg_mx)

    class _BoundPatchedMethod:
        def __init__(self, fn: Any, obj: Any) -> None:
            self._fn, self._obj = fn, obj

        def __call__(self, *a: Any, **kw: Any) -> Any:
            return self._fn(self._obj, *a, **kw)

    blk.norm1.__dict__["_gb300_5b_orig_methods"] = {}
    blk.norm1.__dict__["forward"] = _BoundPatchedMethod(type(blk.norm1).forward, blk.norm1)
    pred_calls = [0]
    orig_rn = type(blk)._run_norm1_qkv_pending
    blk._run_norm1_qkv_pending = types.MethodType(  # type: ignore[method-assign]
        lambda self, *a, **kw: (pred_calls.__setitem__(0, pred_calls[0] + 1) or orig_rn(self, *a, **kw)),
        blk,
    )
    with G.install_g26a(m_cnt):
        xb = torch.randn(1, 2 + 2 * 4 * 4, 256)
        _ = blk._run_norm1_qkv_pending(xb, None, thw=(2, 4, 4), n_prefix_tokens=2, return_y=True)
        assert pred_calls[0] == 1, f"Expected exactly 1 predecessor call on return_y=True, got {pred_calls[0]}"
        assert "forward" in blk.norm1.__dict__
    RESULTS["v2_p1_p2_regressions"] = True


class _TopSlotsTupleStateMod(nn.Module):
    """Top-level `__slots__` module returning `(dict_state, slot_state)` tuple from `__getstate__` (`#3063` [P2-3])."""

    __slots__ = ("extra_tag",)

    def __init__(self) -> None:
        super().__init__()
        from second_opt.vos.attention_3d import FlashAttention3D

        self.fa = FlashAttention3D(
            d_model=128, n_heads=1, head_dim=128, asym_kv_pool=True, asym_kv_stride=2, asym_kv_min_hw=1
        )
        self.extra_tag = "hello_slots_v3"

    def __getstate__(self) -> tuple[dict[str, Any], dict[str, Any]]:
        base = super().__getstate__()
        return (base if isinstance(base, dict) else dict(self.__dict__), {"extra_tag": self.extra_tag})

    def __setstate__(self, state: tuple[dict[str, Any], dict[str, Any]]) -> None:
        d_st, s_st = state
        super().__setstate__(d_st)
        self.extra_tag = s_st["extra_tag"]


def test_cpu_v3_3063_regressions() -> None:
    import pickle

    from second_opt.model import RMSNorm as _VOSRMSNorm
    from second_opt.vos.attention_3d import FlashAttention3D
    from second_opt.vos.models import VOSHybridBlock
    from torch._subclasses.fake_tensor import FakeTensorMode

    # 1. [P1-1] Standalone FlashAttention3D BF16 CPU autocast pools FP32 x_2d BEFORE linear cast (0.25 preserved!)
    for stride, hw in ((2, 2), (3, 3)):
        fa_ac = FlashAttention3D(
            d_model=128, n_heads=1, head_dim=128,
            asym_kv_pool=True, asym_kv_stride=stride, asym_kv_min_hw=1,
            qk_norm=False, use_3d_rope=False,
        )
        with torch.no_grad():
            for p in fa_ac.parameters():
                p.zero_()
            fa_ac.wq.weight.copy_(torch.eye(128))
            fa_ac.wk.weight.copy_(torch.eye(128))
            fa_ac.wv.weight.copy_(torch.eye(128))
            fa_ac.wo.weight.copy_(torch.eye(128))
        l_tot = 2 * hw * hw
        f1 = hw * hw
        x_ac = torch.zeros(1, l_tot, 128, dtype=torch.float32)
        x_ac[0, f1, 0] = 257.0
        x_ac[0, f1 + 1, 0] = -256.0
        thw = (2, hw, hw)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            y_nat = fa_ac(x_ac, grid_thw=thw)
        with G.install_g26a(fa_ac):
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                y_g26 = fa_ac(x_ac, grid_thw=thw)
        assert float((y_nat.float() - y_g26.float()).abs().max().item()) == 0.0

    # 2. [P1-3] Compiled (aot_eager & inductor, fullgraph=True, autocast on/off) partial backward keeps unused grads None
    for backend in ("aot_eager", "inductor"):
        torch._dynamo.reset()
        for autocast_on in (False, True):
            for mode in ("q_only", "xsum_only"):
                x_c = torch.randn(8, 128, dtype=torch.float32, requires_grad=True)
                r_c = torch.randn(8, 128, dtype=torch.float32, requires_grad=True)
                nw_c = nn.Parameter(torch.ones(128, dtype=torch.float32))
                wq_c = nn.Parameter(torch.randn(128, 128, dtype=torch.float32) * 0.02)
                wk_c = nn.Parameter(torch.ones(128, 128, dtype=torch.float32))
                wv_c = nn.Parameter(torch.ones(128, 128, dtype=torch.float32))

                def _fn_n1(xi: torch.Tensor, ri: torch.Tensor) -> torch.Tensor:
                    ctx = torch.amp.autocast("cpu", dtype=torch.bfloat16) if autocast_on else torch.amp.autocast("cpu", enabled=False)
                    with ctx:
                        xs, q_o, _k_o, _v_o = G.g26_bf16_norm1_asymkv_qkv(
                            xi, ri, nw_c, wq_c, wk_c, wv_c, 1, 8, 0, 2, 2, 2, 2, 1e-6,
                        )
                        return q_o.sum() if mode == "q_only" else xs.sum()

                torch.compile(_fn_n1, backend=backend, fullgraph=True)(x_c, r_c).backward()
                assert wk_c.grad is None and wv_c.grad is None
                if mode == "xsum_only":
                    assert wq_c.grad is None and nw_c.grad is None
                else:
                    assert wq_c.grad is not None and nw_c.grad is not None

            x2_c = torch.randn(8, 128, dtype=torch.float32, requires_grad=True)
            wq2 = nn.Parameter(torch.randn(128, 128, dtype=torch.float32) * 0.02)
            wk2 = nn.Parameter(torch.ones(128, 128, dtype=torch.float32))
            wv2 = nn.Parameter(torch.ones(128, 128, dtype=torch.float32))

            def _fn_sa(xi: torch.Tensor) -> torch.Tensor:
                ctx = torch.amp.autocast("cpu", dtype=torch.bfloat16) if autocast_on else torch.amp.autocast("cpu", enabled=False)
                with ctx:
                    q_o, _k_o, _v_o = G.g26_standalone_fa3d_asymkv_qkv(
                        xi, wq2, wk2, wv2, 1, 8, 0, 2, 2, 2, 2, False,
                    )
                    return q_o.sum()

            torch.compile(_fn_sa, backend=backend, fullgraph=True)(x2_c).backward()
            assert wk2.grad is None and wv2.grad is None and wq2.grad is not None

    # 3. [P1-4] Subclass forward override & _VOSRMSNorm.add_norm override
    class _SubFA(FlashAttention3D):
        def forward(self, x: torch.Tensor, *, gain: int = 3) -> torch.Tensor:  # type: ignore[override]
            return x * gain

    sfa = _SubFA(d_model=128, n_heads=1, head_dim=128, asym_kv_pool=True, asym_kv_stride=2, asym_kv_min_hw=1)
    xs_in = torch.ones(1, 4, 128)
    with G.install_g26a(sfa):
        assert torch.equal(sfa(xs_in), xs_in * 3)
        assert torch.equal(sfa(xs_in, gain=4), xs_in * 4)

    class _SubRMS(_VOSRMSNorm):
        def add_norm(self, x: torch.Tensor, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            s = x + residual + 5.0
            return self.forward(s), s

    assert not G._is_5b_rmsnorm_only(_SubRMS(128))
    blk_sub = VOSHybridBlock(
        d_model=128, d_ff=256, kind="A", l_cache=(2, 2, 2), head_dim=128,
        film_mode="none", asym_kv_pool=True, asym_kv_min_hw=1,
    )
    blk_sub.norm1 = _SubRMS(128)
    xb_s = torch.randn(1, 8, 128)
    rb_s = torch.randn(1, 8, 128)
    y_sub_ref = blk_sub.forward_flat_registers_pending(xb_s, rb_s, grid_thw=(2, 2, 2), n_prefix_tokens=0)
    with G.install_g26a(blk_sub):
        y_sub_g26 = blk_sub.forward_flat_registers_pending(xb_s, rb_s, grid_thw=(2, 2, 2), n_prefix_tokens=0)
    assert torch.allclose(y_sub_ref, y_sub_g26, atol=1e-5)

    # 4. [P1-5] DataParallel _replicate_for_data_parallel replica isolation & clean uninstall
    fa_dp = FlashAttention3D(
        d_model=128, n_heads=1, head_dim=128, qk_norm=False, use_3d_rope=False,
        asym_kv_pool=True, asym_kv_stride=2, asym_kv_min_hw=1,
    )
    x_dp = torch.randn(1, 8, 128)
    with G.install_g26a(fa_dp):
        assert float(fa_dp(x_dp, grid_thw=(2, 2, 2)).abs().max().item()) > 0.0
        rep = fa_dp._replicate_for_data_parallel()
        assert "forward" not in rep.__dict__ and "_replicate_for_data_parallel" not in rep.__dict__
        assert G._PREV_STASH_ATTR not in rep.__dict__
        for sub_nm in ("wq", "wk", "wv", "wo"):
            sub_c = copy.deepcopy(getattr(fa_dp, sub_nm))
            with torch.no_grad():
                for p in sub_c.parameters():
                    p.zero_()
            rep._modules[sub_nm] = sub_c
        assert float(rep(x_dp, grid_thw=(2, 2, 2)).abs().max().item()) == 0.0
    assert "_replicate_for_data_parallel" not in fa_dp.__dict__

    # 5. [P1-6] Residual-only backward NaN skip (NaN norm_w & x_eff==0, eps==0) + FP16->BF16 & FP64+FP32=257.0 autocast
    x_n = torch.randn(8, 128, dtype=torch.float32, requires_grad=True)
    r_n = torch.randn(8, 128, dtype=torch.float32, requires_grad=True)
    nw_nan = torch.full((128,), float("nan"), dtype=torch.float32, requires_grad=True)
    w_d = torch.randn(128, 128, dtype=torch.float32, requires_grad=True)
    xs_nan, _, _, _ = G.g26_bf16_norm1_asymkv_qkv(x_n, r_n, nw_nan, w_d, w_d, w_d, 1, 8, 0, 2, 2, 2, 2, 1e-6)
    xs_nan.sum().backward()
    assert x_n.grad is not None and r_n.grad is not None
    assert torch.isfinite(x_n.grad).all() and (x_n.grad == 1.0).all()
    assert torch.isfinite(r_n.grad).all() and (r_n.grad == 1.0).all()

    x_z = torch.zeros(8, 128, dtype=torch.float32, requires_grad=True)
    r_z = torch.zeros(8, 128, dtype=torch.float32, requires_grad=True)
    nw_1 = torch.ones(128, dtype=torch.float32, requires_grad=True)
    xs_z0, _, _, _ = G.g26_bf16_norm1_asymkv_qkv(x_z, r_z, nw_1, w_d.detach(), w_d.detach(), w_d.detach(), 1, 8, 0, 2, 2, 2, 2, 0.0)
    xs_z0.sum().backward()
    assert x_z.grad is not None and r_z.grad is not None
    assert torch.isfinite(x_z.grad).all() and (x_z.grad == 1.0).all()
    assert torch.isfinite(r_z.grad).all() and (r_z.grad == 1.0).all()

    x16 = torch.randn(8, 128, dtype=torch.float16)
    nw32 = torch.ones(128, dtype=torch.float32)
    w32_eye = torch.eye(128, dtype=torch.float32)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        _, q16, k16, v16 = G.g26_bf16_norm1_asymkv_qkv(x16, None, nw32, w32_eye, w32_eye, w32_eye, 1, 8, 0, 2, 2, 2, 2, 1e-6)
    assert q16.dtype == torch.bfloat16 and k16.dtype == torch.bfloat16 and v16.dtype == torch.bfloat16

    x64 = torch.ones(8, 128, dtype=torch.float64)
    emp64 = torch.empty((0,), dtype=torch.float64)
    nw64 = torch.ones(128, dtype=torch.float64)
    wq_257 = torch.zeros(128, 128, dtype=torch.float32)
    wq_257[0, 0] = 257.0
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        _, _, _, _, q64, _, _ = torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_fwd(
            x64, emp64, nw64, wq_257, wq_257, wq_257, 1, 8, 0, 2, 2, 2, 2, 0.0, False, 0,
        )
    assert q64.dtype == torch.float64 and float(q64[0, 0].item()) == 257.0

    # 6. [P2-1 & P2-3] plan_meta!=7, singleton-H strides, 2D transposed q_norm_w, tuple __getstate__ pickle, setattr rollback
    raised_len8 = False
    try:
        G._validate_plan_meta(torch.zeros((8,), dtype=torch.int64))
    except ValueError:
        raised_len8 = True
    assert raised_len8

    q_p2 = torch.randn((2, 2, 1, 128), dtype=torch.bfloat16)
    do_p2 = torch.randn((2, 1, 2, 128), dtype=torch.bfloat16)
    qf8_p2 = q_p2.transpose(1, 2).to(torch.float8_e4m3fn)
    st_p2 = torch.zeros((2, 1, 2, 1), dtype=torch.float32)
    sc_p2 = torch.ones((4,), dtype=torch.float32)
    rstd_p2 = torch.ones((4, 1), dtype=torch.float32)
    q_nw_2d = torch.ones((64, 2), dtype=torch.float32).t()
    assert not q_nw_2d.is_contiguous()
    ring_e = torch.empty((0,), dtype=torch.int32)
    pm_p2 = torch.zeros((7,), dtype=torch.int64)
    e_bf = torch.empty((0,), dtype=torch.bfloat16)
    e_f32 = torch.empty((0,), dtype=torch.float32)
    bwd_args = (
        q_p2, q_p2, q_p2, e_bf, q_nw_2d, e_f32, e_f32,
        rstd_p2, rstd_p2, e_f32, e_f32, e_f32, e_f32,
        qf8_p2, qf8_p2, qf8_p2, do_p2, do_p2, e_bf, e_bf,
        st_p2, sc_p2, ring_e, ring_e, pm_p2,
        float(128 ** -0.5), 0.25, 1.0, 0,
        True, False, False, False, False, False, False, True,
    )
    real_outs = torch.ops.g26_sm103.s15_exec_bwd_kvpad128(*bwd_args)
    with FakeTensorMode() as fm:
        fake_outs = torch.ops.g26_sm103.s15_exec_bwd_kvpad128(
            *[fm.from_tensor(t) if isinstance(t, torch.Tensor) else t for t in bwd_args]
        )
    for ro, fo in zip(real_outs, fake_outs):
        assert ro.shape == fo.shape and ro.stride() == fo.stride() and ro.dtype == fo.dtype

    ts_mod = _TopSlotsTupleStateMod()
    with G.install_g26a(ts_mod):
        loaded_ts = pickle.loads(pickle.dumps(ts_mod))
        assert loaded_ts.extra_tag == "hello_slots_v3"
        assert "forward" not in loaded_ts.fa.__dict__ and G._PREV_STASH_ATTR not in loaded_ts.fa.__dict__

    class _RejectSetattrFA(FlashAttention3D):
        _arm_reject: bool = False

        def __setattr__(self, name: str, value: Any) -> None:
            if self._arm_reject and name == "forward":
                raise RuntimeError("simulated setattr failure")
            super().__setattr__(name, value)

    rfa = _RejectSetattrFA(d_model=128, n_heads=1, head_dim=128, asym_kv_pool=True)
    rfa._arm_reject = True
    failed_ok = False
    try:
        G.install_g26a(rfa)
    except RuntimeError:
        failed_ok = True
    assert failed_ok and G._PREV_STASH_ATTR not in rfa.__dict__
    RESULTS["v3_3063_regressions"] = True


def test_cpu_v4_3066_3069_regressions() -> None:
    from second_opt.vos.attention_3d import FlashAttention3D

    # 1. [P1-1a / #3066] CPU MXFP8 stub over all 8 (need_dx, need_dwq, need_dw_kv) x can_pack in (True, False) + no_grad()
    orig_avail = G._w13.is_wave13_mxfp8_sm103_available
    orig_q1 = G._w13._exec_w13_mxfp8_quant
    orig_qp2 = G._w13._exec_w13_mxfp8_quant_packed2
    orig_mm = G._g9._mxfp8_scaled_mm_v2

    def _stub_q1(t: torch.Tensor, _e5: bool, need_r: bool, need_c: bool, is_weight: bool = False):
        r, c = int(t.shape[0]), int(t.shape[1])
        rp = r if is_weight else ((r + 127) // 128) * 128
        cp = ((c + 31) // 32) * 32
        xr = torch.zeros((rp, cp), device=t.device, dtype=torch.float8_e4m3fn) if need_r else torch.empty((0,), device=t.device, dtype=torch.float8_e4m3fn)
        sr = torch.zeros((rp, max(4, cp // 32)), device=t.device, dtype=torch.float8_e8m0fnu) if need_r else torch.empty((0,), device=t.device, dtype=torch.float8_e8m0fnu)
        xc = torch.zeros((cp, rp), device=t.device, dtype=torch.float8_e4m3fn) if need_c else torch.empty((0,), device=t.device, dtype=torch.float8_e4m3fn)
        sc = torch.zeros((cp, max(4, rp // 32)), device=t.device, dtype=torch.float8_e8m0fnu) if need_c else torch.empty((0,), device=t.device, dtype=torch.float8_e8m0fnu)
        return xr, sr, xc, sc

    def _stub_qp2(t0: torch.Tensor, t1: torch.Tensor, _ax: int, _e5: bool, need_r: bool, need_c: bool):
        cat = torch.cat([t0, t1], dim=0)
        return _stub_q1(cat, False, need_r, need_c)

    def _stub_mm(a: torch.Tensor, _sa: torch.Tensor, bt: torch.Tensor, _sb: torch.Tensor) -> torch.Tensor:
        return torch.zeros((int(a.shape[0]), int(bt.shape[1])), device=a.device, dtype=torch.bfloat16)

    G._w13.is_wave13_mxfp8_sm103_available = lambda _dev=None: True  # type: ignore[assignment]
    G._w13._exec_w13_mxfp8_quant = _stub_q1  # type: ignore[assignment]
    G._w13._exec_w13_mxfp8_quant_packed2 = _stub_qp2  # type: ignore[assignment]
    G._g9._mxfp8_scaled_mm_v2 = _stub_mm  # type: ignore[assignment]
    try:
        x_m = torch.randn(8, 128, dtype=torch.bfloat16)
        wq_m = torch.randn(128, 128, dtype=torch.bfloat16)
        for n_kv_o in (128, 192):
            wk_m = torch.randn(n_kv_o, 128, dtype=torch.bfloat16)
            wv_m = torch.randn(n_kv_o, 128, dtype=torch.bfloat16)
            for ndx in (False, True):
                for ndwq in (False, True):
                    for ndwkv in (False, True):
                        outs_m = torch.ops.g26_sm103.standalone_fa3d_asymkv_qkv_fwd(
                            x_m, wq_m, wk_m, wv_m, 1, 8, 0, 2, 2, 2, 2, True, ndx, ndwq, ndwkv, 0,
                        )
                        assert len({id(t) for t in outs_m}) == len(outs_m)
            with torch.no_grad():
                q_ng, k_ng, v_ng = G.g26_standalone_fa3d_asymkv_qkv(x_m, wq_m, wk_m, wv_m, 1, 8, 0, 2, 2, 2, 2, True)
                assert q_ng.shape == (8, 128) and k_ng.shape == (5, n_kv_o) and v_ng.shape == (5, n_kv_o)
    finally:
        G._w13.is_wave13_mxfp8_sm103_available = orig_avail  # type: ignore[assignment]
        G._w13._exec_w13_mxfp8_quant = orig_q1  # type: ignore[assignment]
        G._w13._exec_w13_mxfp8_quant_packed2 = orig_qp2  # type: ignore[assignment]
        G._g9._mxfp8_scaled_mm_v2 = orig_mm  # type: ignore[assignment]

    # 2. [P1-3 / #3069] Norm1 mixed-dtype FP32 x + FP64 wk & raw lin_code=4 backward
    xm = torch.randn(8, 16, dtype=torch.float32, requires_grad=True)
    rm = torch.randn(8, 16, dtype=torch.float32, requires_grad=True)
    nwm = torch.ones(16, dtype=torch.float32, requires_grad=True)
    wqm = torch.randn(16, 16, dtype=torch.float32, requires_grad=True)
    wkm = torch.randn(16, 16, dtype=torch.float64, requires_grad=True)
    wvm = torch.randn(16, 16, dtype=torch.float32, requires_grad=True)
    xsm, qm, km, vm = G.g26_bf16_norm1_asymkv_qkv(xm, rm, nwm, wqm, wkm, wvm, 1, 8, 0, 2, 2, 2, 2, 1e-6)
    assert qm.dtype == torch.float64
    (qm.sum() + km.sum() + vm.sum() + xsm.double().sum()).backward()
    assert xm.grad is not None and wkm.grad is not None and xm.grad.dtype == torch.float32 and wkm.grad.dtype == torch.float64
    assert torch.isfinite(xm.grad).all() and torch.isfinite(wkm.grad).all()

    xm2 = torch.randn(8, 16, dtype=torch.float32, requires_grad=True)
    emp32 = torch.empty((0,), dtype=torch.float32)
    nwm2 = torch.ones(16, dtype=torch.float32, requires_grad=True)
    wqm2 = torch.randn(16, 16, dtype=torch.float32, requires_grad=True)
    _, _, _, _, qm2, _, _ = torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_fwd(
        xm2, emp32, nwm2, wqm2, wqm2, wqm2, 1, 8, 0, 2, 2, 2, 2, 1e-6, False, 4,
    )
    assert qm2.dtype == torch.float64
    qm2.sum().backward()
    assert xm2.grad is not None and torch.isfinite(xm2.grad).all()

    # 3. [P1-4 / #3069] Standalone double backward cleanly raises RuntimeError
    xd = torch.ones(8, 16, dtype=torch.float32, requires_grad=True)
    wd = torch.ones(16, 16, dtype=torch.float32, requires_grad=True)
    _qd, kd, _vd = G.g26_standalone_fa3d_asymkv_qkv(xd, wd, wd, wd, 1, 8, 0, 2, 2, 2, 2, False)
    raised_dbl = False
    try:
        (gkw,) = torch.autograd.grad(kd.square().sum(), (wd,), create_graph=True)
        _ = torch.autograd.grad(gkw.sum(), (xd,))
    except RuntimeError:
        raised_dbl = True
    assert raised_dbl

    # 4. [P2-1 / #3069] Post-assign __setattr__ failure unwinds completely
    class _PostAssignFailFA(FlashAttention3D):
        _arm_post_fail: bool = False

        def __setattr__(self, name: str, value: Any) -> None:
            super().__setattr__(name, value)
            if self._arm_post_fail and name == "forward":
                raise RuntimeError("post-assign setattr failure")

    pfa = _PostAssignFailFA(d_model=128, n_heads=1, head_dim=128, asym_kv_pool=True)
    pfa._arm_post_fail = True
    failed_post = False
    try:
        G.install_g26a(pfa)
    except RuntimeError:
        failed_post = True
    assert failed_post
    assert "forward" not in pfa.__dict__ and "__getstate__" not in pfa.__dict__
    assert "_replicate_for_data_parallel" not in pfa.__dict__ and G._PREV_STASH_ATTR not in pfa.__dict__
    assert G.g26a_status(pfa)["installed"] is False
    RESULTS["v4_3066_3069_regressions"] = True


def test_cpu_json_stamp_integrity() -> None:
    if not DEFAULT_BENCH_JSON.exists():
        return
    d = json.loads(DEFAULT_BENCH_JSON.read_text())
    cur = G.files_sha256()
    secs = {k: v for k, v in d.items() if isinstance(v, dict) and k != "summary"}
    stale = sorted(k for k, v in secs.items() if v.get("files_sha256") != cur)
    assert stale == [], f"Stale sections in {DEFAULT_BENCH_JSON}: {stale}"
    assert d.get("summary", {}).get("pass") is True, f"summary.pass is not True: {d.get('summary')}"


# =============================================================================
# 2. 100% Eligible Specialization `sm_103a` `ptxas` Gate (`-O3` & `RA2`)
# =============================================================================


def ptxas_inner() -> None:
    from gb300_speedup_lab.fp8_trunk import fa3d_fused_fp8_sdpa as s15
    from gb300_speedup_lab.walnut_h4k4_lab import g11_sdpa_bprop_sm103 as g11

    g11.patch_walnut_h4k4_g11_sdpa_bwd_ws()
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    launched: list[str] = []

    # 1-7. S15 + KV-%128 padded BWD kernels across {bf16, fp16}, BLHD & BHLD, div16 & non-div16 (L_q, L_kv),
    #      cold Step-0 (exact guard) & warm Step-1 (delayed dO + guard), kv_pad128 on & off, H in {4, 2, 1}
    #      (covering H_CHUNK in {4, 2, 1}), batched 3D K-RoPE, v0_resid + v_lam, return_kv (dk_ext + dv_ext),
    #      and inline 30-slot vs side-table ds_ring!
    for dt in (torch.bfloat16, torch.float16):
        for out_bhld in (False, True):
            for Lq, Lkv, R, tag_l in ((256, 136, 8, "div16_pad"), (263, 139, 7, "nondiv16_pad"), (256, 256, 0, "nopad128")):
                for H_c in (4, 2, 1) if (dt == torch.bfloat16 and not out_bhld and tag_l == "div16_pad") else (4,):
                    ring = s15.create_s15_amax_ring(dev)
                    for step_i in range(2):
                        q = torch.randn(2, Lq, H_c, 128, device=dev, dtype=dt, requires_grad=True)
                        k = torch.randn(2, Lkv, H_c, 128, device=dev, dtype=dt, requires_grad=True)
                        v = torch.randn(2, Lkv, H_c, 128, device=dev, dtype=dt, requires_grad=True)
                        has_v0 = (tag_l != "nopad128")
                        v0 = torch.randn(2, Lkv, H_c, 128, device=dev, dtype=dt, requires_grad=True) if has_v0 else None
                        vl = torch.zeros(H_c, device=dev, dtype=torch.float32, requires_grad=True) if has_v0 else None
                        qw = torch.ones(128, device=dev, dtype=torch.float32, requires_grad=True)
                        kw = torch.ones(128, device=dev, dtype=torch.float32, requires_grad=True)
                        cq = torch.ones(Lq - R, 64, device=dev, dtype=torch.float32)
                        sq = torch.zeros(Lq - R, 64, device=dev, dtype=torch.float32)
                        ck = (
                            torch.ones(2, Lkv - R, 64, device=dev, dtype=torch.float32)
                            if (tag_l == "nondiv16_pad")
                            else torch.ones(Lkv - R, 64, device=dev, dtype=torch.float32)
                        )
                        sk = torch.zeros_like(ck)
                        ret_kv = (tag_l == "nondiv16_pad")
                        out_res = G.g26_fa3d_qkv_prep_fp8_sdpa(
                            q, k, v,
                            q_norm_w=qw, k_norm_w=kw,
                            cos_q=cq, sin_q=sq, cos_k=ck, sin_k=sk,
                            v0_resid=v0, v_resid_lambda=vl,
                            amax_ring=ring, n_prefix_tokens=R,
                            out_bhld=out_bhld, return_kv=ret_kv,
                            enable_kv_pad128=(tag_l != "nopad128"),
                        )
                        if ret_kv:
                            o_t, (kr_t, vr_t) = out_res  # type: ignore[misc]
                            loss = o_t.float().sum() + 0.1 * kr_t.float().sum() + 0.1 * vr_t.float().sum()
                        else:
                            o_t = out_res  # type: ignore[assignment]
                            loss = o_t.float().sum()
                        loss.backward()
                        launched.append(f"s15 dt={dt} bhld={out_bhld} {tag_l} H={H_c} step={step_i}")

    # Also cover USE_Q_NORM=False / USE_K_NORM=False / USE_ROPE=False / HAS_V0=True,HAS_V_LAM=False + inline 30-slot ring
    ring_inline = torch.zeros((5, 6), device=dev, dtype=torch.int32)
    for step_i in range(2):
        q_n = torch.randn(1, 144, 4, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        k_n = torch.randn(1, 136, 4, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        v_n = torch.randn(1, 136, 4, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        v0_n = torch.randn(1, 136, 4, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        o_n = G.g26_fa3d_qkv_prep_fp8_sdpa(q_n, k_n, v_n, v0_resid=v0_n, v_resid_lambda=None, amax_ring=ring_inline)
        o_n.backward(torch.ones_like(o_n))
        launched.append(f"s15_nonorm_norope_inline step={step_i}")

    # Active sub-`-75.0` LSE overflow row fixup specialization (`#3063` [P1-2], both bf16 & fp16)
    for dt_ovf in (torch.bfloat16, torch.float16):
        ring_ovf = s15.create_s15_amax_ring(dev)
        q_ovf = torch.zeros(1, 16, 2, 128, device=dev, dtype=dt_ovf)
        k_ovf = torch.zeros(1, 16, 2, 128, device=dev, dtype=dt_ovf)
        v_ovf = torch.ones(1, 16, 2, 128, device=dev, dtype=dt_ovf)
        q_ovf[0, 0, 0, 0] = -128.0
        k_ovf[0, :, 0, 0] = 8.25
        q_ovf.requires_grad_(True)
        k_ovf.requires_grad_(True)
        v_ovf.requires_grad_(True)
        o_ovf = G.g26_fa3d_qkv_prep_fp8_sdpa(q_ovf, k_ovf, v_ovf, amax_ring=ring_ovf, out_bhld=False)
        o_ovf.backward(torch.ones_like(o_ovf))
        launched.append(f"s15_fixup_sub88_active dt={dt_ovf}")

    # Production `1024:16` (`65544 x 19464`) exact specialization (both BLHD & BHLD warm ring)
    for out_bhld_p in (False, True):
        ring_p = s15.create_s15_amax_ring(dev)
        ring_p[:, 3] = 1
        ring_p[:, 4] = torch.tensor(1.0, dtype=torch.float32).view(torch.int32)
        qp = torch.zeros(2, 65544, 16, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        kp = torch.zeros(2, 19464, 16, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        vp = torch.zeros(2, 19464, 16, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        v0p = torch.zeros(2, 19464, 16, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        qwp = torch.ones(128, device=dev, dtype=torch.float32, requires_grad=True)
        kwp = torch.ones(128, device=dev, dtype=torch.float32, requires_grad=True)
        vlp = torch.zeros(16, device=dev, dtype=torch.float32, requires_grad=True)
        cqp = torch.ones(65536, 64, device=dev, dtype=torch.float32)
        sqp = torch.zeros(65536, 64, device=dev, dtype=torch.float32)
        ckp = torch.ones(19456, 64, device=dev, dtype=torch.float32)
        skp = torch.zeros(19456, 64, device=dev, dtype=torch.float32)
        op = G.g26_fa3d_qkv_prep_fp8_sdpa(
            qp, kp, vp, q_norm_w=qwp, k_norm_w=kwp, cos_q=cqp, sin_q=sqp, cos_k=ckp, sin_k=skp,
            v0_resid=v0p, v_resid_lambda=vlp, amax_ring=ring_p, n_prefix_tokens=8, out_bhld=out_bhld_p,
        )
        op.backward(torch.zeros_like(op))
        del qp, kp, vp, v0p, op
        launched.append(f"s15_prod_1024_16 bhld={out_bhld_p}")

    # 8-11. `_g26_add_rmsnorm_fwd_kernel`, `_g26_asymkv_pool_fwd_kernel`, `_g26_rmsnorm_asymkv_unpool_dsum_bwd_kernel`,
    #       `_g26_reduce_dw_parts_kernel` across ALL C in `_SUPPORTED_ASYM_C` (128..4096), ALL `{bf16, fp16, fp32}`,
    #       `has_res in {True, False}`, `STRIDE in {2, 3, 4}`, and div16 & non-div16 M_q!
    for C in sorted(G._SUPPORTED_ASYM_C):
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            for has_res, R, T, H_s, W_s, st in ((True, 8, 2, 8, 8, 2), (False, 3, 2, 5, 7, 3)):
                if C not in (128, 2048, 3072, 4096) and dt == torch.float16:
                    continue
                Lq_a = R + T * H_s * W_s
                B_a = 2 if (C == 2048 and has_res) else 1
                xa = torch.randn(B_a * Lq_a, C, device=dev, dtype=dt, requires_grad=True)
                ra = torch.randn(B_a * Lq_a, C, device=dev, dtype=dt, requires_grad=True) if has_res else None
                nwa = torch.ones(C, device=dev, dtype=torch.float32, requires_grad=True)
                wqa = torch.randn(128, C, device=dev, dtype=dt, requires_grad=True)
                wka = torch.randn(128, C, device=dev, dtype=dt, requires_grad=True)
                wva = torch.randn(128, C, device=dev, dtype=dt, requires_grad=True)
                xs_a, q_a, k_a, v_a = G._G26BF16Norm1AsymKVQKVFn.apply(
                    xa, ra, nwa, wqa, wka, wva, B_a, Lq_a, R, T, H_s, W_s, st, 1e-6
                )
                loss_a = q_a.float().sum() + k_a.float().sum() + v_a.float().sum()
                if has_res:
                    loss_a = loss_a + xs_a.float().sum()
                loss_a.backward()
                launched.append(f"bf16_norm1_asymkv C={C} dt={dt} res={has_res} s={st}")

    # Production `M_q = 131,088, C = 2048` (`RPP = 1, NS = 1`) specialization
    xp2 = torch.zeros(2 * 65544, 2048, device=dev, dtype=torch.bfloat16, requires_grad=True)
    rp2 = torch.zeros(2 * 65544, 2048, device=dev, dtype=torch.bfloat16, requires_grad=True)
    nwp2 = torch.ones(2048, device=dev, dtype=torch.float32, requires_grad=True)
    wp2 = torch.zeros(128, 2048, device=dev, dtype=torch.bfloat16, requires_grad=True)
    xsp2, qp2, kp2, vp2 = G._G26BF16Norm1AsymKVQKVFn.apply(
        xp2, rp2, nwp2, wp2, wp2, wp2, 2, 65544, 8, 16, 64, 64, 2, 1e-6
    )
    (xsp2.float().sum() + qp2.float().sum() + kp2.float().sum() + vp2.float().sum()).backward()
    del xp2, rp2, xsp2, qp2, kp2, vp2
    launched.append("bf16_norm1_asymkv_prod_131088x2048")

    # 12. `_g26_asymkv_pool_fwd_kernel` & `_g26_asymkv_unpool_add3_bwd_kernel` across STRIDE in {2, 3, 4},
    #     {bf16, fp16, fp32}, div16 & non-div16 & int=1 (H_sp=1, W_sp=1 -> H_k=1, W_k=1), and 3-way vs 2-way!
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        for st, H_u, W_u, R_u, C_u in ((2, 8, 8, 8, 256), (3, 5, 7, 3, 192), (4, 9, 9, 1, 128), (2, 1, 1, 0, 128)):
            Lq_u = R_u + 2 * H_u * W_u
            Lkv_u, _, _, _ = G._validate_asymkv_geom(2, Lq_u, R_u, 2, H_u, W_u, st)
            x_u = torch.randn(2 * Lq_u, C_u, device=dev, dtype=dt)
            _ = torch.ops.g26_sm103.asymkv_pool_fwd.default(x_u, 2, Lq_u, R_u, 2, H_u, W_u, st)
            dq_u = torch.randn(2 * Lq_u, C_u, device=dev, dtype=dt)
            dk_u = torch.randn(2 * Lkv_u, C_u, device=dev, dtype=dt)
            dv_u = torch.randn(2 * Lkv_u, C_u, device=dev, dtype=dt)
            for h_dv in (True, False):
                _ = torch.ops.g26_sm103.asymkv_unpool_add3_bwd.default(
                    dq_u, dk_u, dv_u, 2, Lq_u, R_u, 2, H_u, W_u, st, C_u, True, True, h_dv
                )
                launched.append(f"pool_unpool_add3 dt={dt} s={st} {H_u}x{W_u} C={C_u} hdv={h_dv}")

    # 13. `[P1-1]` `_g26_reduce_bwd_parts_kernel` with large head counts `H in {512, 1024, 2048, 32772}` (`0` spills!)
    for H_big in (512, 1024, 2048, 32772):
        dqw_p = torch.zeros(4, 128, device=dev, dtype=torch.float32)
        dkw_p = torch.zeros(4, 128, device=dev, dtype=torch.float32)
        dvl_p = torch.zeros(4, H_big, device=dev, dtype=torch.float32)
        dqw_o = torch.empty(128, device=dev, dtype=torch.float32)
        dkw_o = torch.empty(128, device=dev, dtype=torch.float32)
        dvl_o = torch.empty(H_big, device=dev, dtype=torch.float32)
        G._g26_reduce_bwd_parts_kernel[(3,)](
            dqw_p, dkw_p, dvl_p, dqw_o, dkw_o, dvl_o,
            4, 4, 4, H_big,
            D=128, BLOCK_H=128, BLOCK_R=4,
            USE_Q_NORM=True, USE_K_NORM=True, HAS_V_LAM=True,
            num_warps=4, maxnreg=128,
        )
        del dvl_p, dvl_o
        launched.append(f"reduce_bwd_parts_large_H={H_big}")

    torch.cuda.synchronize()
    Path(os.environ["TRITON_CACHE_DIR"]).parent.joinpath("launched.json").write_text(json.dumps(launched, indent=1))


def run_ptxas(a: Any) -> int:
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    if SAVED_PTX_DIR.parent.exists():
        shutil.rmtree(SAVED_PTX_DIR.parent)
    SAVED_PTX_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, TRITON_CACHE_DIR=str(SAVED_PTX_DIR), PYTHONDONTWRITEBYTECODE="1")
    subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve()), "ptxas_inner"],
        env=env,
        check=True,
        timeout=1800,
        stdin=subprocess.DEVNULL,
    )
    atom = re.compile(r"\b(?:atom|red)\.")
    div64 = re.compile(r"\b(?:div|rem)\.[su]64\b")

    def one(ptx: str) -> dict[str, Any] | None:
        txt = Path(ptx).read_text()
        m = re.search(r"\.entry\s+(\w+)", txt)
        if m is None:
            return None
        name = m.group(1)
        if not name.startswith("_g26_"):
            return None
        st = {
            tag: list(ptxas_stats(ptx, flag_sets=(f,), arch="sm_103a", tmp_dir=str(SAVED_PTX_DIR.parent)))
            for tag, f in PTXAS_FLAG_SETS
        }
        meta_p = Path(ptx).with_suffix(".json")
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        static_smem = sum(int(v) for v in re.findall(r"\.shared\s+[^\n;]*?\.b8\s+\w+\[(\d+)\]", txt))
        code_body = "\n".join(ln.split("//")[0] for ln in txt.splitlines() if not ln.strip().startswith("//"))
        return {
            "kernel": name,
            "cache_key": Path(ptx).parent.name[:16],
            "ptx_path": ptx,
            "num_warps": meta.get("num_warps"),
            "num_stages": meta.get("num_stages"),
            "regs": max(v[0] for v in st.values()),
            "regs_O3": st["O3"][0],
            "regs_RA2": st["RA2_lineinfo"][0],
            "stack_spill_O3": st["O3"][1:],
            "stack_spill_RA2": st["RA2_lineinfo"][1:],
            "worst_bytes": max(max(v[1:]) for v in st.values()),
            "atomics": len(atom.findall(code_body)),
            "div64_ops": len(div64.findall(code_body)),
            "divergent_barriers": len(scan(txt)),
            "smem_bytes": max(int(meta.get("shared", 0) or 0), static_smem),
        }

    ptxs = sorted(glob.glob(os.path.join(str(SAVED_PTX_DIR), "**", "*.ptx"), recursive=True))
    with ThreadPoolExecutor(16) as ex:
        rows = [r for r in ex.map(one, ptxs) if r is not None]
    names = sorted({r["kernel"] for r in rows})
    per_kernel_counts = {n: sum(1 for r in rows if r["kernel"] == n) for n in names}
    res = {
        "flag_sets": {k: list(v) for k, v in PTXAS_FLAG_SETS},
        "arch": "sm_103a",
        "saved_ptx_dir": str(SAVED_PTX_DIR),
        "n_variants": len(rows),
        "per_kernel_counts": per_kernel_counts,
        "launched_configs_count": len(json.loads((SAVED_PTX_DIR.parent / "launched.json").read_text())),
        "kernels_covered": names,
        "missing_kernels": sorted(WANT_KERNELS - set(names)),
        "all_kernels_covered": WANT_KERNELS <= set(names),
        "kernels": rows,
        "spill_free": all(r["worst_bytes"] == 0 for r in rows),
        "atomic_free": all(r["atomics"] == 0 for r in rows),
        "div64_free": all(r["div64_ops"] == 0 for r in rows),
        "barrier_free": all(r["divergent_barriers"] == 0 for r in rows),
        "max_smem_bytes": max((r["smem_bytes"] for r in rows), default=0),
        "max_regs": max((r["regs"] for r in rows), default=0),
    }
    res["smem_ok"] = res["max_smem_bytes"] <= SMEM_CAP
    res["pass"] = bool(
        rows
        and res["all_kernels_covered"]
        and res["spill_free"]
        and res["atomic_free"]
        and res["div64_free"]
        and res["barrier_free"]
        and res["smem_ok"]
    )
    for r in rows:
        if r["worst_bytes"] != 0 or r["atomics"] != 0 or r["div64_ops"] != 0 or r["divergent_barriers"] != 0:
            print("[g26a] BAD PTX:", r, flush=True)
    print(
        "[g26a] ptxas_summary",
        json.dumps({k: v for k, v in res.items() if k != "kernels"}),
        flush=True,
    )
    if a.json:
        _write(a.json, "ptxas", res)
    return 0 if res["pass"] else 1


# =============================================================================
# 3. GPU Parity, `#3017` Adversarial Guards, `opcheck`, & 4-Block A/B Gate
# =============================================================================


def _cuda_ms(fn: Any, warmup: int = 2, reps: int = 5) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return float(statistics.median(ts))


def gpu_s15_kvpad128_parity_opcheck_and_adv3017() -> dict[str, Any]:
    from gb300_speedup_lab.fp8_trunk import fa3d_fused_fp8_sdpa as s15
    from gb300_speedup_lab.walnut_h4k4_lab import g11_sdpa_bprop_sm103 as g11

    g11.patch_walnut_h4k4_g11_sdpa_bwd_ws()
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    gen = torch.Generator(device=dev).manual_seed(2026)
    rec: dict[str, Any] = {}

    # 1. CUDA `opcheck` (`test_aot_dispatch_dynamic` included!) across all 5 `g26_sm103::*` custom ops
    B_o, R_o, T_o, H_o, W_o, s_o, C_o = 2, 2, 2, 4, 4, 2, 128
    Lq_o = R_o + T_o * H_o * W_o
    Lkv_o, _, _, _ = G._validate_asymkv_geom(B_o, Lq_o, R_o, T_o, H_o, W_o, s_o)
    Mq_o, Mkv_o = B_o * Lq_o, B_o * Lkv_o
    xo = torch.randn(Mq_o, C_o, device=dev, dtype=torch.bfloat16, generator=gen)
    ro = torch.randn(Mq_o, C_o, device=dev, dtype=torch.bfloat16, generator=gen)
    nwo = torch.ones(C_o, device=dev, dtype=torch.float32)
    wqo = torch.randn(C_o, C_o, device=dev, dtype=torch.bfloat16, generator=gen)
    torch.library.opcheck(
        torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_fwd.default,
        (xo, ro, nwo, wqo, wqo, wqo, B_o, Lq_o, R_o, T_o, H_o, W_o, s_o, 1e-6, True),
    )
    rstdo = torch.ones(Mq_o, device=dev, dtype=torch.float32)
    hqo = torch.randn(Mq_o, C_o, device=dev, dtype=torch.bfloat16, generator=gen)
    hkvo = torch.randn(Mkv_o, C_o, device=dev, dtype=torch.bfloat16, generator=gen)
    gqo = torch.randn(Mq_o, C_o, device=dev, dtype=torch.bfloat16, generator=gen)
    gko = torch.randn(Mkv_o, C_o, device=dev, dtype=torch.bfloat16, generator=gen)
    gvo = torch.randn(Mkv_o, C_o, device=dev, dtype=torch.bfloat16, generator=gen)
    torch.library.opcheck(
        torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_bwd.default,
        (
            xo, nwo, rstdo, hqo, hkvo, wqo, wqo, wqo, xo, gqo, gko, gvo,
            B_o, Lq_o, R_o, T_o, H_o, W_o, s_o, 1e-6,
            True, True, True, True, True, True, True, True, True,
        ),
    )
    torch.library.opcheck(
        torch.ops.g26_sm103.asymkv_pool_fwd.default,
        (xo, B_o, Lq_o, R_o, T_o, H_o, W_o, s_o),
    )
    torch.library.opcheck(
        torch.ops.g26_sm103.asymkv_unpool_add3_bwd.default,
        (gqo, gko, gvo, B_o, Lq_o, R_o, T_o, H_o, W_o, s_o, C_o, True, True, True),
    )
    # `s15_exec_bwd_kvpad128` opcheck (stateless empty-ring mode -> pure functional!)
    q_s = torch.randn(1, 144, 2, 128, device=dev, dtype=torch.bfloat16, generator=gen)
    k_s = torch.randn(1, 136, 2, 128, device=dev, dtype=torch.bfloat16, generator=gen)
    v_s = torch.randn(1, 136, 2, 128, device=dev, dtype=torch.bfloat16, generator=gen)
    v0_s = torch.randn(1, 136, 2, 128, device=dev, dtype=torch.bfloat16, generator=gen)
    qw_s = torch.ones(128, device=dev, dtype=torch.float32)
    kw_s = torch.ones(128, device=dev, dtype=torch.float32)
    vl_s = torch.zeros(2, device=dev, dtype=torch.float32)
    rq_s = torch.ones(144, 2, device=dev, dtype=torch.float32)
    rk_s = torch.ones(136, 2, device=dev, dtype=torch.float32)
    cq_s = torch.ones(136, 64, device=dev, dtype=torch.float32)
    sq_s = torch.zeros(136, 64, device=dev, dtype=torch.float32)
    ck_s = torch.ones(128, 64, device=dev, dtype=torch.float32)
    sk_s = torch.zeros(128, 64, device=dev, dtype=torch.float32)
    qf8 = torch.randn(1, 2, 144, 128, device=dev, generator=gen).to(torch.float8_e4m3fn)
    kf8 = torch.randn(1, 2, 136, 128, device=dev, generator=gen).to(torch.float8_e4m3fn)
    vf8 = torch.randn(1, 2, 136, 128, device=dev, generator=gen).to(torch.float8_e4m3fn)
    o_s = torch.randn(1, 2, 144, 128, device=dev, dtype=torch.bfloat16, generator=gen)
    do_s = torch.randn(1, 2, 144, 128, device=dev, dtype=torch.bfloat16, generator=gen)
    emp_bf = torch.empty(0, device=dev, dtype=torch.bfloat16)
    st_s = torch.full((1, 2, 144, 1), 4.0, device=dev, dtype=torch.float32)
    sc_s = torch.ones(4, device=dev, dtype=torch.float32)
    ring_e = torch.empty(0, device=dev, dtype=torch.int32)
    pm_s = torch.zeros(7, dtype=torch.int64)
    qf8_u8_before = qf8.view(torch.uint8).clone()
    kf8_u8_before = kf8.view(torch.uint8).clone()
    vf8_u8_before = vf8.view(torch.uint8).clone()
    torch.library.opcheck(
        torch.ops.g26_sm103.s15_exec_bwd_kvpad128.default,
        (
            q_s, k_s, v_s, v0_s, qw_s, kw_s, vl_s, rq_s, rk_s, cq_s, sq_s, ck_s, sk_s,
            qf8, kf8, vf8, o_s, do_s, emp_bf, emp_bf, st_s, sc_s, ring_e, ring_e, pm_s,
            0.0883883476, 0.25, 1.0, 8, True, True, True, True, True, False, False, True,
        ),
        # PyTorch's SchemaCheckMode calls `torch.allclose` on fp8 inputs (`mul_cuda` unimplemented on Float8_e4m3fn);
        # run autograd/faketensor/aot_dispatch_dynamic via opcheck + explicit byte-exact non-mutation check on fp8 inputs!
        test_utils=("test_autograd_registration", "test_faketensor", "test_aot_dispatch_dynamic"),
    )
    assert torch.equal(qf8.view(torch.uint8), qf8_u8_before)
    assert torch.equal(kf8.view(torch.uint8), kf8_u8_before)
    assert torch.equal(vf8.view(torch.uint8), vf8_u8_before)
    rec["opcheck_all_5_ops"] = True

    # 2. CUDA ZeroTensor + _neg_view + AutocastCUDA (`float64` `1e12 + 1.0` preserved!)
    zt_c = torch.ops.aten._efficientzerotensor.default((Mq_o, C_o), dtype=torch.bfloat16, device=dev)
    neg_c = -xo
    xs_z, _, _, _, q_z, _, _ = torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_fwd.default(
        neg_c, zt_c, nwo, wqo, wqo, wqo, B_o, Lq_o, R_o, T_o, H_o, W_o, s_o, 1e-6, True
    )
    assert torch.equal(xs_z, -xo) and torch.isfinite(q_z).all()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x32_ac = xo.float()
        r32_ac = ro.float()
        w32_ac = wqo.float()
        _, _, _, _, q_ac_bf16, _, _ = torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_fwd.default(
            x32_ac, r32_ac, nwo, w32_ac, w32_ac, w32_ac, B_o, Lq_o, R_o, T_o, H_o, W_o, s_o, 1e-6, True
        )
        assert q_ac_bf16.dtype == torch.bfloat16
        x64_c = torch.full((Mq_o, C_o), 1e12, device=dev, dtype=torch.float64)
        r64_c = torch.ones((Mq_o, C_o), device=dev, dtype=torch.float64)
        nw64_c = torch.ones((C_o,), device=dev, dtype=torch.float64)
        w64_c = torch.eye(C_o, device=dev, dtype=torch.float64)
        xs64_c, _, _, _, q64_c, _, _ = torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_fwd.default(
            x64_c, r64_c, nw64_c, w64_c, w64_c, w64_c, B_o, Lq_o, R_o, T_o, H_o, W_o, s_o, 1e-12, True
        )
        assert xs64_c.dtype == torch.float64 and q64_c.dtype == torch.float64
        assert bool((xs64_c - 1e12 == 1.0).all())
    rec["zerotensor_negview_autocast_fp64"] = True

    # 3. Cold Step-0 + Warm Step-1 parity across BLHD & BHLD on `1024:8` (`32776 x 11272`) + `return_kv=True`
    #    - Without QK-RMSNorm (`1024_8_noqknorm_blhd`): 100% `torch.equal == True` on ALL of `O, dQ, dK, dV, dV0, ring`!
    #    - With QK-RMSNorm (`num_warps=8` zero-spill vs `S15` `num_warps=4` reduction order): `0.0` bitwise exact on
    #      `O, dV, dV0, ring` and `rel_l2 < 2e-5` (1 BF16 ULP tie-boundary rounding) on `dQ, dK`.
    #    - `block2_retkv_nov0_blhd` (exact block-2 `return_kv=True, has_v0=False, dk_ext=0, dv_ext!=0`): `0.0` bitwise
    #      exact on `O, dV, ring` (`dv_eq == True`) and `rel_l2 < 2e-5` on `dQ, dK`.
    #    - `odd_retkv_withv0_blhd` (`return_kv=True, has_v0=True, dk_ext!=0, dv_ext!=0`): `0.0` bitwise exact on `O, ring`
    #      and `< 4e-3` (1 BF16 ULP, as G26 fuses `dk_ext/dv_ext` in FP32 without S15's intermediate BF16 `.add_()`).
    parity_cases: dict[str, Any] = {}
    for out_bhld, ret_kv, use_qk, has_v0_c, Lq, Lkv, H, R, tag in (
        (False, False, False, True, 32776, 11272, 16, 8, "1024_8_noqknorm_blhd"),
        (False, False, True, True, 32776, 11272, 16, 8, "1024_8_blhd"),
        (True, False, True, True, 32776, 11272, 16, 8, "1024_8_bhld"),
        (False, True, True, False, 264, 392, 8, 8, "block2_retkv_nov0_blhd"),
        (False, True, True, True, 264, 392, 8, 8, "odd_retkv_withv0_blhd"),
    ):
        q0 = torch.randn(2, Lq, H, 128, device=dev, dtype=torch.bfloat16, generator=gen)
        k0 = torch.randn(2, Lkv, H, 128, device=dev, dtype=torch.bfloat16, generator=gen)
        v0_in = torch.randn(2, Lkv, H, 128, device=dev, dtype=torch.bfloat16, generator=gen)
        v0_res = torch.randn(2, Lkv, H, 128, device=dev, dtype=torch.bfloat16, generator=gen)
        qw0 = torch.ones(128, device=dev, dtype=torch.float32) + 0.1 * torch.randn(128, device=dev, generator=gen)
        kw0 = torch.ones(128, device=dev, dtype=torch.float32) + 0.1 * torch.randn(128, device=dev, generator=gen)
        vl0 = torch.zeros(H, device=dev, dtype=torch.float32)
        cq = torch.cos(torch.randn(Lq - R, 64, device=dev, generator=gen))
        sq = torch.sin(torch.randn(Lq - R, 64, device=dev, generator=gen))
        ck = torch.cos(torch.randn(Lkv - R, 64, device=dev, generator=gen))
        sk = torch.sin(torch.randn(Lkv - R, 64, device=dev, generator=gen))
        do0 = (
            torch.randn(2, H, Lq, 128, device=dev, dtype=torch.bfloat16, generator=gen)
            if out_bhld
            else torch.randn(2, Lq, H, 128, device=dev, dtype=torch.bfloat16, generator=gen).transpose(1, 2)
        )
        dk_r0 = (
            torch.randn(2, Lkv, H, 128, device=dev, dtype=torch.bfloat16, generator=gen)
            if has_v0_c
            else torch.zeros(2, Lkv, H, 128, device=dev, dtype=torch.bfloat16)
        )
        dv_r0 = torch.randn(2, Lkv, H, 128, device=dev, dtype=torch.bfloat16, generator=gen)
        ring_r = s15.create_s15_amax_ring(dev)
        ring_g = s15.create_s15_amax_ring(dev)

        for step_idx in range(2):
            qr, kr, vr = (t.detach().clone().requires_grad_(True) for t in (q0, k0, v0_in))
            v0r = v0_res.detach().clone().requires_grad_(True) if has_v0_c else None
            qwr = qw0.detach().clone().requires_grad_(True) if use_qk else None
            kwr = kw0.detach().clone().requires_grad_(True) if use_qk else None
            vlr = vl0.detach().clone().requires_grad_(True) if has_v0_c else None
            out_r = s15.s15_fa3d_qkv_prep_fp8_sdpa(
                qr, kr, vr, q_norm_w=qwr, k_norm_w=kwr, cos_q=cq, sin_q=sq, cos_k=ck, sin_k=sk,
                v0_resid=v0r, v_resid_lambda=vlr, amax_ring=ring_r, n_prefix_tokens=R,
                out_bhld=out_bhld, return_kv=ret_kv,
            )
            if ret_kv:
                or_t, (krr, vrr) = out_r  # type: ignore[misc]
                if has_v0_c:
                    torch.autograd.backward((or_t, krr, vrr), (do0, dk_r0, dv_r0))
                else:
                    torch.autograd.backward((or_t, vrr), (do0, dv_r0))
            else:
                or_t = out_r  # type: ignore[assignment]
                or_t.backward(do0)

            qg, kg, vg = (t.detach().clone().requires_grad_(True) for t in (q0, k0, v0_in))
            v0g = v0_res.detach().clone().requires_grad_(True) if has_v0_c else None
            qwg = qw0.detach().clone().requires_grad_(True) if use_qk else None
            kwg = kw0.detach().clone().requires_grad_(True) if use_qk else None
            vlg = vl0.detach().clone().requires_grad_(True) if has_v0_c else None
            out_g = G.g26_fa3d_qkv_prep_fp8_sdpa(
                qg, kg, vg, q_norm_w=qwg, k_norm_w=kwg, cos_q=cq, sin_q=sq, cos_k=ck, sin_k=sk,
                v0_resid=v0g, v_resid_lambda=vlg, amax_ring=ring_g, n_prefix_tokens=R,
                out_bhld=out_bhld, return_kv=ret_kv,
            )
            if ret_kv:
                og_t, (krg, vrg) = out_g  # type: ignore[misc]
                if has_v0_c:
                    torch.autograd.backward((og_t, krg, vrg), (do0, dk_r0, dv_r0))
                else:
                    torch.autograd.backward((og_t, vrg), (do0, dv_r0))
            else:
                og_t = out_g  # type: ignore[assignment]
                og_t.backward(do0)

            c_rec = {
                "o_eq": bool(torch.equal(og_t, or_t)),
                "dq_eq": bool(torch.equal(qg.grad, qr.grad)),
                "dk_eq": bool(torch.equal(kg.grad, kr.grad)),
                "dv_eq": bool(torch.equal(vg.grad, vr.grad)),
                "dv0_eq": bool(torch.equal(v0g.grad, v0r.grad)) if (v0g is not None and v0r is not None) else True,
                "dq_rel": _rel(qg.grad, qr.grad),
                "dk_rel": _rel(kg.grad, kr.grad),
                "dv_rel": _rel(vg.grad, vr.grad),
                "dv0_rel": _rel(v0g.grad, v0r.grad) if (v0g is not None and v0r is not None) else 0.0,
                "dqw_rel": _rel(qwg.grad, qwr.grad) if (qwg is not None and qwr is not None) else 0.0,
                "dkw_rel": _rel(kwg.grad, kwr.grad) if (kwg is not None and kwr is not None) else 0.0,
                "dvlam_rel": _rel(vlg.grad, vlr.grad) if (vlg is not None and vlr is not None) else 0.0,
                "ring_eq": bool(torch.equal(ring_g, ring_r)),
            }
            assert c_rec["o_eq"] and c_rec["ring_eq"], (tag, step_idx, c_rec)
            if not use_qk:
                assert c_rec["dq_eq"] and c_rec["dk_eq"] and c_rec["dv_eq"] and c_rec["dv0_eq"], (tag, step_idx, c_rec)
            elif ret_kv and has_v0_c:
                assert c_rec["dq_rel"] < 5e-5 and c_rec["dqw_rel"] < 1e-5, (tag, step_idx, c_rec)
                assert max(c_rec["dk_rel"], c_rec["dv_rel"], c_rec["dv0_rel"], c_rec["dkw_rel"], c_rec["dvlam_rel"]) < 4e-3, (
                    tag,
                    step_idx,
                    c_rec,
                )
            else:
                assert c_rec["dv_eq"] and c_rec["dv0_eq"], (tag, step_idx, c_rec)
                assert max(c_rec["dq_rel"], c_rec["dk_rel"]) < 5e-5, (tag, step_idx, c_rec)
                assert max(c_rec["dqw_rel"], c_rec["dkw_rel"], c_rec["dvlam_rel"]) < 1e-5, (tag, step_idx, c_rec)
            parity_cases[f"{tag}_step{step_idx}"] = c_rec
    rec["parity_cases"] = parity_cases

    # 4. `#3017` Adversarial `s_max < 0, LSE > 1` (`L_kv = 4104`) + Extreme `LSE < -80` (`0` NaNs & bitwise exact!)
    Ba, Lqa, Lkva, Ha, Da = 1, 264, 4104, 16, 128
    k_dir = F.normalize(torch.ones(1, 1, Ha, Da, device=dev, dtype=torch.float32), dim=-1)
    k_adv = F.normalize(0.92 * k_dir + 0.08 * torch.randn(Ba, Lkva, Ha, Da, device=dev, generator=gen), dim=-1).bfloat16()
    q_adv = (-1.5 * k_dir.expand(Ba, Lqa, Ha, Da)).bfloat16()
    v_dir = torch.ones(Ba, 1, Ha, Da, device=dev, dtype=torch.bfloat16)
    v_adv = (v_dir + 0.01 * torch.randn(Ba, Lkva, Ha, Da, device=dev, generator=gen).bfloat16()).contiguous()
    do_adv = v_dir.expand(Ba, Lqa, Ha, Da).transpose(1, 2).contiguous()

    for warm_step in range(2):
        if warm_step == 0:
            ring_ar = s15.create_s15_amax_ring(dev)
            ring_ag = s15.create_s15_amax_ring(dev)
        qar, kar, var = (t.detach().clone().requires_grad_(True) for t in (q_adv, k_adv, v_adv))
        oar = s15.s15_fa3d_qkv_prep_fp8_sdpa(qar, kar, var, amax_ring=ring_ar, out_bhld=True)
        oar.backward(do_adv)
        qag, kag, vag = (t.detach().clone().requires_grad_(True) for t in (q_adv, k_adv, v_adv))
        oag = G.g26_fa3d_qkv_prep_fp8_sdpa(qag, kag, vag, amax_ring=ring_ag, out_bhld=True)
        oag.backward(do_adv)
        c_ref = float(s15._s15_get_ds_ring(ring_ar)[5].view(torch.float32).item())
        c_g26 = float(s15._s15_get_ds_ring(ring_ag)[5].view(torch.float32).item())
        assert torch.equal(oag, oar) and torch.equal(qag.grad, qar.grad) and torch.equal(kag.grad, kar.grad) and torch.equal(vag.grad, var.grad)
        assert c_g26 <= c_ref * 1.0001, f"ds_ring inflated on step {warm_step}: {c_g26} > {c_ref}"
    rec["adv_3017_zero_ds_inflation"] = {"c_ref": c_ref, "c_g26": c_g26}

    # Extreme negative LSE (`s_ij ~ -90 -> LSE ~ -84 < 1.0`): verify `0` NaNs, bitwise exact grads, AND `bad_lse` skips ds observe!
    q_ext = (-90.0 * k_dir[:, :, :4, :].expand(1, 136, 4, 128)).bfloat16()
    k_ext = (10.0 * k_dir[:, :, :4, :].expand(1, 136, 4, 128)).bfloat16()
    v_ext = torch.randn(1, 136, 4, 128, device=dev, dtype=torch.bfloat16, generator=gen)
    do_ext = torch.randn(1, 4, 136, 128, device=dev, dtype=torch.bfloat16, generator=gen)
    ring_er = s15.create_s15_amax_ring(dev)
    ring_eg = s15.create_s15_amax_ring(dev)
    qer, ker, ver = (t.detach().clone().requires_grad_(True) for t in (q_ext, k_ext, v_ext))
    s15.s15_fa3d_qkv_prep_fp8_sdpa(qer, ker, ver, sm_scale=1.0, amax_ring=ring_er, out_bhld=True).backward(do_ext)
    qeg, keg, veg = (t.detach().clone().requires_grad_(True) for t in (q_ext, k_ext, v_ext))
    G.g26_fa3d_qkv_prep_fp8_sdpa(qeg, keg, veg, sm_scale=1.0, amax_ring=ring_eg, out_bhld=True).backward(do_ext)
    assert torch.isfinite(qeg.grad).all() and torch.isfinite(keg.grad).all() and torch.isfinite(veg.grad).all()
    assert torch.equal(qeg.grad, qer.grad) and torch.equal(keg.grad, ker.grad) and torch.equal(veg.grad, ver.grad)
    assert int(s15._s15_get_ds_ring(ring_eg)[5].item()) == 0
    rec["extreme_neg_lse_nan_free_and_guarded"] = True

    # 4b. `#3021` Regression Gate: N = 12 consecutive guarded skips (`>> 6` ring slots!) after a valid seeded step
    #     must leave `ds_ring` history (`slots 0..3`) and active scale (`slot 4`) 100% FINITE & UNCHANGED (`== pre_skip_scale`)!
    ring_3021 = s15.create_s15_amax_ring(dev)
    q_seed = torch.randn(Ba, Lqa, Ha, Da, device=dev, dtype=torch.bfloat16, generator=gen, requires_grad=True)
    k_seed = torch.randn(Ba, Lkva, Ha, Da, device=dev, dtype=torch.bfloat16, generator=gen, requires_grad=True)
    v_seed = torch.randn(Ba, Lkva, Ha, Da, device=dev, dtype=torch.bfloat16, generator=gen, requires_grad=True)
    do_seed = torch.randn(Ba, Ha, Lqa, Da, device=dev, dtype=torch.bfloat16, generator=gen)
    for _ in range(2):
        qs_i = q_seed.detach().clone().requires_grad_(True)
        ks_i = k_seed.detach().clone().requires_grad_(True)
        vs_i = v_seed.detach().clone().requires_grad_(True)
        G.g26_fa3d_qkv_prep_fp8_sdpa(qs_i, ks_i, vs_i, amax_ring=ring_3021, out_bhld=True).backward(do_seed)
    # Trigger one rotation so slot 5 commits into slots 0..4, then snapshot pre-skip scale!
    s15._s15_rotate_ring_and_ds_inplace(ring_3021)
    ds_3021 = s15._s15_get_ds_ring(ring_3021)
    pre_skip_slots_0_4 = ds_3021[:5].clone()
    pre_skip_c_ds = float(ds_3021[4].view(torch.float32).item())
    assert math.isfinite(pre_skip_c_ds) and pre_skip_c_ds > 0.0, f"Expected positive finite pre-skip c_ds, got {pre_skip_c_ds}"

    n_consec_skips = 12  # 2x the 6-slot ring length
    for skip_i in range(n_consec_skips):
        qa_i = q_adv.detach().clone().requires_grad_(True)
        ka_i = k_adv.detach().clone().requires_grad_(True)
        va_i = v_adv.detach().clone().requires_grad_(True)
        oa_i = G.g26_fa3d_qkv_prep_fp8_sdpa(qa_i, ka_i, va_i, amax_ring=ring_3021, out_bhld=True)
        oa_i.backward(do_adv)
        assert torch.isfinite(qa_i.grad).all() and torch.isfinite(ka_i.grad).all() and torch.isfinite(va_i.grad).all()
        assert int(ds_3021[5].item()) == 0, f"Expected guarded skip to leave staging slot 5 untouched on step {skip_i}"
        assert torch.equal(ds_3021[:5], pre_skip_slots_0_4), f"ds_ring[:5] mutated during skip {skip_i}"
    s15._s15_rotate_ring_and_ds_inplace(ring_3021)
    post_skip_c_ds = float(ds_3021[4].view(torch.float32).item())
    assert torch.equal(ds_3021[:5], pre_skip_slots_0_4) and post_skip_c_ds == pre_skip_c_ds
    rec["consec_12_guarded_skips_scale_preserved"] = {
        "n_skips": n_consec_skips,
        "pre_skip_c_ds": pre_skip_c_ds,
        "post_skip_c_ds": post_skip_c_ds,
    }

    # 5. Steady-state zero throwaway allocation check across 10 steps
    ring_mem = s15.create_s15_amax_ring(dev)
    qm = torch.randn(1, 264, 4, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    km = torch.randn(1, 136, 4, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    vm = torch.randn(1, 136, 4, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    dom = torch.randn(1, 4, 264, 128, device=dev, dtype=torch.bfloat16)
    for _ in range(3):
        qm.grad = km.grad = vm.grad = None
        G.g26_fa3d_qkv_prep_fp8_sdpa(qm, km, vm, amax_ring=ring_mem, out_bhld=True).backward(dom)
    torch.cuda.synchronize()
    mem_before = torch.cuda.memory_allocated(dev)
    for _ in range(10):
        qm.grad = km.grad = vm.grad = None
        G.g26_fa3d_qkv_prep_fp8_sdpa(qm, km, vm, amax_ring=ring_mem, out_bhld=True).backward(dom)
    torch.cuda.synchronize()
    mem_after = torch.cuda.memory_allocated(dev)
    assert mem_after == mem_before, f"Steady-state memory leak: {mem_before} -> {mem_after}"
    rec["steady_zero_leak"] = True

    # 6. `#3044` v2 GPU Regression Suite (`[P1-1]`, `[P1-2]`, `[P1-4]`, `[P1-5]`, `[P1-6]`, `[P1-9]`, `[P2-3]`):
    # [P1-1] Large `H in {512, 1024, 2048, 32772}` on `_g26_reduce_bwd_parts_kernel`
    for H_big in (512, 1024, 2048, 32772):
        dqw_p = torch.randn(7, 128, device=dev, dtype=torch.float32, generator=gen)
        dkw_p = torch.randn(5, 128, device=dev, dtype=torch.float32, generator=gen)
        dvl_p = torch.randn(5, H_big, device=dev, dtype=torch.float32, generator=gen)
        dqw_o = torch.empty(128, device=dev, dtype=torch.float32)
        dkw_o = torch.empty(128, device=dev, dtype=torch.float32)
        dvl_o = torch.empty(H_big, device=dev, dtype=torch.float32)
        G._g26_reduce_bwd_parts_kernel[(3,)](
            dqw_p, dkw_p, dvl_p, dqw_o, dkw_o, dvl_o,
            7, 5, 5, H_big,
            D=128, BLOCK_H=128, BLOCK_R=8,
            USE_Q_NORM=True, USE_K_NORM=True, HAS_V_LAM=True,
            num_warps=4, maxnreg=128,
        )
        assert _rel(dqw_o, dqw_p.sum(dim=0)) < 1e-6 and _rel(dkw_o, dkw_p.sum(dim=0)) < 1e-6
        assert _rel(dvl_o, dvl_p.sum(dim=0)) < 1e-6
        del dvl_p, dvl_o

    # [P1-2] CUDA opcheck with BF16 activations + FP32 transposed master weights + Inductor compile under BF16 autocast!
    wq_fp32_t = torch.randn(C_o, C_o, device=dev, dtype=torch.float32, generator=gen).t()
    wk_fp32 = torch.randn(C_o, C_o, device=dev, dtype=torch.float32, generator=gen)
    torch.library.opcheck(
        torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_bwd.default,
        (
            xo, nwo, rstdo, hqo, hkvo, wq_fp32_t, wk_fp32, wqo, xo, gqo, gko, gvo,
            B_o, Lq_o, R_o, T_o, H_o, W_o, s_o, 1e-6,
            True, True, True, True, True, True, True, True, True,
        ),
    )
    x_ind = torch.randn(Mq_o, C_o, device=dev, dtype=torch.bfloat16, requires_grad=True)
    r_ind = torch.randn(Mq_o, C_o, device=dev, dtype=torch.bfloat16, requires_grad=True)
    nw_ind = torch.ones(C_o, device=dev, dtype=torch.float32, requires_grad=True)
    wq_ind = torch.randn(C_o, C_o, device=dev, dtype=torch.float32, requires_grad=True)
    wk_ind = torch.randn(C_o, C_o, device=dev, dtype=torch.float32, requires_grad=True)
    wv_ind = torch.randn(C_o, C_o, device=dev, dtype=torch.float32, requires_grad=True)

    def _ind_fn(xx: torch.Tensor, rr: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            xs_i, q_i, k_i, v_i = G.g26_bf16_norm1_asymkv_qkv(
                xx, rr, nw_ind, wq_ind, wk_ind, wv_ind, B_o, Lq_o, R_o, T_o, H_o, W_o, s_o, 1e-6
            )
            return xs_i.float().sum() + q_i.float().sum() + k_i.float().sum() + v_i.float().sum()

    torch.compile(_ind_fn, backend="inductor", fullgraph=True)(x_ind, r_ind).backward()
    assert wq_ind.grad is not None and wq_ind.grad.dtype == torch.float32 and torch.isfinite(wq_ind.grad).all()

    # [P1-4] CUDA T=1 / stride=1 non-aliasing opcheck + C=0 NaN-free zeros
    for T_id, s_id in ((1, 2), (2, 1)):
        Lq_id = T_id * 16
        x_id = torch.randn(2 * Lq_id, C_o, device=dev, dtype=torch.bfloat16)
        r_id = torch.randn(2 * Lq_id, C_o, device=dev, dtype=torch.bfloat16)
        torch.library.opcheck(torch.ops.g26_sm103.asymkv_pool_fwd.default, (x_id, 2, Lq_id, 0, T_id, 4, 4, s_id))
        torch.library.opcheck(
            torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_fwd.default,
            (x_id, r_id, nwo, wqo, wqo, wqo, 2, Lq_id, 0, T_id, 4, 4, s_id, 1e-6, True),
        )
    _, _, _, _, q_c0, k_c0, v_c0 = torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_fwd.default(
        torch.empty(8, 0, device=dev, dtype=torch.bfloat16),
        torch.empty(0, device=dev, dtype=torch.bfloat16),
        torch.empty(0, device=dev, dtype=torch.float32),
        torch.empty(16, 0, device=dev, dtype=torch.bfloat16),
        torch.empty(16, 0, device=dev, dtype=torch.bfloat16),
        torch.empty(16, 0, device=dev, dtype=torch.bfloat16),
        2, 4, 0, 1, 2, 2, 2, 1e-6, False,
    )
    assert torch.isfinite(q_c0).all() and (q_c0 == 0).all() and (k_c0 == 0).all() and (v_c0 == 0).all()

    # [P1-6] CUDA Autocast FP32 residual sum precision (`257.0 + -256.0 == 1.0`)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x_257 = torch.full((Mq_o, C_o), 257.0, device=dev, dtype=torch.float32, requires_grad=True)
        r_256 = torch.full((Mq_o, C_o), -256.0, device=dev, dtype=torch.float32, requires_grad=True)
        nw_1 = torch.ones(C_o, device=dev, dtype=torch.float32, requires_grad=True)
        wq_u = torch.full((C_o, C_o), 1.0 / float(C_o), device=dev, dtype=torch.float32, requires_grad=True)
        wz_u = torch.zeros((C_o, C_o), device=dev, dtype=torch.float32)
        xs_u, q_u, _, _ = G.g26_bf16_norm1_asymkv_qkv(
            x_257, r_256, nw_1, wq_u, wz_u, wz_u, B_o, Lq_o, R_o, T_o, H_o, W_o, s_o, 0.0
        )
        assert xs_u.dtype == torch.float32 and bool((xs_u == 1.0).all())
        assert q_u.dtype == torch.bfloat16 and bool((q_u == 1.0).all())

    # [P1-9] & [P2-3] Broadcast-expanded `(q_fp8, o, do)` strides, `n_bhc > 65535` GPU fallback, & `LSE=-100` `V=0, dO=0`!
    qf8_bcast = qf8[:, :, :1, :].expand_as(qf8)
    o_bcast = o_s[:, :, :1, :].expand_as(o_s)
    do_bcast = do_s[:, :, :1, :].expand_as(do_s)
    out_bc = torch.ops.g26_sm103.s15_exec_bwd_kvpad128.default(
        q_s, k_s, v_s, v0_s, qw_s, kw_s, vl_s, rq_s, rk_s, cq_s, sq_s, ck_s, sk_s,
        qf8_bcast, kf8, vf8, o_bcast, do_bcast, emp_bf, emp_bf, st_s, sc_s, ring_e, ring_e, pm_s,
        0.0883883476, 0.25, 1.0, 8, True, True, True, True, True, False, False, True,
    )
    out_ct = torch.ops.g26_sm103.s15_exec_bwd_kvpad128.default(
        q_s, k_s, v_s, v0_s, qw_s, kw_s, vl_s, rq_s, rk_s, cq_s, sq_s, ck_s, sk_s,
        qf8_bcast.contiguous(), kf8, vf8, o_bcast.contiguous(), do_bcast.contiguous(),
        emp_bf, emp_bf, st_s, sc_s, ring_e, ring_e, pm_s,
        0.0883883476, 0.25, 1.0, 8, True, True, True, True, True, False, False, True,
    )
    for t_bc, t_ct in zip(out_bc, out_ct):
        assert torch.equal(t_bc, t_ct)

    B_hi = 66000  # n_bhc = 66000 > 65535 CUDA grid.y limit!
    q_hi = torch.zeros(B_hi, 2, 1, 128, device=dev, dtype=torch.bfloat16)
    qf8_hi = torch.zeros(B_hi, 1, 2, 128, device=dev, dtype=torch.float8_e4m3fn)
    o_hi = torch.zeros(B_hi, 1, 2, 128, device=dev, dtype=torch.bfloat16)
    rq_hi = torch.ones(B_hi * 2, 1, device=dev, dtype=torch.float32)
    st_hi = torch.ones(B_hi, 1, 2, 1, device=dev, dtype=torch.float32)
    out_hi = torch.ops.g26_sm103.s15_exec_bwd_kvpad128.default(
        q_hi, q_hi, q_hi, emp_bf, emp_bf, emp_bf, emp_bf, rq_hi, rq_hi, emp_bf, emp_bf, emp_bf, emp_bf,
        qf8_hi, qf8_hi, qf8_hi, o_hi, o_hi, emp_bf, emp_bf, st_hi, sc_s, ring_e, ring_e, pm_s,
        0.0883883476, 0.25, 1.0, 0, False, False, False, False, False, False, False, True,
    )
    assert all(torch.isfinite(t).all() for t in out_hi[:3])
    del q_hi, qf8_hi, o_hi, rq_hi, st_hi, out_hi

    # `LSE = -100` (`s_ij = -105`, `sm_scale = 1.0`) across ALL FOUR `D_i == 0` `0 * Inf` subcases (`#3044` [P2-3])!
    v_zero = torch.zeros(1, 136, 4, 128, device=dev, dtype=torch.bfloat16)
    v_ones = torch.ones(1, 136, 4, 128, device=dev, dtype=torch.bfloat16)
    do_zero = torch.zeros(1, 4, 136, 128, device=dev, dtype=torch.bfloat16)
    do_ones = torch.ones(1, 4, 136, 128, device=dev, dtype=torch.bfloat16)
    do_orth = torch.cat([torch.ones(1, 4, 136, 64, device=dev), -torch.ones(1, 4, 136, 64, device=dev)], dim=-1).bfloat16()
    for v_src, do_src in ((v_zero, do_zero), (v_ones, do_zero), (v_zero, do_ones), (v_ones, do_orth)):
        q_z0 = (-105.0 * k_dir[:, :, :4, :].expand(1, 136, 4, 128)).bfloat16().detach().clone().requires_grad_(True)
        k_z0 = (1.0 * k_dir[:, :, :4, :].expand(1, 136, 4, 128)).bfloat16().detach().clone().requires_grad_(True)
        v_z0 = v_src.detach().clone().requires_grad_(True)
        q_zr = q_z0.detach().clone().requires_grad_(True)
        k_zr = k_z0.detach().clone().requires_grad_(True)
        v_zr = v_src.detach().clone().requires_grad_(True)
        ring_z0 = s15.create_s15_amax_ring(dev)
        ring_zr = s15.create_s15_amax_ring(dev)
        G.g26_fa3d_qkv_prep_fp8_sdpa(q_z0, k_z0, v_z0, sm_scale=1.0, amax_ring=ring_z0, out_bhld=True).backward(do_src)
        s15.s15_fa3d_qkv_prep_fp8_sdpa(q_zr, k_zr, v_zr, sm_scale=1.0, amax_ring=ring_zr, out_bhld=True).backward(do_src)
        assert torch.isfinite(q_z0.grad).all() and torch.equal(q_z0.grad, q_zr.grad)
        assert torch.isfinite(k_z0.grad).all() and torch.equal(k_z0.grad, k_zr.grad)
        assert torch.isfinite(v_z0.grad).all() and torch.equal(v_z0.grad, v_zr.grad)
    rec["v2_p1_p2_gpu_regressions"] = True

    # 7. `#3063` v3 GPU Regression Suite (`[P1-2]` non-zero dQ at `LSE ~ -92.65` + partner channel & `[P1-7]` CUDA ring seed + B*H>65535):
    from second_opt.vos.attention_3d import FlashAttention3D as _FA3D_chk
    from torch._subclasses.fake_tensor import FakeTensorMode as _FTM_chk

    q_pt = torch.ones((1, 4, 1, 128), device=dev, dtype=torch.bfloat16)
    qw_pt = torch.ones((128,), device=dev, dtype=torch.float32)
    rstd_pt = torch.ones((1, 4, 1), device=dev, dtype=torch.float32)
    cos_pt = torch.ones((1, 4, 1, 64), device=dev, dtype=torch.float32)
    sin_pt = torch.zeros((1, 4, 1, 64), device=dev, dtype=torch.float32)
    dqo_pt = torch.zeros((1, 4, 1, 128), device=dev, dtype=torch.bfloat16)
    dqo_pt[0, 0, 0, 0] = float("nan")
    dqo_pt[0, 0, 0, 64] = 7.0
    dq_out_pt = torch.empty_like(dqo_pt)
    dqw_part_pt = torch.zeros((1, 128), device=dev, dtype=torch.float32)
    G._g26_fa3d_q_prep_bwd_kernel[(1, 1)](
        q_pt, qw_pt, rstd_pt, cos_pt, sin_pt, dqo_pt, dq_out_pt, dqw_part_pt,
        int(dqo_pt.stride(0)), int(dqo_pt.stride(1)), int(dqo_pt.stride(2)),
        4, 0, 1, 1, H=1, H_CHUNK=1, HALF_D=64,
        USE_Q_NORM=False, USE_ROPE=False, BLOCK_L=16, BLOCK_HD=64,
        num_warps=8, num_stages=1, maxnreg=128,
    )
    assert torch.isnan(dq_out_pt[0, 0, 0, 0]) and float(dq_out_pt[0, 0, 0, 64].item()) == 7.0
    G._g26_fa3d_q_prep_bwd_kernel[(1, 1)](
        q_pt, qw_pt, rstd_pt, cos_pt, sin_pt, dqo_pt, dq_out_pt, dqw_part_pt,
        int(dqo_pt.stride(0)), int(dqo_pt.stride(1)), int(dqo_pt.stride(2)),
        4, 0, 1, 1, H=1, H_CHUNK=1, HALF_D=64,
        USE_Q_NORM=True, USE_ROPE=False, BLOCK_L=16, BLOCK_HD=64,
        num_warps=8, num_stages=1, maxnreg=128,
    )
    assert float(dqw_part_pt[0, 64].item()) == 7.0

    for d_tgt in (0.0, 1.5):
        q_nz = torch.randn((1, 16, 2, 128), device=dev, dtype=torch.bfloat16, generator=gen) * 0.2
        k_nz = torch.randn((1, 16, 2, 128), device=dev, dtype=torch.bfloat16, generator=gen) * 0.2
        v_nz = torch.randn((1, 16, 2, 128), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
        do_nz = torch.randn((1, 16, 2, 128), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
        with torch.no_grad():
            q_nz[0, 0, 0].zero_()
            q_nz[0, 0, 0, 0] = -128.0
            k_nz[0, :, 0].zero_()
            v_nz[0, :, 0].zero_()
            k_nz[0, 0, 0, 0] = 8.25
            k_nz[0, 1, 0, 0] = 8.25
            k_nz[0, 1, 0, 1] = 8.0
            k_nz[0, 2:, 0, 0] = 12.0
            v_nz[0, 0, 0, 0] = 2.0
            v_nz[0, 1, 0, 1] = 2.0
            do_nz[0, 0, 0].zero_()
            do_nz[0, 0, 0, 0] = 1.0 if d_tgt == 0.0 else 2.5
            do_nz[0, 0, 0, 1] = -1.0
        for st_idx in (0, 1):
            rg_r = s15.create_s15_amax_ring(dev)
            rg_g = s15.create_s15_amax_ring(dev)
            if st_idx == 1:
                qw_w = torch.randn((1, 16, 2, 128), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
                kw_w = torch.randn((1, 16, 2, 128), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
                vw_w = torch.randn((1, 16, 2, 128), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
                dow_w = torch.randn((1, 2, 16, 128), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
                qw_w[0, 0, 1, 0] = 128.0
                kw_w[0, 0, 1, 0] = 12.0
                vw_w[0, 0, 1, 0] = 2.0
                dow_w[0, 1, 0, 0] = 2.5
                for fn_w, rw in ((s15.s15_fa3d_qkv_prep_fp8_sdpa, rg_r), (G.g26_fa3d_qkv_prep_fp8_sdpa, rg_g)):
                    qt_w = qw_w.detach().clone().requires_grad_(True)
                    kt_w = kw_w.detach().clone().requires_grad_(True)
                    vt_w = vw_w.detach().clone().requires_grad_(True)
                    fn_w(qt_w, kt_w, vt_w, amax_ring=rw, out_bhld=False).backward(dow_w)
            qr_n = q_nz.detach().clone().requires_grad_(True)
            kr_n = k_nz.detach().clone().requires_grad_(True)
            vr_n = v_nz.detach().clone().requires_grad_(True)
            s15.s15_fa3d_qkv_prep_fp8_sdpa(qr_n, kr_n, vr_n, amax_ring=rg_r, out_bhld=False).backward(do_nz.transpose(1, 2))
            qg_n = q_nz.detach().clone().requires_grad_(True)
            kg_n = k_nz.detach().clone().requires_grad_(True)
            vg_n = v_nz.detach().clone().requires_grad_(True)
            G.g26_fa3d_qkv_prep_fp8_sdpa(qg_n, kg_n, vg_n, amax_ring=rg_g, out_bhld=False).backward(do_nz.transpose(1, 2))
            assert qr_n.grad is not None and qg_n.grad is not None and kr_n.grad is not None and kg_n.grad is not None and vr_n.grad is not None and vg_n.grad is not None
            assert torch.isfinite(qg_n.grad).all() and abs(float(qr_n.grad[0, 0, 0, 1].item())) > 0.1
            assert _rel(qg_n.grad, qr_n.grad) < 1e-4 and torch.equal(kg_n.grad, kr_n.grad) and torch.equal(vg_n.grad, vr_n.grad)

    B_big = 66000
    q_bg = torch.ones((B_big, 1, 1, 128), device=dev, dtype=torch.bfloat16)
    do_bg = torch.full((B_big, 1, 1, 128), 3.0, device=dev, dtype=torch.bfloat16)
    qf8_bg = q_bg.transpose(1, 2).to(torch.float8_e4m3fn)
    st_bg = torch.zeros((B_big, 1, 1, 1), device=dev, dtype=torch.float32)
    rstd_bg = torch.ones((B_big, 1), device=dev, dtype=torch.float32)
    live_ring_bg = s15.create_s15_amax_ring(dev)
    pm_bg, rsnap_bg, dsnap_bg = s15._s15_begin_fwd_v2(live_ring_bg, True, True, False)
    emp_f32 = torch.empty((0,), device=dev, dtype=torch.float32)
    G._g26_s15_exec_bwd_kvpad128(
        q_bg, q_bg, q_bg, emp_bf, emp_f32, emp_f32, emp_f32,
        rstd_bg, rstd_bg, emp_f32, emp_f32, emp_f32, emp_f32,
        qf8_bg, qf8_bg, qf8_bg, q_bg, do_bg, emp_bf, emp_bf,
        st_bg, sc_s, rsnap_bg, dsnap_bg, pm_bg,
        float(128 ** -0.5), 0.25, 1.0, 0,
        False, False, False, False, False, False, False, True,
    )
    assert bool((live_ring_bg[s15.S15_SITE_DO, :5] > 0).all().item())
    raised_big_eager = False
    try:
        G.g26_fa3d_qkv_prep_fp8_sdpa(q_bg, q_bg, q_bg, amax_ring=live_ring_bg)
    except ValueError:
        raised_big_eager = True
    assert raised_big_eager
    with _FTM_chk() as fm_bg:
        raised_big_fake = False
        try:
            G.g26_fa3d_qkv_prep_fp8_sdpa(
                fm_bg.from_tensor(q_bg), fm_bg.from_tensor(q_bg), fm_bg.from_tensor(q_bg),
                amax_ring=fm_bg.from_tensor(live_ring_bg),
            )
        except ValueError:
            raised_big_fake = True
        assert raised_big_fake
    del q_bg, do_bg, qf8_bg, st_bg, rstd_bg
    fa_16h = _FA3D_chk(d_model=128, n_heads=16, head_dim=128, qk_norm=False, use_3d_rope=False).to(dev).bfloat16()
    fa_16h._fp8_sdpa_active = True
    x_4100 = torch.randn((4100, 1, 128), device=dev, dtype=torch.bfloat16)
    with G.install_g26a(fa_16h), torch.no_grad():
        out_4100 = fa_16h(x_4100)
    assert out_4100.shape == (4100, 1, 128) and torch.isfinite(out_4100).all()
    # [P1-5 / #3069] Also verify with S15 installed beneath G26-A!
    s15.patch_fa3d_fused_fp8_sdpa(fa_16h)
    with G.install_g26a(fa_16h), torch.no_grad():
        out_4100_s15 = fa_16h(x_4100)
    assert out_4100_s15.shape == (4100, 1, 128) and torch.isfinite(out_4100_s15).all()
    del x_4100, out_4100, out_4100_s15

    # [P2-2 / #3069] Descale-after-accumulate in _g26_fixup_sub88_dq_rows_kernel at descale = 2^60 on cancelling channels!
    guard_260 = torch.tensor([0.0, 1.0, 1.0], device=dev, dtype=torch.float32)
    q_260 = torch.zeros((1, 1, 1, 128), device=dev, dtype=torch.bfloat16)
    k_260 = torch.zeros((1, 1, 2, 128), device=dev, dtype=torch.bfloat16)
    v_260 = torch.zeros((1, 1, 2, 128), device=dev, dtype=torch.bfloat16)
    q_260[0, 0, 0, 0] = 256.0
    q_260[0, 0, 0, 1] = -256.0
    k_260[0, 0, :, 0] = 256.0
    k_260[0, 0, :, 1] = 256.0
    v_260[0, 0, 0, 0] = 1.0
    v_260[0, 0, 0, 1] = -1.0
    o_260 = torch.zeros((1, 1, 1, 128), device=dev, dtype=torch.bfloat16)
    do_260 = torch.zeros((1, 1, 1, 128), device=dev, dtype=torch.bfloat16)
    do_260[0, 0, 0, 0] = 1.0
    do_260[0, 0, 0, 1] = 1.0
    big_260 = float(2.0 ** 60)
    qkv_260 = torch.tensor([big_260, big_260, big_260, 1.0], device=dev, dtype=torch.float32)
    bwd_260 = torch.tensor([big_260, 1.0, 1.0 / big_260], device=dev, dtype=torch.float32)
    dq_260 = torch.full((1, 1, 1, 128), float("nan"), device=dev, dtype=torch.bfloat16)
    G._g26_fixup_sub88_dq_rows_kernel[(1,)](
        guard_260,
        q_260.to(torch.float8_e4m3fn).view(torch.uint8),
        k_260.to(torch.float8_e4m3fn).view(torch.uint8),
        v_260.to(torch.float8_e4m3fn).view(torch.uint8),
        o_260,
        do_260.to(torch.float8_e4m3fn).view(torch.uint8),
        torch.tensor([[-90.0]], device=dev, dtype=torch.float32),
        qkv_260, bwd_260, dq_260,
        1, 1, 1, 2, 1,
        128, 128, 128, 256, 256, 128, 256, 256, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
        float(128 ** -0.5),
        BLOCK_SCAN=256, num_warps=1, num_stages=1, maxnreg=128,
    )
    assert torch.isfinite(dq_260).all()

    # [P2-3 / #3069] Singleton-H stride parity on optimized CUDA s15_exec_bwd_kvpad128 (pad128 True & False)!
    for pad_s1 in (True, False):
        q_h1 = torch.randn((2, 2, 1, 128), device=dev, dtype=torch.bfloat16)
        do_h1 = torch.randn((2, 1, 2, 128), device=dev, dtype=torch.bfloat16)
        qf8_h1 = q_h1.transpose(1, 2).to(torch.float8_e4m3fn)
        st_h1 = torch.full((2, 1, 2, 1), 3.0, device=dev, dtype=torch.float32)
        rstd_h1 = torch.ones((4, 1), device=dev, dtype=torch.float32)
        args_h1 = (
            q_h1, q_h1, q_h1, emp_bf, emp_f32, emp_f32, emp_f32,
            rstd_h1, rstd_h1, emp_f32, emp_f32, emp_f32, emp_f32,
            qf8_h1, qf8_h1, qf8_h1, do_h1, do_h1, emp_bf, emp_bf,
            st_h1, sc_s, ring_e, ring_e, pm_s,
            float(128 ** -0.5), 0.25, 1.0, 0,
            False, False, False, False, False, False, False, pad_s1,
        )
        ro_h1 = torch.ops.g26_sm103.s15_exec_bwd_kvpad128(*args_h1)
        with _FTM_chk() as fm_h1:
            fo_h1 = torch.ops.g26_sm103.s15_exec_bwd_kvpad128(
                *[fm_h1.from_tensor(t) if isinstance(t, torch.Tensor) else t for t in args_h1]
            )
        for rt_i, ft_i in zip(ro_h1, fo_h1):
            assert rt_i.shape == ft_i.shape and rt_i.stride() == ft_i.stride()
    rec["v3_3063_s15_gpu_regressions"] = True
    rec["v4_3069_s15_gpu_regressions"] = True

    rec["pass"] = True
    return rec


def _run_4attn_front_half(model: nn.Module, x_in: torch.Tensor, pending_in: torch.Tensor, thw: tuple[int, int, int], R: int):
    B, L_cat, _C = x_in.shape
    M = B * L_cat
    outs = []
    v0 = None
    for idx in (2, 3, 6, 7):
        blk = model.blocks[idx]  # type: ignore[index]
        need_v0 = idx == 2
        p_cur = pending_in if idx in (2, 6) else None
        x_sum, h_cat, q_flat, k_flat, v_flat, used_asym = blk._run_norm1_qkv_pending(
            x_in, p_cur, thw=thw, n_prefix_tokens=R, return_y=False, attn_mask=None, salience_map=None
        )
        fa_v0 = v0 if (blk.use_value_resid and v0 is not None) else None
        fa_vlam = blk.v_resid_logit if fa_v0 is not None else None
        if q_flat is not None:
            kv_cs = (
                blk.mixer._get_asym_kv_rope(thw, x_in.device, stride=blk.mixer.asym_kv_stride, t_offset=0)
                if (used_asym and blk.mixer.use_3d_rope)
                else None
            )
            bhld_wo_fn = blk._make_q1_bhld_wo_fn(x_sum, M)
            ret = blk.mixer._forward_from_qkv(
                q_flat, k_flat, v_flat,
                B=B, L=L_cat, thw=thw, is_5d=False,
                is_causal=None, attn_mask=None, n_prefix_tokens=R,
                return_kv=need_v0,
                v0_resid=fa_v0, v_resid_lambda=fa_vlam,
                kv_cos_sin=kv_cs, bhld_wo_fn=bhld_wo_fn,
            )
        else:
            kw: dict[str, Any] = {"grid_thw": thw, "n_prefix_tokens": R}
            if fa_v0 is not None:
                kw["v0_resid"] = fa_v0
                kw["v_resid_lambda"] = fa_vlam
            ret = blk.mixer(h_cat, return_kv=True, **kw) if need_v0 else blk.mixer(h_cat, **kw)
        if need_v0:
            attn_out, (_k_r, v0) = ret
        else:
            attn_out = ret
        outs.append(attn_out)
    return outs


def gpu_asymkv_norm1_standalone_and_4blocks_ab() -> dict[str, Any]:
    from second_opt.vos.attention_3d import FlashAttention3D
    from second_opt.vos.fp8_linear import FP8Config, FP8Linear, set_fp8_enabled

    from gb300_speedup_lab.fp8_trunk import fa3d_fused_fp8_sdpa as s15
    from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import patch_asymkv_fused_mxfp8
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g13_walnut_fast_stack_v1 as fs,
        g23_1024_hotspot_fusions_sm103 as G23,
        g23_mxfp8_m_align_sm103 as G23A,
        hyena_a_to_h_and_seam_fusions as g1,
    )
    from gb300_speedup_lab.walnut_h4k4_lab.stack_435353a_on_h4k4 import (
        H4K4DenseTrunkStackConfig,
        WalnutH4K4Config,
        apply_walnut_h4k4_dense_trunk_stack,
        build_walnut_h4k4_model,
    )

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    gen = torch.Generator(device=dev).manual_seed(77)
    rec: dict[str, Any] = {}

    # 1. Standalone `FlashAttention3D(asym_kv_pool=True)` (both BF16 & TRUE `FP8Linear.from_linear` MXFP8!)
    for use_mx_fa, s_val, H_f, W_f in ((False, 2, 16, 16), (False, 3, 15, 17), (True, 2, 16, 16)):
        fa = FlashAttention3D(
            d_model=256, n_heads=2, head_dim=128, qk_norm=True, use_3d_rope=True,
            asym_kv_pool=True, asym_kv_stride=s_val, asym_kv_min_hw=4,
        ).to(device=dev, dtype=torch.bfloat16)
        if use_mx_fa:
            cfg_mx = FP8Config(enabled=True, recipe="mxfp8", min_m=128, min_dim=128)
            fa.wq = FP8Linear.from_linear(fa.wq, cfg_mx)
            fa.wk = FP8Linear.from_linear(fa.wk, cfg_mx)
            fa.wv = FP8Linear.from_linear(fa.wv, cfg_mx)
            assert isinstance(fa.wq, FP8Linear) and isinstance(fa.wk, FP8Linear) and isinstance(fa.wv, FP8Linear)
        s15.patch_fa3d_fused_fp8_sdpa(fa)
        thw_f = (3, H_f, W_f)
        Lq_f = 4 + 3 * H_f * W_f
        x_f = torch.randn(2, Lq_f, 256, device=dev, dtype=torch.bfloat16, generator=gen)
        dy_f = torch.randn_like(x_f)

        fa.zero_grad(set_to_none=True)
        s15.reset_s15_amax_rings(fa)
        xr = x_f.detach().clone().requires_grad_(True)
        yr = fa(xr, grid_thw=thw_f, n_prefix_tokens=4)
        yr.backward(dy_f)
        dx_r = xr.grad.detach().clone()
        dwk_r = fa.wk.weight.grad.detach().clone()

        fa.zero_grad(set_to_none=True)
        s15.reset_s15_amax_rings(fa)
        with G.install_g26a(fa) as h_fa:
            assert h_fa.report["fa3d_standalone_asymkv_patched"] == 1
            xg = x_f.detach().clone().requires_grad_(True)
            yg = fa(xg, grid_thw=thw_f, n_prefix_tokens=4)
            yg.backward(dy_f)
            dx_g = xg.grad.detach().clone()
            dwk_g = fa.wk.weight.grad.detach().clone()
        assert _rel(yg, yr) < (2e-2 if use_mx_fa else 1e-3)
        assert _cos(dx_g, dx_r) > (0.995 if use_mx_fa else 0.9999)
        assert _cos(dwk_g, dwk_r) > (0.995 if use_mx_fa else 0.9999)

    # `[P1-3]` CUDA Inductor compile fwd+bwd on patched standalone `FlashAttention3D(asym_kv_pool=True)`
    fa_ind = FlashAttention3D(
        d_model=256, n_heads=2, head_dim=128, qk_norm=True, use_3d_rope=False,
        asym_kv_pool=True, asym_kv_stride=2, asym_kv_min_hw=4,
    ).to(device=dev, dtype=torch.bfloat16)
    with G.install_g26a(fa_ind):
        xi_fa = torch.randn(2, 2, 8, 8, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
        yi_fa = torch.compile(fa_ind, backend="inductor", fullgraph=True)(xi_fa)
        yi_fa.float().sum().backward()
        assert xi_fa.grad is not None and torch.isfinite(xi_fa.grad).all()

    # `[P1-7]` Rowwise `FP8Linear` (`3 -> 3` rowwise FP8 GEMMs) AND partial-`min_m` `FP8Linear` (`M_q=1552 >= 1024 > M_kv=784`,
    # `1 -> 1` MXFP8 GEMM on `wq` + BF16 on `wk/wv`) delegate natively!
    import second_opt.vos.fp8_linear as _fp8_mod

    for cfg_alt, fn_cls_nm, exp_cnt in (
        (FP8Config(enabled=True, recipe="rowwise", min_m=128, min_dim=128), "_FP8RowwiseLinearFn", 3),
        (FP8Config(enabled=True, recipe="mxfp8", min_m=1024, min_dim=128), "_MXFP8LinearFn", 1),
    ):
        fa_alt = FlashAttention3D(
            d_model=256, n_heads=2, head_dim=128, qk_norm=True, use_3d_rope=True,
            asym_kv_pool=True, asym_kv_stride=2, asym_kv_min_hw=4,
        ).to(device=dev, dtype=torch.bfloat16)
        fa_alt.wq = FP8Linear.from_linear(fa_alt.wq, cfg_alt)
        fa_alt.wk = FP8Linear.from_linear(fa_alt.wk, cfg_alt)
        fa_alt.wv = FP8Linear.from_linear(fa_alt.wv, cfg_alt)
        x_alt = torch.randn(2, 8 + 3 * 16 * 16, 256, device=dev, dtype=torch.bfloat16, generator=gen)
        fp8_calls = [0]
        orig_fn_cls = getattr(_fp8_mod, fn_cls_nm)

        class _CountedProxy:
            @staticmethod
            def apply(*a_l: Any) -> Any:
                fp8_calls[0] += 1
                return orig_fn_cls.apply(*a_l)

        setattr(_fp8_mod, fn_cls_nm, _CountedProxy)
        try:
            _ = fa_alt(x_alt, grid_thw=(3, 16, 16), n_prefix_tokens=8)
            before_cnt = fp8_calls[0]
            fp8_calls[0] = 0
            with G.install_g26a(fa_alt):
                _ = fa_alt(x_alt, grid_thw=(3, 16, 16), n_prefix_tokens=8)
            after_cnt = fp8_calls[0]
        finally:
            setattr(_fp8_mod, fn_cls_nm, orig_fn_cls)
        assert before_cnt == exp_cnt and after_cnt == exp_cnt, (cfg_alt.recipe, cfg_alt.min_m, before_cnt, after_cnt)

    # `FusedAsymKVFlashAttention3D` subclass check
    class _WrapFA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = FlashAttention3D(
                d_model=256, n_heads=2, head_dim=128, qk_norm=True, use_3d_rope=True,
                asym_kv_pool=True, asym_kv_stride=2, asym_kv_min_hw=4,
            )

    wf = _WrapFA().to(device=dev, dtype=torch.bfloat16)
    patch_asymkv_fused_mxfp8(wf, min_hw=4, convert_plain_fa3d=True)
    s15.patch_fa3d_fused_fp8_sdpa(wf)
    with G.install_g26a(wf) as h_wf:
        assert h_wf.report["fused_asym_fa3d_s15_bwd_patched"] == 1
        x_w = torch.randn(2, 4 + 2 * 8 * 8, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
        y_w = wf.attn(x_w, grid_thw=(2, 8, 8), n_prefix_tokens=4)
        y_w.backward(torch.ones_like(y_w))
        assert torch.isfinite(x_w.grad).all()
    rec["standalone_and_fused_asym_fa3d"] = True

    # 1b. `#3063` v3 AsymKV GPU Regression Suite (`[P1-1]`, `[P1-3]`, `[P1-5]`, `[P1-6]`, `[P2-2]`):
    from second_opt.vos.models import VOSHybridBlock as _VOSBlk_chk

    for st_p, hw_p in ((2, 2), (3, 3)):
        fa_p1 = FlashAttention3D(
            d_model=128, n_heads=1, head_dim=128,
            asym_kv_pool=True, asym_kv_stride=st_p, asym_kv_min_hw=1,
            qk_norm=False, use_3d_rope=False,
        ).to(dev)
        with torch.no_grad():
            for p in fa_p1.parameters():
                p.zero_()
            fa_p1.wq.weight.copy_(torch.eye(128, device=dev))
            fa_p1.wk.weight.copy_(torch.eye(128, device=dev))
            fa_p1.wv.weight.copy_(torch.eye(128, device=dev))
            fa_p1.wo.weight.copy_(torch.eye(128, device=dev))
        xp1 = torch.zeros(1, 2 * hw_p * hw_p, 128, device=dev, dtype=torch.float32)
        xp1[0, hw_p * hw_p, 0] = 257.0
        xp1[0, hw_p * hw_p + 1, 0] = -256.0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yp_nat = fa_p1(xp1, grid_thw=(2, hw_p, hw_p))
        with G.install_g26a(fa_p1), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yp_g26 = fa_p1(xp1, grid_thw=(2, hw_p, hw_p))
        assert float((yp_nat.float() - yp_g26.float()).abs().max().item()) == 0.0

    torch._dynamo.reset()
    xp3 = torch.randn(8, 128, device=dev, dtype=torch.float32, requires_grad=True)
    rp3 = torch.randn(8, 128, device=dev, dtype=torch.float32, requires_grad=True)
    nwp3 = nn.Parameter(torch.ones(128, device=dev, dtype=torch.float32))
    wqp3 = nn.Parameter(torch.randn(128, 128, device=dev, dtype=torch.float32) * 0.02)
    wkp3 = nn.Parameter(torch.ones(128, 128, device=dev, dtype=torch.float32))
    wvp3 = nn.Parameter(torch.ones(128, 128, device=dev, dtype=torch.float32))

    def _fn_ind_gpu(xi: torch.Tensor, ri: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _xs, qo, _ko, _vo = G.g26_bf16_norm1_asymkv_qkv(
                xi, ri, nwp3, wqp3, wkp3, wvp3, 1, 8, 0, 2, 2, 2, 2, 1e-6,
            )
            return qo.sum()

    torch.compile(_fn_ind_gpu, backend="inductor", fullgraph=True)(xp3, rp3).backward()
    assert wkp3.grad is None and wvp3.grad is None and wqp3.grad is not None
    torch._dynamo.reset()

    fa_rep_c = FlashAttention3D(
        d_model=128, n_heads=1, head_dim=128, qk_norm=True, use_3d_rope=True,
        asym_kv_pool=True, asym_kv_stride=2, asym_kv_min_hw=1,
    ).to(dev)
    x_rc = torch.randn(1, 8, 128, device=dev)
    with G.install_g26a(fa_rep_c):
        rep_c = torch.nn.parallel.replicate(fa_rep_c, [dev, dev])[1]
        assert "forward" not in rep_c.__dict__
        for m_r in rep_c.modules():
            for kp_r in ("weight", "bias", "q_norm_w", "k_norm_w"):
                vp_r = getattr(m_r, kp_r, None)
                if isinstance(vp_r, torch.Tensor):
                    m_r.__dict__[kp_r] = torch.zeros_like(vp_r)
                    if kp_r in m_r._parameters:
                        m_r._parameters[kp_r] = m_r.__dict__[kp_r]
        assert float(fa_rep_c(x_rc, grid_thw=(2, 2, 2)).abs().max().item()) > 0.0
        assert float(rep_c(x_rc, grid_thw=(2, 2, 2)).abs().max().item()) == 0.0

    xn_g = torch.randn(8, 128, device=dev, dtype=torch.float32, requires_grad=True)
    rn_g = torch.randn(8, 128, device=dev, dtype=torch.float32, requires_grad=True)
    nwn_g = torch.full((128,), float("nan"), device=dev, dtype=torch.float32, requires_grad=True)
    wd_g = torch.randn(128, 128, device=dev, dtype=torch.float32, requires_grad=True)
    xsn_g, _, _, _ = G.g26_bf16_norm1_asymkv_qkv(xn_g, rn_g, nwn_g, wd_g, wd_g, wd_g, 1, 8, 0, 2, 2, 2, 2, 1e-6)
    xsn_g.sum().backward()
    assert xn_g.grad is not None and rn_g.grad is not None
    assert torch.isfinite(xn_g.grad).all() and (xn_g.grad == 1.0).all()
    assert torch.isfinite(rn_g.grad).all() and (rn_g.grad == 1.0).all()

    blk_thr = _VOSBlk_chk(
        d_model=256, d_ff=512, kind="A", l_cache=(4, 8, 8), head_dim=128,
        film_mode="none", asym_kv_pool=True, asym_kv_min_hw=1,
    ).to(dev).bfloat16()
    cfg_thr = FP8Config(enabled=True, recipe="mxfp8", min_m=16, min_dim=64)
    blk_thr.mixer.wq = FP8Linear.from_linear(blk_thr.mixer.wq, cfg_thr)
    blk_thr.mixer.wk = FP8Linear.from_linear(blk_thr.mixer.wk, cfg_thr)
    blk_thr.mixer.wv = FP8Linear.from_linear(blk_thr.mixer.wv, cfg_thr)
    class _BoundPatchedMethod:
        def __init__(self, fn_b: Any, obj_b: Any) -> None:
            self._fn, self._obj = fn_b, obj_b

        def __call__(self, *a_t: Any, **kw_t: Any) -> Any:
            return self._fn(self._obj, *a_t, **kw_t)

    blk_thr.norm1.__dict__["_gb300_5b_orig_methods"] = {}
    blk_thr.norm1.__dict__["forward"] = _BoundPatchedMethod(type(blk_thr.norm1).forward, blk_thr.norm1)
    with G.install_g26a(blk_thr):
        keys_thr = set(blk_thr.norm1.__dict__.keys())

        def _thr_fn(tid: int) -> torch.Tensor:
            torch.cuda.set_device(dev)
            assert set(blk_thr.norm1.__dict__.keys()) == keys_thr
            xt_i = torch.randn(4, 8 + 2 * 4 * 4, 256, device=dev, dtype=torch.bfloat16) + tid * 0.01
            rt_i = torch.randn(4, 8 + 2 * 4 * 4, 256, device=dev, dtype=torch.bfloat16)
            with torch.no_grad():
                yt_i = blk_thr.forward_flat_registers_pending(xt_i, rt_i, grid_thw=(2, 4, 4), n_prefix_tokens=8)
            assert set(blk_thr.norm1.__dict__.keys()) == keys_thr
            return yt_i

        with ThreadPoolExecutor(max_workers=4) as ex_t:
            for fut_t in [ex_t.submit(_thr_fn, i_t) for i_t in range(8)]:
                assert torch.isfinite(fut_t.result()).all()
        assert set(blk_thr.norm1.__dict__.keys()) == keys_thr

        # [P1-2a & P1-2c / #3069] Wave-13 Path 2 resets _nvfp4_qkv_ring_rotated_this_step=False & traces under isolated fullgraph=True!
        blk_thr._nvfp4_qkv_ring_rotated_this_step = True  # type: ignore[attr-defined]
        xt_fg = torch.randn(4, 8 + 2 * 4 * 4, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
        rt_fg = torch.randn(4, 8 + 2 * 4 * 4, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
        _ = blk_thr.forward_flat_registers_pending(xt_fg, rt_fg, grid_thw=(2, 4, 4), n_prefix_tokens=8)
        assert blk_thr._nvfp4_qkv_ring_rotated_this_step is False
        torch._dynamo.reset()

        def _fn_w13_fg(xi: torch.Tensor, ri: torch.Tensor) -> torch.Tensor:
            xs_o, _hc_o, qf_o, kf_o, vf_o, ua_o = blk_thr._run_norm1_qkv_pending(
                xi, ri, thw=(2, 4, 4), n_prefix_tokens=8, return_y=False,
            )
            assert ua_o and qf_o is not None and kf_o is not None and vf_o is not None
            return xs_o.float().sum() + qf_o.float().sum() + kf_o.float().sum() + vf_o.float().sum()

        torch.compile(_fn_w13_fg, backend="inductor", fullgraph=True)(
            xt_fg.detach().clone().requires_grad_(True), rt_fg.detach().clone().requires_grad_(True)
        ).backward()
        torch._dynamo.reset()

    # [P1-2b / #3069] C = 8320 (> 8192) cap falls back instead of entering Wave-13 Path 2!
    import types as _types_v4
    from torch._subclasses.fake_tensor import FakeTensorMode as _FTM_v4

    blk_8320 = _VOSBlk_chk(
        d_model=8320, d_ff=256, kind="A", l_cache=(2, 2, 2), head_dim=128,
        film_mode="none", asym_kv_pool=True, asym_kv_min_hw=1,
    ).to(dev).bfloat16()
    blk_8320.mixer.wq = FP8Linear.from_linear(blk_8320.mixer.wq, cfg_thr)
    blk_8320.mixer.wk = FP8Linear.from_linear(blk_8320.mixer.wk, cfg_thr)
    blk_8320.mixer.wv = FP8Linear.from_linear(blk_8320.mixer.wv, cfg_thr)
    fb_8320 = [0]
    orig_rn_8320 = type(blk_8320)._run_norm1_qkv_pending
    blk_8320._run_norm1_qkv_pending = _types_v4.MethodType(  # type: ignore[method-assign]
        lambda self_b, *a_b, **kw_b: (fb_8320.__setitem__(0, fb_8320[0] + 1) or orig_rn_8320(self_b, *a_b, **kw_b)),
        blk_8320,
    )
    with G.install_g26a(blk_8320), torch.no_grad():
        _ = blk_8320._run_norm1_qkv_pending(
            torch.randn(4, 16, 8320, device=dev, dtype=torch.bfloat16),
            None, thw=(2, 2, 2), n_prefix_tokens=8, return_y=False,
        )
    assert fb_8320[0] == 1
    del blk_8320

    # [P1-1a & P1-1b / #3066 + #3069] Standalone MXFP8 all 16 (8 need_* x can_pack) non-aliasing + live MX FakeTensor/opcheck + Inductor!
    xm_v4 = torch.randn(80, 128, device=dev, dtype=torch.bfloat16, generator=gen)
    for n_out_v4 in (128, 192):
        wqm_v4 = torch.randn(128, 128, device=dev, dtype=torch.bfloat16, generator=gen) * 0.02
        wkm_v4 = torch.randn(n_out_v4, 128, device=dev, dtype=torch.bfloat16, generator=gen) * 0.02
        wvm_v4 = torch.randn(n_out_v4, 128, device=dev, dtype=torch.bfloat16, generator=gen) * 0.02
        for ndx_4 in (False, True):
            for ndwq_4 in (False, True):
                for ndwkv_4 in (False, True):
                    args_4 = (xm_v4, wqm_v4, wkm_v4, wvm_v4, 2, 40, 8, 2, 4, 4, 2, True, ndx_4, ndwq_4, ndwkv_4, 0)
                    ro_4 = torch.ops.g26_sm103.standalone_fa3d_asymkv_qkv_fwd(*args_4)
                    assert len({id(t) for t in ro_4}) == len(ro_4)
                    with _FTM_v4() as fm_4:
                        fo_4 = torch.ops.g26_sm103.standalone_fa3d_asymkv_qkv_fwd(
                            *[fm_4.from_tensor(t) if isinstance(t, torch.Tensor) else t for t in args_4]
                        )
                    assert fo_4[3].numel() == 0
                    for rt_4, ft_4 in zip(ro_4, fo_4):
                        assert rt_4.shape == ft_4.shape and rt_4.dtype == ft_4.dtype and rt_4.stride() == ft_4.stride()
                    if (ndx_4, ndwq_4, ndwkv_4) in ((False, False, False), (True, True, True)):
                        torch.library.opcheck(
                            torch.ops.g26_sm103.standalone_fa3d_asymkv_qkv_fwd.default,
                            args_4,
                            test_utils=("test_autograd_registration", "test_faketensor", "test_aot_dispatch_dynamic"),
                        )
        with torch.no_grad():
            q_ng4, k_ng4, _ = G.g26_standalone_fa3d_asymkv_qkv(xm_v4.float(), wqm_v4, wkm_v4, wvm_v4, 2, 40, 8, 2, 4, 4, 2, True)
            assert q_ng4.dtype == torch.bfloat16 and k_ng4.shape == (56, n_out_v4)
        torch._dynamo.reset()
        xc_4 = xm_v4.float().detach().clone().requires_grad_(True)
        wqc_4 = nn.Parameter(wqm_v4.detach().clone())
        wkc_4 = nn.Parameter(wkm_v4.detach().clone())
        wvc_4 = nn.Parameter(wvm_v4.detach().clone())

        def _fn_mx_v4(xi: torch.Tensor) -> torch.Tensor:
            qi, ki, vi = G.g26_standalone_fa3d_asymkv_qkv(xi, wqc_4, wkc_4, wvc_4, 2, 40, 8, 2, 4, 4, 2, True)
            return qi.float().sum() + ki.float().sum() + vi.float().sum()

        torch.compile(_fn_mx_v4, backend="inductor", fullgraph=True)(xc_4).backward()
        assert xc_4.grad is not None and wkc_4.grad is not None and torch.isfinite(xc_4.grad).all()
        torch._dynamo.reset()

    # [P1-3, P1-5 Asym, & P3 / #3066 + #3069] CUDA mixed FP32+FP64 Norm1, FusedAsymKV B*H>65535 S15 bypass, & precast FP32 bwd sum!
    xm_64 = torch.randn(8, 16, device=dev, dtype=torch.float32, requires_grad=True)
    rm_64 = torch.randn(8, 16, device=dev, dtype=torch.float32, requires_grad=True)
    nw_64 = torch.ones(16, device=dev, dtype=torch.float32, requires_grad=True)
    wq_64 = torch.randn(16, 16, device=dev, dtype=torch.float32, requires_grad=True)
    wk_64 = torch.randn(16, 16, device=dev, dtype=torch.float64, requires_grad=True)
    wv_64 = torch.randn(16, 16, device=dev, dtype=torch.float32, requires_grad=True)
    _, q_64, k_64, v_64 = G.g26_bf16_norm1_asymkv_qkv(xm_64, rm_64, nw_64, wq_64, wk_64, wv_64, 1, 8, 0, 2, 2, 2, 2, 1e-6)
    (q_64.sum() + k_64.sum() + v_64.sum()).backward()
    assert xm_64.grad is not None and wk_64.grad is not None and torch.isfinite(xm_64.grad).all()

    class _WrapAsymBig(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = FlashAttention3D(
                d_model=256, n_heads=16, head_dim=128, qk_norm=False, use_3d_rope=False,
                asym_kv_pool=True, asym_kv_stride=2, asym_kv_min_hw=2,
            )

    wab = _WrapAsymBig().to(dev).bfloat16()
    patch_asymkv_fused_mxfp8(wab, min_hw=2, convert_plain_fa3d=True)
    s15.patch_fa3d_fused_fp8_sdpa(wab)
    with G.install_g26a(wab), torch.no_grad():
        y_wab = wab.attn(torch.randn(4100, 8, 256, device=dev, dtype=torch.bfloat16), grid_thw=(2, 2, 2))
    assert y_wab.shape == (4100, 8, 256) and torch.isfinite(y_wab).all()
    del wab, y_wab

    fa_p3 = FlashAttention3D(
        d_model=128, n_heads=1, head_dim=128, qk_norm=False, use_3d_rope=False,
        asym_kv_pool=True, asym_kv_stride=2, asym_kv_min_hw=1,
    ).to(dev)
    with torch.no_grad():
        fa_p3.wk.weight.zero_()
    xp3_r = torch.randn(1, 8, 128, device=dev, dtype=torch.float32, requires_grad=True)
    xp3_g = xp3_r.detach().clone().requires_grad_(True)
    gop3 = torch.randn(1, 8, 128, device=dev, dtype=torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        fa_p3(xp3_r, grid_thw=(2, 2, 2)).backward(gop3)
    with G.install_g26a(fa_p3), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        fa_p3(xp3_g, grid_thw=(2, 2, 2)).backward(gop3)
    assert xp3_r.grad is not None and xp3_g.grad is not None and torch.equal(xp3_r.grad, xp3_g.grad)
    rec["v3_3063_asymkv_gpu_regressions"] = True
    rec["v4_3066_3069_asymkv_gpu_regressions"] = True

    # 2. 4-Attention-Block `1024:16, mbs=2, ga=2` A/B + FP8 <-> BF16 Cooldown Toggle!
    ab_4blk: dict[str, Any] = {}
    for prec in ("bf16_fp8sdpa", "mxfp8_nvfp4mlp_fp8sdpa"):
        mx = prec.startswith("mxfp8")
        nv = "nvfp4mlp" in prec
        rel_relax = G23A.install_g23_geometry_relax() if mx else None
        model = build_walnut_h4k4_model(
            WalnutH4K4Config(img_size=1024, t_len=16),
            device=dev,
            extra_kwargs={"layer_pattern": tuple("HHAAHHAA"), "fov_norm_rope": True},
        )
        apply_walnut_h4k4_dense_trunk_stack(
            model,
            H4K4DenseTrunkStackConfig(
                enable_mxfp8_trunk=mx,
                enable_nvfp4_mlp_dense=nv,
                enable_nvfp4_qkv=False,
                enable_fa3d_fp8_sdpa=True,
                enable_regional_compile=False,
            ),
        )
        g1.patch_walnut_h4k4_g1_fusions(model, enable_a_to_h_defer_out=True, save_qkv_spatial=True, enable_seam2_nvfp4_rht=nv)
        h_fs = fs.apply_walnut_fast_stack_v1(model, None, config=fs.WalnutFastStackV1Config.up_to_rung("g14"))
        G23.install_g23b(model, img=1024, T=16)
        try:
            L_cat = 8 + 16 * 64 * 64
            x0 = torch.randn(2, L_cat, 2048, device=dev, dtype=torch.bfloat16, generator=gen)
            p0 = torch.randn(2, L_cat, 2048, device=dev, dtype=torch.bfloat16, generator=gen)
            gos = [torch.randn(2, L_cat, 2048, device=dev, dtype=torch.bfloat16, generator=gen) for _ in range(4)]

            def _step():
                model.zero_grad(set_to_none=True)
                x = x0.detach().requires_grad_(True)
                p = p0.detach().requires_grad_(True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    outs = _run_4attn_front_half(model, x, p, (16, 64, 64), 8)
                torch.autograd.backward(outs, gos)
                return outs, x.grad, p.grad

            s15.reset_s15_amax_rings(model)
            _step()
            _step()
            outs_b, dx_b, dp_b = _step()
            base_ms = 2.0 * _cuda_ms(_step, warmup=2, reps=5)

            s15.reset_s15_amax_rings(model)
            h26 = G.install_g26a(model)
            _step()
            _step()
            outs_g, dx_g, dp_g = _step()
            g26_ms = 2.0 * _cuda_ms(_step, warmup=2, reps=5)

            # Verify 10% BF16 cooldown toggle (`set_fp8_enabled(False)` + `set_s15_fp8_sdpa_enabled(False)` -> `True`)
            if mx:
                set_fp8_enabled(model, False)
                s15.set_s15_fp8_sdpa_enabled(model, False)
                try:
                    L_cd = 8 + 2 * 16 * 16
                    x_cd = torch.randn(1, L_cd, 2048, device=dev, dtype=torch.bfloat16, requires_grad=True)
                    p_cd = torch.randn(1, L_cd, 2048, device=dev, dtype=torch.bfloat16, requires_grad=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        o_cd = _run_4attn_front_half(model, x_cd, p_cd, (2, 16, 16), 8)
                    sum(t.float().sum() for t in o_cd).backward()
                    assert torch.isfinite(x_cd.grad).all() and torch.isfinite(p_cd.grad).all()
                finally:
                    set_fp8_enabled(model, True)
                    s15.set_s15_fp8_sdpa_enabled(model, True)

            h26.uninstall()
            s15.reset_s15_amax_rings(model)
            _step()
            _step()
            outs_u, _, _ = _step()

            max_fwd_diff = max(float((og.float() - ob.float()).abs().max().item()) for og, ob in zip(outs_g, outs_b))
            restored_exact = all(torch.equal(ou, ob) for ou, ob in zip(outs_u, outs_b))
            saved_ms = round(base_ms - g26_ms, 2)
            dx_c = _cos(dx_g, dx_b)
            dp_c = _cos(dp_g, dp_b)
            assert max_fwd_diff == 0.0, f"Expected 0.0 fwd diff in {prec}, got {max_fwd_diff}"
            assert restored_exact, f"uninstall() failed to restore exact bitwise outputs in {prec}"
            assert saved_ms >= 35.0, f"Expected >= 35 ms saved across 4 attn blocks in {prec}, got {saved_ms}"
            assert dx_c > 0.9999 and dp_c > 0.9999, (prec, dx_c, dp_c)
            ab_4blk[prec] = {
                "base_ga2_ms": round(base_ms, 2),
                "g26a_ga2_ms": round(g26_ms, 2),
                "saved_ga2_ms": saved_ms,
                "max_fwd_diff": max_fwd_diff,
                "dx_cos": round(dx_c, 6),
                "dp_cos": round(dp_c, 6),
                "restored_exact": restored_exact,
            }
        finally:
            G23.uninstall_g23b(model)
            with contextlib.suppress(Exception):
                fs.unapply_walnut_fast_stack_v1(h_fs)
            if rel_relax is not None:
                rel_relax()
            del model
            torch.cuda.empty_cache()

    rec["ab_4attn_blocks_1024_16_ga2"] = ab_4blk
    rec["pass"] = True
    return rec


# =============================================================================
# 4. Stacked `full_g25` (`G23-B + G25-A/G24-A1 + G24-A2 + G25-B1 + G25-B2`) Helpers, DDP, & Bench
# =============================================================================


def _grads_by_group(model: nn.Module) -> dict[str, torch.Tensor]:
    groups: dict[str, list[torch.Tensor]] = {}
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        clean = n.replace("._orig_mod", "")
        parts = clean.split(".")
        key = ".".join(parts[:2]) if parts[0] == "blocks" else parts[0]
        groups.setdefault(key, []).append(p.grad.detach().float().reshape(-1))
    return {k: torch.cat(v) for k, v in groups.items()}


def _close_trainer23(tr: Any) -> None:
    for attr in ("h",):
        obj = getattr(tr, attr, None)
        if obj is not None and hasattr(obj, "uninstall"):
            with contextlib.suppress(Exception):
                obj.uninstall()


def _build_full_g25_trainer(
    *,
    T: int,
    ga: int,
    precision: str,
    enable_g26a: bool,
    dev: torch.device,
):
    """Assemble exact `full_g25` (`G23-B + G25-A/G24-A1 + G24-A2 + G25-B1 + G25-B2`) +/- `G26-A`."""
    import torch.distributed as dist

    from gb300_speedup_lab.walnut_h4k4_lab import (
        g23_1024_hotspot_fusions_sm103 as G23,
        g23_mxfp8_m_align_sm103 as G23A,
        g24_1024_gmoe_decoder_opt_sm103 as G24A2,
        g24_hyena64_tc_fft_sm103 as G24A1,
        g25_1024_anchorcv_mfbank_sm103 as G25B2,
        g25_1024_decoder_stem_fusions_sm103 as G25B1,
    )

    handles: list[Any] = []
    rel_relax = G23A.install_g23_geometry_relax() if precision.startswith("mxfp8") else None
    G24A1.patch_g24_hyena64_tc_fft()
    h_b2 = G25B2.install_g25b2()
    handles.append(h_b2)
    tr = None

    def _pre_ddp(m: nn.Module) -> dict[str, Any]:
        r23 = G23.install_g23b(m, img=1024, T=T)
        h24 = G24A2.patch_gmoe_fused_sigmoid_router(m)
        h25_b1 = G25B1.install_g25b1(m)
        handles.extend([h24, h25_b1])
        rep: dict[str, Any] = {
            "g23b": r23,
            "g24a2": h24.report,
            "g25b1": h25_b1.report,
            "g25b2": getattr(h_b2, "report", True),
        }
        if enable_g26a:
            h26 = G.install_g26a(m)
            handles.append(h26)
            rep["g26a"] = h26.report
        return rep

    def _cleanup() -> None:
        for h in reversed(handles):
            with contextlib.suppress(Exception):
                h.uninstall()
        if tr is not None:
            with contextlib.suppress(Exception):
                G23.uninstall_g23b(tr.model)
            _close_trainer23(tr)
        with contextlib.suppress(Exception):
            G24A1.unpatch_g24_hyena64_tc_fft()
        if rel_relax is not None:
            with contextlib.suppress(Exception):
                rel_relax()
        if dist.is_initialized():
            with contextlib.suppress(Exception):
                dist.destroy_process_group()

    try:
        cfg = G23.G23Cfg(img=1024, T=T, mbs=2, ga=ga, precision=precision, compile_regions=True, ema=True)
        tr = G23.Trainer23(cfg, dev, pre_ddp_hook=_pre_ddp)
    except BaseException:
        _cleanup()
        raise

    return tr, G23, _cleanup


def run_ddp(a: Any) -> int:
    import torch._dynamo as dynamo
    import torch._dynamo.utils as du
    import torch.distributed as dist

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    dynamo.reset()
    du.counters.clear()
    tr, _G23, cleanup = _build_full_g25_trainer(T=8, ga=1, precision=a.precision, enable_g26a=True, dev=dev)
    try:
        s0 = tr.step(seed=21, timed=False)
        s1 = tr.step(seed=22, timed=False)
        graphs_before = _unique_graphs(du)
        s2 = tr.step(seed=23, timed=False)
        s3 = tr.step(seed=24, timed=False)
        graphs_after = _unique_graphs(du)
        recomp_steady = graphs_after - graphs_before
        gb = int(sum(du.counters["graph_break"].values()))
        steps = [s0, s1, s2, s3]
        losses = [x for st in steps for x in st["loss"]]
        rep26 = tr.patch_report["g26a"]
        rec = {
            "ddp_type": type(tr.ddp).__name__,
            "static_graph": bool(tr.static_graph),
            "world_size": dist.get_world_size() if dist.is_initialized() else None,
            "img": 1024,
            "T": 8,
            "mbs": 2,
            "ga": 1,
            "precision": a.precision,
            "g26a_report": rep26,
            "losses": losses,
            "step_ms": [round(st["total_ms"], 2) for st in steps],
            "graph_breaks": gb,
            "recompiles_steady": int(recomp_steady),
            "unique_graphs_before_steady": graphs_before,
            "unique_graphs_after_steady": graphs_after,
            "unique_graphs": graphs_after,
        }
        rec["pass"] = bool(
            rec["ddp_type"] == "DistributedDataParallel"
            and rec["static_graph"] is True
            and gb == 0
            and recomp_steady == 0
            and rep26["fa3d_s15_bwd_patched"] >= 4
            and rep26["attn_blocks_norm1_asymkv_patched"] == 4
            and all(math.isfinite(float(x)) for x in losses)
        )
        print("[g26a] ddp", json.dumps(rec), flush=True)
        if a.json:
            _write(a.json, "ddp_static_graph_smoke", rec)
        return 0 if rec["pass"] else 1
    finally:
        cleanup()


def run_bench(a: Any) -> int:
    import torch._dynamo as dynamo
    import torch._dynamo.utils as du

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    torch.cuda.reset_peak_memory_stats()
    dynamo.reset()
    du.counters.clear()
    enable_g26 = (a.arm == "full_g25_g26a")
    tr, G23, cleanup = _build_full_g25_trainer(
        T=int(a.T), ga=2, precision=a.precision, enable_g26a=enable_g26, dev=dev
    )
    try:
        # Step 0: capture initial loss & parameter-group gradients before warmup
        r0 = tr.step(seed=100, timed=False)
        grads0 = {k: v.cpu() for k, v in _grads_by_group(tr.model).items()}

        # Remaining warmup steps (completes compile / ring seeding / allocator stabilization)
        warm_steps = [tr.step(seed=101 + i, timed=False) for i in range(max(1, int(a.warmup) - 1))]
        graphs_before = _unique_graphs(du)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        # Steady-state UNTIMED (`0` BucketTimer hooks!) production steps
        steady = [tr.step(seed=200 + i, timed=False) for i in range(int(a.steps))]
        graphs_after = _unique_graphs(du)
        peak_alloc = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        peak_res = round(torch.cuda.max_memory_reserved() / 2**30, 2)
        gb = int(sum(du.counters["graph_break"].values()))

        # 1 warmup `timed=True` step absorbs `BucketTimer`'s module-hook Dynamo recompile (`#3063` [P2-4])
        # AFTER `steady`, `graphs_after`, `peak_alloc`, and `gb` are already captured, followed by the clean timed step!
        _ = tr.step(seed=998, timed=True)
        timed_step = tr.step(seed=999, timed=True)
        buckets = G23.bucketize(timed_step["buckets"])

        med = {k: round(statistics.median(s[k] for s in steady), 2) for k in ("total_ms", "fwd_ms", "bwd_ms", "opt_ms")}
        tag = f"{a.arm}_{a.precision}_1024_{a.T}"
        gp = CACHE / f"grads_{tag}.pt"
        torch.save({"grads": grads0}, gp)
        rec = {
            "arm": a.arm,
            "baseline_stack": "full_g25 (G23-B + G25-A/G24-A1 + G24-A2 + G25-B1 + G25-B2)",
            "precision": a.precision,
            "img": 1024,
            "T": int(a.T),
            "mbs": 2,
            "ga": 2,
            "warmup_steps": int(a.warmup),
            "measured_steps": int(a.steps),
            "median_ms": med,
            "steady_total_ms": [round(s["total_ms"], 2) for s in steady],
            "steady_steps": steady,
            "warmup_total_ms": [round(r0["total_ms"], 2)] + [round(s["total_ms"], 2) for s in warm_steps],
            "loss0": r0["loss"],
            "loss_traj": [s["loss"] for s in steady],
            "buckets_ms": buckets,
            "peak_alloc_GB": peak_alloc,
            "peak_reserved_GB": peak_res,
            "grads_file": str(gp),
            "patch_report": tr.patch_report,
            "graph_breaks": gb,
            "recompiles_steady": int(graphs_after - graphs_before),
            "unique_graphs_before_steady": graphs_before,
            "unique_graphs_after_steady": graphs_after,
            "unique_graphs": graphs_after,
        }
        print(
            f"[g26a] bench {tag}",
            json.dumps(
                {
                    "median_ms": med,
                    "steady_total_ms": rec["steady_total_ms"],
                    "peak_alloc_GB": peak_alloc,
                    "graph_breaks": gb,
                    "recompiles_steady": rec["recompiles_steady"],
                }
            ),
            flush=True,
        )
        if a.json:
            _write(a.json, f"bench_{tag}", rec)
        return 0 if (gb == 0 and rec["recompiles_steady"] == 0) else 1
    finally:
        cleanup()


def run_compare(a: Any) -> int:
    from gb300_speedup_lab.walnut_h4k4_lab import g23_mxfp8_m_align_sm103 as G23A

    d = json.loads(Path(a.json).read_text())
    out: dict[str, Any] = {}
    pairs_seen = 0
    for key in sorted(k for k in d if k.startswith("bench_full_g25_g26a_")):
        base_key = key.replace("bench_full_g25_g26a_", "bench_full_g25_", 1)
        base = d.get(base_key)
        arm = d[key]
        if not isinstance(base, dict):
            continue
        pairs_seen += 1
        ga_ = torch.load(arm["grads_file"], map_location="cpu", weights_only=True)["grads"]
        gb_ = torch.load(base["grads_file"], map_location="cpu", weights_only=True)["grads"]
        assert set(ga_.keys()) == set(gb_.keys()) and len(ga_) > 0, (key, set(ga_) ^ set(gb_))
        cos = G23A.grad_cosines(ga_, gb_)
        keys_c = sorted(ga_.keys())
        va_all = torch.cat([ga_[k].double() for k in keys_c])
        vb_all = torch.cat([gb_[k].double() for k in keys_c])
        global_cos = float((va_all @ vb_all) / (va_all.norm() * vb_all.norm()))
        b_tot = float(base["median_ms"]["total_ms"])
        g_tot = float(arm["median_ms"]["total_ms"])
        b_bkt = base.get("buckets_ms", {})
        g_bkt = arm.get("buckets_ms", {})
        b_attn = float((b_bkt.get("2b_attn_fp8sdpa_mixer") or b_bkt.get("2b_attn_blocks") or {}).get("total_ms", 0.0))
        g_attn = float((g_bkt.get("2b_attn_fp8sdpa_mixer") or g_bkt.get("2b_attn_blocks") or {}).get("total_ms", 0.0))
        l0_b = [float(x) for x in base["loss0"]]
        l0_g = [float(x) for x in arm["loss0"]]
        assert len(l0_b) == len(l0_g) and len(l0_b) > 0
        l0_rel = max(abs(x - y) / max(abs(y), 1e-12) for x, y in zip(l0_g, l0_b))
        label = key.replace("bench_full_g25_g26a_", "", 1)
        out[label] = {
            "ms_full_g25": b_tot,
            "ms_full_g25_g26a": g_tot,
            "saved_ms_per_step": round(b_tot - g_tot, 2),
            "change_pct": round(100.0 * (g_tot / b_tot - 1.0), 2),
            "sub_second_achieved": bool(g_tot < 1000.0),
            "fwd_ms": [base["median_ms"]["fwd_ms"], arm["median_ms"]["fwd_ms"]],
            "bwd_ms": [base["median_ms"]["bwd_ms"], arm["median_ms"]["bwd_ms"]],
            "opt_ms": [base["median_ms"]["opt_ms"], arm["median_ms"]["opt_ms"]],
            "attn_blocks_bucket_ms": [b_attn, g_attn, round(b_attn - g_attn, 2)],
            "ranges_non_overlapping": bool(max(arm["steady_total_ms"]) < min(base["steady_total_ms"])),
            "peak_alloc_GB": [base["peak_alloc_GB"], arm["peak_alloc_GB"]],
            "peak_reserved_GB": [base["peak_reserved_GB"], arm["peak_reserved_GB"]],
            "loss0_full_g25": l0_b,
            "loss0_full_g25_g26a": l0_g,
            "loss0_max_rel_diff": l0_rel,
            "global_grad_cosine": round(global_cos, 6),
            "grad_cosine_min": min(cos.values()) if cos else None,
            "grad_cosine_min_ge16": round(min((v for k, v in cos.items() if ga_[k].numel() >= 16), default=1.0), 6),
            "grad_cosines": {k: round(v, 6) for k, v in cos.items()},
        }
    out["pilot_ablations"] = G.PILOT_ABLATIONS
    print(json.dumps(out, indent=1), flush=True)
    _write(a.json, "compare", out)

    d = json.loads(Path(a.json).read_text())
    cur = G.files_sha256()
    secs = {k: v for k, v in d.items() if isinstance(v, dict) and k != "summary"}
    stale = sorted(k for k, v in secs.items() if v.get("files_sha256") != cur)
    bench_secs = [v for k, v in secs.items() if k.startswith("bench_")]
    pair_items = [(k, v) for k, v in out.items() if isinstance(v, dict) and "ms_full_g25" in v]
    passes = {
        "cpu": d.get("cpu", {}).get("fails") == 0,
        "gpu": d.get("gpu", {}).get("result", {}).get("fails") == [],
        "ptxas": bool(d.get("ptxas", {}).get("pass")),
        "ddp_static_graph_smoke": bool(d.get("ddp_static_graph_smoke", {}).get("pass")),
        "bench_pairs_ge_4": pairs_seen >= 4,
        "bench_graph_breaks_0": bool(bench_secs) and all(v.get("graph_breaks") == 0 for v in bench_secs),
        "bench_recompiles_steady_0": bool(bench_secs) and all(v.get("recompiles_steady") == 0 for v in bench_secs),
        "bench_all_speedups_positive": bool(pair_items) and all(v["saved_ms_per_step"] > 0 for _, v in pair_items),
        "bench_loss0_parity": bool(pair_items) and all(v["loss0_max_rel_diff"] < 5e-3 for _, v in pair_items),
        "bench_grad_cosines_ok": bool(pair_items)
        and all(
            v["global_grad_cosine"] > (0.95 if "nvfp4" in k else 0.99)
            for k, v in pair_items
        ),
    }
    summ = {
        "stale_sections": stale,
        "sections": sorted(secs),
        "n_sections": len(secs),
        "checks": passes,
        "pass": bool(not stale and all(passes.values())),
    }
    print("[g26a] summary", json.dumps(summ), flush=True)
    _write(a.json, "summary", summ)
    return 0 if summ["pass"] else 1


# =============================================================================
# 5. CLI Dispatch & Atomic JSON Section Writer
# =============================================================================


def _write(out_json: str, key: str, rec: dict[str, Any]) -> None:
    import fcntl

    rec = {
        **rec,
        "files_sha256": G.files_sha256(),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "torch": torch.__version__,
        "host": os.uname().nodename,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    p = Path(out_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    lck = p.with_name(f".{p.name}.lock")
    with open(lck, "a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            old = json.loads(p.read_text()) if p.exists() else {}
            old[key] = rec
            tmp = p.with_name(f".{p.name}.{os.getpid()}.{time.time_ns()}.tmp")
            tmp.write_text(json.dumps(old, indent=1, sort_keys=True, default=str))
            os.replace(tmp, p)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def run_cpu(out_json: str | None) -> int:
    names = [n for n in globals() if n.startswith("test_cpu_") and n != "test_cpu_json_stamp_integrity"]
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
    print(f"{len(names) - fails}/{len(names)} ok", flush=True)
    if out_json:
        _write(out_json, "cpu", {"results": res, "fails": fails, "metrics": RESULTS})
    return 1 if fails else 0


def run_gpu(a: Any) -> int:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    res: dict[str, Any] = {}
    for name, fn in (
        ("s15_kvpad128_parity_opcheck_and_adv3017", gpu_s15_kvpad128_parity_opcheck_and_adv3017),
        ("asymkv_norm1_standalone_and_4blocks_ab", gpu_asymkv_norm1_standalone_and_4blocks_ab),
    ):
        if a.only and name not in a.only.split(","):
            continue
        t0 = time.time()
        try:
            res[name] = fn()
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            res[name] = {"pass": False, "error": repr(e)[:500]}
        res[name]["sec"] = round(time.time() - t0, 1)
        print(f"[g26a] {name} pass={res[name].get('pass')} ({res[name]['sec']} s)", flush=True)
    res["fails"] = [k for k, v in res.items() if isinstance(v, dict) and not v.get("pass")]
    if a.json:
        _write(a.json, "gpu" if not a.only else f"gpu_{a.only.replace(',', '_')}", {"result": res})
    print("[g26a] fails", res["fails"], flush=True)
    return 1 if res["fails"] else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("cpu", "gpu", "ptxas", "ptxas_inner", "ddp", "bench", "compare"))
    ap.add_argument("--json", default=None)
    ap.add_argument("--only", default="")
    ap.add_argument("--arm", default="full_g25_g26a", choices=("full_g25", "full_g25_g26a"))
    ap.add_argument("--precision", default="bf16_fp8sdpa")
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--steps", type=int, default=9)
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
