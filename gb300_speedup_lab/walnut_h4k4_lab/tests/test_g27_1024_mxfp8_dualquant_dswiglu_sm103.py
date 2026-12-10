#!/usr/bin/env python3
"""CPU + GB300 (`sm_103a`) pytest suite & stacked `full_g26_max_speed` E2E benchmark harness for Wave `G27-A`.

Modes:
  cpu     [--json OUT]   Repo hygiene, `TOUCHED` SHA-256 manifest, pure-CPU exact E8M0/MXFP8/SwiGLU parity across IEEE
                         edge cases (`0`, `-0`, `NaN`, `+/-Inf`, subnormals, `NATIVE_E8M0 in {True, False}`, non-%32 `R`
                         zero-padding), `torch.library.opcheck` (`test_schema`, `test_autograd_registration`,
                         `test_faketensor`), zero output aliasing across all flag subsets, `FakeTensorMode`, `ZeroTensor`,
                         `_neg_view`, `AutocastCPU` (`float64`-preserving), double-bwd `RuntimeError`, and full
                         reversible lifecycle stress (`install_g27a`/`uninstall_g27a` refcounting, GC `weakref.finalize`,
                         `copy`/`deepcopy`, `pickle` dict & `__slots__` tuple `__getstate__`, `DataParallel`
                         `_replicate_for_data_parallel`, pre- & post-assign `__setattr__` exception rollback, buried
                         hooks, and module hook/override opt-outs).
  ptxas   --json OUT     100% eligible specialization `sm_103a` `ptxas` gate (`-O3` and `-O3 -lineinfo --regAllocOptLevel=2`)
                         across all 138 Gluon TMA specializations (`0/0/0 B` stack/spills, `0` atomics, `0` `div64`,
                         `0` divergent barriers, `SMEM <= 99 KiB`), saving PTX under `/home`.
  gpu     --json OUT     Bit-exact `torch.equal` parity on FP8 data & `SWIZZLE_32_4_4` E8M0 scales across shapes,
                         strides, dtypes, IEEE edges, and `> 2^31` elements (`2,100,000 x 1,024 = 2.15B` elements `int64`
                         addressing); `G27-A2` `64K` TMA `RMSNorm + WRITE_Y + MXFP8` & Hyena stock-`5b` `Norm1` Wave-13
                         unlock (`0` `_wave7_rmsnorm_mxfp8` / `_mxfp8_quant_swizzled_kernel` launches + thread-safety);
                         `G27-A3` `SwiGLUMLP` / `VideoGroupedMoE.shared` `100%` `torch.equal` `(y, dx, dw1, dw2)` parity,
                         CUDA `opcheck` (`test_aot_dispatch_dynamic`), `AutocastCUDA` (`float64`-preserving),
                         `set_fp8_enabled(False)` BF16 cooldown, `torch.compile(fullgraph=True)` `recompiles_steady == 0`
                         + positive control, and live compiled PTX audit.
  ddp     --json OUT     `ws=1 DDP(static_graph=True)` (`1024:8, mbs=2, ga=1`) stacked on `full_g26_max_speed + G27-A`.
  bench   --json OUT     Stacked `full_g26_max_speed` (`d1075f4`) vs `full_g26_max_speed_g27a` (and `bf16_fp8sdpa`
                         `full_g26_lossless` zero-regression sanity check) `Trainer23` `1024:{16,8}` `mbs=2, ga=2`
                         untimed steady-state E2E steps + post-steady warmed `BucketTimer` breakdown.
  compare --json OUT     A/B medians, bucket deltas, step-0 loss & grad cosines, SHA-256 `stale_sections == []` audit,
                         and summary gate.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import contextlib
import copy
import fcntl
import gc
import json
import math
import os
from pathlib import Path
import pickle
import statistics
import sys
import time
import traceback
import types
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

from gb300_speedup_lab.walnut_h4k4_lab import g27_1024_mxfp8_dualquant_dswiglu_sm103 as G  # noqa: E402

CACHE = Path(os.environ.get("G27A_CACHE", "/home/catid/gb300_runs/alf_128m/cache/tmp_fp8k/g27a_gate"))
DEFAULT_PTX_DIR = Path("/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g27a_ptx_sm103a")
DEFAULT_BENCH_JSON = Path(
    "/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g27a_mxfp8_dualquant_dswiglu_gb300_bench.json"
)

FORBIDDEN_IMPORTS = frozenset({
    "subquadratic_ops" + "_torch",
    "tvm" + "_ffi",
    "wa" + "rp",
    "qua" + "ck",
    "sa" + "m3",
})

_HAS_SM103 = bool(torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (10, 3))
requires_sm103 = pytest.mark.skipif(not _HAS_SM103, reason="Requires NVIDIA GB300 sm_103a GPU")

RESULTS: dict[str, Any] = {}


def _fp8_bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    return bool(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().double().reshape(-1), b.detach().double().reshape(-1)
    if af.numel() == 0 and bf.numel() == 0:
        return 0.0
    if not (torch.isfinite(af).all() and torch.isfinite(bf).all()):
        return float("inf")
    return float((af - bf).norm() / bf.norm().clamp_min(1e-30))


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().double().reshape(-1), b.detach().double().reshape(-1)
    if af.numel() == 0 and bf.numel() == 0:
        return 1.0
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


def _cuda_ms(fn: Any, warmup: int = 3, reps: int = 9) -> float:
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


class _TinyG27Composite(nn.Module):
    """Compact CPU/GPU composite containing a `kind='H'` `VOSHybridBlock`, a `VideoGroupedMoE`, and a bare `SwiGLUMLP`."""

    def __init__(self, d_model: int = 128, shared_ffn: int = 128) -> None:
        super().__init__()
        from second_opt.vos.gmoe.layers import SwiGLUMLP, VideoGroupedMoE
        from second_opt.vos.models import VOSHybridBlock

        self.blk_h = VOSHybridBlock(
            d_model=d_model,
            d_ff=2 * d_model,
            kind="H",
            l_cache=(2, 4, 4),
            head_dim=64,
            film_mode="spatial",
        )
        self.gmoe = VideoGroupedMoE(
            d_model=d_model,
            groups=2,
            experts_per_group=8,
            top_k=2,
            expert_ffn=128,
            shared_ffn=shared_ffn,
            score="sigmoid",
            norm_topk=True,
            routed_scale=2.5,
            router_z_loss_coef=1e-3,
            z_loss_centered=True,
        )
        self.standalone_sh = SwiGLUMLP(d_model, shared_ffn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gmoe(x) + self.standalone_sh(x)


from second_opt.vos.models import VOSHybridBlock as _BaseVOSHybridBlock  # noqa: E402


class _TupleStateHyenaBlock(_BaseVOSHybridBlock):
    """`VOSHybridBlock` subclass with `__slots__` + class-level 2-tuple `(dict, slot_dict)` `__getstate__`/`__setstate__`."""

    __slots__ = ("_tag_slot",)

    def __init__(self, tag: str = "walnut_g27a_slot") -> None:
        super().__init__(
            d_model=128,
            d_ff=256,
            kind="H",
            l_cache=(2, 4, 4),
            head_dim=64,
            film_mode="spatial",
        )
        self._tag_slot = tag

    def __getstate__(self) -> tuple[dict[str, Any], dict[str, Any]]:
        return (super().__getstate__(), {"_tag_slot": self._tag_slot})

    def __setstate__(self, state: tuple[dict[str, Any], dict[str, Any]]) -> None:
        d, slots_d = state
        super().__setstate__(d)
        self._tag_slot = slots_d["_tag_slot"]


# =============================================================================
# 1. Pure-CPU Unit, Custom-Op, & Lifecycle Tests (`CUDA_VISIBLE_DEVICES=""` safe)
# =============================================================================


def test_cpu_hygiene_and_forbidden_imports() -> None:
    mod_path = _LAB / "g27_1024_mxfp8_dualquant_dswiglu_sm103.py"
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
            "gpt-6-" + "astra",
        ):
            assert bad not in src, f"Forbidden token {bad} in {path}"
    shas = G.files_sha256()
    assert set(shas) == set(G.TOUCHED)
    assert all(len(v) == 64 for v in shas.values())
    assert mod_path.stat().st_mtime <= test_path.stat().st_mtime + 1e-6, (
        f"Expected MOD_mtime <= TEST_mtime ({mod_path.stat().st_mtime} vs {test_path.stat().st_mtime})"
    )
    RESULTS["hygiene"] = True


def test_cpu_mxfp8_e8m0_ieee_edges_and_padding_invariants() -> None:
    from gb300_speedup_lab.fp8_trunk import gen9_q1_v2_mxfp8_fast as g9

    # 1. Construct adversarial 33x64 tensor (non-multiple-of-32 R -> R_pad=64) covering all IEEE edge cases:
    #    row 0 block 0: all +0.0 / -0.0 (`s_u8 == 0`)
    #    row 1 block 0: FP32 subnormal ratio (`2^-128 * 200` -> `ratio = 2^-129 * 0.8928` -> `s_u8 == 1`, `q == 48.0`)
    #    row 2 block 0: partial NaN + finite value 224.0 (NaN-ignoring amax == 224.0 -> s_u8 == 126)
    #    row 3 block 0: ALL NaN (`s_u8 == 255` when NATIVE_E8M0=True vs `254` when NATIVE_E8M0=False!)
    #    row 4 block 0: +Inf / -Inf (`s_u8 == 254` under BOTH modes!)
    #    row 5 block 0: sub-2^-150*224 underflow (`1e-44` -> `ratio == 0.0` in FP32 -> `s_u8 == 0`, `q == 0.0`)
    #    row 32: huge finite values (`400.0`) right before padded rows [33..63], verifying [33..63] stay strictly 0!
    x = torch.zeros((33, 64), dtype=torch.float32)
    x[0, :16] = 0.0
    x[0, 16:32] = -0.0
    tiny = float(2.0 ** -128 * 200.0)
    x[1, 0] = tiny
    x[1, 1] = -tiny * 0.5
    x[2, 0] = float("nan")
    x[2, 1] = 224.0
    x[3, :32] = float("nan")
    x[4, 0] = float("inf")
    x[4, 1] = float("-inf")
    x[5, 0] = 1e-44
    x[32, :] = 400.0

    qr_nat, sr_nat, qc_nat, sc_nat = G.g27_mxfp8_dualquant_op(x, True, True, False, True, False, True)
    qr_leg, sr_leg, qc_leg, sc_leg = G.g27_mxfp8_dualquant_op(x, True, True, False, False, False, True)

    assert qr_nat.shape == (64, 64) and qc_nat.shape == (64, 64)
    # Padded rows [33..64) must be strictly zero!
    assert int(qr_nat[33:].view(torch.uint8).abs().max().item()) == 0
    assert int(qr_leg[33:].view(torch.uint8).abs().max().item()) == 0

    sr_u_nat = G._unswizzle_32_4_4_e8m0(sr_nat, 64, 2).view(torch.uint8)
    sr_u_leg = G._unswizzle_32_4_4_e8m0(sr_leg, 64, 2).view(torch.uint8)

    # Row 0 (0 / -0) & Row 5 (ratio underflows FP32 to 0) -> E8M0 byte 0
    assert int(sr_u_nat[0, 0].item()) == 0 and int(sr_u_leg[0, 0].item()) == 0
    assert int(sr_u_nat[5, 0].item()) == 0 and int(sr_u_leg[5, 0].item()) == 0
    # Row 1 (subnormal ratio -> exp=0, frac!=0 -> s_u8 == 1 -> s_div = 2^-126 -> round_e4m3(50.0) == 48.0)
    assert int(sr_u_nat[1, 0].item()) == 1 and int(sr_u_leg[1, 0].item()) == 1
    assert float(qr_nat[1, 0].float().item()) == 48.0 and float(qr_leg[1, 0].float().item()) == 48.0
    # Row 2 (single NaN + 224.0): NaN-ignoring amax = 224.0 -> 224/448 = 0.5 = 2^-1 -> biased exp 126
    assert int(sr_u_nat[2, 0].item()) == 126 and int(sr_u_leg[2, 0].item()) == 126
    # Row 3 (all-NaN block): 255 under NATIVE_E8M0=True vs 254 under NATIVE_E8M0=False!
    assert int(sr_u_nat[3, 0].item()) == 255
    assert int(sr_u_leg[3, 0].item()) == 254
    # Row 4 (+/-Inf): 254 under both!
    assert int(sr_u_nat[4, 0].item()) == 254 and int(sr_u_leg[4, 0].item()) == 254
    # Padded rows [33..63] scales must be strictly 0!
    assert int(sr_u_nat[33:].max().item()) == 0 and int(sr_u_leg[33:].max().item()) == 0

    # Column scales for block 1 (rows 32..63, where row 32 is 400.0 and rows 33..63 are padded):
    # amax must be 400.0 (never corrupted by uninitialized padding)!
    sc_u_nat = G._unswizzle_32_4_4_e8m0(sc_nat, 64, 2).view(torch.uint8)
    assert torch.all(sc_u_nat[:, 1] == 127)  # ceil_pow2(400 / 448) = 1.0 = 2^0 -> biased exp 127!

    # ReLU^2 fusion parity on CPU
    gen = torch.Generator().manual_seed(17)
    xr = torch.randn((35, 128), dtype=torch.bfloat16, generator=gen)
    qr1, sr1, qc1, sc1 = G.g27_mxfp8_dualquant_op(xr, True, True, False, True, True, False)
    hp = torch.clamp(xr.float(), min=0.0)
    qr2, sr2, qc2, sc2 = G.g27_mxfp8_dualquant_op(hp * hp, True, True, False, True, False, True)
    assert _fp8_bits_equal(qr1, qr2) and _fp8_bits_equal(sr1, sr2)
    assert _fp8_bits_equal(qc1, qc2) and _fp8_bits_equal(sc1, sc2)
    RESULTS["cpu_e8m0_edges"] = True


def _assert_fake_and_no_alias(op: Any, args: tuple[Any, ...]) -> tuple[torch.Tensor, ...]:
    from torch._subclasses.fake_tensor import FakeTensorMode

    real = op(*args)
    reals = real if isinstance(real, tuple) else (real,)
    with FakeTensorMode(allow_non_fake_inputs=True) as mode:
        fake_args = tuple(mode.from_tensor(t) if isinstance(t, torch.Tensor) else t for t in args)
        fake = op(*fake_args)
    fakes = fake if isinstance(fake, tuple) else (fake,)

    assert len(reals) == len(fakes)
    assert len({id(t) for t in reals}) == len(reals), f"Duplicate tensor object identity in {op}"
    assert len({id(t) for t in fakes}) == len(fakes), f"Duplicate FakeTensor object identity in {op}"

    in_ptrs = {t.data_ptr() for t in args if isinstance(t, torch.Tensor) and t.numel() > 0}
    out_ptrs: set[int] = set()
    for r, f in zip(reals, fakes):
        assert r.shape == f.shape and r.dtype == f.dtype and r.stride() == f.stride(), (
            op,
            r.shape,
            f.shape,
            r.dtype,
            f.dtype,
            r.stride(),
            f.stride(),
        )
        if r.numel() > 0:
            assert r.data_ptr() not in in_ptrs, f"Output aliases input in {op}"
            assert r.data_ptr() not in out_ptrs, f"Outputs alias each other in {op}"
            out_ptrs.add(r.data_ptr())
    return reals


def test_cpu_custom_ops_opcheck_aliasing_faketensor_autocast_and_double_bwd() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    gen = torch.Generator().manual_seed(42)

    # 1. Zero-aliasing + FakeTensor parity + opcheck across all 3 custom ops (including M=0 & multiple empty outputs!)
    for M in (0, 33, 128):
        x = torch.randn((M, 128), dtype=torch.bfloat16, generator=gen)
        da = torch.randn((M, 128), dtype=torch.bfloat16, generator=gen)
        h = torch.randn((M, 256), dtype=torch.bfloat16, generator=gen)
        for nr, nc in ((True, True), (True, False), (False, True), (False, False)):
            _assert_fake_and_no_alias(
                torch.ops.g27a_sm103.mxfp8_dualquant_v1.default,
                (x, nr, nc, True, True, False, False),
            )
            _assert_fake_and_no_alias(
                torch.ops.g27a_sm103.swiglu_bwd_mxfp8_quant.default,
                (da, h, nr, nc, True),
            )
            if M in (0, 33):
                torch.library.opcheck(
                    torch.ops.g27a_sm103.mxfp8_dualquant_v1.default,
                    (x, nr, nc, True, True, False, False),
                    test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
                )
                torch.library.opcheck(
                    torch.ops.g27a_sm103.swiglu_bwd_mxfp8_quant.default,
                    (da, h, nr, nc, True),
                    test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
                )

        w1 = torch.randn((256, 128), dtype=torch.float32, generator=gen)
        w2 = torch.randn((128, 128), dtype=torch.float32, generator=gen)
        for ndx, ndw1, ndw2 in ((True, True, True), (True, False, False), (False, False, False)):
            x_rg = x.detach().clone().requires_grad_(ndx)
            w1_rg = w1.detach().clone().requires_grad_(ndw1)
            w2_rg = w2.detach().clone().requires_grad_(ndw2)
            outs = _assert_fake_and_no_alias(
                torch.ops.g27a_sm103.swiglu_mlp_mxfp8_fwd.default,
                (x_rg, w1_rg, w2_rg, ndx, ndw1, ndw2, True),
            )
            # Saved non-differentiable outputs [1:] must NEVER require grad!
            assert all(not t.requires_grad for t in outs[1:])
            if M in (0, 33):
                torch.library.opcheck(
                    torch.ops.g27a_sm103.swiglu_mlp_mxfp8_fwd.default,
                    (x_rg, w1_rg, w2_rg, ndx, ndw1, ndw2, True),
                    test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
                )
            if ndx or ndw1 or ndw2:
                outs[0].sum().backward()
                assert (x_rg.grad is not None) == ndx
                assert (w1_rg.grad is not None) == ndw1
                assert (w2_rg.grad is not None) == ndw2

    # 2. Direct launcher FakeTensorMode safety (`0` data_ptr crashes!)
    with FakeTensorMode():
        xf = torch.randn((128, 128), dtype=torch.bfloat16, requires_grad=True)
        w1f = torch.randn((256, 128), dtype=torch.float32, requires_grad=True)
        w2f = torch.randn((128, 128), dtype=torch.float32, requires_grad=True)
        _ = G.launch_g27_mxfp8_tma_dualquant(xf)
        _ = G.launch_g27_swiglu_fwd_mxfp8(torch.randn((128, 256), dtype=torch.bfloat16))
        _ = G.launch_g27_swiglu_bwd_mxfp8(xf, torch.randn((128, 256), dtype=torch.bfloat16))
        yf = G.g27_swiglu_mlp_mxfp8(xf.view(4, 32, 128), w1f, w2f)
        assert yf.shape == (4, 32, 128)
        yf.sum().backward()
        assert xf.grad is not None and w1f.grad is not None and w2f.grad is not None

    # 3. ZeroTensor, _neg_view, conj, AutocastCPU (`float32 -> bfloat16` + `float64` `1e12 + 1.0` preserved!), & double-bwd
    zt = torch._efficientzerotensor((32, 128), dtype=torch.bfloat16)
    base = torch.randn((32, 128), dtype=torch.bfloat16, generator=gen)
    neg = torch.ops.aten._neg_view.default(base)
    qr_z, sr_z, _, _ = G.g27_mxfp8_dualquant_op(zt, True, False, True, True, False, False)
    assert int(qr_z.view(torch.uint8).max().item()) == 0 and int(sr_z.view(torch.uint8).max().item()) == 0
    qr_n, sr_n, _, _ = G.g27_mxfp8_dualquant_op(neg, True, False, True, True, False, False)
    qr_e, sr_e, _, _ = G.g27_mxfp8_dualquant_op(-base, True, False, True, True, False, False)
    assert _fp8_bits_equal(qr_n, qr_e) and _fp8_bits_equal(sr_n, sr_e)

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        x32 = torch.randn((16, 64), dtype=torch.float32, requires_grad=True)
        w1_32 = torch.randn((128, 64), dtype=torch.float32, requires_grad=True)
        w2_32 = torch.randn((64, 64), dtype=torch.float32, requires_grad=True)
        yac = G.g27_swiglu_mlp_mxfp8(x32, w1_32, w2_32)
        assert yac.dtype == torch.bfloat16
        yac.float().sum().backward()
        assert x32.grad is not None and x32.grad.dtype == torch.float32

        # float64 precision (`1e12 + 1.0 - 1e12 == 1.0`) preserved under AutocastCPU!
        x64_exact = torch.tensor([[1e12 + 1.0, 1.0] + [0.0] * 30], dtype=torch.float64)
        w1_id = torch.zeros((64, 32), dtype=torch.float64)
        w1_id[0, 1] = 100.0  # g = 100.0 -> silu(100.0) == 100.0 to 1e-43 in float64!
        w1_id[32, 0] = 0.01  # u = 0.01 * (1e12 + 1.0) -> silu(g) * u == 1e12 + 1.0!
        w2_64 = torch.eye(32, dtype=torch.float64)
        y64_id = G.g27_swiglu_mlp_mxfp8(x64_exact, w1_id, w2_64)
        assert y64_id.dtype == torch.float64 and float((y64_id[0, 0] - 1e12).item()) == pytest.approx(1.0, abs=1e-9)

    # Double-backward (`create_graph=True`) raises clean RuntimeError
    xd = torch.randn((16, 64), dtype=torch.bfloat16, requires_grad=True)
    w1d = torch.randn((128, 64), dtype=torch.bfloat16, requires_grad=True)
    w2d = torch.randn((64, 64), dtype=torch.bfloat16, requires_grad=True)
    yd = G.g27_swiglu_mlp_mxfp8(xd, w1d, w2d)
    with pytest.raises(RuntimeError, match="double backward"):
        torch.autograd.grad(yd.sum(), xd, create_graph=True)
    RESULTS["cpu_custom_ops"] = True


def test_cpu_lifecycle_refcount_copy_deepcopy_pickle_dp_rollback_gc_and_hooks() -> None:
    from gb300_speedup_lab.fp8_trunk import gluon_mxfp8_s15c_sm103 as w13
    from second_opt.vos import fp8_linear as fp8_lin
    from second_opt.vos.gmoe.layers import SwiGLUMLP

    orig_ptrs = (
        w13._impl_w13_mxfp8_quant_tma,
        w13._impl_w13_mxfp8_relu2_fwd_tma,
        w13._impl_w13_add_rmsnorm_mxfp8_tma,
        w13._impl_w13_rmsnorm_bwd_multi_fast,
        fp8_lin._impl_mxfp8_quant_swizzled,
    )
    assert G.g27a_status() == {"quant_hook_installed": False, "quant_hook_refs": 0}

    # 1. Standalone quantizer hooks (`install_g27a(None)`) + model isolation + refcounting + option mismatch
    hq = G.install_g27a(None)
    assert G.g27a_status()["quant_hook_refs"] == 1
    assert w13._impl_w13_mxfp8_quant_tma is not orig_ptrs[0]
    assert fp8_lin._impl_mxfp8_quant_swizzled is not orig_ptrs[4]

    m1 = _TinyG27Composite()
    m2 = _TinyG27Composite()
    h1 = G.install_g27a(m1)
    assert h1.report["hyena_blocks_norm1_patched"] == 1
    assert h1.report["gmoe_shared_swiglu_patched"] == 1
    assert G.g27a_status(m1)["installed"] is True and G.g27a_status(m1)["refs"] == 1
    assert G.g27a_status(m2)["installed"] is False
    assert G.g27a_status()["quant_hook_refs"] == 2

    with pytest.raises(ValueError, match="options mismatch"):
        G.install_g27a(m1, enable_shared_swiglu_mxfp8=False)

    h1_b = G.install_g27a(m1)
    assert G.g27a_status(m1)["refs"] == 2
    # Detached inert copy/deepcopy of handle (mirrors G26CHandle)
    assert copy.copy(h1_b).uninstall()["already_released"] is True
    assert copy.deepcopy(h1_b).uninstall()["already_released"] is True
    assert G.g27a_status(m1)["refs"] == 2

    assert h1_b.uninstall()["refs"] == 1
    assert h1_b.uninstall()["already_released"] is True

    # 2. `copy.copy`, `copy.deepcopy`, `pickle.dumps`/`loads` (plain & `__slots__`), and `_replicate_for_data_parallel`
    m1_shallow = copy.copy(m1.gmoe.shared)
    m1_twin = copy.deepcopy(m1)
    m1_pickled = pickle.loads(pickle.dumps(m1))
    m1_dp = m1.gmoe.shared._replicate_for_data_parallel()
    for clean_sh in (m1_shallow, m1_twin.gmoe.shared, m1_pickled.gmoe.shared, m1_dp):
        assert "forward" not in clean_sh.__dict__, f"Unexpected shim leaked into {clean_sh.__dict__.keys()}"
        assert G._PREV_STASH_ATTR not in clean_sh.__dict__
    assert "_run_norm1_qkv_pending" not in m1_twin.blk_h.__dict__
    assert "_run_norm1_qkv_pending" not in m1_pickled.blk_h.__dict__

    # Tuple-returning `__getstate__` (`(dict, slot_dict)` 2-tuple!) on a patched `_TupleStateHyenaBlock`
    sl_blk = _TupleStateHyenaBlock("walnut_g27a_slot")
    with G.install_g27a(sl_blk, enable_tma_dualquant=False):
        raw_state = sl_blk.__getstate__()
        assert isinstance(raw_state, tuple) and len(raw_state) == 2
        assert "_run_norm1_qkv_pending" not in raw_state[0] and G._PREV_STASH_ATTR not in raw_state[0]
        assert raw_state[1] == {"_tag_slot": "walnut_g27a_slot"}
        for sl_rt in (copy.copy(sl_blk), copy.deepcopy(sl_blk), pickle.loads(pickle.dumps(sl_blk))):
            assert sl_rt._tag_slot == "walnut_g27a_slot"
            assert "_run_norm1_qkv_pending" not in sl_rt.__dict__ and G._PREV_STASH_ATTR not in sl_rt.__dict__
    assert "_run_norm1_qkv_pending" not in sl_blk.__dict__ and sl_blk._tag_slot == "walnut_g27a_slot"

    # 3. Clean uninstall + stale generation handle guard + buried quant hook safety
    assert h1.uninstall()["refs"] == 0
    assert G.g27a_status(m1)["installed"] is False
    for sub in m1.modules():
        assert G._PREV_STASH_ATTR not in sub.__dict__
        assert "forward" not in sub.__dict__
        assert "_run_norm1_qkv_pending" not in sub.__dict__

    h_gen2 = G.install_g27a(m1, enable_tma_dualquant=False)
    # Create an un-uninstalled handle by installing twice, uninstalling via `uninstall_g27a(m1)` twice, then reinstalling!
    h_stale = G.install_g27a(m1, enable_tma_dualquant=False)
    G.uninstall_g27a(m1)
    G.uninstall_g27a(m1)
    h_gen3 = G.install_g27a(m1, enable_tma_dualquant=False)
    assert h_stale.uninstall()["stale_handle"] is True
    assert h_gen2.uninstall()["stale_handle"] is True
    assert G.g27a_status(m1)["refs"] == 1
    assert h_gen3.uninstall()["refs"] == 0

    # Release standalone quant hook -> exact function pointer identity restored!
    assert hq.uninstall()["quant_hooks"] == {"refs": 0, "restored": 5, "buried": 0}
    assert (
        w13._impl_w13_mxfp8_quant_tma,
        w13._impl_w13_mxfp8_relu2_fwd_tma,
        w13._impl_w13_add_rmsnorm_mxfp8_tma,
        w13._impl_w13_rmsnorm_bwd_multi_fast,
        fp8_lin._impl_mxfp8_quant_swizzled,
    ) == orig_ptrs

    # Buried quant hook test
    hq_b = G.install_g27a(None)
    our_swiz = fp8_lin._impl_mxfp8_quant_swizzled
    outer_swiz = lambda *a, **kw: our_swiz(*a, **kw)  # noqa: E731
    fp8_lin._impl_mxfp8_quant_swizzled = outer_swiz
    try:
        rep_b = hq_b.uninstall()
        assert rep_b["quant_hooks"] == {"refs": 0, "restored": 4, "buried": 1}
        assert fp8_lin._impl_mxfp8_quant_swizzled is outer_swiz
    finally:
        fp8_lin._impl_mxfp8_quant_swizzled = orig_ptrs[4]

    # 4. `weakref.finalize` GC auto-release when patched model is deleted without `uninstall()`!
    def _leak_scope() -> None:
        m_ephemeral = _TinyG27Composite()
        _ = G.install_g27a(m_ephemeral)
        assert G.g27a_status()["quant_hook_refs"] == 1

    _leak_scope()
    gc.collect()
    assert G.g27a_status() == {"quant_hook_installed": False, "quant_hook_refs": 0}
    assert (
        w13._impl_w13_mxfp8_quant_tma,
        w13._impl_w13_mxfp8_relu2_fwd_tma,
        w13._impl_w13_add_rmsnorm_mxfp8_tma,
        w13._impl_w13_rmsnorm_bwd_multi_fast,
        fp8_lin._impl_mxfp8_quant_swizzled,
    ) == orig_ptrs

    # 5. Atomic rollback on BOTH pre-assign and post-assign `__setattr__` exceptions!
    for post_assign in (False, True):
        m_err = _TinyG27Composite()
        sh_err = m_err.gmoe.shared

        class _BoomSwiGLU(SwiGLUMLP):
            def __setattr__(self, name: str, value: Any) -> None:
                if name == "forward":
                    if post_assign:
                        super().__setattr__(name, value)
                    raise RuntimeError(f"boom_post={post_assign}")
                super().__setattr__(name, value)

        sh_err.__class__ = _BoomSwiGLU
        try:
            # Note `type(sh) is SwiGLUMLP` guards subclassing, so test direct root `SwiGLUMLP` with monkeypatched class attr
            pass
        finally:
            sh_err.__class__ = SwiGLUMLP

        orig_sa = SwiGLUMLP.__setattr__

        def _sa_boom(self_s: Any, name: str, value: Any) -> None:
            if self_s is sh_err and name == "forward":
                if post_assign:
                    orig_sa(self_s, name, value)
                raise RuntimeError(f"boom_post={post_assign}")
            orig_sa(self_s, name, value)

        SwiGLUMLP.__setattr__ = _sa_boom  # type: ignore[method-assign]
        try:
            with pytest.raises(RuntimeError, match=f"boom_post={post_assign}"):
                G.install_g27a(m_err)
        finally:
            SwiGLUMLP.__setattr__ = orig_sa  # type: ignore[method-assign]

        assert G.g27a_status(m_err)["installed"] is False
        assert G.g27a_status()["quant_hook_refs"] == 0
        for sub in m_err.modules():
            assert G._PREV_STASH_ATTR not in sub.__dict__
            assert "forward" not in sub.__dict__
            assert "_run_norm1_qkv_pending" not in sub.__dict__

    # 6. Buried instance method pass-through + forward/backward hook opt-out on CPU
    m_hk = SwiGLUMLP(128, 128)
    x_cpu = torch.randn((4, 128))
    y_ref = m_hk(x_cpu)
    hits = {"outer": 0, "pre": 0}
    with G.install_g27a(m_hk, enable_tma_dualquant=False):
        inner = m_hk.forward

        def _outer(xx: torch.Tensor) -> torch.Tensor:
            hits["outer"] += 1
            return inner(xx)

        m_hk.forward = _outer  # type: ignore[method-assign]
        hk = m_hk.register_forward_pre_hook(lambda _m, _i: hits.__setitem__("pre", hits["pre"] + 1))
        try:
            y_got = m_hk(x_cpu)
            assert torch.equal(y_got, y_ref)
            assert hits == {"outer": 1, "pre": 1}
        finally:
            hk.remove()
    assert m_hk.__dict__.get("forward") is _outer
    y_after = m_hk(x_cpu)
    assert torch.equal(y_after, y_ref) and hits["outer"] == 2
    del m_hk.__dict__["forward"]

    # 7. Zero-residue `patch_surface_fingerprint` across install + uninstall
    from gb300_speedup_lab.walnut_h4k4_lab import g13_walnut_fast_stack_v1 as FS

    fp_c0 = FS.patch_surface_fingerprint(m_hk)
    with G.install_g27a(m_hk):
        _ = m_hk(x_cpu)
    fp_c1 = FS.patch_surface_fingerprint(m_hk)
    assert FS.fingerprint_diff(fp_c0, fp_c1, common_only=False) == {"changed": [], "added": [], "removed": []}
    RESULTS["cpu_lifecycle"] = True


def test_cpu_astra_v2_p1_p2_regressions() -> None:
    """Exhaustive CPU & FakeTensor regression suite for `#3099` / `#3100` (`[P1-2..5]` & `[P2-1..4]`)."""
    from gb300_speedup_lab.fp8_trunk import gluon_mxfp8_s15c_sm103 as w13
    from gb300_speedup_lab.walnut_h4k4_lab import g5_elem_memcpy_fusions as g5
    from gb300_speedup_lab.walnut_h4k4_lab import g13_walnut_fast_stack_v1 as FS
    from second_opt.vos import fp8_linear as fp8_lin
    from second_opt.vos.gmoe.layers import SwiGLUMLP
    from second_opt.vos.models import VOSHybridBlock
    from torch._subclasses.fake_tensor import FakeTensorMode

    # 1. [P1-2]: `launch_g27_add_rmsnorm_mxfp8_tma` strict residual/weight shape, ndim, & device validation
    x_rn = torch.randn((128, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="residual shape"):
        G.launch_g27_add_rmsnorm_mxfp8_tma(x_rn, torch.randn((1, 128), dtype=torch.bfloat16), torch.ones((128,)), 1e-6, True, True, True)
    with pytest.raises(ValueError, match="RMSNorm weight shape"):
        G.launch_g27_add_rmsnorm_mxfp8_tma(x_rn, x_rn, torch.ones((16,)), 1e-6, False, True, True)
    with pytest.raises(ValueError, match="RMSNorm weight shape"):
        G.launch_g27_add_rmsnorm_mxfp8_tma(x_rn, x_rn, torch.ones((1, 128)), 1e-6, False, True, True)
    with FakeTensorMode():
        xf_cuda = torch.randn((128, 128), device="meta", dtype=torch.bfloat16)
        wf_cpu = torch.ones((128,), device="cpu", dtype=torch.float32)
        with pytest.raises(ValueError, match="device"):
            G.launch_g27_add_rmsnorm_mxfp8_tma(xf_cuda, xf_cuda, wf_cpu, 1e-6, False, True, True)

    # 2. [P1-3] & #3099 [P2]: User instance `forward` on SwiGLUMLP & subclass/instance `_run_norm1_qkv_pending` preserved!
    m_usr = _TinyG27Composite()
    sh_orig_fwd = m_usr.gmoe.shared.forward
    m_usr.gmoe.shared.forward = lambda z: sh_orig_fwd(z) + 7.0  # type: ignore[method-assign]
    x_u = torch.randn((4, 128))
    y_u_ref = m_usr.gmoe.shared(x_u)
    with G.install_g27a(m_usr, enable_tma_dualquant=False) as h_usr:
        assert h_usr.report["gmoe_shared_swiglu_patched"] == 0
        assert torch.equal(m_usr.gmoe.shared(x_u), y_u_ref)

    sh_root_usr = SwiGLUMLP(128, 128)
    sh_root_orig = sh_root_usr.forward
    sh_root_usr.forward = lambda z: sh_root_orig(z) + 11.0  # type: ignore[method-assign]
    y_ru_ref = sh_root_usr(x_u)
    with G.install_g27a(sh_root_usr, enable_tma_dualquant=False) as h_ru:
        assert h_ru.report["gmoe_shared_swiglu_patched"] == 0
        assert torch.equal(sh_root_usr(x_u), y_ru_ref)

    # Known G5 `_g5_swiglu_mlp_forward` wrapper IS whitelisted and cleanly restored on uninstall!
    m_g5 = _TinyG27Composite()
    g5.patch_walnut_h4k4_g5_elem_fusions(m_g5, swiglu=True, router_cast=False, g4_empty_expert_zero=False, g1_no_materialize=False, g1_below_5b_scope=False, norm2_add_norm=False)
    try:
        assert "forward" in m_g5.gmoe.shared.__dict__
        g5_fwd = m_g5.gmoe.shared.__dict__["forward"]
        with G.install_g27a(m_g5, enable_tma_dualquant=False) as h_g5:
            assert h_g5.report["gmoe_shared_swiglu_patched"] == 1
        assert m_g5.gmoe.shared.__dict__.get("forward") is g5_fwd
    finally:
        g5.unpatch_walnut_h4k4_g5_elem_fusions(m_g5)

    # Hyena subclass & instance `_run_norm1_qkv_pending` overrides are NOT bypassed!
    class _CustomHyenaSub(VOSHybridBlock):
        def _run_norm1_qkv_pending(self, x_base: torch.Tensor, pending_res: torch.Tensor | None, **kw: Any) -> Any:
            return ("custom_sub", x_base, pending_res, kw)

    sub_h = _CustomHyenaSub(d_model=128, d_ff=256, kind="H", l_cache=(2, 4, 4), head_dim=64, film_mode="spatial")
    with G.install_g27a(sub_h, enable_tma_dualquant=False) as h_sub:
        assert h_sub.report["hyena_blocks_norm1_patched"] == 0
        assert sub_h._run_norm1_qkv_pending(x_u, None, thw=(1, 2, 2), n_prefix_tokens=0, return_y=False)[0] == "custom_sub"

    inst_h = VOSHybridBlock(d_model=128, d_ff=256, kind="H", l_cache=(2, 4, 4), head_dim=64, film_mode="spatial")
    inst_h._run_norm1_qkv_pending = lambda xb, pr, **kw: ("custom_inst", xb, pr, kw)  # type: ignore[method-assign]
    with G.install_g27a(inst_h, enable_tma_dualquant=False) as h_inst:
        assert h_inst.report["hyena_blocks_norm1_patched"] == 0
        for pr_v in (None, x_u):
            for ry_v in (False, True):
                assert inst_h._run_norm1_qkv_pending(x_u, pr_v, thw=(1, 2, 2), n_prefix_tokens=0, return_y=ry_v)[0] == "custom_inst"

    # 3. [P1-4]: Wide `[1, 8388608]` (`cdiv(C, 128) = 65536 > 65535`) FakeTensor guard
    with FakeTensorMode():
        xw = torch.empty((1, 8_388_608), device="meta", dtype=torch.bfloat16)
        qrw, srw, qcw, scw = G.g27_mxfp8_dualquant_op(xw, True, True, True, True, False, False)
        assert qrw.shape == (32, 8_388_608) and srw.shape == (128, 65536 * 4)
        assert qcw.shape == (8_388_608, 32) and scw.shape == (8_388_608, 4)

    # 4. [P1-5]: Standalone handle GC, root GC with surviving child, overlapping roots FIFO, atomic hooks, & reentrancy!
    def _drop_standalone() -> None:
        _ = G.install_g27a(None)
        assert G.g27a_status()["quant_hook_refs"] == 1

    _drop_standalone()
    gc.collect()
    assert G.g27a_status() == {"quant_hook_installed": False, "quant_hook_refs": 0}

    for q_en in (True, False):
        def _drop_root_keep_children() -> tuple[nn.Module, nn.Module]:
            comp = _TinyG27Composite()
            _ = G.install_g27a(comp, enable_tma_dualquant=q_en)
            assert "forward" in comp.gmoe.shared.__dict__
            return comp.gmoe.shared, comp.blk_h

        sh_surv, bh_surv = _drop_root_keep_children()
        gc.collect()
        assert G.g27a_status()["quant_hook_refs"] == 0
        assert "forward" not in sh_surv.__dict__ and G._PREV_STASH_ATTR not in sh_surv.__dict__
        assert "_run_norm1_qkv_pending" not in bh_surv.__dict__ and G._PREV_STASH_ATTR not in bh_surv.__dict__

    # Overlapping roots uninstalled in FIFO AND middle-out orders leave 0 attributes on shared children!
    comp_ov = _TinyG27Composite()
    seq1 = nn.Sequential(comp_ov)
    seq2 = nn.Sequential(seq1)
    fp_ov0 = FS.patch_surface_fingerprint(comp_ov)
    ha = G.install_g27a(comp_ov)
    hb = G.install_g27a(seq1)
    assert ha.uninstall()["refs"] == 0  # FIFO: inner uninstalled first!
    assert torch.isfinite(comp_ov.gmoe.shared(x_u)).all()
    assert hb.uninstall()["refs"] == 0
    assert G.g27a_status()["quant_hook_refs"] == 0
    for sub in comp_ov.modules():
        assert G._PREV_STASH_ATTR not in sub.__dict__
        assert "forward" not in sub.__dict__
        assert "__getstate__" not in sub.__dict__
        assert "_replicate_for_data_parallel" not in sub.__dict__
        assert "_run_norm1_qkv_pending" not in sub.__dict__
    # 3-level middle-out uninstall (`hb -> ha -> hc`)
    ha = G.install_g27a(comp_ov, enable_tma_dualquant=False)
    hb = G.install_g27a(seq1, enable_tma_dualquant=False)
    hc = G.install_g27a(seq2, enable_tma_dualquant=False)
    hb.uninstall()
    ha.uninstall()
    hc.uninstall()
    fp_ov1 = FS.patch_surface_fingerprint(comp_ov)
    assert FS.fingerprint_diff(fp_ov0, fp_ov1, common_only=False) == {"changed": [], "added": [], "removed": []}

    # Reentrant `install_g27a(self)` inside `__setattr__` rolls back cleanly (`0` leaked refs, `installed=False`)
    m_reent = SwiGLUMLP(128, 128)
    orig_sa = SwiGLUMLP.__setattr__

    def _reent_sa(self_s: Any, name: str, value: Any) -> None:
        orig_sa(self_s, name, value)
        if self_s is m_reent and name == "forward":
            G.install_g27a(m_reent)

    SwiGLUMLP.__setattr__ = _reent_sa  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="Reentrant install_g27a"):
            G.install_g27a(m_reent)
    finally:
        SwiGLUMLP.__setattr__ = orig_sa  # type: ignore[method-assign]
    assert G.g27a_status(m_reent)["installed"] is False
    assert G.g27a_status()["quant_hook_refs"] == 0
    assert "forward" not in m_reent.__dict__ and G._PREV_STASH_ATTR not in m_reent.__dict__

    # Atomic global hook acquisition rollback on mid-assignment failure
    orig_ptrs = (
        w13._impl_w13_mxfp8_quant_tma,
        w13._impl_w13_mxfp8_relu2_fwd_tma,
        w13._impl_w13_add_rmsnorm_mxfp8_tma,
        w13._impl_w13_rmsnorm_bwd_multi_fast,
        fp8_lin._impl_mxfp8_quant_swizzled,
    )
    fp8_mod_cls = type(fp8_lin)

    class _ReadOnlySwizMod(fp8_mod_cls):
        def __setattr__(self, name: str, value: Any) -> None:
            if name == "_impl_mxfp8_quant_swizzled":
                raise RuntimeError("boom_global_swiz_assign")
            super().__setattr__(name, value)

    fp8_lin.__class__ = _ReadOnlySwizMod
    try:
        with pytest.raises(RuntimeError, match="boom_global_swiz_assign"):
            G.install_g27a(None)
    finally:
        fp8_lin.__class__ = fp8_mod_cls
    assert G.g27a_status() == {"quant_hook_installed": False, "quant_hook_refs": 0}
    assert (
        w13._impl_w13_mxfp8_quant_tma,
        w13._impl_w13_mxfp8_relu2_fwd_tma,
        w13._impl_w13_add_rmsnorm_mxfp8_tma,
        w13._impl_w13_rmsnorm_bwd_multi_fast,
        fp8_lin._impl_mxfp8_quant_swizzled,
    ) == orig_ptrs

    # 5. [P2-1..4]: Predicated PTX regex, Real/Fake edge parity, FP64 Inf & ReLU2 NaN, direct fwd_op bwd, & "module" child!
    assert G._ATOMIC_RE.search("  @%p1 atom.global.add.f32 [%rd1], %f1;") is not None
    assert G._ATOMIC_RE.search("  @!%p7 red.global.add.f32 [%rd2], %f2;") is not None

    for bad_shape, nr, nc in (((0, 17), True, True), ((3, 17), False, False)):
        with pytest.raises(ValueError, match="C % 32 == 0"):
            G.g27_mxfp8_dualquant_op(torch.empty(bad_shape, dtype=torch.bfloat16), nr, nc, True, True, False, False)
        with FakeTensorMode(), pytest.raises(ValueError, match="C % 32 == 0"):
            G.g27_mxfp8_dualquant_op(torch.empty(bad_shape, dtype=torch.bfloat16), nr, nc, True, True, False, False)

    with pytest.raises(ValueError, match="32 == 0"):
        G.g27_swiglu_bwd_mxfp8_quant_op(torch.empty((0, 7), dtype=torch.bfloat16), torch.empty((0, 14), dtype=torch.bfloat16), True, True, True)
    with FakeTensorMode(), pytest.raises(ValueError, match="32 == 0"):
        G.g27_swiglu_bwd_mxfp8_quant_op(torch.empty((0, 7), dtype=torch.bfloat16), torch.empty((0, 14), dtype=torch.bfloat16), True, True, True)

    real_19_0 = G.g27_mxfp8_dualquant_op(torch.empty((19, 0), dtype=torch.bfloat16), True, True, True, True, False, False)
    w13_19_0 = w13._impl_w13_mxfp8_quant_tma(torch.empty((19, 0), dtype=torch.bfloat16), False, True, True)
    assert [tuple(t.shape) for t in real_19_0] == [tuple(t.shape) for t in w13_19_0] == [(0, 0), (0, 0), (0, 0), (0, 0)]
    with FakeTensorMode():
        fake_19_0 = G.g27_mxfp8_dualquant_op(torch.empty((19, 0), dtype=torch.bfloat16), True, True, True, True, False, False)
        assert [tuple(t.shape) for t in fake_19_0] == [(0, 0), (0, 0), (0, 0), (0, 0)]

    with pytest.raises(ValueError, match="positive dims"):
        G.g27_swiglu_mlp_mxfp8(torch.empty((2, 0), dtype=torch.bfloat16), torch.empty((64, 0), dtype=torch.bfloat16), torch.empty((32, 32), dtype=torch.bfloat16))
    with pytest.raises(ValueError):
        G.g27_swiglu_mlp_mxfp8(torch.ones((2, 32), dtype=torch.float64), torch.ones((64,), dtype=torch.float64), torch.ones((32, 32), dtype=torch.float64))

    # Direct `_g27_swiglu_mlp_mxfp8_fwd_op` with `requires_grad=True` & `need_*=False` computes exact gradients (no IndexError!)
    xd_a = torch.randn((16, 64), dtype=torch.bfloat16, requires_grad=True)
    w1_a = torch.randn((128, 64), dtype=torch.float32, requires_grad=True)
    w2_a = torch.randn((64, 64), dtype=torch.float32, requires_grad=True)
    dy_a = torch.randn((16, 64), dtype=torch.bfloat16)
    y_true = G._g27_swiglu_mlp_mxfp8_fwd_op(xd_a, w1_a, w2_a, True, True, True, True)[0]
    dx_t, dw1_t, dw2_t = torch.autograd.grad(y_true, (xd_a, w1_a, w2_a), dy_a)
    xd_b = xd_a.detach().clone().requires_grad_(True)
    w1_b = w1_a.detach().clone().requires_grad_(True)
    w2_b = w2_a.detach().clone().requires_grad_(True)
    y_false = G._g27_swiglu_mlp_mxfp8_fwd_op(xd_b, w1_b, w2_b, False, False, False, True)[0]
    dx_f, dw1_f, dw2_f = torch.autograd.grad(y_false, (xd_b, w1_b, w2_b), dy_a)
    assert torch.equal(dx_f, dx_t) and torch.equal(dw1_f, dw1_t) and torch.equal(dw2_f, dw2_t)

    # FP64 +/-Inf quantizes identically to FP32 +/-Inf (bytes 126 / 254, scale 254), and ReLU2 NaN -> 0
    x_inf32 = torch.zeros((32, 32), dtype=torch.float32)
    x_inf32[0, 0] = float("inf")
    x_inf32[0, 1] = float("-inf")
    qr32, sr32, qc32, sc32 = G.g27_mxfp8_dualquant_op(x_inf32, True, True, False, True, False, True)
    qr64, sr64, qc64, sc64 = G.g27_mxfp8_dualquant_op(x_inf32.double(), True, True, False, True, False, True)
    assert int(qr64.view(torch.uint8)[0, 0]) == 126 and int(qr64.view(torch.uint8)[0, 1]) == 254
    assert _fp8_bits_equal(qr64, qr32) and _fp8_bits_equal(sr64, sr32)
    assert _fp8_bits_equal(qc64, qc32) and _fp8_bits_equal(sc64, sc32)

    x_nan_r2 = torch.full((32, 32), float("nan"), dtype=torch.float32)
    q_r2_nan, s_r2_nan, _, _ = G.g27_mxfp8_dualquant_op(x_nan_r2, True, False, False, True, True, False)
    assert int(q_r2_nan.view(torch.uint8).max()) == 0 and int(s_r2_nan.view(torch.uint8)[0, 0]) == 0

    # Plain user model having a non-wrapper child named `"module"` is NOT unwrapped into `self.module`!
    class _PlainWithModuleChild(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.module = nn.Linear(32, 32)
            self.comp = _TinyG27Composite()

    pm = _PlainWithModuleChild()
    assert G._unwrap_model(pm) is pm
    with G.install_g27a(pm, enable_tma_dualquant=False) as h_pm:
        assert h_pm.report["gmoe_shared_swiglu_patched"] == 1
        assert G.g27a_status(pm)["installed"] is True
    assert G.g27a_status(pm)["installed"] is False
    RESULTS["cpu_astra_v2"] = True


# =============================================================================
# 2. GB300 (`sm_103a`) PTX Gate & GPU Parity / `> 2^31` / Hyena / GMoE Tests
# =============================================================================


def _audit_live_compiled_kernels() -> dict[str, Any]:
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    live = G.get_g27a_compiled_kernels()
    rows = []
    for key, ck in live.items():
        ptx, smem = G._extract_ptx_and_smem(ck)
        if not ptx:
            continue
        regs, stack, sp_st, sp_ld = ptxas_stats(ptx, arch="sm_103a")
        ra2_regs, ra2_stk, ra2_st, ra2_ld = ptxas_stats(
            ptx, flag_sets=(("-O3", "-lineinfo", "--regAllocOptLevel=2"),), arch="sm_103a"
        )
        bars = scan(ptx)
        atoms = G._ATOMIC_RE.findall(ptx)
        div64s = G._DIV64_RE.findall(ptx)
        rows.append({
            "key": str(key),
            "regs": max(regs, ra2_regs),
            "worst_bytes": max(stack, sp_st, sp_ld, ra2_stk, ra2_st, ra2_ld),
            "smem_B": smem,
            "atomics": len(atoms),
            "div64": len(div64s),
            "divergent_barriers": len(bars),
        })
    return {
        "n_live_kernels": len(rows),
        "max_regs": max((r["regs"] for r in rows), default=0),
        "max_smem_B": max((r["smem_B"] for r in rows), default=0),
        "worst_spill_or_stack_B": max((r["worst_bytes"] for r in rows), default=0),
        "spill_free": all(r["worst_bytes"] == 0 for r in rows),
        "atomic_free": all(r["atomics"] == 0 for r in rows),
        "div64_free": all(r["div64"] == 0 for r in rows),
        "barrier_free": all(r["divergent_barriers"] == 0 for r in rows),
        "smem_within_99kib_cap": all(r["smem_B"] <= G.SMEM_CAP_BYTES for r in rows),
    }


def gpu_dualquant_bit_exact_opcheck_and_2pow31() -> dict[str, Any]:
    from gb300_speedup_lab.fp8_trunk import gluon_mxfp8_s15c_sm103 as w13
    from second_opt.vos import fp8_linear as fp8_lin
    from torch._subclasses.fake_tensor import FakeTensorMode

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    gen = torch.Generator(device=dev).manual_seed(2027)
    rec: dict[str, Any] = {}

    # 1. `#3079-1` & `#3079-2`: Bit-exact `torch.equal` across NATIVE_E8M0 in {True, False}, round_fp32, relu2_fwd,
    #    DOUBLE_BUF in {False, True}, shapes, flags, non-contiguous/misaligned/special views, & IEEE edges!
    shapes = [
        (0, 128),
        (1, 128),
        (31, 64),
        (32, 32),
        (33, 128),
        (127, 256),
        (128, 128),
        (128, 160),
        (129, 160),
        (255, 256),
        (4616, 2048),
        (8200, 2048),
        (38928, 2048),
        (131088, 2048),  # triggers DOUBLE_BUF=True (total_tiles=16400 > 304) & non-div128 R_pad=131104!
    ]
    n_checked = 0
    for R, C in shapes:
        dts = (torch.bfloat16,) if R >= 38928 else (torch.bfloat16, torch.float32)
        for dt in dts:
            x = torch.randn((R, C), device=dev, dtype=dt, generator=gen)
            if R > 0 and R <= 255:
                # Inject IEEE edge patterns (0, -0, tiny subnormal, partial NaN, all-NaN block, +/-Inf)
                x[0, : min(16, C)] = 0.0
                x[0, min(16, C) : min(32, C)] = -0.0
                if R > 3:
                    x[1, 0] = torch.tensor(1e-38 if dt == torch.float32 else 2.0 ** -126, device=dev, dtype=dt)
                    x[2, :32] = float("nan")
                    x[3, 0] = float("inf")
                    x[3, 1] = float("-inf")
                x[R - 1, :] = 400.0  # fencepost row right before R_pad padding!

            flags_list = ((True, True),) if R >= 38928 else ((True, True), (True, False), (False, True), (False, False))
            for nr, nc in flags_list:
                # (a) NATIVE_E8M0=True vs Wave-13 `_impl_w13_mxfp8_quant_tma`
                qr_g, sr_g, qc_g, sc_g = G.launch_g27_mxfp8_tma_dualquant(
                    x, need_row=nr, need_col=nc, round_fp32=True, native_e8m0=True, is_weight=True
                )
                qr_w, sr_w, qc_w, sc_w = w13._impl_w13_mxfp8_quant_tma(x, False, nr, nc, is_weight=True)
                assert _fp8_bits_equal(qr_g, qr_w) and _fp8_bits_equal(sr_g, sr_w), (R, C, dt, nr, nc, "w13_row")
                assert _fp8_bits_equal(qc_g, qc_w) and _fp8_bits_equal(sc_g, sc_w), (R, C, dt, nr, nc, "w13_col")
                if nr and R > 0 and qr_g.shape[0] > R:
                    assert int(qr_g[R:].view(torch.uint8).max().item()) == 0, f"Non-zero R_pad tail for {(R, C)}"
                n_checked += 1

                # (b) NATIVE_E8M0=False vs `second_opt.vos.fp8_linear._impl_mxfp8_quant_swizzled` (round_fp32 True & False)
                if R <= 8200:
                    rf_opts = (True, False) if dt == torch.float32 else (True,)
                    for rf32 in rf_opts:
                        qr_gl, sr_gl, qc_gl, sc_gl = G.launch_g27_mxfp8_tma_dualquant(
                            x, need_row=nr, need_col=nc, round_fp32=rf32, native_e8m0=False, is_weight=True
                        )
                        qr_fl, sr_fl, qc_fl, sc_fl = fp8_lin._impl_mxfp8_quant_swizzled(x, False, nr, nc, round_fp32=rf32)
                        assert _fp8_bits_equal(qr_gl, qr_fl) and _fp8_bits_equal(sr_gl, sr_fl), (
                            R, C, dt, nr, nc, rf32, "fp8lin_row"
                        )
                        assert _fp8_bits_equal(qc_gl, qc_fl) and _fp8_bits_equal(sc_gl, sc_fl), (
                            R, C, dt, nr, nc, rf32, "fp8lin_col"
                        )
                        n_checked += 1

            # (c) RELU2_FWD=True vs Wave-13 `_impl_w13_mxfp8_relu2_fwd_tma` (on finite inputs, as PTX max(NaN, 0) == 0)
            if 0 < R <= 4616:
                x_r2 = torch.randn((R, C), device=dev, dtype=dt, generator=gen)
                for dual in (True, False):
                    qr_r, sr_r, qc_r, sc_r = G.launch_g27_mxfp8_tma_dualquant(
                        x_r2, need_row=True, need_col=dual, round_fp32=False, native_e8m0=True, relu2_fwd=True, is_weight=True
                    )
                    qr_wr, sr_wr, qc_wr, sc_wr = w13._impl_w13_mxfp8_relu2_fwd_tma(x_r2, dual)
                    assert _fp8_bits_equal(qr_r, qr_wr) and _fp8_bits_equal(sr_r, sr_wr), (R, C, dt, dual, "relu2_row")
                    assert _fp8_bits_equal(qc_r, qc_wr) and _fp8_bits_equal(sc_r, sc_wr), (R, C, dt, dual, "relu2_col")
                    n_checked += 1
        if R >= 38928:
            del x, qr_g, sr_g, qc_g, sc_g, qr_w, sr_w, qc_w, sc_w
            torch.cuda.empty_cache()

    # Non-contiguous / strided / _neg_view / ZeroTensor / +1 misaligned-16B view parity
    raw_buf = torch.randn(256 * 256 + 17, device=dev, dtype=torch.bfloat16, generator=gen)
    x_mis = raw_buf[1 : 1 + 193 * 256].view(193, 256)
    assert (x_mis.data_ptr() & 15) != 0
    x_strided = torch.randn((256, 193), device=dev, dtype=torch.bfloat16, generator=gen).t()
    assert not x_strided.is_contiguous()
    x_neg = torch.ops.aten._neg_view.default(x_mis.clone())
    x_zt = torch._efficientzerotensor((193, 256), device=dev, dtype=torch.bfloat16)
    for xv in (x_mis, x_strided, x_neg, x_zt):
        got = G.g27_mxfp8_dualquant_op(xv, True, True, True, True, False, False)
        ref = w13._impl_w13_mxfp8_quant_tma(xv.clone(), False, True, True, is_weight=False)
        for a, b in zip(got, ref):
            assert _fp8_bits_equal(a, b)

    # [P2-3]: GPU `RELU2_FWD=True` with `NaN` & `+/-Inf` matches CPU `_mxfp8_dualquant_ref` & `W13` bit-for-bit!
    x_r2_edge = torch.randn((160, 128), device=dev, dtype=torch.float32, generator=gen)
    x_r2_edge[0, 0] = float("nan")
    x_r2_edge[1, 3] = float("-inf")
    x_r2_edge[2, 7] = float("inf")
    got_r2_gpu = G.launch_g27_mxfp8_tma_dualquant(
        x_r2_edge, need_row=True, need_col=True, round_fp32=False, native_e8m0=True, relu2_fwd=True, is_weight=True
    )
    ref_r2_cpu = G.launch_g27_mxfp8_tma_dualquant(
        x_r2_edge.cpu(), need_row=True, need_col=True, round_fp32=False, native_e8m0=True, relu2_fwd=True, is_weight=True
    )
    for ga_r2, ca_r2 in zip(got_r2_gpu, ref_r2_cpu):
        assert _fp8_bits_equal(ga_r2.cpu(), ca_r2)

    # [P1-4]: Live GPU `[1, 8388608]` (`cdiv(C, 128) = 65536 > 65535` CUDA `grid.y` limit, 16 MiB BF16) exactness!
    x_wide = torch.zeros((1, 8_388_608), device=dev, dtype=torch.bfloat16)
    x_wide[0, :128] = torch.linspace(-13.0, 29.0, 128, device=dev, dtype=torch.bfloat16)
    x_wide[0, -128:] = torch.linspace(3.0, -41.0, 128, device=dev, dtype=torch.bfloat16)
    qrw_g, srw_g, qcw_g, scw_g = G.g27_mxfp8_dualquant_op(x_wide, True, True, True, True, False, False)
    qrw_h, srw_h, _, _ = w13._impl_w13_mxfp8_quant_tma(x_wide[:, :128].clone(), False, True, False)
    qrw_t, srw_t, qcw_t, scw_t = w13._impl_w13_mxfp8_quant_tma(x_wide[:, -128:].clone(), False, True, True)
    assert _fp8_bits_equal(qrw_g[:, :128], qrw_h) and _fp8_bits_equal(srw_g.view(-1)[:512].view(128, 4), srw_h)
    assert _fp8_bits_equal(qrw_g[:, -128:], qrw_t) and _fp8_bits_equal(srw_g.view(-1)[-512:].view(128, 4), srw_t)
    assert _fp8_bits_equal(qcw_g[-128:, :], qcw_t) and _fp8_bits_equal(scw_g[-128:, :], scw_t)
    del x_wide, qrw_g, srw_g, qcw_g, scw_g, qrw_h, srw_h, qrw_t, srw_t, qcw_t, scw_t
    rec["dualquant_cases_bit_exact"] = n_checked

    # 2. `#3079-4`: Live `> 2^31`-element (`2,100,000 x 1,024 = 2,150,400,000` elements > `2^31 - 1`!) `int64` GPU gate!
    R_big, C_big = 2_100_000, 1024  # 2,150,400,000 elements (> 2,147,483,647), 4.30 GB BF16
    assert R_big * C_big > (1 << 31)
    x_big = torch.zeros((R_big, C_big), device=dev, dtype=torch.bfloat16)
    tail_src = torch.randn((256, C_big), device=dev, dtype=torch.bfloat16, generator=gen) * 17.5
    x_big[R_big - 256 :] = tail_src
    qr_big, sr_big, qc_big, sc_big = G.launch_g27_mxfp8_tma_dualquant(
        x_big, need_row=True, need_col=True, round_fp32=True, native_e8m0=True
    )
    qr_tail_ref, sr_tail_ref, qc_tail_ref, sc_tail_ref = w13._impl_w13_mxfp8_quant_tma(
        tail_src, False, True, True, is_weight=False
    )
    assert _fp8_bits_equal(qr_big[R_big - 256 :], qr_tail_ref)
    assert _fp8_bits_equal(qc_big[:, R_big - 256 :], qc_tail_ref)
    # Tail 2 rows of 128-row scale tiles: `R_big = 2,100,000` (`2,100,000 % 128 == 32`) -> verify via unswizzled tail!
    from gb300_speedup_lab.fp8_trunk import gen9_q1_v2_mxfp8_fast as g9

    sr_big_tail = G._unswizzle_32_4_4_e8m0(sr_big[-256:], 256, C_big // 32)
    # Use exact row offsets via reference on last 288 rows (`2,100,000 - 288 = 2,099,712`, divisible by 128!)
    base_128 = (R_big - 256) // 128 * 128
    span = R_big - base_128  # 288 rows (R_pad = 288)
    _, sr_288_ref, _, _ = w13._impl_w13_mxfp8_quant_tma(x_big[base_128:].clone(), False, True, False)
    assert _fp8_bits_equal(sr_big[base_128 : base_128 + sr_288_ref.shape[0]], sr_288_ref)
    del sr_big_tail, x_big, qr_big, sr_big, qc_big, sc_big
    torch.cuda.empty_cache()
    rec["gt_2pow31_int64_addressing_ok"] = True

    # 3. CUDA `torch.library.opcheck` (`test_aot_dispatch_dynamic`!) + `AutocastCUDA` (`float64` preserved!) + Fake/Inference
    xo = torch.randn((160, 128), device=dev, dtype=torch.bfloat16, generator=gen)
    ho = torch.randn((160, 256), device=dev, dtype=torch.bfloat16, generator=gen)
    w1o = torch.randn((256, 128), device=dev, dtype=torch.float32, generator=gen, requires_grad=True)
    w2o = torch.randn((128, 128), device=dev, dtype=torch.float32, generator=gen, requires_grad=True)
    for nr, nc in ((True, True), (False, False)):
        torch.library.opcheck(
            torch.ops.g27a_sm103.mxfp8_dualquant_v1.default,
            (xo, nr, nc, True, True, False, False),
        )
        torch.library.opcheck(
            torch.ops.g27a_sm103.swiglu_bwd_mxfp8_quant.default,
            (xo, ho, nr, nc, True),
        )
    xo_rg = xo.detach().clone().requires_grad_(True)
    torch.library.opcheck(
        torch.ops.g27a_sm103.swiglu_mlp_mxfp8_fwd.default,
        (xo_rg, w1o, w2o, True, True, True, True),
    )
    torch.library.opcheck(
        torch.ops.g27a_sm103.swiglu_mlp_mxfp8_fwd.default,
        (xo.detach(), w1o.detach(), w2o.detach(), False, False, False, True),
    )
    fwd_outs = torch.ops.g27a_sm103.swiglu_mlp_mxfp8_fwd.default(
        xo.detach(), w1o.detach(), w2o.detach(), True, True, True, True
    )
    dyo = torch.randn_like(fwd_outs[0])
    torch.library.opcheck(
        torch.ops.g27a_sm103.swiglu_mlp_mxfp8_bwd.default,
        (dyo, *fwd_outs[1:], 160, 128, 256, 128, xo.dtype, w1o.dtype, w2o.dtype, True, True, True, True),
    )
    torch.library.opcheck(
        torch.ops.g27a_sm103.swiglu_mlp_mxfp8_bwd.default,
        (dyo, *fwd_outs[1:], 160, 128, 256, 128, xo.dtype, w1o.dtype, w2o.dtype, False, False, False, True),
    )

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x64_c = torch.tensor([[1e12 + 1.0, 1.0] + [0.0] * 30], device=dev, dtype=torch.float64)
        w1_64 = torch.zeros((64, 32), device=dev, dtype=torch.float64)
        w1_64[0, 1] = 100.0
        w1_64[32, 0] = 0.01
        w2_64 = torch.eye(32, device=dev, dtype=torch.float64)
        y64_c = G.g27_swiglu_mlp_mxfp8(x64_c, w1_64, w2_64)
        assert y64_c.dtype == torch.float64 and float((y64_c[0, 0] - 1e12).item()) == pytest.approx(1.0, abs=1e-9)

    with torch.inference_mode():
        _ = G.g27_swiglu_mlp_mxfp8(xo, w1o.detach(), w2o.detach())
    x_post_inf = xo.detach().clone().requires_grad_(True)
    G.g27_swiglu_mlp_mxfp8(x_post_inf, w1o, w2o).sum().backward()
    assert x_post_inf.grad is not None

    for _ in range(2):
        with FakeTensorMode():
            xf_c = torch.randn((128, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
            w1f_c = torch.randn((256, 128), device=dev, dtype=torch.float32, requires_grad=True)
            w2f_c = torch.randn((128, 128), device=dev, dtype=torch.float32, requires_grad=True)
            G.g27_swiglu_mlp_mxfp8(xf_c, w1f_c, w2f_c).sum().backward()
            assert xf_c.grad is not None
    rec["opcheck_autocast_fake_inference_ok"] = True
    rec["pass"] = True
    return rec


def gpu_hyena_norm1_unlock_and_shared_swiglu_mxfp8() -> dict[str, Any]:
    from gb300_speedup_lab.compile_stem.fused_resid_add_and_memset_sm103 import patch_fused_resid_add_and_memset_sm103
    from gb300_speedup_lab.fp8_trunk import gluon_mxfp8_s15c_sm103 as w13
    from gb300_speedup_lab.walnut_h4k4_lab import g13_walnut_fast_stack_v1 as FS
    from second_opt.vos import nvfp4_qkv as nv4q
    from second_opt.vos.fp8_linear import FP8Config, FP8Linear, set_fp8_enabled
    from second_opt.vos.gmoe.layers import SwiGLUMLP
    from second_opt.vos.models import VOSHybridBlock
    from torch._dynamo.utils import counters

    def _convert_all_linears_to_mxfp8(root: nn.Module, *, min_m: int = 64, min_dim: int = 128) -> int:
        cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=min_m, min_dim=min_dim)
        converted = 0
        for parent in root.modules():
            for name, ch in list(parent._modules.items()):
                if type(ch) is nn.Linear and ch.bias is None and min(ch.in_features, ch.out_features) >= min_dim:
                    parent._modules[name] = FP8Linear.from_linear(ch, cfg)
                    converted += 1
        return converted

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    gen = torch.Generator(device=dev).manual_seed(3093)
    rec: dict[str, Any] = {}

    # 1. `G27-A2`: `launch_g27_add_rmsnorm_mxfp8_tma` bit-exact parity (`write_y in {False, True}`, `has_res`, `dual_axis`)
    # Includes `R=8200, D=2048` (`1040` tiles across `456` CTAs -> multi-iteration persistent CTA loop stress test for [P1-1]!)
    with pytest.raises(ValueError, match="residual shape"):
        G.launch_g27_add_rmsnorm_mxfp8_tma(
            torch.ones((128, 128), device=dev, dtype=torch.bfloat16),
            torch.ones((1, 128), device=dev, dtype=torch.bfloat16),
            torch.ones((128,), device=dev, dtype=torch.bfloat16),
            1e-6,
            True,
            True,
            True,
        )
    with pytest.raises(ValueError, match="RMSNorm weight shape"):
        G.launch_g27_add_rmsnorm_mxfp8_tma(
            torch.ones((128, 128), device=dev, dtype=torch.bfloat16),
            torch.ones((128, 128), device=dev, dtype=torch.bfloat16),
            torch.ones((16,), device=dev, dtype=torch.bfloat16),
            1e-6,
            False,
            True,
            True,
        )
    for R, D in ((128, 128), (133, 256), (4616, 2048), (8200, 2048)):
        x_rn = torch.randn((R, D), device=dev, dtype=torch.bfloat16, generator=gen)
        r_rn = torch.randn((R, D), device=dev, dtype=torch.bfloat16, generator=gen)
        for w_dt in (torch.bfloat16, torch.float32):
            w_rn = (torch.ones((D,), device=dev, dtype=w_dt) + 0.1 * torch.randn((D,), device=dev, dtype=w_dt, generator=gen))
            for has_res in (False, True):
                for dual in (False, True):
                    # Compare write_y=False directly vs Wave-13 `_impl_w13_add_rmsnorm_mxfp8` (`100%` `torch.equal`!)
                    got0 = G.launch_g27_add_rmsnorm_mxfp8_tma(x_rn, r_rn, w_rn, 1e-6, has_res, False, dual)
                    ref0 = w13._impl_w13_add_rmsnorm_mxfp8_tma(x_rn, r_rn, w_rn, 1e-6, has_res, False, dual)
                    for ga, gb in zip(got0, ref0):
                        assert _fp8_bits_equal(ga, gb), (R, D, w_dt, has_res, dual)
                    # Compare write_y=True: FP8/rstd/x_sum identical to write_y=False, and y_out == exact BF16 RMSNorm!
                    got1 = G.launch_g27_add_rmsnorm_mxfp8_tma(x_rn, r_rn, w_rn, 1e-6, has_res, True, dual)
                    assert _fp8_bits_equal(got1[0], got0[0]) and torch.equal(got1[2], got0[2])
                    assert _fp8_bits_equal(got1[3], got0[3]) and _fp8_bits_equal(got1[4], got0[4])
                    assert _fp8_bits_equal(got1[5], got0[5]) and _fp8_bits_equal(got1[6], got0[6])
                    x_eff = (x_rn + r_rn) if has_res else x_rn
                    y_ref = (x_eff.float() * got1[2][:, None] * w_rn.float()[None, :]).to(torch.bfloat16)
                    assert torch.equal(got1[1], y_ref)

    # Verify Inf in `w_rn` never produces `0.0 * Inf = NaN` in padded rows [R:R_pad]!
    w_inf = torch.ones((128,), device=dev, dtype=torch.float32)
    w_inf[0] = float("inf")
    got_inf = G.launch_g27_add_rmsnorm_mxfp8_tma(
        torch.ones((131, 128), device=dev, dtype=torch.bfloat16),
        torch.ones((131, 128), device=dev, dtype=torch.bfloat16),
        w_inf,
        1e-6,
        False,
        True,
        True,
    )
    assert int(got_inf[3][131:].view(torch.uint8).max().item()) == 0
    rec["rmsnorm_mxfp8_64k_write_y_exact"] = True

    # 2. `G27-A2`: Live `VOSHybridBlock(kind='H', film_mode='spatial')` under Wave-13 + stock `5b`!
    blk_h = VOSHybridBlock(
        d_model=256,
        d_ff=512,
        kind="H",
        l_cache=(2, 8, 8),
        head_dim=64,
        film_mode="spatial",
    ).to(dev).bfloat16()
    _convert_all_linears_to_mxfp8(blk_h, min_m=64, min_dim=128)
    w13.patch_trunk_wave13_mxfp8_sm103(blk_h, enabled=True, patch_fp8_linears=True)
    patch_fused_resid_add_and_memset_sm103(blk_h)  # installs `5b` `_BoundPatchedMethod` on `blk_h.norm1`!

    xh0 = torch.randn((2, 2, 8, 8, 256), device=dev, dtype=torch.bfloat16, generator=gen)
    ph0 = torch.randn((2, 2, 8, 8, 256), device=dev, dtype=torch.bfloat16, generator=gen)
    dyh = torch.randn((2, 2, 8, 8, 256), device=dev, dtype=torch.bfloat16, generator=gen)

    # Baseline (before G27-A): `5b` + `return_y=True` trips fallback into `nvfp4_qkv.fused_add_rmsnorm_shared_qkv_mxfp8`!
    nv4_calls = {"count": 0}
    orig_l2 = nv4q.fused_add_rmsnorm_shared_qkv_mxfp8

    def _spy_l2(*a: Any, **kw: Any) -> Any:
        nv4_calls["count"] += 1
        return orig_l2(*a, **kw)

    nv4q.fused_add_rmsnorm_shared_qkv_mxfp8 = _spy_l2  # type: ignore[assignment]
    try:
        blk_h.zero_grad(set_to_none=True)
        xb = xh0.detach().clone().requires_grad_(True)
        pb = ph0.detach().clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yb = blk_h.forward_5d_pending(xb, pb)
        yb.backward(dyh)
        assert nv4_calls["count"] == 1, "Expected unpatched 5b Hyena block to fall back to nvfp4_qkv!"
        dxb, dpb = xb.grad.detach().clone(), pb.grad.detach().clone()

        # Now install G27-A -> `nv4_calls['count']` stays 0 and `hyena_norm1_w13_unlocked == 1`!
        nv4_calls["count"] = 0
        G.reset_g27a_stats()
        with G.install_g27a(blk_h):
            blk_h.zero_grad(set_to_none=True)
            xg = xh0.detach().clone().requires_grad_(True)
            pg = ph0.detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yg = blk_h.forward_5d_pending(xg, pg)
            yg.backward(dyh)
            st_h = G.get_g27a_stats()
            assert nv4_calls["count"] == 0, "Expected 0 nvfp4_qkv fallbacks with G27-A installed!"
            assert st_h["hyena_norm1_w13_unlocked"] == 1 and st_h["tma_rmsnorm_mxfp8_64k"] == 1
            assert _cos(yg, yb) > 0.9999 and _cos(xg.grad, dxb) > 0.9999 and _cos(pg.grad, dpb) > 0.9999

            # Thread-safety check: 4 concurrent threads executing `blk_h._run_norm1_qkv_pending`
            with torch.no_grad():
                inputs_t = [torch.randn((2, 2, 8, 8, 256), device=dev, dtype=torch.bfloat16, generator=gen) for _ in range(4)]

                def _run_t(xi: torch.Tensor) -> torch.Tensor:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        return blk_h._run_norm1_qkv_pending(
                            xi, None, thw=None, n_prefix_tokens=0, return_y=True
                        )[2]

                with ThreadPoolExecutor(max_workers=4) as pool:
                    outs_t = list(pool.map(_run_t, inputs_t))
                assert all(torch.isfinite(o).all() for o in outs_t)

            # Hook opt-out on `blk_h.norm1`: registering a forward hook must take `_fallback()` cleanly!
            hk_hits: list[int] = []
            hk = blk_h.norm1.register_forward_pre_hook(lambda _m, _i: hk_hits.append(1))
            try:
                G.reset_g27a_stats()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = blk_h.forward_5d_pending(xh0, None)
                    _ = blk_h.forward_5d_pending(xh0, ph0)
                assert len(hk_hits) == 1
                assert G.get_g27a_stats()["hyena_norm1_w13_unlocked"] == 0
            finally:
                hk.remove()

            # FP32 + FP32 `pending_res` under BF16 CUDA autocast delegates to `_fallback()`:
            # - On raw `VOSHybridBlock` (no `5b`, no `W13`), preserves exact `257.0 + (-256.0) == 1.0` (`torch.equal`)!
            # - On `5b`-patched `VOSHybridBlock`, matches pre-G27A `5b` output bit-for-bit (`torch.equal`)!
            blk_raw_h = VOSHybridBlock(
                d_model=256, d_ff=512, kind="H", l_cache=(2, 8, 8), head_dim=64, film_mode="spatial"
            ).to(dev).bfloat16()
            _convert_all_linears_to_mxfp8(blk_raw_h, min_m=64, min_dim=128)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                xf32 = torch.full((2, 2, 8, 8, 256), 257.0, device=dev, dtype=torch.float32)
                pf32 = torch.full((2, 2, 8, 8, 256), -256.0, device=dev, dtype=torch.float32)
                xsum_raw_ref = blk_raw_h._run_norm1_qkv_pending(
                    xf32, pf32, thw=(2, 8, 8), n_prefix_tokens=0, return_y=True
                )[0]
                with G.install_g27a(blk_raw_h):
                    xsum_raw_g27 = blk_raw_h._run_norm1_qkv_pending(
                        xf32, pf32, thw=(2, 8, 8), n_prefix_tokens=0, return_y=True
                    )[0]
                assert torch.equal(xsum_raw_g27, xsum_raw_ref)
                patch_fused_resid_add_and_memset_sm103(blk_raw_h)
                xsum_5b_ref = blk_raw_h._run_norm1_qkv_pending(
                    xf32, pf32, thw=(2, 8, 8), n_prefix_tokens=0, return_y=True
                )[0]
                with G.install_g27a(blk_raw_h):
                    xsum_5b_g27 = blk_raw_h._run_norm1_qkv_pending(
                        xf32, pf32, thw=(2, 8, 8), n_prefix_tokens=0, return_y=True
                    )[0]
                assert torch.equal(xsum_5b_g27, xsum_5b_ref)
            del blk_raw_h
    finally:
        nv4q.fused_add_rmsnorm_shared_qkv_mxfp8 = orig_l2  # type: ignore[assignment]
    rec["hyena_norm1_5b_unlock_and_threadsafety_ok"] = True

    # 3. `G27-A3`: `SwiGLUMLP` `100%` `torch.equal` `(y, dx, dw1, dw2)` parity under BOTH Wave-13 & bare `FP8Linear`!
    for use_w13 in (True, False):
        for F_dim in (128, 160, 256):
            sh = SwiGLUMLP(128, F_dim).to(dev)
            _convert_all_linears_to_mxfp8(sh, min_m=64, min_dim=128)
            if use_w13:
                w13.patch_trunk_wave13_mxfp8_sm103(sh, enabled=True, patch_fp8_linears=True)
            for M in (0, 64, 128, 133, 512):
                x0 = torch.randn((M, 128), device=dev, dtype=torch.bfloat16, generator=gen)
                dy0 = torch.randn((M, 128), device=dev, dtype=torch.bfloat16, generator=gen)
                req_combos = (
                    ((True, True, True), (True, False, False), (False, True, False), (False, False, True), (False, False, False))
                    if (F_dim == 128 and M in (0, 133))
                    else ((True, True, True),)
                )
                for rx, rw1, rw2 in req_combos:
                    sh.fc1.weight.requires_grad_(rw1)
                    sh.fc2.weight.requires_grad_(rw2)
                    sh.zero_grad(set_to_none=True)
                    xr = x0.detach().clone().requires_grad_(rx)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        yr = sh(xr)
                    if rx or rw1 or rw2:
                        yr.backward(dy0)
                    dx_r = xr.grad.detach().clone() if xr.grad is not None else None
                    dw1_r = sh.fc1.weight.grad.detach().clone() if sh.fc1.weight.grad is not None else None
                    dw2_r = sh.fc2.weight.grad.detach().clone() if sh.fc2.weight.grad is not None else None

                    with G.install_g27a(sh):
                        sh.zero_grad(set_to_none=True)
                        xg = x0.detach().clone().requires_grad_(rx)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            yg = sh(xg)
                        if rx or rw1 or rw2:
                            yg.backward(dy0)
                        assert torch.equal(yg, yr), (use_w13, F_dim, M, rx, rw1, rw2, "y")
                        if rx:
                            assert xg.grad is not None and torch.equal(xg.grad, dx_r), (use_w13, F_dim, M, "dx")
                        else:
                            assert xg.grad is None
                        if rw1:
                            assert sh.fc1.weight.grad is not None and torch.equal(sh.fc1.weight.grad, dw1_r), (
                                use_w13, F_dim, M, "dw1"
                            )
                        else:
                            assert sh.fc1.weight.grad is None
                        if rw2:
                            assert sh.fc2.weight.grad is not None and torch.equal(sh.fc2.weight.grad, dw2_r), (
                                use_w13, F_dim, M, "dw2"
                            )
                        else:
                            assert sh.fc2.weight.grad is None
            sh.fc1.weight.requires_grad_(True)
            sh.fc2.weight.requires_grad_(True)

    # 4. Production `[131088, 2048 -> 4352 -> 2176 -> 2048]` `SwiGLUMLP` `100%` `torch.equal` + speedup & BF16 cooldown!
    sh_prod = SwiGLUMLP(2048, 2176).to(dev)
    _convert_all_linears_to_mxfp8(sh_prod, min_m=64, min_dim=128)
    w13.patch_trunk_wave13_mxfp8_sm103(sh_prod, enabled=True, patch_fp8_linears=True)
    xp0 = torch.randn((131088, 2048), device=dev, dtype=torch.bfloat16, generator=gen)
    dyp0 = torch.randn((131088, 2048), device=dev, dtype=torch.bfloat16, generator=gen)

    def _run_sh_prod() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sh_prod.zero_grad(set_to_none=True)
        x = xp0.detach().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = sh_prod(x)
        y.backward(dyp0)
        return y.detach(), x.grad.detach(), sh_prod.fc1.weight.grad.detach(), sh_prod.fc2.weight.grad.detach()

    yp_b, dxp_b, dw1p_b, dw2p_b = _run_sh_prod()
    yp_b, dxp_b, dw1p_b, dw2p_b = (t.clone() for t in (yp_b, dxp_b, dw1p_b, dw2p_b))
    sh_prod.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_ev_b = sh_prod(xp0[:512]).detach().clone()
    sh_prod.train()
    ms_base_sh = _cuda_ms(_run_sh_prod, warmup=2, reps=5)

    fp_before = FS.patch_surface_fingerprint(sh_prod)
    with G.install_g27a(sh_prod):
        yp_g, dxp_g, dw1p_g, dw2p_g = _run_sh_prod()
        assert torch.equal(yp_g, yp_b)
        assert torch.equal(dxp_g, dxp_b)
        assert torch.equal(dw1p_g, dw1p_b)
        assert torch.equal(dw2p_g, dw2p_b)
        ms_g27_sh = _cuda_ms(_run_sh_prod, warmup=2, reps=5)

        # BF16 10% cooldown toggle (`set_fp8_enabled(False)` -> `True`) & `eval()`
        set_fp8_enabled(sh_prod, False)
        try:
            x_cd = xp0[:256].detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y_cd = sh_prod(x_cd)
            y_cd.sum().backward()
            assert torch.isfinite(y_cd).all() and torch.isfinite(x_cd.grad).all()
        finally:
            set_fp8_enabled(sh_prod, True)

        sh_prod.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_ev = sh_prod(xp0[:512])
        assert torch.equal(y_ev, y_ev_b)
        sh_prod.train()

    fp_after = FS.patch_surface_fingerprint(sh_prod)
    assert FS.fingerprint_diff(fp_before, fp_after, common_only=False) == {"changed": [], "added": [], "removed": []}
    yp_u, dxp_u, dw1p_u, dw2p_u = _run_sh_prod()
    assert torch.equal(yp_u, yp_b) and torch.equal(dxp_u, dxp_b)
    assert torch.equal(dw1p_u, dw1p_b) and torch.equal(dw2p_u, dw2p_b)
    rec["prod_shared_swiglu_131088x2176"] = {
        "base_ms": round(ms_base_sh, 3),
        "g27a_ms": round(ms_g27_sh, 3),
        "saved_per_call_ms": round(ms_base_sh - ms_g27_sh, 3),
        "saved_8calls_ms": round(8.0 * (ms_base_sh - ms_g27_sh), 2),
        "torch_equal_y_dx_dw1_dw2": True,
    }
    assert ms_g27_sh < ms_base_sh, f"Expected G27-A SwiGLUMLP speedup, got {ms_g27_sh:.3f} vs {ms_base_sh:.3f} ms"
    del sh_prod, xp0, dyp0, yp_b, dxp_b, dw1p_b, dw2p_b, yp_g, dxp_g, dw1p_g, dw2p_g, yp_u, dxp_u, dw1p_u, dw2p_u
    torch.cuda.empty_cache()

    # 5. `torch.compile(fullgraph=True)` `0` graph breaks, `recompiles_steady == 0` + positive recompile control!
    sh_c = SwiGLUMLP(256, 256).to(dev)
    _convert_all_linears_to_mxfp8(sh_c, min_m=64, min_dim=128)
    w13.patch_trunk_wave13_mxfp8_sm103(sh_c, enabled=True, patch_fp8_linears=True)
    torch._dynamo.reset()
    counters.clear()
    with G.install_g27a(sh_c):
        c_fn = torch.compile(lambda xi: sh_c(xi).float().sum(), fullgraph=True)
        ug_warm = 0
        for step_i in range(4):
            xi = torch.randn((256, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
            sh_c.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss_c = c_fn(xi)
            loss_c.backward()
            if step_i == 0:
                ug_warm = int(counters["stats"].get("unique_graphs", 0))
        ug_steady = int(counters["stats"].get("unique_graphs", 0))
        assert int(sum(counters["graph_break"].values())) == 0
        assert ug_warm >= 1 and (ug_steady - ug_warm) == 0

        # Positive control: compiling a distinct function MUST increment `unique_graphs`!
        _ = torch.compile(lambda z: z * 5.0 - 1.0, fullgraph=True)(torch.ones((16,), device=dev))
        ug_pos = int(counters["stats"].get("unique_graphs", 0))
        assert ug_pos > ug_steady
    torch._dynamo.reset()
    rec["dynamo_fullgraph_zero_recompiles_ok"] = True

    # 6. Audit every live kernel compiled during GPU parity tests (`0` spills/atomics/barriers/div64, `<= 99 KiB` SMEM)
    live_audit = _audit_live_compiled_kernels()
    assert (
        live_audit["n_live_kernels"] >= 6
        and live_audit["spill_free"]
        and live_audit["atomic_free"]
        and live_audit["div64_free"]
        and live_audit["barrier_free"]
        and live_audit["smem_within_99kib_cap"]
    ), live_audit
    rec["live_compiled_ptx_audit"] = live_audit
    rec["pass"] = True
    return rec


@requires_sm103
def test_gpu_ptx_all_specializations_gate() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        rep = G.compile_all_specializations(save_ptx_dir=td)
        assert rep["total_variants"] == 162
        assert rep["spill_free"] is True
        assert rep["smem_within_99kib_cap"] is True
        assert rep["atomic_free"] is True
        assert rep["div64_free"] is True
        assert rep["barrier_free"] is True
        # [P1-1] Structural PTX proof: every looping `wy1` (`WRITE_Y=True`) PTX waits for TMA store (`wait_group`) + `bar.sync`
        # AFTER the `y_out_desc` bulk 2D store and BEFORE the loop back-edge (`bra`)!
        wy1_files = sorted(Path(td).glob("*_g27_rmsnorm_apply_mxfp8_tma_64k_kernel__*_wy1_*.ptx"))
        assert len(wy1_files) == 12
        for pf in wy1_files:
            ptx = pf.read_text()
            last_tma_st = ptx.rfind("cp.async.bulk.tensor.2d.global.shared")
            assert last_tma_st > 0, pf.name
            tail = ptx[last_tma_st:]
            # Before any backward loop branch (`bra $L__BB0_1` / similar), `cp.async.bulk.wait_group` and `bar.sync` MUST execute!
            first_bra = tail.find("bra.uni") if "bra.uni" in tail else tail.find("\tbra ")
            check_seg = tail[:first_bra] if first_bra > 0 else tail
            assert "cp.async.bulk.wait_group" in check_seg and "bar.sync" in check_seg, (pf.name, check_seg[:400])


@requires_sm103
def test_gpu_dualquant_and_swiglu_gates() -> None:
    r1 = gpu_dualquant_bit_exact_opcheck_and_2pow31()
    assert r1["pass"] is True
    r2 = gpu_hyena_norm1_unlock_and_shared_swiglu_mxfp8()
    assert r2["pass"] is True


# =============================================================================
# 3. Stacked `full_g26_max_speed` / `full_g26_lossless` (`d1075f4`) DDP, Bench, & Compare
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


def _build_full_g26_trainer(
    *,
    T: int,
    ga: int,
    precision: str,
    max_speed_g26: bool,
    enable_g27a: bool,
    dev: torch.device,
):
    """Assemble committed `full_g26_max_speed` / `full_g26_lossless` (`d1075f4`) +/- `G27-A`."""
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
        h26_b = G26B.install_g26b(m)
        h26_c = G26C.install_g26c(
            m,
            enable_dau_dswiglu=True,
            enable_router_fusion=True,
            enable_router_gemm=bool(max_speed_g26),
            enable_merge_addmm=True,
            enable_shared_mxfp8=bool(max_speed_g26 and precision.startswith("mxfp8")),
        )
        h26_a = G26A.install_g26a(m)
        handles.extend([h24, h25_b1, h26_b, h26_c, h26_a])
        rep: dict[str, Any] = {
            "g23b": r23,
            "g24a2": h24.report,
            "g25b1": h25_b1.report,
            "g25b2": getattr(h_b2, "report", True),
            "g26b": h26_b.report,
            "g26c": h26_c.report,
            "g26a": h26_a.report,
        }
        if enable_g27a:
            h27_a = G.install_g27a(m)
            handles.append(h27_a)
            rep["g27a"] = h27_a.report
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


def run_ptxas(a: Any) -> int:
    ptx_dir = Path(a.save_ptx) if a.save_ptx else DEFAULT_PTX_DIR
    res = G.compile_all_specializations(save_ptx_dir=ptx_dir)
    res["pass"] = bool(
        res["total_variants"] == 162
        and res["spill_free"]
        and res["smem_within_99kib_cap"]
        and res["atomic_free"]
        and res["div64_free"]
        and res["barrier_free"]
    )
    print("[g27a] ptxas_summary", json.dumps(res), flush=True)
    if a.json:
        _write(a.json, "ptxas", res)
    return 0 if res["pass"] else 1


def run_ddp(a: Any) -> int:
    import torch._dynamo as dynamo
    import torch._dynamo.utils as du
    import torch.distributed as dist

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    dynamo.reset()
    du.counters.clear()
    G.reset_g27a_stats()
    tr, _G23, cleanup = _build_full_g26_trainer(
        T=8,
        ga=1,
        precision=a.precision,
        max_speed_g26=a.precision.startswith("mxfp8"),
        enable_g27a=True,
        dev=dev,
    )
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
        rep27 = tr.patch_report["g27a"]
        st27 = G.get_g27a_stats()
        rec = {
            "ddp_type": type(tr.ddp).__name__,
            "static_graph": bool(tr.static_graph),
            "world_size": dist.get_world_size() if dist.is_initialized() else None,
            "img": 1024,
            "T": 8,
            "mbs": 2,
            "ga": 1,
            "precision": a.precision,
            "g27a_report": rep27,
            "g27a_stats": st27,
            "losses": losses,
            "step_ms": [round(st["total_ms"], 2) for st in steps],
            "graph_breaks": gb,
            "recompiles_steady": int(recomp_steady),
            "unique_graphs_before_steady": graphs_before,
            "unique_graphs_after_steady": graphs_after,
            "unique_graphs": graphs_after,
        }
        mxfp8_active = a.precision.startswith("mxfp8")
        rec["pass"] = bool(
            rec["ddp_type"] == "DistributedDataParallel"
            and rec["static_graph"] is True
            and gb == 0
            and recomp_steady == 0
            and rep27["hyena_blocks_norm1_patched"] == 4
            and rep27["gmoe_shared_swiglu_patched"] == 4
            and (not mxfp8_active or (st27["hyena_norm1_w13_unlocked"] > 0 and st27["shared_swiglu_mxfp8_fwd"] > 0 and st27["shared_swiglu_mxfp8_bwd"] > 0))
            and all(math.isfinite(float(x)) for x in losses)
        )
        print("[g27a] ddp", json.dumps(rec), flush=True)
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
    G.reset_g27a_stats()

    enable_g27 = a.arm.endswith("_g27a")
    max_speed_g26 = a.arm.startswith("full_g26_max_speed")
    tr, G23, cleanup = _build_full_g26_trainer(
        T=int(a.T),
        ga=2,
        precision=a.precision,
        max_speed_g26=max_speed_g26,
        enable_g27a=enable_g27,
        dev=dev,
    )
    try:
        r0 = tr.step(seed=100, timed=False)
        grads0 = {k: v.cpu() for k, v in _grads_by_group(tr.model).items()}

        warm_steps = [tr.step(seed=101 + i, timed=False) for i in range(max(1, int(a.warmup) - 1))]
        graphs_before = _unique_graphs(du)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        G.reset_g27a_stats()

        # Steady-state UNTIMED (`0` BucketTimer hooks!) production steps
        steady = [tr.step(seed=200 + i, timed=False) for i in range(int(a.steps))]
        graphs_after = _unique_graphs(du)
        steady_g27a_stats = G.get_g27a_stats()
        peak_alloc = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        peak_res = round(torch.cuda.max_memory_reserved() / 2**30, 2)
        gb = int(sum(du.counters["graph_break"].values()))

        # 1 warmup `timed=True` step absorbs `BucketTimer`'s module-hook Dynamo recompile AFTER `steady` is captured!
        _ = tr.step(seed=998, timed=True)
        timed_step = tr.step(seed=999, timed=True)
        buckets = G23.bucketize(timed_step["buckets"])

        med = {k: round(statistics.median(s[k] for s in steady), 2) for k in ("total_ms", "fwd_ms", "bwd_ms", "opt_ms")}
        tag = f"{a.arm}_{a.precision}_1024_{a.T}"
        gp = CACHE / f"grads_{tag}.pt"
        torch.save({"grads": grads0}, gp)
        rec = {
            "arm": a.arm,
            "baseline_stack": (
                "full_g26_max_speed (d1075f4: G23A + G23B + G24A1 + G24A2 + G25B1 + G25B2 + G26B + G26C(router_gemm,shared_mxfp8) + G26A)"
                if max_speed_g26
                else "full_g26_lossless (d1075f4: G23B + G24A1 + G24A2 + G25B1 + G25B2 + G26B + G26C(lossless) + G26A)"
            ),
            "precision": a.precision,
            "img": 1024,
            "T": int(a.T),
            "mbs": 2,
            "ga": 2,
            "warmup_steps": int(a.warmup),
            "measured_steps": int(a.steps),
            "median_ms": med,
            "min_total_ms": round(min(s["total_ms"] for s in steady), 2),
            "max_total_ms": round(max(s["total_ms"] for s in steady), 2),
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
            "g27a_stats_steady": steady_g27a_stats,
            "graph_breaks": gb,
            "recompiles_steady": int(graphs_after - graphs_before),
            "unique_graphs_before_steady": graphs_before,
            "unique_graphs_after_steady": graphs_after,
            "unique_graphs": graphs_after,
        }
        print(
            f"[g27a] bench {tag}",
            json.dumps({
                "median_ms": med,
                "steady_total_ms": rec["steady_total_ms"],
                "peak_alloc_GB": peak_alloc,
                "graph_breaks": gb,
                "recompiles_steady": rec["recompiles_steady"],
                "g27a_stats_steady": steady_g27a_stats,
            }),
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
    for key in sorted(k for k in d if k.startswith("bench_") and "_g27a_" in k):
        base_key = key.replace("_g27a_", "_", 1)
        base = d.get(base_key)
        arm = d[key]
        if not isinstance(base, dict):
            continue
        pairs_seen += 1
        ga_ = torch.load(arm["grads_file"], map_location="cpu", weights_only=True)["grads"]
        gb_ = torch.load(base["grads_file"], map_location="cpu", weights_only=True)["grads"]
        assert set(ga_.keys()) == set(gb_.keys()) and len(ga_) > 0, (key, set(ga_) ^ set(gb_))
        cos = G23A.grad_cosines(ga_, gb_)
        dot_ab = 0.0
        na2 = 0.0
        nb2 = 0.0
        for k in sorted(ga_.keys()):
            va = ga_[k].double()
            vb = gb_[k].double()
            dot_ab += float(torch.dot(va, vb))
            na2 += float(torch.dot(va, va))
            nb2 += float(torch.dot(vb, vb))
            del va, vb
        global_cos = float(dot_ab / max((na2 * nb2) ** 0.5, 1e-30))
        min_ge16 = round(min((v for k, v in cos.items() if ga_[k].numel() >= 16), default=1.0), 6)
        del ga_, gb_
        gc.collect()
        b_tot = float(base["median_ms"]["total_ms"])
        g_tot = float(arm["median_ms"]["total_ms"])
        b_bkt = base.get("buckets_ms", {})
        g_bkt = arm.get("buckets_ms", {})

        def _bkt_pair(bname: str) -> list[float]:
            bv = float((b_bkt.get(bname) or {}).get("total_ms", 0.0))
            gv = float((g_bkt.get(bname) or {}).get("total_ms", 0.0))
            return [round(bv, 2), round(gv, 2), round(bv - gv, 2)]

        l0_b = [float(x) for x in base["loss0"]]
        l0_g = [float(x) for x in arm["loss0"]]
        assert len(l0_b) == len(l0_g) and len(l0_b) > 0
        l0_rel = max(abs(x - y) / max(abs(y), 1e-12) for x, y in zip(l0_g, l0_b))
        label = key.replace("bench_", "", 1)
        out[label] = {
            "base_key": base_key.replace("bench_", "", 1),
            "ms_base_full_g26": b_tot,
            "ms_with_g27a": g_tot,
            "saved_ms_per_step": round(b_tot - g_tot, 2),
            "change_pct": round(100.0 * (g_tot / b_tot - 1.0), 2),
            "fwd_ms": [base["median_ms"]["fwd_ms"], arm["median_ms"]["fwd_ms"]],
            "bwd_ms": [base["median_ms"]["bwd_ms"], arm["median_ms"]["bwd_ms"]],
            "opt_ms": [base["median_ms"]["opt_ms"], arm["median_ms"]["opt_ms"]],
            "hyena_bucket_ms": _bkt_pair("2a_hyena_mixer"),
            "gmoe_bucket_ms": _bkt_pair("3_gmoe"),
            "norms_bucket_ms": _bkt_pair("2d_norms"),
            "ranges_non_overlapping": bool(max(arm["steady_total_ms"]) < min(base["steady_total_ms"])),
            "peak_alloc_GB": [base["peak_alloc_GB"], arm["peak_alloc_GB"]],
            "peak_reserved_GB": [base["peak_reserved_GB"], arm["peak_reserved_GB"]],
            "loss0_base": l0_b,
            "loss0_g27a": l0_g,
            "loss0_max_rel_diff": l0_rel,
            "global_grad_cosine": round(global_cos, 6),
            "grad_cosine_min": min(cos.values()) if cos else None,
            "grad_cosine_min_ge16": min_ge16,
            "grad_cosines": {k: round(v, 6) for k, v in cos.items()},
            "g27a_stats_steady": arm.get("g27a_stats_steady", {}),
        }
    out["pilot_ablations"] = G.PILOT_ABLATIONS
    print(json.dumps(out, indent=1), flush=True)
    _write(a.json, "compare", out)

    d = json.loads(Path(a.json).read_text())
    cur = G.files_sha256()
    secs = {k: v for k, v in d.items() if isinstance(v, dict) and k != "summary"}
    stale = sorted(k for k, v in secs.items() if v.get("files_sha256") != cur)
    bench_secs = [v for k, v in secs.items() if k.startswith("bench_")]
    pair_items = [(k, v) for k, v in out.items() if isinstance(v, dict) and "ms_base_full_g26" in v]
    mxfp8_pairs = [(k, v) for k, v in pair_items if "mxfp8" in k]
    bf16_pairs = [(k, v) for k, v in pair_items if "bf16_fp8sdpa" in k]

    mod_mtime = (_LAB / "g27_1024_mxfp8_dualquant_dswiglu_sm103.py").stat().st_mtime
    test_mtime = Path(__file__).resolve().stat().st_mtime
    json_mtime = Path(a.json).stat().st_mtime

    passes = {
        "mtime_order_mod_lt_test_lt_json": bool(mod_mtime < test_mtime < json_mtime),
        "cpu": d.get("cpu", {}).get("fails") == 0,
        "gpu": d.get("gpu", {}).get("result", {}).get("fails") == [],
        "ptxas": bool(d.get("ptxas", {}).get("pass")),
        "ddp_static_graph_smoke": bool(d.get("ddp_static_graph_smoke", {}).get("pass")),
        "bench_pairs_ge_3": pairs_seen >= 3 and len(mxfp8_pairs) >= 2,
        "bench_graph_breaks_0": bool(bench_secs) and all(v.get("graph_breaks") == 0 for v in bench_secs),
        "bench_recompiles_steady_0": bool(bench_secs) and all(v.get("recompiles_steady") == 0 for v in bench_secs),
        "bench_mxfp8_speedups_positive": bool(mxfp8_pairs) and all(v["saved_ms_per_step"] > 0 for _, v in mxfp8_pairs),
        "bench_bf16_no_regression": all(v["saved_ms_per_step"] >= -5.0 for _, v in bf16_pairs),
        "bench_loss0_parity": bool(pair_items) and all(v["loss0_max_rel_diff"] < 5e-3 for _, v in pair_items),
        "bench_grad_cosines_ok": bool(pair_items)
        and all(v["global_grad_cosine"] > (0.95 if "nvfp4" in k else 0.99) for k, v in pair_items),
    }
    summ = {
        "stale_sections": stale,
        "sections": sorted(secs),
        "n_sections": len(secs),
        "mtimes": {"mod": round(mod_mtime, 3), "test": round(test_mtime, 3), "json": round(json_mtime, 3)},
        "checks": passes,
        "pass": bool(not stale and all(passes.values())),
    }
    print("[g27a] summary", json.dumps(summ), flush=True)
    _write(a.json, "summary", summ)
    return 0 if summ["pass"] else 1


# =============================================================================
# 4. CLI Dispatch & Atomic Stamped JSON Section Writer
# =============================================================================


def _write(out_json: str, key: str, rec: dict[str, Any]) -> None:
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
    CACHE.mkdir(parents=True, exist_ok=True)
    lck = CACHE / f".{p.name}.lock"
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
    print(f"{len(names) - fails}/{len(names)} ok", flush=True)
    if out_json:
        _write(out_json, "cpu", {"results": res, "fails": fails, "metrics": RESULTS})
    return 1 if fails else 0


def run_gpu(a: Any) -> int:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    res: dict[str, Any] = {}
    for name, fn in (
        ("dualquant_bit_exact_opcheck_and_2pow31", gpu_dualquant_bit_exact_opcheck_and_2pow31),
        ("hyena_norm1_unlock_and_shared_swiglu_mxfp8", gpu_hyena_norm1_unlock_and_shared_swiglu_mxfp8),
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
        print(f"[g27a] {name} pass={res[name].get('pass')} ({res[name]['sec']} s)", flush=True)
    res["fails"] = [k for k, v in res.items() if isinstance(v, dict) and not v.get("pass")]
    if a.json:
        _write(a.json, "gpu" if not a.only else f"gpu_{a.only.replace(',', '_')}", {"result": res})
    print("[g27a] fails", res["fails"], flush=True)
    return 1 if res["fails"] else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("cpu", "ptxas", "gpu", "ddp", "bench", "compare"))
    ap.add_argument("--json", default=str(DEFAULT_BENCH_JSON))
    ap.add_argument("--save-ptx", default=str(DEFAULT_PTX_DIR))
    ap.add_argument("--only", default="")
    ap.add_argument(
        "--arm",
        default="full_g26_max_speed_g27a",
        choices=("full_g26_max_speed", "full_g26_max_speed_g27a", "full_g26_lossless", "full_g26_lossless_g27a"),
    )
    ap.add_argument("--precision", default="mxfp8_nvfp4mlp_fp8sdpa")
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--steps", type=int, default=9)
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if a.mode == "cpu":
        return run_cpu(a.json)
    if a.mode == "ptxas":
        return run_ptxas(a)
    if a.mode == "gpu":
        return run_gpu(a)
    if a.mode == "ddp":
        return run_ddp(a)
    if a.mode == "bench":
        return run_bench(a)
    return run_compare(a)


if __name__ == "__main__":
    sys.exit(main())
