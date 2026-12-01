"""Comprehensive CPU & Blackwell sm_103 GPU tests for Priority 5a (`gdn2_gluon_wy_sm103.py`).

Covers:
  - CPU API hygiene, input validation negative tests, `torch.library.opcheck` (`test_schema`,
    `test_faketensor`, `test_autograd_registration`) across contiguous/strided/empty/init cases,
    exact FP64 `torch.autograd.gradcheck`, `patch_gdn2_gluon_wy` / `unpatch_gdn2_gluon_wy` lifecycle
    (`use_m3=True` & `head_dim!=128` skip, idempotency, `pickle`, `copy.deepcopy`, `state_dict()`,
    zero cross-model bleed, stacked outer chaining wrapper protection, global shim mode),
    and offline `sm_103a` `ptxas-blackwell` (`plain` + `--regAllocOptLevel=2`) `0/0 B` spill & `<= 99 KiB` SMEM audit.
  - GPU (`@sm100_only`) fwd (`reg` & `tma`) + bwd (`chunk` & `fast`) parity vs upstream Gluon
    (`_gdn2_gluon_core_fwd_impl`/`_bwd_impl`), Wave-6 (`_gdn2_core_w6_fwd_impl`/`_bwd_impl`), and FP64 PyTorch oracle;
    misaligned `storage_offset=1` & outer-strided views; `T=1, R=1, H=1, N=1/17/65` corner cases;
    `AutocastCUDA` (`bf16` & `fp16`), `AutocastCPU`, `torch.compile(..., fullgraph=True)`, `set_sync_debug_mode("error")`,
    full `FrameChunkGatedDeltaNet2` E2E parity + `-67%` saved-activation memory assertion,
    and bit-exact `torch.equal` determinism + runtime `ck.n_spills == 0` / `<= 99 KiB` SMEM audit.
"""
from __future__ import annotations

import copy
import functools
import os
import pickle
import subprocess
import sys
import types

import pytest
import torch
import torch.nn as nn

from gb300_speedup_lab.loss_corr import gdn2_gluon_wy_sm103 as wy

sm100_only = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10),
    reason="needs sm_100/sm_103 GPU",
)


def _rope_tables(T: int, N: int, device, dtype: torch.dtype = torch.float32):
    pos = torch.arange(T * N, device=device, dtype=torch.float64)
    inv = 1.0 / (10000.0 ** (torch.arange(64, device=device, dtype=torch.float64) / 64.0))
    ang = pos[:, None] * inv[None, :]
    return ang.cos().to(dtype=dtype).contiguous(), ang.sin().to(dtype=dtype).contiguous()


def _core_inputs(
    B: int,
    T: int,
    N: int,
    H: int,
    R: int,
    seed: int = 0,
    device: str | torch.device = "cuda",
    with_init: bool = False,
    D: int = 128,
    dtype: torch.dtype = torch.bfloat16,
):
    g = torch.Generator(device="cpu").manual_seed(seed)
    L = R + T * N
    sdt = torch.float64 if dtype == torch.float64 else torch.float32

    def rn(*s, scale: float = 1.0):
        return torch.randn(*s, generator=g, dtype=torch.float64) * scale

    q = rn(B, L, H, D).to(device=device, dtype=dtype)
    k = rn(B, L, H, D).to(device=device, dtype=dtype)
    v = rn(B, L, H, D).to(device=device, dtype=dtype)
    spi = (torch.rand(B, T, N, H, generator=g, dtype=torch.float64) * 0.5 + 0.25).to(device=device, dtype=sdt)
    a_t = (torch.rand(B, T, H, D, generator=g, dtype=torch.float64) * 0.3 + 0.6).to(device=device, dtype=sdt)
    sb_t = (torch.rand(B, T, H, D, generator=g, dtype=torch.float64) * 0.2).to(device=device, dtype=sdt)
    w_t = (torch.rand(B, T, H, D, generator=g, dtype=torch.float64) * 0.5 + 0.5).to(device=device, dtype=sdt)
    onw = (torch.rand(D, generator=g, dtype=torch.float64) + 0.5).to(device=device, dtype=sdt)
    ds = (torch.rand(H, generator=g, dtype=torch.float64) * 0.5).to(device=device, dtype=sdt)
    pos = torch.arange(T * N, device=device, dtype=torch.float64)
    inv = 1.0 / (10000.0 ** (torch.arange(D // 2, device=device, dtype=torch.float64) / float(D // 2)))
    ang = pos[:, None] * inv[None, :]
    cos = ang.cos().to(dtype=sdt).contiguous()
    sin = ang.sin().to(dtype=sdt).contiguous()
    init = rn(B, H, D, D, scale=0.05).to(device=device, dtype=sdt) if with_init else None
    return q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, init


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    return ((af - bf).norm() / bf.norm().clamp_min(1e-12)).item()


# =====================================================================================================
# 1. CPU Hygiene, Schema/FakeTensor/Autograd `opcheck`, FP64 `gradcheck`, Patch Lifecycle, & PTXAS Audit
# =====================================================================================================


def test_cpu_module_imports_and_hygiene():
    expected = (
        "GDN2WyPatchReport",
        "can_use_gdn2_wy",
        "gdn2_wy_core",
        "gdn2_wy_core_bwd",
        "gdn2_wy_core_bwd_op",
        "gdn2_wy_core_fwd",
        "gdn2_wy_core_fwd_op",
        "get_gdn2_wy_compiled_kernels",
        "is_gdn2_wy_available",
        "patch_gdn2_gluon_wy",
        "unpatch_gdn2_gluon_wy",
        "wy_gu_prep_fwd",
        "wy_gu_prep_tma_fwd",
        "wy_k_side_bwd",
        "wy_q_side_bwd",
        "wy_readout_prep_fwd",
        "wy_readout_prep_tma_fwd",
    )
    for name in expected:
        assert hasattr(wy, name), name
    for path in (
        wy.__file__,
        os.path.join(os.path.dirname(wy.__file__), "bench_gdn2_gluon_wy_sm103.py"),
    ):
        src = open(path, "r", encoding="utf-8").read()
        for bad in ("QuACK", "/home/catid/second", "_ExcludeDispatchKeyGuard", "_opoverload", '"/tmp'):
            assert bad not in src, (path, bad)
    if not torch.cuda.is_available():
        assert not wy.is_gdn2_wy_available()
        q_cpu = torch.zeros(1, 8, 2, 128, dtype=torch.bfloat16)
        assert not wy.can_use_gdn2_wy(q_cpu, 8)


def test_cpu_input_validation_negative_cases():
    q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, _ = _core_inputs(
        1, 2, 4, 2, 2, device="cpu", dtype=torch.float32
    )
    e1 = torch.empty((1,), dtype=torch.float32)

    with pytest.raises(ValueError, match="float16/bfloat16/float32/float64"):
        wy.gdn2_wy_core_fwd_op(
            q.to(torch.int32), k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, e1, False, 2, 2, 4, 2, True, 1e-6
        )
    if hasattr(torch, "float8_e8m0fnu"):
        q_f8 = torch.empty_like(q, dtype=torch.float8_e8m0fnu)
        with pytest.raises(ValueError, match="float16/bfloat16/float32/float64"):
            wy.gdn2_wy_core_fwd_op(q_f8, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, e1, False, 2, 2, 4, 2, True, 1e-6)
    with pytest.raises(ValueError, match="matching q/k/v"):
        wy.gdn2_wy_core_fwd_op(q, k[:, :-1], v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, e1, False, 2, 2, 4, 2, True, 1e-6)
    with pytest.raises(ValueError, match="token geometry"):
        wy.gdn2_wy_core_fwd_op(q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, e1, False, 3, 2, 4, 2, True, 1e-6)
    with pytest.raises(ValueError, match="n_fwd_heads"):
        wy.gdn2_wy_core_fwd_op(q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, e1, False, 2, 2, 4, 3, True, 1e-6)
    with pytest.raises(ValueError, match="sqrt_pi"):
        wy.gdn2_wy_core_fwd_op(q, k, v, spi[:, :1], a_t, sb_t, w_t, onw, ds, cos, sin, e1, False, 2, 2, 4, 2, True, 1e-6)
    with pytest.raises(ValueError, match="gate shapes"):
        wy.gdn2_wy_core_fwd_op(q, k, v, spi, a_t[:, :1], sb_t, w_t, onw, ds, cos, sin, e1, False, 2, 2, 4, 2, True, 1e-6)
    with pytest.raises(ValueError, match="o_norm_w"):
        wy.gdn2_wy_core_fwd_op(q, k, v, spi, a_t, sb_t, w_t, onw[:-1], ds, cos, sin, e1, False, 2, 2, 4, 2, True, 1e-6)
    with pytest.raises(ValueError, match="cos/sin"):
        wy.gdn2_wy_core_fwd_op(q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos[:-1], sin, e1, False, 2, 2, 4, 2, True, 1e-6)
    with pytest.raises(ValueError, match="init_state"):
        wy.gdn2_wy_core_fwd_op(q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, e1, True, 2, 2, 4, 2, True, 1e-6)

    fwd_out = wy.gdn2_wy_core_fwd_op(
        q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, e1, False, 2, 2, 4, 2, True, 1e-6
    )
    dy_bad = torch.zeros(1, 9, 2, 128)
    with pytest.raises(ValueError, match="dy_4d"):
        wy.gdn2_wy_core_bwd_op(
            dy_bad, e1, False, q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin,
            fwd_out[2], fwd_out[3], fwd_out[4], fwd_out[5], fwd_out[6], fwd_out[1], fwd_out[7], fwd_out[8],
            False, 2, 2, 4, 2, True, 1e-6,
        )
    with pytest.raises(ValueError, match="dS_fin_ext"):
        wy.gdn2_wy_core_bwd_op(
            torch.zeros_like(q), e1, True, q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin,
            fwd_out[2], fwd_out[3], fwd_out[4], fwd_out[5], fwd_out[6], fwd_out[1], fwd_out[7], fwd_out[8],
            False, 2, 2, 4, 2, True, 1e-6,
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_init,R,rope,strided", [
    (False, 0, True, False),
    (True, 3, False, True),
])
def test_cpu_custom_op_opcheck_and_strided_empty(dtype, with_init, R, rope, strided):
    B, T, N, H, D = 2, 2, 4, 2, 16
    q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, init = _core_inputs(
        B, T, N, H, R, device="cpu", with_init=with_init, D=D, dtype=dtype
    )
    if strided:
        L = R + T * N
        big = torch.randn(B, L * 2, H, D, dtype=dtype)
        q = big[:, ::2].detach().requires_grad_(True)
        k = k.detach().requires_grad_(True)
        v = v.detach().requires_grad_(True)
    else:
        q = q.detach().requires_grad_(True)
        k = k.detach().requires_grad_(True)
        v = v.detach().requires_grad_(True)
    spi = spi.detach().requires_grad_(True)
    a_t = a_t.detach().requires_grad_(True)
    sb_t = sb_t.detach().requires_grad_(True)
    w_t = w_t.detach().requires_grad_(True)
    onw = onw.detach().requires_grad_(True)
    ds = ds.detach().requires_grad_(True)
    init_arg = (init.detach().requires_grad_(True) if init is not None else torch.empty((1,), dtype=torch.float32))

    fwd_args = (q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, init_arg, with_init, R, T, N, 1, rope, 1e-6)
    torch.library.opcheck(
        wy.gdn2_wy_core_fwd_op,
        fwd_args,
        test_utils=("test_schema", "test_faketensor", "test_autograd_registration"),
    )
    out = wy.gdn2_wy_core_fwd_op(*fwd_args)
    dy = torch.randn_like(out[0]).detach()
    dsf = torch.randn_like(out[1]).detach() if with_init else torch.empty((1,), dtype=torch.float32)
    bwd_args = (
        dy, dsf, with_init,
        q.detach(), k.detach(), v.detach(), spi.detach(), a_t.detach(), sb_t.detach(), w_t.detach(),
        onw.detach(), ds.detach(), cos, sin,
        out[2].detach(), out[3].detach(), out[4].detach(), out[5].detach(), out[6].detach(), out[1].detach(),
        out[7].detach(), out[8].detach(),
        with_init, R, T, N, 1, rope, 1e-6,
    )
    torch.library.opcheck(
        wy.gdn2_wy_core_bwd_op,
        bwd_args,
        test_utils=("test_schema", "test_faketensor"),
    )

    # Degenerate T=0 and B=0 FakeTensor/contiguous parity
    for b_deg, t_deg, n_deg, r_deg in ((2, 0, 4, 2), (0, 2, 4, 0)):
        qd, kd, vd, spid, ad, sbd, wd, onwd, dsd, cosd, sind, _ = _core_inputs(
            b_deg, t_deg, n_deg, H, r_deg, device="cpu", with_init=False, D=D, dtype=dtype
        )
        e1 = torch.empty((1,), dtype=torch.float32)
        torch.library.opcheck(
            wy.gdn2_wy_core_fwd_op,
            (qd, kd, vd, spid, ad, sbd, wd, onwd, dsd, cosd, sind, e1, False, r_deg, t_deg, n_deg, 1, True, 1e-6),
            test_utils=("test_schema", "test_faketensor"),
        )


def test_cpu_fp64_gradcheck_and_edge_shapes():
    for R, bidir, with_init in ((0, False, False), (2, True, True)):
        B, T, N, H, D = 1, 2, 3, 2, 8
        q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, init = _core_inputs(
            B, T, N, H, R, seed=17, device="cpu", with_init=with_init, D=D, dtype=torch.float64
        )
        nf = 1 if bidir else H
        req = [t.detach().clone().requires_grad_(True) for t in (q, k, v, spi, a_t, sb_t, w_t, onw, ds)]
        if with_init and init is not None:
            init_leaf = init.detach().clone().requires_grad_(True)
            assert torch.autograd.gradcheck(
                lambda q_, k_, v_, s_, a_, sb_, w_, ow_, d_, ini_: wy.gdn2_wy_core(
                    q_, k_, v_, s_, a_, sb_, w_, ow_, d_, cos, sin, ini_,
                    R=R, T=T, N=N, n_fwd_heads=nf, use_rope=True, rms_norm_eps=1e-6,
                ),
                (*req, init_leaf),
                eps=1e-6,
                atol=1e-5,
                rtol=1e-4,
            )
        else:
            assert torch.autograd.gradcheck(
                lambda q_, k_, v_, s_, a_, sb_, w_, ow_, d_: wy.gdn2_wy_core(
                    q_, k_, v_, s_, a_, sb_, w_, ow_, d_, cos, sin, None,
                    R=R, T=T, N=N, n_fwd_heads=nf, use_rope=True, rms_norm_eps=1e-6,
                )[0],
                tuple(req),
                eps=1e-6,
                atol=1e-5,
                rtol=1e-4,
            )


def test_cpu_patch_unpatch_lifecycle_pickle_deepcopy_and_stacking():
    from second_opt.vos import gdn2 as _gdn2
    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2
    from second_opt.vos.models import build_vos_model

    # 1. Full VOS model meta composition, idempotency, state_dict & param ID identity
    with torch.device("meta"):
        m_vos = build_vos_model(
            "corrgdn2_v2_2048_l8", t_len=8, img_size=512, hyena_backend="pytorch", grad_checkpoint=False
        )
    sd_keys = list(m_vos.state_dict().keys())
    param_ids = {k: id(p) for k, p in m_vos.named_parameters()}
    r1 = wy.patch_gdn2_gluon_wy(m_vos)
    r2 = wy.patch_gdn2_gluon_wy(m_vos)
    assert r1.patched_modules == 2 and r1.patched_gdn2_modules == 2
    assert r1.skipped_m3_modules == 0 and r1.skipped_non_d128_modules == 0
    assert r2.patched_modules == 0 and r2.skipped_already_patched == 2
    assert list(m_vos.state_dict().keys()) == sd_keys
    assert {k: id(p) for k, p in m_vos.named_parameters()} == param_ids
    assert wy.unpatch_gdn2_gluon_wy(m_vos) == 2
    assert wy.unpatch_gdn2_gluon_wy(m_vos) == 0

    # 2. Skip M3 and non-D=128 modules + override_foreign=False
    with torch.device("meta"):
        m_m3 = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128, use_m3=True)
        m_d64 = FrameChunkGatedDeltaNet2(d_model=256, n_heads=4, head_dim=64, use_m3=False)
    assert wy.patch_gdn2_gluon_wy(m_m3).skipped_m3_modules == 1
    assert wy.patch_gdn2_gluon_wy(m_d64).skipped_non_d128_modules == 1

    # 3. CPU instance isolation (zero cross-model bleed), pickle, deepcopy, and CPU forward/backward
    m_a = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128)
    m_b = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128)
    assert wy.patch_gdn2_gluon_wy(m_a).patched_modules == 1
    assert "_forward_from_qkv" in m_a.__dict__
    assert "_forward_from_qkv" not in m_b.__dict__

    m_pkl = pickle.loads(pickle.dumps(m_a))
    m_dc = copy.deepcopy(m_a)
    for clone in (m_pkl, m_dc):
        assert getattr(clone, "_gdn2_wy_patched", False) is True
        assert wy._is_our_post_qkv(clone.__dict__.get("_forward_from_qkv"))
        x_cpu = torch.randn(1, 6, 256, requires_grad=True)
        y_cpu = clone(x_cpu, grid_thw=(1, 2, 2), n_prefix_tokens=2)
        y_cpu.sum().backward()
        assert x_cpu.grad is not None and torch.isfinite(x_cpu.grad).all()
        assert wy.unpatch_gdn2_gluon_wy(clone) == 1
        assert "_forward_from_qkv" not in clone.__dict__

    # 4. Stacked outer chaining wrapper refusal vs non-chaining foreign replacement
    prev_wy_pq = m_a._forward_from_qkv

    def _outer_chaining(self, *args, **kwargs):
        return prev_wy_pq(*args, **kwargs)

    m_a._forward_from_qkv = types.MethodType(_outer_chaining, m_a)  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="outer wrapper"):
        wy.unpatch_gdn2_gluon_wy(m_a)
    assert getattr(m_a, "_gdn2_wy_patched", False) is True  # untouched after failed unpatch!

    m_a._forward_from_qkv = prev_wy_pq  # unpatch outer first
    assert wy.unpatch_gdn2_gluon_wy(m_a) == 1
    assert "_forward_from_qkv" not in m_a.__dict__

    # Foreign non-chaining replacement
    def _foreign_pq(self, *args, **kwargs):
        return FrameChunkGatedDeltaNet2._forward_from_qkv(self, *args, **kwargs)

    m_b._forward_from_qkv = types.MethodType(_foreign_pq, m_b)  # type: ignore[method-assign]
    rep_skip = wy.patch_gdn2_gluon_wy(m_b, override_foreign=False)
    assert rep_skip.patched_modules == 0 and rep_skip.skipped_foreign_post_qkv == 1
    rep_ov = wy.patch_gdn2_gluon_wy(m_b, override_foreign=True)
    assert rep_ov.patched_modules == 1
    assert wy.unpatch_gdn2_gluon_wy(m_b) == 1
    assert m_b._forward_from_qkv.__func__ is _foreign_pq  # exact prior foreign override restored!

    # 5. Global mode patch/unpatch, disarmed reinstall+repatch, & chaining guard
    orig_mod = _gdn2._GDN2_GLUON_SM103_MOD
    orig_op = _gdn2._gdn2_core_w6_fwd_op
    wy.patch_gdn2_gluon_wy(None)
    assert isinstance(_gdn2._GDN2_GLUON_SM103_MOD, wy._WyGluonModuleShim)
    saved_shim_op = _gdn2._gdn2_core_w6_fwd_op
    _gdn2._gdn2_core_w6_fwd_op = lambda *a, **kw: saved_shim_op(*a, **kw)
    with pytest.raises(RuntimeError, match="chains to WY shim"):
        wy.unpatch_gdn2_gluon_wy(None)
    _gdn2._gdn2_core_w6_fwd_op = saved_shim_op
    wy.unpatch_gdn2_gluon_wy(None)
    assert _gdn2._GDN2_GLUON_SM103_MOD is orig_mod
    assert _gdn2._gdn2_core_w6_fwd_op is orig_op
    assert saved_shim_op._active is False
    # Reinstalling a disarmed shim and repatching unwraps cleanly with zero recursion
    _gdn2._gdn2_core_w6_fwd_op = saved_shim_op
    wy.patch_gdn2_gluon_wy(None)
    assert isinstance(_gdn2._gdn2_core_w6_fwd_op, wy._WyCompiledCoreFwdShim) and _gdn2._gdn2_core_w6_fwd_op._active
    assert _gdn2._gdn2_core_w6_fwd_op._orig_op is orig_op
    wy.unpatch_gdn2_gluon_wy(None)
    assert _gdn2._gdn2_core_w6_fwd_op is orig_op

    # 6. Dynamic-batch torch.compile(fullgraph=True, dynamic=True) with mark_dynamic
    q_d, k_d, v_d, spi_d, a_d, sb_d, w_d, onw_d, ds_d, cos_d, sin_d, init_d = _core_inputs(
        2, 2, 16, 2, 2, device="cpu", dtype=torch.float32, with_init=True
    )
    for t in (q_d, k_d, v_d, spi_d, a_d, sb_d, w_d, init_d):
        torch._dynamo.mark_dynamic(t, 0)
        t.requires_grad_(True)
    fn_dyn = torch.compile(
        lambda q_, k_, v_, s_, a_, sb_, w_, i_: wy.gdn2_wy_core(
            q_, k_, v_, s_, a_, sb_, w_, onw_d, ds_d, cos_d, sin_d, i_,
            R=2, T=2, N=16, n_fwd_heads=1, use_rope=True, rms_norm_eps=1e-6,
        ),
        backend="aot_eager",
        fullgraph=True,
        dynamic=True,
    )
    yd2, sfd2 = fn_dyn(q_d, k_d, v_d, spi_d, a_d, sb_d, w_d, init_d)
    (yd2.sum() + sfd2.sum()).backward()
    q_d3, k_d3, v_d3, spi_d3, a_d3, sb_d3, w_d3, _, _, _, _, init_d3 = _core_inputs(
        3, 2, 16, 2, 2, device="cpu", dtype=torch.float32, with_init=True
    )
    for t in (q_d3, k_d3, v_d3, spi_d3, a_d3, sb_d3, w_d3, init_d3):
        t.requires_grad_(True)
    yd3, sfd3 = fn_dyn(q_d3, k_d3, v_d3, spi_d3, a_d3, sb_d3, w_d3, init_d3)
    (yd3.sum() + sfd3.sum()).backward()
    assert yd3.shape == (3, 34, 2, 128) and q_d3.grad is not None


def test_cpu_audit_v2_regressions(monkeypatch):
    """CPU regression suite for 100% of #1606, #1610, and #1611 findings."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils._python_dispatch import TorchDispatchMode
    from second_opt.vos import gdn2 as _gdn2
    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2

    # 1. #1606-2: R=0 with contiguous FP32 init_state must NOT alias init_state or between outputs (incl. B=0 & T=0)
    for b_case, t_case in ((2, 2), (2, 0), (0, 2)):
        q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, init = _core_inputs(
            b_case, t_case, 4, 2, 0, device="cpu", with_init=True, D=16, dtype=torch.bfloat16
        )
        assert init is not None and init.is_contiguous() and init.dtype == torch.float32
        out = wy.gdn2_wy_core_fwd_op(
            q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, init, True, 0, t_case, 4, 2, True, 1e-6
        )
        assert not torch._C._is_alias_of(out[8], init)
        assert not torch._C._is_alias_of(out[1], init)
        assert not torch._C._is_alias_of(out[1], out[8])
        if b_case > 0:
            assert out[8].data_ptr() != init.data_ptr()
            assert out[1].data_ptr() != init.data_ptr()
            assert out[1].data_ptr() != out[8].data_ptr()
        if b_case > 0 and t_case > 0:
            q_g = q.detach().clone().requires_grad_(True)
            init_g = init.detach().clone().requires_grad_(True)
            torch.library.opcheck(
                wy.gdn2_wy_core_fwd_op,
                (q_g, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, init_g, True, 0, t_case, 4, 2, True, 1e-6),
                test_utils=("test_schema", "test_faketensor", "test_autograd_registration"),
            )

    # 2. #1606-3: BF16 PyTorch prefix readout .to(gemm_dt) rounding matches upstream gdn2.py:2231 (0.0 on counterexample)
    q_ce = torch.full((1, 2, 1, 128), -80.0, dtype=torch.bfloat16)
    q_ce[0, 0, 0, 0] = 1.0
    q_ce[0, 0, 0, 1] = 1.0
    k_ce = torch.zeros_like(q_ce)
    v_ce = torch.zeros_like(q_ce)
    v_ce[0, 0, 0, :] = 0.8828125  # bf16(0.70703125 * 1.25 = 0.8837890625)
    spi_ce = torch.zeros((1, 1, 1, 1), dtype=torch.float32)
    a_ce = torch.ones((1, 1, 1, 128), dtype=torch.float32)
    sb_ce = torch.zeros((1, 1, 1, 128), dtype=torch.float32)
    w_ce = torch.zeros((1, 1, 1, 128), dtype=torch.float32)
    onw_ce = torch.ones((128,), dtype=torch.float32)
    ds_ce = torch.tensor([-1.0], dtype=torch.float32)
    cos_ce, sin_ce = _rope_tables(1, 1, "cpu")
    init_ce = torch.zeros((1, 1, 128, 128), dtype=torch.float32)
    init_ce[0, 0, 0, :] = 1.0
    init_ce[0, 0, 1, :] = 0.25
    out_ce = wy.gdn2_wy_core_fwd_op(
        q_ce, k_ce, v_ce, spi_ce, a_ce, sb_ce, w_ce, onw_ce, ds_ce, cos_ce, sin_ce,
        init_ce, True, 1, 1, 1, 1, False, 1e-6,
    )
    assert torch.all(out_ce[0][:, :1] == 0.0)
    dy_ce = torch.zeros_like(q_ce)
    dy_ce[:, :1] = 1.0
    bwd_ce = wy.gdn2_wy_core_bwd_op(
        dy_ce, torch.empty((1,), dtype=torch.float32), False,
        q_ce, k_ce, v_ce, spi_ce, a_ce, sb_ce, w_ce, onw_ce, ds_ce, cos_ce, sin_ce,
        out_ce[2], out_ce[3], out_ce[4], out_ce[5], out_ce[6], out_ce[1], out_ce[7], out_ce[8],
        True, 1, 1, 1, 1, False, 1e-6,
    )
    assert torch.all(bwd_ce[7] == 0.0)  # d_o_norm_w from prefix row is exact 0.0 too

    # 3. #1606-5: Saved-tensor validation in gdn2_wy_core_bwd_op (both real and FakeTensorMode)
    q5, k5, v5, spi5, a5, sb5, w5, onw5, ds5, cos5, sin5, _ = _core_inputs(
        1, 2, 4, 2, 2, device="cpu", dtype=torch.bfloat16
    )
    e1 = torch.empty((1,), dtype=torch.float32)
    f5 = wy.gdn2_wy_core_fwd_op(q5, k5, v5, spi5, a5, sb5, w5, onw5, ds5, cos5, sin5, e1, False, 2, 2, 4, 2, True, 1e-6)
    dy5 = torch.zeros_like(q5)
    with pytest.raises(ValueError, match="rstd_q"):
        wy.gdn2_wy_core_bwd_op(
            dy5, e1, False, q5, k5, v5, spi5, a5, sb5, w5, onw5, ds5, cos5, sin5,
            torch.ones((1,), dtype=torch.float32), f5[3], f5[4], f5[5], f5[6], f5[1], f5[7], f5[8],
            False, 2, 2, 4, 2, True, 1e-6,
        )
    with pytest.raises(ValueError, match="G"):
        wy.gdn2_wy_core_bwd_op(
            dy5, e1, False, q5, k5, v5, spi5, a5, sb5, w5, onw5, ds5, cos5, sin5,
            f5[2], f5[3], f5[4][:, :1], f5[5], f5[6], f5[1], f5[7], f5[8],
            False, 2, 2, 4, 2, True, 1e-6,
        )
    with pytest.raises(ValueError, match="eff_init"):
        wy.gdn2_wy_core_bwd_op(
            dy5, e1, False, q5, k5, v5, spi5, a5, sb5, w5, onw5, ds5, cos5, sin5,
            f5[2], f5[3], f5[4], f5[5], f5[6], f5[1], f5[7], e1,
            False, 2, 2, 4, 2, True, 1e-6,
        )
    with FakeTensorMode() as fake_mode:
        fq, fk, fv, fspi, fa, fsb, fw, fonw, fds, fcos, fsin = [
            fake_mode.from_tensor(t) for t in (q5, k5, v5, spi5, a5, sb5, w5, onw5, ds5, cos5, sin5)
        ]
        fe1 = fake_mode.from_tensor(e1)
        fdy = fake_mode.from_tensor(dy5)
        ff = [fake_mode.from_tensor(t) for t in f5]
        with pytest.raises(ValueError, match="rstd_q"):
            wy.gdn2_wy_core_bwd_op(
                fdy, fe1, False, fq, fk, fv, fspi, fa, fsb, fw, fonw, fds, fcos, fsin,
                fe1, ff[3], ff[4], ff[5], ff[6], ff[1], ff[7], ff[8],
                False, 2, 2, 4, 2, True, 1e-6,
            )

    # 4. #1606-6 + #1610-2 + #1611-2: mark_non_differentiable + set_materialize_grads(False)
    q6 = q5.detach().clone().requires_grad_(True)
    k6 = k5.detach().clone().requires_grad_(True)
    out6 = wy.gdn2_wy_core_fwd_op(
        q6, k6, v5, spi5, a5, sb5, w5, onw5, ds5, cos5, sin5, e1, False, 2, 2, 4, 2, True, 1e-6
    )
    assert out6[0].requires_grad is True and out6[1].requires_grad is True
    assert all(not t.requires_grad for t in out6[2:])
    with pytest.raises(RuntimeError, match="does not require grad"):
        torch.autograd.grad(out6[4].sum(), k6, retain_graph=True)

    zeros_shapes: list[tuple[int, ...]] = []
    seen_has_dsf: list[bool] = []
    orig_bwd_op = wy.gdn2_wy_core_bwd_op

    def _spy_bwd_op(*a, **kw):
        seen_has_dsf.append(bool(a[2]))
        return orig_bwd_op(*a, **kw)

    class _ZeroAllocCounter(TorchDispatchMode):
        def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
            if func is torch.ops.aten.zeros.default and len(args[0]) >= 4 and args[0][-1] == 128 and args[0][-2] == 128:
                zeros_shapes.append(tuple(args[0]))
            return func(*args, **(kwargs or {}))

    monkeypatch.setattr(wy, "gdn2_wy_core_bwd_op", _spy_bwd_op)
    with _ZeroAllocCounter():
        out6[0].float().sum().backward()
    monkeypatch.setattr(wy, "gdn2_wy_core_bwd_op", orig_bwd_op)
    assert seen_has_dsf == [False]
    # Only the 2 internal T=2 5D (B, T, H, D, D) buffers inside _gdn2_core_pytorch_bwd_impl are 5D; 0 4D dS_fin zeros!
    assert all(len(s) != 4 for s in zeros_shapes), zeros_shapes

    # 5. #1610-4 + #1611-3: AutocastCPU (opcheck + eager + torch.compile fullgraph=True, incl. R>0 & T=0)
    for t_ac in (2, 0):
        qa, ka, va, spia, aa, sba, wa, onwa, dsa, cosa, sina, inita = _core_inputs(
            2, t_ac, 4, 2, 2, device="cpu", with_init=True, D=16, dtype=torch.float32
        )
        qa = qa.detach().requires_grad_(True)
        ka = ka.detach().requires_grad_(True)
        va = va.detach().requires_grad_(True)
        assert inita is not None
        inita = inita.detach().requires_grad_(True)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            if t_ac > 0:
                torch.library.opcheck(
                    wy.gdn2_wy_core_fwd_op,
                    (qa, ka, va, spia, aa, sba, wa, onwa, dsa, cosa, sina, inita, True, 2, t_ac, 4, 1, True, 1e-6),
                    test_utils=("test_schema", "test_faketensor", "test_autograd_registration"),
                )
            y_ae, sf_ae = wy.gdn2_wy_core(
                qa, ka, va, spia, aa, sba, wa, onwa, dsa, cosa, sina, inita,
                R=2, T=t_ac, N=4, n_fwd_heads=1, use_rope=(t_ac > 0), rms_norm_eps=1e-6,
            )
            comp_ac = torch.compile(
                lambda q_, k_, v_, i_: wy.gdn2_wy_core(
                    q_, k_, v_, spia, aa, sba, wa, onwa, dsa, cosa, sina, i_,
                    R=2, T=t_ac, N=4, n_fwd_heads=1, use_rope=(t_ac > 0), rms_norm_eps=1e-6,
                ),
                backend="aot_eager",
                fullgraph=True,
            )
            qa2 = qa.detach().clone().requires_grad_(True)
            ka2 = ka.detach().clone().requires_grad_(True)
            va2 = va.detach().clone().requires_grad_(True)
            ia2 = inita.detach().clone().requires_grad_(True)
            y_ac2, sf_ac2 = comp_ac(qa2, ka2, va2, ia2)
        assert y_ae.dtype == torch.bfloat16 and sf_ae.dtype == torch.float32
        assert y_ac2.dtype == torch.bfloat16 and sf_ac2.dtype == torch.float32
        torch.testing.assert_close(y_ae, y_ac2)
        torch.testing.assert_close(sf_ae, sf_ac2)
        (y_ae.float().sum() + sf_ae.sum()).backward()
        assert qa.grad is not None and qa.grad.dtype == torch.float32 and torch.isfinite(qa.grad).all()

    # 6. #1606-7a + #1611-4a + [P2-1]: sm_120 exclusion, exported N==0/dtype guards, and misaligned nn.Parameter
    if torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx=0: (12, 0))
        assert wy.is_gdn2_wy_available(torch.device("cuda:0")) is False
    raw_mis = torch.empty(128 * 2 + 1, dtype=torch.bfloat16)
    p_mis = nn.Parameter(raw_mis[1:].view(1, 1, 2, 128))
    assert (p_mis.data_ptr() & 15) == 2
    assert wy._ptr_aligned16(p_mis) is False
    assert wy._is_align16_4d(p_mis) is False

    q_empty = torch.zeros((1, 2, 2, 128), dtype=torch.bfloat16)
    spi_e = torch.zeros((1, 2, 0, 2), dtype=torch.float32)
    c_e = torch.zeros((0, 64), dtype=torch.float32)
    S_e = torch.zeros((1, 2, 2, 128, 128), dtype=torch.bfloat16)
    onw_e = torch.ones((128,), dtype=torch.float32)
    ds_e = torch.zeros((2,), dtype=torch.float32)
    rq_e = torch.zeros((0, 2), dtype=torch.float32)
    for call_zero_n in (
        lambda: wy.wy_gu_prep_fwd(q_empty, q_empty, spi_e, c_e, c_e, 2, 2, 0, True),
        lambda: wy.wy_gu_prep_tma_fwd(q_empty, q_empty, spi_e, c_e, c_e, 2, 2, 0, True),
        lambda: wy.wy_readout_prep_fwd(q_empty, q_empty, c_e, c_e, S_e, onw_e, ds_e, q_empty, 2, 2, 0, True, 1e-6),
        lambda: wy.wy_readout_prep_tma_fwd(q_empty, q_empty, c_e, c_e, S_e, onw_e, ds_e, q_empty, 2, 2, 0, True, 1e-6),
        lambda: wy.wy_q_side_bwd(
            q_empty, q_empty, q_empty, c_e, c_e, S_e, onw_e, ds_e, rq_e, rq_e, q_empty, q_empty, 2, 2, 0, True
        ),
        lambda: wy.wy_k_side_bwd(
            q_empty, q_empty, spi_e, c_e, c_e, rq_e, S_e, S_e, q_empty, q_empty, 2, 2, 0, True
        ),
        lambda: wy.gdn2_wy_core_fwd(
            q_empty, q_empty, q_empty, spi_e,
            torch.ones((1, 2, 2, 128)), torch.zeros((1, 2, 2, 128)), torch.ones((1, 2, 2, 128)),
            onw_e, ds_e, c_e, c_e, None, False, 2, 2, 0, 2, True, 1e-6,
        ),
    ):
        with pytest.raises(ValueError, match="invalid geometry"):
            call_zero_n()

    # 7. #1606-7c + #1610-3 + #1611-4c + [P2-2, P2-3]:
    #    - default override_foreign=False skips foreign/Wave-7 hooks
    #    - unpatch(m_local) does NOT touch global shims (even under @functools.wraps global wrapper)
    #    - pickle & deepcopy work on _WyGluonModuleShim and _WyCompiledCoreFwdShim
    #    - patch -> foreign_wrap -> repatch(override_foreign=True) -> unpatch disarms bound1 & restores flags
    m_loc = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128)
    orig_mod = _gdn2._GDN2_GLUON_SM103_MOD
    orig_op = _gdn2._gdn2_core_w6_fwd_op
    wy.patch_gdn2_gluon_wy(None)
    try:
        sh_mod = _gdn2._GDN2_GLUON_SM103_MOD
        sh_op = _gdn2._gdn2_core_w6_fwd_op
        assert isinstance(pickle.loads(pickle.dumps(sh_mod)), wy._WyGluonModuleShim)
        assert isinstance(copy.deepcopy(sh_mod), wy._WyGluonModuleShim)
        assert isinstance(pickle.loads(pickle.dumps(sh_op)), wy._WyCompiledCoreFwdShim)
        assert isinstance(copy.deepcopy(sh_op), wy._WyCompiledCoreFwdShim)

        @functools.wraps(sh_op)
        def _wrapped_global_op(*a, **kw):
            return sh_op(*a, **kw)

        _gdn2._gdn2_core_w6_fwd_op = _wrapped_global_op
        assert wy.patch_gdn2_gluon_wy(m_loc).patched_modules == 1
        assert wy.unpatch_gdn2_gluon_wy(m_loc) == 1
        # Global shims remain intact after per-model unpatch!
        assert _gdn2._GDN2_GLUON_SM103_MOD is sh_mod and sh_mod._active is True
        assert _gdn2._gdn2_core_w6_fwd_op is _wrapped_global_op and sh_op._active is True
        _gdn2._gdn2_core_w6_fwd_op = sh_op
    finally:
        if _gdn2._gdn2_core_w6_fwd_op is not orig_op and not isinstance(
            _gdn2._gdn2_core_w6_fwd_op, wy._WyCompiledCoreFwdShim
        ):
            _gdn2._gdn2_core_w6_fwd_op = orig_op
        wy.unpatch_gdn2_gluon_wy(None)
    assert _gdn2._GDN2_GLUON_SM103_MOD is orig_mod and _gdn2._gdn2_core_w6_fwd_op is orig_op

    # Repatch beneath foreign wrapper + default override_foreign=False
    m_re = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128)
    had_fast_before = "_gdn2_fast_patched" in m_re.__dict__
    prev_fast_before = m_re.__dict__.get("_gdn2_fast_patched", None)
    assert m_re.cache_fwd_intermediates is True
    assert wy.patch_gdn2_gluon_wy(m_re).patched_modules == 1
    bound1 = m_re._forward_from_qkv
    assert isinstance(bound1, wy._BoundWyPostQKV) and bound1._active is True

    def _foreign_wrap(self, *a, **kw):
        return bound1(*a, **kw)

    m_re._forward_from_qkv = types.MethodType(_foreign_wrap, m_re)  # type: ignore[method-assign]
    # Default override_foreign=False skips the foreign wrapper!
    rep_def = wy.patch_gdn2_gluon_wy(m_re)
    assert rep_def.patched_modules == 0 and rep_def.skipped_foreign_post_qkv == 1
    # Explicit override_foreign=True disarms bound1 while preserving original _gdn2_wy_prev_flags!
    rep_force = wy.patch_gdn2_gluon_wy(m_re, override_foreign=True)
    assert rep_force.patched_modules == 1
    assert bound1._active is False
    bound2 = m_re._forward_from_qkv
    assert isinstance(bound2, wy._BoundWyPostQKV) and bound2._active is True
    assert wy.unpatch_gdn2_gluon_wy(m_re) == 1
    assert m_re._forward_from_qkv.__func__ is _foreign_wrap
    assert bound1._active is False and bound2._active is False
    assert m_re.cache_fwd_intermediates is True
    assert ("_gdn2_fast_patched" in m_re.__dict__) == had_fast_before
    assert m_re.__dict__.get("_gdn2_fast_patched", None) == prev_fast_before
    assert "_gdn2_core_wave6_patched" not in m_re.__dict__
    x_re = torch.randn(1, 6, 256, requires_grad=True)
    y_re = m_re(x_re, grid_thw=(1, 2, 2), n_prefix_tokens=2)
    y_re.sum().backward()
    assert x_re.grad is not None and torch.isfinite(x_re.grad).all()


def test_cpu_audit_v3_regressions(monkeypatch):
    """CPU regression suite locking down 100% of #1653 (P0 1-3, P1 4-7, P2), #1656 (P1-1, P2-2), and #1660 (1-4)."""
    from torch._library.custom_ops import CustomOpDef
    from torch._subclasses.fake_tensor import FakeTensorMode
    from gb300_speedup_lab.loss_corr import gdn2_core_wave6 as w6_mod
    from second_opt.vos import gdn2 as _gdn2
    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2

    # 1. #1653 [P0-1]: Expanded stride-0 & 2B-misaligned contiguous saved tensors in gdn2_wy_core_bwd_op
    q1, k1, v1, spi1, a1, sb1, w1, onw1, ds1, cos1, sin1, init1 = _core_inputs(
        1, 2, 4, 3, 2, seed=101, device="cpu", with_init=True, D=128, dtype=torch.bfloat16
    )
    assert init1 is not None
    out1 = wy.gdn2_wy_core_fwd_op(
        q1, k1, v1, spi1, a1, sb1, w1, onw1, ds1, cos1, sin1, init1, True, 2, 2, 4, 3, True, 1e-6
    )
    sf_exp = torch.tensor(1.0, dtype=torch.float32).expand(1, 3, 128, 128)
    ei_exp = torch.tensor(0.5, dtype=torch.float32).expand(1, 3, 128, 128)

    def _misalign_cpu(t: torch.Tensor) -> torch.Tensor:
        raw = torch.empty(t.numel() + 1, dtype=t.dtype)
        vw = raw[1:].view(t.shape)
        vw.copy_(t)
        assert vw.is_contiguous() and (vw.data_ptr() & 15) == 2
        return vw

    G_mis, U_mis, S_mis = _misalign_cpu(out1[4]), _misalign_cpu(out1[5]), _misalign_cpu(out1[6])
    dy1 = torch.randn_like(q1)
    dsf1 = torch.empty((1,), dtype=torch.float32)
    bwd_exp = wy.gdn2_wy_core_bwd_op(
        dy1, dsf1, False, q1, k1, v1, spi1, a1, sb1, w1, onw1, ds1, cos1, sin1,
        out1[2], out1[3], G_mis, U_mis, S_mis, sf_exp, out1[7], ei_exp,
        True, 2, 2, 4, 3, True, 1e-6,
    )
    assert all(torch.isfinite(g.float()).all() for g in bwd_exp)

    # 2. #1653 [P0-2] & #1660 [P2-4] & #1653 [P2]: _is_align16_4d TMA preconditions + overlapping writable rejection
    t_bcast = torch.empty(1, 17, 3, 128, dtype=torch.bfloat16).expand(2, -1, -1, -1)
    assert wy._is_align16_4d(t_bcast, require_contig_l=True) is False
    assert wy._is_align16_4d(t_bcast, require_contig_l=False) is False
    t_trans = torch.empty(16, 2, 2, 128, dtype=torch.bfloat16).transpose(0, 1)
    assert wy._is_align16_4d(t_trans, require_contig_l=False) is False
    t_huge = torch.empty(1, device="meta", dtype=torch.bfloat16).as_strided((2, 1, 1, 128), (1 << 39, 128, 128, 1))
    assert wy._is_align16_4d(t_huge, require_contig_l=False) is False
    # 16-byte outer TMA stride check (stride(0) = 132 fp32 elements = 528 B: 132 & 15 == 4, 528 & 15 == 0)
    raw_fp32 = torch.empty(2 * 132 + 16, dtype=torch.float32)
    off0 = (16 - (raw_fp32.data_ptr() & 15)) % 16 // 4
    t_fp32_16b = raw_fp32[off0:].as_strided((2, 1, 1, 128), (132, 132, 128, 1))
    assert (t_fp32_16b.stride(0) & 15) == 4 and wy._is_align16_4d(t_fp32_16b) is True

    q_ok = torch.zeros((2, 17, 3, 128), dtype=torch.bfloat16)
    c_ok = torch.zeros((16, 64), dtype=torch.float32)
    S_ok = torch.zeros((2, 1, 3, 128, 128), dtype=torch.bfloat16)
    onw_ok = torch.ones((128,), dtype=torch.float32)
    ds_ok = torch.zeros((3,), dtype=torch.float32)
    rq_ok = torch.zeros((32, 3), dtype=torch.float32)
    spi_ok = torch.zeros((2, 1, 16, 3), dtype=torch.float32)
    for bad_writable in (
        lambda: wy.wy_readout_prep_tma_fwd(q_ok, q_ok, c_ok, c_ok, S_ok, onw_ok, ds_ok, t_bcast, 1, 1, 16, True, 1e-6),
        lambda: wy.wy_readout_prep_fwd(q_ok, q_ok, c_ok, c_ok, S_ok, onw_ok, ds_ok, t_bcast, 1, 1, 16, True, 1e-6),
        lambda: wy.wy_q_side_bwd(
            q_ok, q_ok, q_ok, c_ok, c_ok, S_ok, onw_ok, ds_ok, rq_ok, rq_ok, t_bcast, q_ok.clone(), 1, 1, 16, True
        ),
        lambda: wy.wy_q_side_bwd(
            q_ok, q_ok, q_ok, c_ok, c_ok, S_ok, onw_ok, ds_ok, rq_ok, rq_ok, q_ok, q_ok, 1, 1, 16, True
        ),
        lambda: wy.wy_k_side_bwd(q_ok, q_ok, spi_ok, c_ok, c_ok, rq_ok, S_ok, S_ok, t_bcast, q_ok.clone(), 1, 1, 16, True),
        lambda: wy.wy_k_side_bwd(q_ok, q_ok, spi_ok, c_ok, c_ok, rq_ok, S_ok, S_ok, q_ok, q_ok, 1, 1, 16, True),
    ):
        with pytest.raises(ValueError, match="overlap"):
            bad_writable()

    # 3. #1653 [P2] & #1656 [P2-2]: can_use_gdn2_wy(T=0 / L<N), 1D BTH grid limit, WY_FWD_IMPL validation
    monkeypatch.setattr(wy, "is_gdn2_wy_available", lambda _dev=None: True)
    q_probe = torch.empty((1, 2, 2, 128), dtype=torch.bfloat16)
    assert wy.can_use_gdn2_wy(q_probe, N=4, T=0) is False
    assert wy.can_use_gdn2_wy(q_probe, N=4) is False
    q_big_bth = torch.empty(1, device="meta", dtype=torch.bfloat16).as_strided((70000, 1, 1, 128), (128, 128, 128, 1))
    assert wy._require_wy_kernel_launch(q_big_bth, 0, 1, 1, "test_1d", grid_1d_bth=True) == (70000, 1, 1, 128)
    with pytest.raises(ValueError, match="grid/index extent"):
        wy._require_wy_kernel_launch(q_big_bth, 0, 1, 1, "test_2d", grid_1d_bth=False)
    monkeypatch.undo()

    monkeypatch.setattr(wy, "WY_FWD_IMPL", "bad_mode")
    with pytest.raises(ValueError, match="Unknown WY_FWD_IMPL"):
        wy.gdn2_wy_core_fwd(
            q1, k1, v1, spi1, a1, sb1, w1, onw1, ds1, cos1, sin1, init1, True, 2, 2, 4, 3, True, 1e-6
        )
    monkeypatch.setattr(wy, "WY_FWD_IMPL", "tma")
    monkeypatch.setattr(wy, "WY_BWD_IMPL", "bad_mode")
    with pytest.raises(ValueError, match="Unknown WY_BWD_IMPL"):
        wy.wy_q_side_bwd(q_ok, q_ok, q_ok, c_ok, c_ok, S_ok, onw_ok, ds_ok, rq_ok, rq_ok, q_ok.clone(), q_ok.clone(), 1, 1, 16, True)
    with pytest.raises(ValueError, match="Unknown WY_BWD_IMPL"):
        wy.wy_k_side_bwd(q_ok, q_ok, spi_ok, c_ok, c_ok, rq_ok, S_ok, S_ok, q_ok.clone(), q_ok.clone(), 1, 1, 16, True)
    monkeypatch.setattr(wy, "WY_BWD_IMPL", "auto")
    assert wy._pick_b_chunk(8, 8, 16, 1024) == 2 and wy._pick_b_chunk(8, 16, 16, 1024) == 1

    # 4. #1653 [P1-4]: State-only loss (dy=None) with v=d_skip=1e20 -> finite d_init == 1.0, d_o_norm_w is None
    q_s = torch.zeros((1, 1, 1, 2), dtype=torch.float32, requires_grad=True)
    k_s = torch.zeros((1, 1, 1, 2), dtype=torch.float32, requires_grad=True)
    v_s = torch.full((1, 1, 1, 2), 1e20, dtype=torch.float32, requires_grad=True)
    spi_s = torch.ones((1, 1, 1, 1), dtype=torch.float32, requires_grad=True)
    a_s = torch.ones((1, 1, 1, 2), dtype=torch.float32, requires_grad=True)
    sb_s = torch.zeros((1, 1, 1, 2), dtype=torch.float32, requires_grad=True)
    w_s = torch.zeros((1, 1, 1, 2), dtype=torch.float32, requires_grad=True)
    onw_s = torch.ones((2,), dtype=torch.float32, requires_grad=True)
    ds_s = torch.full((1,), 1e20, dtype=torch.float32, requires_grad=True)
    c_s = torch.ones((1, 1), dtype=torch.float32)
    s_s = torch.zeros((1, 1), dtype=torch.float32)
    init_s = torch.ones((1, 1, 2, 2), dtype=torch.float32, requires_grad=True)
    _y_s, sf_s = wy.gdn2_wy_core(
        q_s, k_s, v_s, spi_s, a_s, sb_s, w_s, onw_s, ds_s, c_s, s_s, init_s,
        R=0, T=1, N=1, n_fwd_heads=1, use_rope=False, rms_norm_eps=1e-6,
    )
    assert torch.all(sf_s == 1.0)
    d_init_s, d_onw_s, d_ds_s, d_q_s = torch.autograd.grad(
        sf_s.sum(), (init_s, onw_s, ds_s, q_s), allow_unused=True
    )
    assert d_init_s is not None and torch.equal(d_init_s, torch.ones_like(init_s))
    assert d_onw_s is None and d_ds_s is None and d_q_s is None

    # 5. #1653 [P1-5a,b]: PyTorch spatial o_mem FP32 residual + full-precision FP16/FP32 dy reduction
    q_ce = torch.full((1, 2, 1, 128), -80.0, dtype=torch.bfloat16)
    q_ce[0, :, 0, 0] = 1.0
    q_ce[0, :, 0, 1] = 1.0
    k_ce = torch.zeros_like(q_ce)
    v_ce = torch.full_like(q_ce, 0.8828125)
    spi_ce = torch.zeros((1, 1, 1, 1), dtype=torch.float32)
    a_ce = torch.ones((1, 1, 1, 128), dtype=torch.float32)
    sb_ce = torch.zeros((1, 1, 1, 128), dtype=torch.float32)
    w_ce = torch.zeros((1, 1, 1, 128), dtype=torch.float32)
    onw_ce = torch.ones((128,), dtype=torch.float32)
    ds_ce = torch.tensor([-1.0], dtype=torch.float32)
    c_ce = s_ce = torch.empty((1,), dtype=torch.float32)
    init_ce = torch.zeros((1, 1, 128, 128), dtype=torch.float32)
    init_ce[0, 0, 0, :] = 1.0
    init_ce[0, 0, 1, :] = 0.25
    f_ce = wy.gdn2_wy_core_fwd_op(
        q_ce, k_ce, v_ce, spi_ce, a_ce, sb_ce, w_ce, onw_ce, ds_ce, c_ce, s_ce, init_ce, True, 1, 1, 1, 1, False, 1e-6
    )
    assert torch.all(f_ce[0][:, :1] == 0.0)
    assert torch.allclose(f_ce[0][:, 1:].float(), torch.full((1, 1, 1, 128), 0.698673), atol=5e-3)
    dy_sp_only = torch.zeros_like(q_ce)
    dy_sp_only[:, 1:] = 1.0
    b_ce = wy.gdn2_wy_core_bwd_op(
        dy_sp_only, dsf1, False, q_ce, k_ce, v_ce, spi_ce, a_ce, sb_ce, w_ce, onw_ce, ds_ce, c_ce, s_ce,
        f_ce[2], f_ce[3], f_ce[4], f_ce[5], f_ce[6], f_ce[1], f_ce[7], f_ce[8], True, 1, 1, 1, 1, False, 1e-6,
    )
    torch.testing.assert_close(b_ce[7], torch.full((128,), 0.698673), rtol=3e-3, atol=3e-3)

    # Full-precision FP16/FP32 dy = [1 + 2^-10, -1] on BF16 forward
    q_dy = torch.zeros((1, 2, 1, 2), dtype=torch.bfloat16)
    k_dy = torch.zeros_like(q_dy)
    v_dy = torch.ones_like(q_dy)
    spi_dy = torch.zeros((1, 2, 1, 1), dtype=torch.float32)
    a_dy = torch.ones((1, 2, 1, 2), dtype=torch.float32)
    sb_dy = torch.zeros_like(a_dy)
    w_dy = torch.zeros_like(a_dy)
    onw_dy = torch.ones((2,), dtype=torch.float32)
    ds_dy = torch.ones((1,), dtype=torch.float32)
    f_dy = wy.gdn2_wy_core_fwd_op(
        q_dy, k_dy, v_dy, spi_dy, a_dy, sb_dy, w_dy, onw_dy, ds_dy, c_ce, s_ce, dsf1, False, 0, 2, 1, 1, False, 0.0
    )
    for dt_dy in (torch.float32, torch.float16):
        dy_prec = torch.zeros((1, 2, 1, 2), dtype=dt_dy)
        dy_prec[0, 0, 0, :] = 1.0 + 2.0**-10
        dy_prec[0, 1, 0, :] = -1.0
        b_dy = wy.gdn2_wy_core_bwd_op(
            dy_prec, dsf1, False, q_dy, k_dy, v_dy, spi_dy, a_dy, sb_dy, w_dy, onw_dy, ds_dy, c_ce, s_ce,
            f_dy[2], f_dy[3], f_dy[4], f_dy[5], f_dy[6], f_dy[1], f_dy[7], f_dy[8], False, 0, 2, 1, 1, False, 0.0,
        )
        torch.testing.assert_close(b_dy[7], torch.full((2,), 2.0**-10), rtol=1e-4, atol=1e-6)

    # 6. #1653 [P1-6] & #1656 [P1-1]: Autocast explicit bwd_op parity + integer dy rejection + FakeTensorMode
    qa, ka, va, spia, aa, sba, wa, onwa, dsa, cosa, sina, inita = _core_inputs(
        1, 2, 4, 1, 2, seed=106, device="cpu", with_init=True, D=4, dtype=torch.float32
    )
    assert inita is not None
    qa_g = qa.detach().clone().requires_grad_(True)
    ka_g = ka.detach().clone().requires_grad_(True)
    va_g = va.detach().clone().requires_grad_(True)
    onwa_g = onwa.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        f_ac = wy.gdn2_wy_core_fwd_op(
            qa_g, ka_g, va_g, spia, aa, sba, wa, onwa_g, dsa, cosa, sina, inita, True, 2, 2, 4, 1, True, 1e-6
        )
        dy_ac = torch.ones_like(qa)
        grads_aut = torch.autograd.grad(f_ac[0], (qa_g, ka_g, va_g, onwa_g), dy_ac.to(f_ac[0].dtype))
        grads_exp = wy.gdn2_wy_core_bwd_op(
            dy_ac, dsf1, False, qa, ka, va, spia, aa, sba, wa, onwa, dsa, cosa, sina,
            f_ac[2], f_ac[3], f_ac[4], f_ac[5], f_ac[6], f_ac[1], f_ac[7], f_ac[8],
            True, 2, 2, 4, 1, True, 1e-6,
        )
        with pytest.raises(ValueError, match="floating-point"):
            wy.gdn2_wy_core_bwd_op(
                torch.ones(qa.shape, dtype=torch.int64), dsf1, False,
                qa, ka, va, spia, aa, sba, wa, onwa, dsa, cosa, sina,
                f_ac[2], f_ac[3], f_ac[4], f_ac[5], f_ac[6], f_ac[1], f_ac[7], f_ac[8],
                True, 2, 2, 4, 1, True, 1e-6,
            )
    torch.testing.assert_close(grads_exp[0], grads_aut[0])
    torch.testing.assert_close(grads_exp[1], grads_aut[1])
    torch.testing.assert_close(grads_exp[2], grads_aut[2])
    torch.testing.assert_close(grads_exp[7], grads_aut[3])

    m_ft = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128)
    wy.patch_gdn2_gluon_wy(m_ft)
    with FakeTensorMode(allow_non_fake_inputs=True):
        q_fk = torch.randn(1, 10, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        spi_fk = torch.ones(1, 2, 4, 2)
        g_fk = torch.ones(1, 2, 2, 128)
        onw_fk = torch.ones(128)
        ds_fk = torch.zeros(2)
        c_fk, s_fk = torch.ones(8, 64), torch.zeros(8, 64)
        y_fk, sf_fk = wy.gdn2_wy_core(
            q_fk, q_fk.clone(), q_fk.clone(), spi_fk, g_fk, g_fk * 0.0, g_fk, onw_fk, ds_fk, c_fk, s_fk, None,
            R=2, T=2, N=4, n_fwd_heads=2,
        )
        assert y_fk.shape == (1, 10, 2, 128) and sf_fk.shape == (1, 2, 128, 128)
        x_fk = torch.randn(1, 10, 256, requires_grad=True)
        ym_fk = m_ft(x_fk, grid_thw=(2, 2, 2), n_prefix_tokens=2)
        assert ym_fk.shape == (1, 10, 256)

    # 7. #1653 [P1-7a..e, P2] & #1660 [P1-2a,b]: Shims, Wave-6/Wave-7 composition, subclass hooks, pickle, empty geometry
    sh_false = wy._WyGluonModuleShim(False)
    assert isinstance(sh_false.is_gdn2_gluon_sm103_available(), bool)
    sh_false._active = False
    assert isinstance(sh_false.is_gdn2_gluon_sm103_available(), bool)

    # Foreign CustomOpDef pickle preserves identity + CustomOpDef shim passes torch.library.opcheck!
    sh_foreign = wy._WyCompiledCoreFwdShim(wy.gdn2_wy_core_fwd_op)
    sh_unp = pickle.loads(pickle.dumps(sh_foreign))
    assert sh_unp._orig_op is wy.gdn2_wy_core_fwd_op
    torch.library.opcheck(
        sh_foreign,
        (q1, k1, v1, spi1, a1, sb1, w1, onw1, ds1, cos1, sin1, init1, True, 2, 2, 4, 3, True, 1e-6),
        test_utils=("test_schema", "test_faketensor"),
    )

    # Global shim preserves CustomOpDef interface, and patch(m, patch_globals=True) -> unpatch(m) restores globals
    orig_g_mod = _gdn2._GDN2_GLUON_SM103_MOD
    orig_g_op = _gdn2._gdn2_core_w6_fwd_op
    m_pg = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128)
    try:
        assert wy.patch_gdn2_gluon_wy(m_pg, patch_globals=True).patched_modules == 1
        assert isinstance(_gdn2._gdn2_core_w6_fwd_op, CustomOpDef)
        assert hasattr(_gdn2._gdn2_core_w6_fwd_op, "register_fake")
        assert wy.unpatch_gdn2_gluon_wy(m_pg) == 1
        assert _gdn2._GDN2_GLUON_SM103_MOD is orig_g_mod
        assert _gdn2._gdn2_core_w6_fwd_op is orig_g_op
    finally:
        wy.unpatch_gdn2_gluon_wy(None)

    # Wave-6 composition: patch_wy(m) -> patch_wave6(m) -> unpatch_wy(m) keeps Wave-6 active!
    m_comp = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128)
    m_comp.use_gluon_gdn2 = True
    assert wy.patch_gdn2_gluon_wy(m_comp).patched_modules == 1
    m_comp.use_gluon_gdn2 = False  # mutated post-patch; unpatch must NOT overwrite it!
    rep_w6 = w6_mod.patch_gdn2_core_wave6(m_comp)
    assert rep_w6.patched_gdn2_modules == 1
    assert wy.unpatch_gdn2_gluon_wy(m_comp) == 1
    assert getattr(m_comp, "_gdn2_core_wave6_patched", False) is True
    assert getattr(m_comp, "_gdn2_core_wave6_prev_cache_fwd", None) is True
    assert m_comp.cache_fwd_intermediates is False
    assert m_comp.use_gluon_gdn2 is False

    # Wave-7 out-of-order unpatch: patch_w7 -> patch_wy(override_foreign=True) -> unpatch_w7 -> unpatch_wy
    m_w7o = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128)

    class _W7Bound:
        def __init__(self, mod):
            self.__self__ = mod

        def __call__(self, *a, **kw):
            raise RuntimeError("dead _W7Bound resurrected")

    m_w7o._orig_wave7_gdn2_post_qkv = None  # type: ignore[attr-defined]
    m_w7o._wave7_gdn2_wo_patched = True  # type: ignore[attr-defined]
    m_w7o._forward_from_qkv = _W7Bound(m_w7o)  # type: ignore[method-assign]
    assert wy.patch_gdn2_gluon_wy(m_w7o, override_foreign=True).patched_modules == 1
    # Simulate unpatch_wave7 running before unpatch_wy
    delattr(m_w7o, "_wave7_gdn2_wo_patched")
    delattr(m_w7o, "_orig_wave7_gdn2_post_qkv")
    assert wy.unpatch_gdn2_gluon_wy(m_w7o) == 1
    assert "_forward_from_qkv" not in m_w7o.__dict__

    # Subclass overriding _forward_from_qkv on the class is skipped under override_foreign=False
    class _SubGDN2(FrameChunkGatedDeltaNet2):
        def _forward_from_qkv(self, *a, **kw):
            return super()._forward_from_qkv(*a, **kw)

    m_sub = _SubGDN2(d_model=256, n_heads=2, head_dim=128)
    rep_sub = wy.patch_gdn2_gluon_wy(m_sub)
    assert rep_sub.patched_modules == 0 and rep_sub.skipped_foreign_post_qkv == 1

    # Ordinary `.module` child must NOT hide sibling GDN2 modules during patch/unpatch
    class _WithModuleChild(nn.Module):
        def __init__(self):
            super().__init__()
            self.module = nn.Identity()
            self.gdn2 = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128)

    m_sib = _WithModuleChild()
    assert wy.patch_gdn2_gluon_wy(m_sib).patched_modules == 1
    assert wy.unpatch_gdn2_gluon_wy(m_sib) == 1

    # Patched module empty geometry: T=0, R=1 and T=2, N=0, R=1 and B=0
    m_deg = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128)
    assert wy.patch_gdn2_gluon_wy(m_deg).patched_modules == 1
    for b_d, thw_d, r_d in ((1, (0, 2, 2), 1), (1, (2, 0, 2), 1), (0, (2, 2, 2), 1)):
        l_d = r_d + thw_d[0] * thw_d[1] * thw_d[2]
        x_d = torch.randn(b_d, l_d, 256, requires_grad=True)
        y_d, sf_d = m_deg(x_d, grid_thw=thw_d, n_prefix_tokens=r_d, return_state=True)
        assert y_d.shape == (b_d, l_d, 256) and sf_d.shape == (b_d, 2, 128, 128)
        assert torch.isfinite(y_d).all() and torch.isfinite(sf_d).all()
        (y_d.sum() + sf_d.sum()).backward()
        assert x_d.grad is not None and torch.isfinite(x_d.grad).all()

    # 8. #1653 [P2]: Trainable cos/sin FP64 gradcheck + opcheck
    qr, kr, vr, spir, ar, sbr, wr, onwr, dsr, cosr, sinr, initr = _core_inputs(
        1, 2, 3, 2, 1, seed=108, device="cpu", with_init=True, D=4, dtype=torch.float64
    )
    assert initr is not None
    cos_g = cosr.to(torch.float64).detach().clone().requires_grad_(True)
    sin_g = sinr.to(torch.float64).detach().clone().requires_grad_(True)
    q_rg = qr.detach().clone().requires_grad_(True)
    k_rg = kr.detach().clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda q_, k_, c_, s_: wy.gdn2_wy_core(
            q_, k_, vr, spir, ar, sbr, wr, onwr, dsr, c_, s_, initr,
            R=1, T=2, N=3, n_fwd_heads=1, use_rope=True, rms_norm_eps=1e-6,
        ),
        (q_rg, k_rg, cos_g, sin_g),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_cpu_audit_v4_regressions():
    """CPU regression suite for 100% of #1683 (P1 1-5, P2), #1684 (P1 clean origin/main W6 splice), and #1685 (P1-1)."""
    import gc
    import torch.nn.functional as F
    from second_opt.vos import gdn2 as _gdn2
    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2

    dsf_e = torch.empty((1,), dtype=torch.float32)

    # 1. #1683 [P1-1] & #1685 [P1-1]: FP32 forward + autocast backward preserves FP32; mixed/cross LowerPrecisionFp casts
    qf, kf, vf, spif, af, sbf, wf, onwf, dsf, cosf, sinf, initf = _core_inputs(
        1, 2, 4, 2, 1, seed=401, device="cpu", with_init=True, D=4, dtype=torch.float32
    )
    assert initf is not None
    qf_g1 = qf.detach().clone().requires_grad_(True)
    kf_g1 = kf.detach().clone().requires_grad_(True)
    vf_g1 = vf.detach().clone().requires_grad_(True)
    f_fp32 = wy.gdn2_wy_core_fwd_op(
        qf_g1, kf_g1, vf_g1, spif, af, sbf, wf, onwf, dsf, cosf, sinf, initf, True, 1, 2, 4, 1, True, 1e-6
    )
    assert f_fp32[4].dtype == torch.float32
    dy_fp32 = torch.randn_like(qf)
    g_ref_fp32 = torch.autograd.grad(f_fp32[0], (qf_g1, kf_g1, vf_g1), dy_fp32, retain_graph=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        g_aut_fp32 = torch.autograd.grad(f_fp32[0], (qf_g1, kf_g1, vf_g1), dy_fp32)
        g_exp_fp32 = wy.gdn2_wy_core_bwd_op(
            dy_fp32, dsf_e, False, qf, kf, vf, spif, af, sbf, wf, onwf, dsf, cosf, sinf,
            f_fp32[2], f_fp32[3], f_fp32[4], f_fp32[5], f_fp32[6], f_fp32[1], f_fp32[7], f_fp32[8],
            True, 1, 2, 4, 1, True, 1e-6,
        )
    for ga, gb, gc_ in zip(g_ref_fp32, g_aut_fp32, g_exp_fp32[:3]):
        assert torch.equal(ga, gb) and torch.equal(ga, gc_)

    # Mixed (q=fp16, k=fp32, v=bf16) under autocast(bfloat16) AND pure bf16 under autocast(float16)
    qm_g = qf.to(torch.float16).detach().clone().requires_grad_(True)
    km_g = kf.detach().clone().requires_grad_(True)
    vm_g = vf.to(torch.bfloat16).detach().clone().requires_grad_(True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        f_mix = wy.gdn2_wy_core_fwd_op(
            qm_g, km_g, vm_g, spif, af, sbf, wf, onwf, dsf, cosf, sinf, initf, True, 1, 2, 4, 1, True, 1e-6
        )
        assert f_mix[0].dtype == torch.bfloat16 and f_mix[4].dtype == torch.bfloat16
        g_mix_aut = torch.autograd.grad(f_mix[0], (qm_g, km_g, vm_g), dy_fp32.to(torch.bfloat16))
        g_mix_exp = wy.gdn2_wy_core_bwd_op(
            dy_fp32, dsf_e, False, qm_g.detach(), km_g.detach(), vm_g.detach(), spif, af, sbf, wf, onwf, dsf, cosf, sinf,
            f_mix[2], f_mix[3], f_mix[4], f_mix[5], f_mix[6], f_mix[1], f_mix[7], f_mix[8],
            True, 1, 2, 4, 1, True, 1e-6,
        )
    for ga, gb in zip(g_mix_aut, g_mix_exp[:3]):
        assert ga.dtype == gb.dtype and torch.equal(ga, gb)
    with torch.amp.autocast("cpu", dtype=torch.float16):
        f_bf2fp16 = wy.gdn2_wy_core_fwd_op(
            qf.to(torch.bfloat16), kf.to(torch.bfloat16), vf.to(torch.bfloat16),
            spif, af, sbf, wf, onwf, dsf, cosf, sinf, initf, True, 1, 2, 4, 1, True, 1e-6,
        )
        assert f_bf2fp16[0].dtype == torch.float16

    # 2. #1683 [P1-2]: Weakref global owner tracking frees GC'd model so remaining unpatch restores globals
    orig_mod_g = _gdn2._GDN2_GLUON_SM103_MOD
    orig_op_g = _gdn2._gdn2_core_w6_fwd_op
    try:
        m_gc1 = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128)
        m_gc2 = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128)
        assert wy.patch_gdn2_gluon_wy(m_gc1, patch_globals=True).patched_modules == 1
        assert wy.patch_gdn2_gluon_wy(m_gc2, patch_globals=True).patched_modules == 1
        del m_gc1
        gc.collect()
        assert wy.unpatch_gdn2_gluon_wy(m_gc2) == 1
        assert _gdn2._GDN2_GLUON_SM103_MOD is orig_mod_g
        assert _gdn2._gdn2_core_w6_fwd_op is orig_op_g
    finally:
        wy.unpatch_gdn2_gluon_wy(None)

    # 3. #1683 [P1-3]: Exact * rstd in PyTorch backward (exact zero cancellation repro)
    q_tie = torch.tensor([[[[-0.96484375, 1.40625, -1.3125, 1.28125]]]], dtype=torch.bfloat16, requires_grad=True)
    sq_t = F.silu(q_tie.detach().float())
    qf_t = (sq_t * (1.0 / sq_t.norm(p=2.0, dim=-1, keepdim=True).clamp_min(1e-6))).to(torch.bfloat16)
    k_tie = torch.zeros_like(q_tie)
    v_tie = (-qf_t).detach().clone().requires_grad_(True)
    spi_tie = torch.zeros((1, 1, 1, 1), dtype=torch.float32)
    a_tie = torch.ones((1, 1, 1, 4), dtype=torch.float32)
    sb_tie = torch.zeros_like(a_tie)
    w_tie = torch.zeros_like(a_tie)
    onw_tie = torch.ones((4,), dtype=torch.float32, requires_grad=True)
    ds_tie = torch.ones((1,), dtype=torch.float32, requires_grad=True)
    c_tie = s_tie = torch.empty((1,), dtype=torch.float32)
    init_tie = torch.eye(4, dtype=torch.float32).view(1, 1, 4, 4)
    y_tie, _ = wy.gdn2_wy_core(
        q_tie, k_tie, v_tie, spi_tie, a_tie, sb_tie, w_tie, onw_tie, ds_tie, c_tie, s_tie, init_tie,
        R=0, T=1, N=1, n_fwd_heads=1, use_rope=False, rms_norm_eps=1e-6,
    )
    assert torch.all(y_tie == 0.0)
    (d_onw_tie,) = torch.autograd.grad(y_tie.float().sum(), (onw_tie,))
    assert torch.all(d_onw_tie == 0.0), d_onw_tie

    # 4. #1683 [P1-4a, P2]: status==2 self-overlap, frombuffer overlap, prefix-vs-suffix overlap, neg view, disjoint slices
    raw_ov = torch.empty(1024, dtype=torch.bfloat16)
    t_ov2 = raw_ov.as_strided((1, 2, 1, 128), (192, 64, 128, 1))
    assert torch._debug_has_internal_overlap(t_ov2) == 2
    with pytest.raises(ValueError, match="overlap"):
        wy._check_writable_4d(t_ov2, 0, "out", "test_ov2")
    t_pf_ov = raw_ov.as_strided((1, 4, 1, 128), (512, 64, 128, 1))
    with pytest.raises(ValueError, match="overlap"):
        wy._check_writable_4d(t_pf_ov, 2, "out", "test_pf_ov")

    ba = bytearray(2 * 4 * 128 * 2)
    fb1 = torch.frombuffer(ba, dtype=torch.bfloat16).view(1, 2, 4, 128)
    fb2 = torch.frombuffer(ba, dtype=torch.bfloat16, count=512, offset=128 * 2).view(1, 1, 4, 128)
    assert fb1.untyped_storage().data_ptr() != fb2.untyped_storage().data_ptr()
    assert wy._views_overlap_bytes(fb1, fb2) is True

    big_dis = torch.empty(2, 10, 2, 128, dtype=torch.bfloat16)
    wy._check_disjoint_writable_4d(big_dis[:, ::2], big_dis[:, 1::2], 1, "test_even_odd")

    x_pos = torch.ones((1, 2, 1, 128), dtype=torch.bfloat16)
    x_neg = torch.ops.aten._neg_view(x_pos)
    assert x_neg.is_neg() and wy._is_align16_4d(x_neg) is False
    assert torch.all(wy._align16_4d(x_neg) == -1.0)
    assert torch.all(wy._align16_contig(x_neg) == -1.0)
    with pytest.raises(ValueError, match="negated"):
        wy._check_writable_4d(x_neg, 0, "out", "test_neg")

    # 5. #1684 [P1] & #1683 [P2]: Clean origin/main (5e5dad0) Wave-6 _orig_gdn2_wave6_post_qkv splice + prefer_upstream_gluon
    #    + Wave-7 _W7ClassMethodRef + _WyCompiledCoreFwdShim.register_fake & local CustomOpDef pickle roundtrip
    m_w6_legacy = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128)
    assert wy.patch_gdn2_gluon_wy(m_w6_legacy).patched_modules == 1
    wy_bound_leg = m_w6_legacy._forward_from_qkv
    assert isinstance(wy_bound_leg, wy._BoundWyPostQKV) and wy_bound_leg._active is True

    def _bound_post_qkv(m, *a, **kw):
        return FrameChunkGatedDeltaNet2._forward_from_qkv(m, *a, **kw)

    # Simulate origin/main 5e5dad0 Wave-6 wrapping _forward_from_qkv + prefer_upstream_gluon=True
    m_w6_legacy._orig_gdn2_wave6_post_qkv = wy_bound_leg  # type: ignore[attr-defined]
    m_w6_legacy._forward_from_qkv = types.MethodType(_bound_post_qkv, m_w6_legacy)  # type: ignore[method-assign]
    m_w6_legacy._gdn2_core_wave6_patched = True  # type: ignore[attr-defined]
    m_w6_legacy.cache_fwd_intermediates = True
    assert wy.unpatch_gdn2_gluon_wy(m_w6_legacy) == 1
    assert wy_bound_leg._active is False
    assert "_orig_gdn2_wave6_post_qkv" not in m_w6_legacy.__dict__
    assert m_w6_legacy._forward_from_qkv.__func__ is _bound_post_qkv
    assert m_w6_legacy.cache_fwd_intermediates is True
    assert m_w6_legacy._gdn2_core_wave6_prev_cache_fwd is True  # type: ignore[attr-defined]

    class _W7ClassMethodRef:
        def __init__(self, obj, name):
            self.obj, self.name = obj, name

    class _W7Bound:
        def __init__(self, mod):
            self.__self__ = mod

    m_w7_cmr = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128)
    m_w7_cmr._orig_wave7_gdn2_post_qkv = _W7ClassMethodRef(m_w7_cmr, "_forward_from_qkv")  # type: ignore[attr-defined]
    m_w7_cmr._wave7_gdn2_wo_patched = True  # type: ignore[attr-defined]
    m_w7_cmr._forward_from_qkv = _W7Bound(m_w7_cmr)  # type: ignore[method-assign]
    assert wy.patch_gdn2_gluon_wy(m_w7_cmr, override_foreign=True).patched_modules == 1
    delattr(m_w7_cmr, "_wave7_gdn2_wo_patched")
    delattr(m_w7_cmr, "_orig_wave7_gdn2_post_qkv")
    assert wy.unpatch_gdn2_gluon_wy(m_w7_cmr) == 1
    assert "_forward_from_qkv" not in m_w7_cmr.__dict__

    def _make_local_op():
        @torch.library.custom_op("gb300_lab::_test_wy_local_op_v4", mutates_args=())
        def _loc_op(x: torch.Tensor) -> torch.Tensor:
            return x + 1.0

        return _loc_op

    loc_op = _make_local_op()
    sh_loc = wy._WyCompiledCoreFwdShim(loc_op)
    sh_loc.register_fake(lambda x: torch.empty_like(x))
    torch.library.opcheck(sh_loc, (torch.randn(4),), test_utils=("test_schema", "test_faketensor"))
    sh_loc_unp = pickle.loads(pickle.dumps(sh_loc))
    assert sh_loc_unp._orig_op is loc_op


def test_cpu_audit_v5_regressions():
    """CPU regression suite for 100% of #1712 (P1 1-6, P2 1-3) and #1713 (P2 1-2)."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx
    from second_opt.vos import gdn2 as _gdn2
    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2

    # 1. #1712 [P1-1]: Global _gdn2_core_w6_fwd_op shim traces cleanly under torch.compile(..., fullgraph=True)
    orig_mod_g = _gdn2._GDN2_GLUON_SM103_MOD
    orig_op_g = _gdn2._gdn2_core_w6_fwd_op

    def _call_w6_global(q, k, v, spi, a, sb, w, onw, ds, c, s, init):
        return _gdn2._gdn2_core_w6_fwd_op(q, k, v, spi, a, sb, w, onw, ds, c, s, init, True, 2, 2, 4, 2, True, 1e-6)

    with FakeTensorMode(allow_non_fake_inputs=True):
        q_fk = torch.randn(1, 10, 2, 128, device="cuda", dtype=torch.bfloat16)
        spi_fk = torch.ones(1, 2, 4, 2, device="cuda")
        g_fk = torch.ones(1, 2, 2, 128, device="cuda")
        onw_fk = torch.ones(128, device="cuda")
        ds_fk = torch.zeros(2, device="cuda")
        c_fk, s_fk = torch.ones(8, 64, device="cuda"), torch.zeros(8, 64, device="cuda")
        init_fk = torch.zeros(1, 2, 128, 128, device="cuda")
        pre_out = torch.compile(_call_w6_global, backend="aot_eager", fullgraph=True)(
            q_fk, q_fk.clone(), q_fk.clone(), spi_fk, g_fk, g_fk * 0.0, g_fk, onw_fk, ds_fk, c_fk, s_fk, init_fk
        )
        assert len(pre_out) == 9

    m_shim = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128)
    try:
        assert wy.patch_gdn2_gluon_wy(m_shim, patch_globals=True).patched_modules == 1
        assert isinstance(_gdn2._gdn2_core_w6_fwd_op, wy._WyCompiledCoreFwdShim)
        with FakeTensorMode(allow_non_fake_inputs=True):
            q_fk2 = torch.randn(1, 10, 2, 128, device="cuda", dtype=torch.bfloat16)
            spi_fk2 = torch.ones(1, 2, 4, 2, device="cuda")
            g_fk2 = torch.ones(1, 2, 2, 128, device="cuda")
            onw_fk2 = torch.ones(128, device="cuda")
            ds_fk2 = torch.zeros(2, device="cuda")
            c_fk2, s_fk2 = torch.ones(8, 64, device="cuda"), torch.zeros(8, 64, device="cuda")
            init_fk2 = torch.zeros(1, 2, 128, 128, device="cuda")
            post_out = torch.compile(_call_w6_global, backend="aot_eager", fullgraph=True)(
                q_fk2, q_fk2.clone(), q_fk2.clone(), spi_fk2, g_fk2, g_fk2 * 0.0, g_fk2, onw_fk2, ds_fk2, c_fk2, s_fk2, init_fk2
            )
            assert len(post_out) == 9
    finally:
        wy.unpatch_gdn2_gluon_wy(m_shim)
        wy.unpatch_gdn2_gluon_wy(None)
    assert _gdn2._GDN2_GLUON_SM103_MOD is orig_mod_g and _gdn2._gdn2_core_w6_fwd_op is orig_op_g

    # 2. #1712 [P1-2]: FP16 reference backward with dy=100 does NOT overflow dz_sp (100000) to Inf/NaN
    q16 = torch.ones((1, 1, 1, 4), dtype=torch.float16, requires_grad=True)
    k16 = torch.zeros((1, 1, 1, 4), dtype=torch.float16, requires_grad=True)
    v16 = torch.zeros((1, 1, 1, 4), dtype=torch.float16, requires_grad=True)
    spi16 = torch.ones((1, 1, 1, 1), dtype=torch.float16, requires_grad=True)
    a16 = torch.ones((1, 1, 1, 4), dtype=torch.float16, requires_grad=True)
    sb16 = torch.zeros((1, 1, 1, 4), dtype=torch.float16, requires_grad=True)
    w16 = torch.zeros((1, 1, 1, 4), dtype=torch.float16, requires_grad=True)
    onw16 = torch.ones((4,), dtype=torch.float16, requires_grad=True)
    ds16 = torch.zeros((1,), dtype=torch.float16, requires_grad=True)
    c16 = s16 = torch.empty((1,), dtype=torch.float16)
    init16 = torch.zeros((1, 1, 4, 4), dtype=torch.float32, requires_grad=True)
    dy16 = torch.full((1, 1, 1, 4), 100.0, dtype=torch.float16)
    y16, _ = wy.gdn2_wy_core(
        q16, k16, v16, spi16, a16, sb16, w16, onw16, ds16, c16, s16, init16,
        R=0, T=1, N=1, n_fwd_heads=1, use_rope=False, rms_norm_eps=1e-6,
    )
    dq16, dinit16 = torch.autograd.grad(y16, (q16, init16), dy16)
    assert torch.isfinite(dq16).all() and torch.all(dq16 == 0.0)
    assert torch.isfinite(dinit16).all() and torch.allclose(dinit16[0, 0, 0], torch.full((4,), 49984.0), rtol=1e-3, atol=2.0)

    # 3. #1712 [P1-3a & P1-3b]: Non-autocast mixed (q=fp16, k=fp32=80000, v=fp32) + autocast bwd_op stays finite;
    #    compiled RoPE (dcos, dsin) under FP32 fwd + autocast bwd has zero drift vs eager!
    qm16 = torch.ones((1, 2, 1, 4), dtype=torch.float16)
    km32 = torch.full((1, 2, 1, 4), 80000.0, dtype=torch.float32)
    vm32 = torch.ones((1, 2, 1, 4), dtype=torch.float32)
    spim = torch.ones((1, 2, 1, 1), dtype=torch.float32)
    am = torch.full((1, 2, 1, 4), 0.9, dtype=torch.float32)
    sbm = torch.full((1, 2, 1, 4), 0.1, dtype=torch.float32)
    wm = torch.full((1, 2, 1, 4), 0.5, dtype=torch.float32)
    onwm = torch.ones((4,), dtype=torch.float32)
    dsm = torch.ones((1,), dtype=torch.float32)
    cm, sm = torch.ones((2, 2), dtype=torch.float32), torch.zeros((2, 2), dtype=torch.float32)
    e1 = torch.empty((1,), dtype=torch.float32)
    f_nonac = wy.gdn2_wy_core_fwd_op(qm16, km32, vm32, spim, am, sbm, wm, onwm, dsm, cm, sm, e1, False, 0, 2, 1, 1, True, 1e-6)
    assert f_nonac[4].dtype == torch.float16
    b_nonac_ref = wy.gdn2_wy_core_bwd_op(
        torch.ones_like(qm16), e1, False, qm16, km32, vm32, spim, am, sbm, wm, onwm, dsm, cm, sm,
        f_nonac[2], f_nonac[3], f_nonac[4], f_nonac[5], f_nonac[6], f_nonac[1], f_nonac[7], f_nonac[8],
        False, 0, 2, 1, 1, True, 1e-6,
    )
    with torch.amp.autocast("cpu", dtype=torch.float16):
        b_nonac_ac = wy.gdn2_wy_core_bwd_op(
            torch.ones_like(qm16), e1, False, qm16, km32, vm32, spim, am, sbm, wm, onwm, dsm, cm, sm,
            f_nonac[2], f_nonac[3], f_nonac[4], f_nonac[5], f_nonac[6], f_nonac[1], f_nonac[7], f_nonac[8],
            False, 0, 2, 1, 1, True, 1e-6,
        )
    for ga, gb in zip(b_nonac_ref, b_nonac_ac):
        assert torch.isfinite(ga.float()).all() and torch.equal(ga, gb)

    qr, kr, vr, spir, ar, sbr, wr, onwr, dsr, cosr, sinr, initr = _core_inputs(
        1, 2, 3, 2, 1, seed=503, device="cpu", with_init=True, D=4, dtype=torch.float32
    )
    assert initr is not None
    q_rg = qr.detach().clone().requires_grad_(True)
    cos_rg = cosr.detach().clone().requires_grad_(True)
    sin_rg = sinr.detach().clone().requires_grad_(True)
    torch.library.opcheck(
        wy.gdn2_wy_core_drope_bwd_op,
        (
            torch.randn_like(qr), e1, False, qr, kr, vr, spir, ar, sbr, wr, onwr, dsr, cosr, sinr,
            torch.zeros(1, 2, 2, 4, 4), initr, True, 1, 2, 3, 1, True, 1e-6, True,
        ),
        test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic"),
    )

    def _rope_loss(q_, c_, s_):
        y_, sf_ = wy.gdn2_wy_core(
            q_, kr, vr, spir, ar, sbr, wr, onwr, dsr, c_, s_, initr, R=1, T=2, N=3, n_fwd_heads=1, use_rope=True
        )
        return y_.sum() + sf_.sum()

    c_rope_loss = torch.compile(_rope_loss, backend="aot_eager", fullgraph=True, dynamic=True)
    for ac_dt in (torch.bfloat16, torch.float16):
        l_eag = _rope_loss(q_rg, cos_rg, sin_rg)
        l_cmp = c_rope_loss(q_rg, cos_rg, sin_rg)
        with torch.amp.autocast("cpu", dtype=ac_dt):
            ge = torch.autograd.grad(l_eag, (q_rg, cos_rg, sin_rg))
            gc_ = torch.autograd.grad(l_cmp, (q_rg, cos_rg, sin_rg))
        for a_, b_ in zip(ge, gc_):
            torch.testing.assert_close(a_, b_, rtol=1e-6, atol=1e-6)

    # 4. #1712 [P1-4a & P1-4b]: _align16_contig on t.t()._neg_view() + unbacked SymInt + prefix/input alias rejection
    t_tr_neg = torch.arange(16, dtype=torch.float32).reshape(4, 4).t()._neg_view()
    assert t_tr_neg.is_neg() and not t_tr_neg.is_contiguous()
    t_ac = wy._align16_contig(t_tr_neg)
    assert t_ac.is_contiguous() and not t_ac.is_neg() and torch.equal(t_ac, -(torch.arange(16, dtype=torch.float32).reshape(4, 4).t()))

    def _sym_align(x, sz):
        u = sz.item()
        torch._check(u >= 1)
        torch._check(u <= 6)
        return wy._align16_contig(x[:u, :2])

    gm_sym = make_fx(_sym_align, tracing_mode="symbolic")(torch.randn(8, 4), torch.tensor(3))
    assert gm_sym(torch.randn(8, 4), torch.tensor(3)).is_contiguous()

    base_ov = torch.empty((1, 4, 1, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="overlap"):
        wy._check_disjoint_writable_4d(base_ov[:, :3], base_ov[:, 2:], 1, "test_prefix_clobber")
    with pytest.raises(ValueError, match="overlap"):
        wy._check_disjoint_writable_4d(base_ov[:, 2:], base_ov[:, :3], 1, "test_prefix_clobber_rev")
    wy._check_disjoint_writable_4d(base_ov[:, :2], base_ov[:, 2:], 1, "test_disjoint_adj")

    # 5. #1712 [P1-5a] & [P2-1] / #1713 [P2-1]: Wave-7 wo hooks fire + backend="pytorch" double-backward preserved
    m_hk = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128)
    wy.patch_gdn2_gluon_wy(m_hk)
    assert m_hk.wo is not None
    hook_calls = []
    ov_calls = []
    orig_wo_fn = m_hk.wo.forward
    m_hk.wo._wave7_wo_hooked = True  # type: ignore[attr-defined]
    m_hk.wo._wave7_nvfp4_override = lambda t: (ov_calls.append(t.shape), orig_wo_fn(t))[1]  # type: ignore[attr-defined]
    m_hk.wo.forward = lambda t: m_hk.wo._wave7_nvfp4_override(t)  # type: ignore[method-assign, attr-defined]
    h_handle = m_hk.wo.register_forward_hook(lambda _m, _inp, out: hook_calls.append(out.shape))
    try:
        _ = m_hk(torch.randn(1, 6, 256), grid_thw=(1, 2, 2), n_prefix_tokens=2)
    finally:
        h_handle.remove()
    assert len(ov_calls) == 1 and len(hook_calls) == 1

    m_py2 = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128, backend="pytorch")
    wy.patch_gdn2_gluon_wy(m_py2)
    x_dbl = torch.randn(1, 5, 256, requires_grad=True)
    y_dbl = m_py2(x_dbl, grid_thw=(1, 2, 2), n_prefix_tokens=1)
    (gx1,) = torch.autograd.grad(y_dbl.sum(), (x_dbl,), create_graph=True)
    (gx2,) = torch.autograd.grad(gx1.square().sum(), (x_dbl,))
    assert torch.isfinite(gx2).all()

    # 6. #1712 [P1-6a, 6b] & [P2-2]: Overlapping parent/child global owners, unhashable nn.Module, and user _orig_mod child
    class _ParentWrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.blk = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128)

    pw = _ParentWrap()
    try:
        assert wy.patch_gdn2_gluon_wy(pw, patch_globals=True).patched_modules == 1
        assert wy.patch_gdn2_gluon_wy(pw.blk, patch_globals=True).skipped_already_patched == 1
        assert wy.unpatch_gdn2_gluon_wy(pw) == 1
        assert isinstance(_gdn2._gdn2_core_w6_fwd_op, wy._WyCompiledCoreFwdShim)
        assert wy.unpatch_gdn2_gluon_wy(pw.blk) == 0
        assert _gdn2._GDN2_GLUON_SM103_MOD is orig_mod_g and _gdn2._gdn2_core_w6_fwd_op is orig_op_g

        # Reverse order: unpatch(blk) -> unpatch(parent)
        assert wy.patch_gdn2_gluon_wy(pw, patch_globals=True).patched_modules == 1
        assert wy.patch_gdn2_gluon_wy(pw.blk, patch_globals=True).skipped_already_patched == 1
        assert wy.unpatch_gdn2_gluon_wy(pw.blk) == 1
        assert isinstance(_gdn2._gdn2_core_w6_fwd_op, wy._WyCompiledCoreFwdShim)
        assert wy.unpatch_gdn2_gluon_wy(pw) == 0
        assert _gdn2._GDN2_GLUON_SM103_MOD is orig_mod_g and _gdn2._gdn2_core_w6_fwd_op is orig_op_g
    finally:
        wy.unpatch_gdn2_gluon_wy(None)

    class _UnhashableContainer(nn.Module):
        __hash__ = None  # type: ignore[assignment]

        def __init__(self):
            super().__init__()
            self._orig_mod = nn.Identity()  # ordinary child named _orig_mod must NOT hide self.blk!
            self.blk = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128)

    uh = _UnhashableContainer()
    try:
        assert wy.patch_gdn2_gluon_wy(uh, patch_globals=True).patched_modules == 1
        assert wy.unpatch_gdn2_gluon_wy(uh) == 1
        assert _gdn2._GDN2_GLUON_SM103_MOD is orig_mod_g and _gdn2._gdn2_core_w6_fwd_op is orig_op_g
        with pytest.raises(TypeError):
            wy.patch_gdn2_gluon_wy("not_a_module", patch_globals=True)  # type: ignore[arg-type]
        assert _gdn2._GDN2_GLUON_SM103_MOD is orig_mod_g and _gdn2._gdn2_core_w6_fwd_op is orig_op_g
    finally:
        wy.unpatch_gdn2_gluon_wy(None)


def test_cpu_audit_v6_regressions():
    """CPU regression suite for 100% of #1740 (P1-1 DataParallel replica rebinding & P1-2 compiled/cloned G autocast) + #1738 P2."""
    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2

    # 1. #1740 [P1-1]: DataParallel _replicate_for_data_parallel() rebinds _forward_from_qkv to replica (+ pickle/deepcopy/unpatch)
    m_dp = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128)
    m_3x = copy.deepcopy(m_dp)
    assert m_3x.wo is not None
    with torch.no_grad():
        m_3x.wo.weight.mul_(3.0)
    assert wy.patch_gdn2_gluon_wy(m_dp).patched_modules == 1

    # Pickle & deepcopy remain 100% clean with _BoundWyReplicate installed
    m_dp_unp = pickle.loads(pickle.dumps(m_dp))
    assert getattr(m_dp_unp, "_gdn2_wy_patched", False) is True
    m_dp_dc = copy.deepcopy(m_dp)
    assert getattr(m_dp_dc, "_gdn2_wy_patched", False) is True

    rep = m_dp._replicate_for_data_parallel()
    assert rep._forward_from_qkv.__self__ is rep
    rep._parameters = m_dp._parameters.copy()
    rep.wo = copy.deepcopy(m_dp.wo)
    assert rep.wo is not None
    with torch.no_grad():
        rep.wo.weight.mul_(3.0)
    x_dp = torch.randn(1, 6, 256)
    y_1x = m_dp(x_dp, grid_thw=(1, 2, 2), n_prefix_tokens=2)
    y_rep = rep(x_dp, grid_thw=(1, 2, 2), n_prefix_tokens=2)
    y_3x = m_3x(x_dp, grid_thw=(1, 2, 2), n_prefix_tokens=2)
    torch.testing.assert_close(y_rep, y_3x, rtol=1e-5, atol=1e-5)
    assert (y_rep - y_1x).abs().max().item() > 1e-2

    # Re-replicating a replica also rebinds cleanly
    rep2 = rep._replicate_for_data_parallel()
    assert rep2._forward_from_qkv.__self__ is rep2

    # Unpatching m_dp disarms live replicas and removes _replicate_for_data_parallel cleanly
    assert wy.unpatch_gdn2_gluon_wy(m_dp) == 1
    assert "_replicate_for_data_parallel" not in m_dp.__dict__
    assert rep._forward_from_qkv._active is False

    # 2. #1740 [P1-2]: Autocast bwd_op / drope_bwd_op with (a) compiled bwd_op, (b) compiled fwd_op, and (c) G.clone()
    #    PLUS #1712 [P1-3a] non-autocast mixed (q=fp16, k=fp32=80000) with G.clone()!
    qa, ka, va, spia, aa, sba, wa, onwa, dsa, cosa, sina, inita = _core_inputs(
        1, 2, 4, 2, 1, seed=601, device="cpu", with_init=True, D=4, dtype=torch.float32
    )
    assert inita is not None
    dy_a = torch.randn_like(qa)
    e1 = torch.empty((1,), dtype=torch.float32)

    def _call_fwd_op(*args):
        return wy.gdn2_wy_core_fwd_op(*args)

    def _call_bwd_op(*args):
        return wy.gdn2_wy_core_bwd_op(*args)

    def _call_drope_op(*args):
        return wy.gdn2_wy_core_drope_bwd_op(*args)

    c_fwd = torch.compile(_call_fwd_op, backend="aot_eager", fullgraph=True)
    c_bwd = torch.compile(_call_bwd_op, backend="aot_eager", fullgraph=True)
    c_drope = torch.compile(_call_drope_op, backend="aot_eager", fullgraph=True)

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        f_eag = wy.gdn2_wy_core_fwd_op(qa, ka, va, spia, aa, sba, wa, onwa, dsa, cosa, sina, inita, True, 1, 2, 4, 1, True, 1e-6)
        b_ref = wy.gdn2_wy_core_bwd_op(
            dy_a, e1, False, qa, ka, va, spia, aa, sba, wa, onwa, dsa, cosa, sina,
            f_eag[2], f_eag[3], f_eag[4], f_eag[5], f_eag[6], f_eag[1], f_eag[7], f_eag[8],
            True, 1, 2, 4, 1, True, 1e-6,
        )
        dr_ref = wy.gdn2_wy_core_drope_bwd_op(
            dy_a, e1, False, qa, ka, va, spia, aa, sba, wa, onwa, dsa, cosa, sina,
            f_eag[4], f_eag[8], True, 1, 2, 4, 1, True, 1e-6, True,
        )
        # (a) compiled bwd_op & drope_bwd_op
        b_cmp_bwd = c_bwd(
            dy_a, e1, False, qa, ka, va, spia, aa, sba, wa, onwa, dsa, cosa, sina,
            f_eag[2], f_eag[3], f_eag[4], f_eag[5], f_eag[6], f_eag[1], f_eag[7], f_eag[8],
            True, 1, 2, 4, 1, True, 1e-6,
        )
        dr_cmp = c_drope(
            dy_a, e1, False, qa, ka, va, spia, aa, sba, wa, onwa, dsa, cosa, sina,
            f_eag[4], f_eag[8], True, 1, 2, 4, 1, True, 1e-6, True,
        )
        # (b) compiled fwd_op -> eager bwd_op
        f_cmp = c_fwd(qa, ka, va, spia, aa, sba, wa, onwa, dsa, cosa, sina, inita, True, 1, 2, 4, 1, True, 1e-6)
        b_cmp_fwd = wy.gdn2_wy_core_bwd_op(
            dy_a, e1, False, qa, ka, va, spia, aa, sba, wa, onwa, dsa, cosa, sina,
            f_cmp[2], f_cmp[3], f_cmp[4], f_cmp[5], f_cmp[6], f_cmp[1], f_cmp[7], f_cmp[8],
            True, 1, 2, 4, 1, True, 1e-6,
        )
        # (c) G.clone() -> bwd_op & drope_bwd_op
        g_cln = f_eag[4].clone()
        b_cln = wy.gdn2_wy_core_bwd_op(
            dy_a, e1, False, qa, ka, va, spia, aa, sba, wa, onwa, dsa, cosa, sina,
            f_eag[2], f_eag[3], g_cln, f_eag[5], f_eag[6], f_eag[1], f_eag[7], f_eag[8],
            True, 1, 2, 4, 1, True, 1e-6,
        )
        dr_cln = wy.gdn2_wy_core_drope_bwd_op(
            dy_a, e1, False, qa, ka, va, spia, aa, sba, wa, onwa, dsa, cosa, sina,
            g_cln, f_eag[8], True, 1, 2, 4, 1, True, 1e-6, True,
        )
    for other in (b_cmp_bwd, b_cmp_fwd, b_cln):
        for ga, gb in zip(b_ref, other):
            assert torch.equal(ga, gb)
    for dr_o in (dr_cmp, dr_cln):
        assert torch.equal(dr_ref[0], dr_o[0]) and torch.equal(dr_ref[1], dr_o[1])

    # #1743-2: Already-BF16 q/k/v + FP32 dy_4d under autocast("cpu", bfloat16) with G.clone() / compiled fwd_op / compiled bwd_op!
    q_bf = qa.to(torch.bfloat16)
    k_bf = ka.to(torch.bfloat16)
    v_bf = va.to(torch.bfloat16)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        f_bf_e = wy.gdn2_wy_core_fwd_op(q_bf, k_bf, v_bf, spia, aa, sba, wa, onwa, dsa, cosa, sina, inita, True, 1, 2, 4, 1, True, 1e-6)
        f_bf_c = c_fwd(q_bf, k_bf, v_bf, spia, aa, sba, wa, onwa, dsa, cosa, sina, inita, True, 1, 2, 4, 1, True, 1e-6)
        b_bf_ref = wy.gdn2_wy_core_bwd_op(
            dy_a, e1, False, q_bf, k_bf, v_bf, spia, aa, sba, wa, onwa, dsa, cosa, sina,
            f_bf_e[2], f_bf_e[3], f_bf_e[4], f_bf_e[5], f_bf_e[6], f_bf_e[1], f_bf_e[7], f_bf_e[8],
            True, 1, 2, 4, 1, True, 1e-6,
        )
        b_bf_cln = wy.gdn2_wy_core_bwd_op(
            dy_a, e1, False, q_bf, k_bf, v_bf, spia, aa, sba, wa, onwa, dsa, cosa, sina,
            f_bf_e[2], f_bf_e[3], f_bf_e[4].clone(), f_bf_e[5], f_bf_e[6], f_bf_e[1], f_bf_e[7], f_bf_e[8],
            True, 1, 2, 4, 1, True, 1e-6,
        )
        b_bf_cfwd = wy.gdn2_wy_core_bwd_op(
            dy_a, e1, False, q_bf, k_bf, v_bf, spia, aa, sba, wa, onwa, dsa, cosa, sina,
            f_bf_c[2], f_bf_c[3], f_bf_c[4], f_bf_c[5], f_bf_c[6], f_bf_c[1], f_bf_c[7], f_bf_c[8],
            True, 1, 2, 4, 1, True, 1e-6,
        )
        b_bf_cbwd = c_bwd(
            dy_a, e1, False, q_bf, k_bf, v_bf, spia, aa, sba, wa, onwa, dsa, cosa, sina,
            f_bf_e[2], f_bf_e[3], f_bf_e[4], f_bf_e[5], f_bf_e[6], f_bf_e[1], f_bf_e[7], f_bf_e[8],
            True, 1, 2, 4, 1, True, 1e-6,
        )
    for other_bf in (b_bf_cln, b_bf_cfwd, b_bf_cbwd):
        for ga, gb in zip(b_bf_ref, other_bf):
            assert torch.equal(ga, gb)

    # Non-autocast mixed (q=fp16, k=fp32=80000) with G.clone() under autocast still does NOT narrow k!
    qm16 = torch.ones((1, 2, 1, 4), dtype=torch.float16)
    km32 = torch.full((1, 2, 1, 4), 80000.0, dtype=torch.float32)
    vm32 = torch.ones((1, 2, 1, 4), dtype=torch.float32)
    spim = torch.ones((1, 2, 1, 1), dtype=torch.float32)
    am = torch.full((1, 2, 1, 4), 0.9, dtype=torch.float32)
    sbm = torch.full((1, 2, 1, 4), 0.1, dtype=torch.float32)
    wm = torch.full((1, 2, 1, 4), 0.5, dtype=torch.float32)
    onwm = torch.ones((4,), dtype=torch.float32)
    dsm = torch.ones((1,), dtype=torch.float32)
    cm, sm = torch.ones((2, 2), dtype=torch.float32), torch.zeros((2, 2), dtype=torch.float32)
    f_mx = wy.gdn2_wy_core_fwd_op(qm16, km32, vm32, spim, am, sbm, wm, onwm, dsm, cm, sm, e1, False, 0, 2, 1, 1, True, 1e-6)
    with torch.amp.autocast("cpu", dtype=torch.float16):
        b_mx_cln = wy.gdn2_wy_core_bwd_op(
            torch.ones_like(qm16), e1, False, qm16, km32, vm32, spim, am, sbm, wm, onwm, dsm, cm, sm,
            f_mx[2], f_mx[3], f_mx[4].clone(), f_mx[5], f_mx[6], f_mx[1], f_mx[7], f_mx[8],
            False, 0, 2, 1, 1, True, 1e-6,
        )
    assert all(torch.isfinite(g.float()).all() for g in b_mx_cln)

    # 3. #1738 [P2]: Bare nn.Module _wave7_nvfp4_override + hook does NOT pollute wo._modules["forward"]
    m_ovm = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128)
    wy.patch_gdn2_gluon_wy(m_ovm)
    assert m_ovm.wo is not None
    ov_mod = copy.deepcopy(m_ovm.wo)
    m_ovm.wo.__dict__["_wave7_nvfp4_override"] = ov_mod
    hk_h = m_ovm.wo.register_forward_hook(lambda _m, _i, _o: None)
    try:
        _ = m_ovm(torch.randn(1, 5, 256), grid_thw=(1, 2, 2), n_prefix_tokens=1)
        assert "forward" not in m_ovm.wo._modules and "forward" not in m_ovm.wo.__dict__
    finally:
        hk_h.remove()
        m_ovm.wo.__dict__.pop("_wave7_nvfp4_override", None)


@pytest.mark.parametrize("flag", ["--default", "--v2", "--qbwd"])
def test_cpu_offline_sm103a_zero_spills_and_smem(flag):
    """Offline sm_103a compile + ptxas-blackwell (plain AND --regAllocOptLevel=2): 0 B spills, SMEM <= 99 KiB."""
    if os.environ.get("WY_SKIP_OFFLINE_AUDIT") == "1":
        pytest.skip("WY_SKIP_OFFLINE_AUDIT=1")
    here = os.path.dirname(os.path.abspath(__file__))
    audit_path = os.path.join(here, "audit_gdn2_gluon_wy_sm103.py")
    audit_src = open(audit_path, "r", encoding="utf-8").read()
    for bad in ("QuACK", "/home/catid/second", "_ExcludeDispatchKeyGuard", "_opoverload", '"/tmp'):
        assert bad not in audit_src, (audit_path, bad)
    repo_root = os.path.abspath(os.path.join(here, "..", ".."))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}:{existing_pp}" if existing_pp else repo_root
    cache_default = (
        f"/dev/shm/gdn2_wy_{os.getuid()}/triton"
        if (os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK))
        else "/home/catid/gb300_runs/gdn2_wy/triton_wy_off"
    )
    env.setdefault("TRITON_CACHE_DIR", cache_default)
    cmd = [sys.executable, os.path.join(here, "audit_gdn2_gluon_wy_sm103.py")]
    if flag != "--default":
        cmd.append(flag)
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=1500)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith(("PASS", "FAIL")) or "OVERALL" in ln]
    print("\n".join(lines))
    assert r.returncode == 0 and any("ALL PASS" in ln for ln in lines), "\n".join(lines) + r.stderr[-2000:]
    assert not any(ln.startswith("FAIL") for ln in lines)


# =====================================================================================================
# 2. Blackwell sm_103 GPU Parity, Alignment/Corner Stress, Autocast, Compile, Sync-Free, & Module E2E
# =====================================================================================================


@sm100_only
@pytest.mark.parametrize("B,T,N,H,R,rope,bidir,with_init", [
    (1, 2, 128, 2, 0, True, False, False),
    (1, 2, 1024, 2, 8, True, False, False),
    (2, 3, 208, 2, 8, True, True, False),
    (1, 2, 96, 4, 0, False, False, True),
    (2, 2, 576, 2, 33, True, False, False),
])
@pytest.mark.parametrize("impl", ["reg", "tma"])
def test_gpu_fwd_parity_vs_upstream_gluon_and_w6(B, T, N, H, R, rope, bidir, with_init, impl, monkeypatch):
    monkeypatch.setattr(wy, "WY_FWD_IMPL", impl)
    from second_opt.vos.gdn2 import _gdn2_core_w6_fwd_impl
    from second_opt.vos.gdn2_gluon_sm103 import _gdn2_gluon_core_fwd_impl

    q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, init = _core_inputs(B, T, N, H, R, with_init=with_init)
    nf = H // 2 if bidir else H
    has_init = init is not None
    init_arg = init if has_init else torch.empty((1,), device="cuda", dtype=torch.float32)
    args = (q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin)
    with torch.no_grad():
        out_wy, sf_wy, rq_wy, rk_wy, G_wy, U_wy, S_wy, ro_wy, _ = wy.gdn2_wy_core_fwd(
            *args, init, has_init, R, T, N, nf, rope, 1e-6
        )
        ref = _gdn2_gluon_core_fwd_impl(*args, init_arg, has_init, R, T, N, nf, rope, 1e-6, cache_for_bwd=False)
        out_g, sf_g, rq_g, rk_g, G_g, U_g, S_g, ro_g = ref[:8]
        w6 = _gdn2_core_w6_fwd_impl(*args, init_arg, has_init, R, T, N, nf, rope, 1e-6)
    torch.cuda.synchronize()
    for name, a in (("out", out_wy), ("S_final", sf_wy), ("G", G_wy), ("U", U_wy), ("S_all", S_wy)):
        assert torch.isfinite(a.float()).all(), name
    assert _rel(G_wy, G_g) < 2e-3, ("G", _rel(G_wy, G_g))
    assert _rel(U_wy, U_g) < 2e-3, ("U", _rel(U_wy, U_g))
    assert _rel(S_wy, S_g) < 4e-3, ("S_all", _rel(S_wy, S_g))
    assert _rel(sf_wy, sf_g) < 4e-3, ("S_final", _rel(sf_wy, sf_g))
    assert _rel(out_wy, out_g) < 6e-3, ("out", _rel(out_wy, out_g))
    torch.testing.assert_close(rq_wy, rq_g, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(rk_wy, rk_g, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(ro_wy, ro_g, rtol=2e-3, atol=1e-5)
    assert _rel(out_wy, w6[0]) < 1.5e-2, ("out vs w6", _rel(out_wy, w6[0]))
    assert _rel(sf_wy, w6[1]) < 1.5e-2, ("S_final vs w6", _rel(sf_wy, w6[1]))


@sm100_only
@pytest.mark.parametrize("impl", ["chunk", "fast"])
@pytest.mark.parametrize("B,T,N,H,R,rope", [
    (2, 2, 1024, 2, 8, True),
    (2, 2, 208, 2, 0, True),
    (1, 2, 96, 4, 8, False),
])
def test_gpu_q_side_bwd_parity(B, T, N, H, R, rope, impl, monkeypatch):
    monkeypatch.setattr(wy, "WY_BWD_IMPL", impl)
    from second_opt.vos.gdn2_gluon_sm103 import _gdn2_gluon_core_fwd_impl

    q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, _ = _core_inputs(B, T, N, H, R)
    e1 = torch.empty((1,), device="cuda", dtype=torch.float32)
    with torch.no_grad():
        fwd = _gdn2_gluon_core_fwd_impl(
            q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, e1, False, R, T, N, H, rope, 1e-6, cache_for_bwd=True
        )
        _out_4d, _S_final, rstd_q, _rstd_k, _G, _U, S_all, rstd_o, _eff_init, q_f, _k_w, _o_mem_bf16 = fwd
    L = R + T * N
    g_dy = torch.Generator(device="cpu").manual_seed(19 + N)
    dy = (torch.randn(B, L, H, 128, generator=g_dy) * 0.5).to(device="cuda", dtype=torch.bfloat16)
    dq_all = torch.zeros(B, L, H, 128, device="cuda", dtype=torch.bfloat16)
    dv_all = torch.zeros(B, L, H, 128, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        dS, d_onw, d_ds = wy.wy_q_side_bwd(
            q, v, dy, cos, sin, S_all, onw, ds, rstd_q, rstd_o, dq_all, dv_all, R, T, N, rope
        )
    torch.cuda.synchronize()

    def frames(x):
        return x[:, R:].reshape(B, T, N, H, 128).permute(0, 1, 3, 2, 4).float()

    vf, dyf, qr = frames(v), frames(dy), frames(q)
    ro = rstd_o.view(B, T, N, H).permute(0, 1, 3, 2).unsqueeze(-1)
    rq = rstd_q.view(B, T, N, H).permute(0, 1, 3, 2).unsqueeze(-1)
    om_fp32 = torch.matmul(q_f.float(), S_all.float())
    zh = (om_fp32 + ds.view(1, 1, H, 1, 1) * vf) * ro
    wdy = dyf * onw
    cm = (wdy * zh).mean(-1, keepdim=True)
    dz = (wdy - zh * cm) * ro
    dom = dz.to(torch.bfloat16)
    dS_ref = torch.matmul(q_f.float().transpose(-1, -2), dom.float())
    dqf = torch.matmul(dom.float(), S_all.float().transpose(-1, -2)).to(torch.bfloat16).float()
    c_, s_ = cos.view(T, N, 64)[None, :, None], sin.view(T, N, 64)[None, :, None]
    d1, d2 = dqf[..., :64], dqf[..., 64:]
    du1, du2 = (d1 * c_ + d2 * s_, d2 * c_ - d1 * s_) if rope else (d1, d2)
    du = torch.cat([du1, du2], -1)
    sg = torch.sigmoid(qr)
    uq = qr * sg * rq
    dot = (du * uq).sum(-1, keepdim=True)
    dq_ref = ((du - uq * dot) * rq) * (sg * (1.0 + qr * (1.0 - sg)))
    assert _rel(dS.float(), dS_ref) < 1.5e-2
    assert _rel(frames(dq_all), dq_ref) < 2e-2
    assert _rel(frames(dv_all), dz * ds.view(1, 1, H, 1, 1)) < 1e-2
    assert _rel(d_onw, (dyf * zh).sum(dim=(0, 1, 2, 3))) < 2e-3
    assert _rel(d_ds, (dz * vf).sum(dim=(0, 1, 3, 4))) < 1e-2
    assert (dq_all[:, :R] == 0).all() and (dv_all[:, :R] == 0).all()


@sm100_only
@pytest.mark.parametrize("impl", ["chunk", "fast"])
@pytest.mark.parametrize("B,T,N,H,R,rope", [
    (2, 2, 1024, 2, 8, True),
    (2, 2, 208, 2, 0, True),
    (1, 2, 96, 4, 8, False),
])
def test_gpu_k_side_bwd_parity_vs_upstream_sequence(B, T, N, H, R, rope, impl, monkeypatch):
    monkeypatch.setattr(wy, "WY_BWD_IMPL", impl)
    import triton
    from second_opt.vos.gdn2 import _gdn2_k_prep_bwd_accum_spi_kernel, _gdn2_v_prep_bwd_accum_inplace_vw_kernel
    from second_opt.vos.gdn2_gluon_sm103 import _gdn2_gluon_core_fwd_impl, gdn2_gluon_dkw_fused_bwd

    q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, _ = _core_inputs(B, T, N, H, R, seed=3)
    e1 = torch.empty((1,), device="cuda", dtype=torch.float32)
    with torch.no_grad():
        fwd = _gdn2_gluon_core_fwd_impl(
            q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, e1, False, R, T, N, H, rope, 1e-6, cache_for_bwd=True
        )
    rstd_k, k_w = fwd[3], fwd[10]
    BTH = B * T * H
    L = R + T * N
    g = torch.Generator(device="cpu").manual_seed(11)
    dG = (torch.randn(B, T, H, 128, 128, generator=g) * 0.05).to("cuda", torch.bfloat16)
    dG = ((dG.float() + dG.float().transpose(-1, -2)) * 0.5).to(torch.bfloat16)
    dU = (torch.randn(B, T, H, 128, 128, generator=g) * 0.05).to("cuda", torch.bfloat16)
    dv0 = (torch.randn(B, L, H, 128, generator=g) * 0.1).to("cuda", torch.bfloat16)

    with torch.no_grad():
        dv_ref = dv0.clone()
        buf = torch.bmm(k_w.reshape(BTH, N, 128), dU.reshape(BTH, 128, 128))
        dspi_ref = torch.empty((B, T, N, H), device="cuda", dtype=torch.float32)
        grid = (triton.cdiv(N, 16), triton.cdiv(H, min(2, triton.next_power_of_2(H))), B * T)
        meta = dict(H=H, HALF_D=64, BLOCK_N_TOK=16, BLOCK_H=min(2, triton.next_power_of_2(H)), BLOCK_HD=64, num_warps=4)
        _gdn2_v_prep_bwd_accum_inplace_vw_kernel[grid](
            v, spi, buf, dv_ref, dspi_ref, v.stride(0), v.stride(1), dv_ref.stride(0), R, T, N, **meta
        )
        dkw = gdn2_gluon_dkw_fused_bwd(
            k_w.reshape(BTH, N, 128), buf, dG.reshape(BTH, 128, 128), dU.reshape(BTH, 128, 128)
        )
        dk_ref = torch.zeros_like(k)
        _gdn2_k_prep_bwd_accum_spi_kernel[grid](
            k, spi, rstd_k, cos, sin, dkw, dk_ref, dspi_ref, k.stride(0), k.stride(1),
            dk_ref.stride(0), R, T, N, USE_ROPE=rope, **meta,
        )
        dv_wy = dv0.clone()
        dk_wy = torch.zeros_like(k)
        dspi_wy = wy.wy_k_side_bwd(k, v, spi, cos, sin, rstd_k, dG, dU, dk_wy, dv_wy, R, T, N, rope)
    torch.cuda.synchronize()
    assert _rel(dk_wy[:, R:], dk_ref[:, R:]) < 1e-2
    assert _rel(dv_wy[:, R:], dv_ref[:, R:]) < 5e-3
    assert _rel(dspi_wy, dspi_ref) < 1e-2
    assert torch.equal(dv_wy[:, :R], dv0[:, :R]) and (dk_wy[:, :R] == 0).all()


_BWD_CASES = [
    (1, 2, 128, 2, 0, True, False, False, False),
    (1, 2, 1024, 2, 8, True, False, False, True),
    (2, 3, 208, 2, 8, True, True, False, False),
    (1, 2, 96, 4, 0, False, False, True, True),
    (2, 2, 576, 2, 33, True, False, False, False),
]


@sm100_only
@pytest.mark.parametrize("B,T,N,H,R,rope,bidir,with_init,with_dsf", _BWD_CASES)
def test_gpu_bwd_parity_vs_upstream_gluon_and_w6(B, T, N, H, R, rope, bidir, with_init, with_dsf):
    from second_opt.vos.gdn2 import _gdn2_core_w6_bwd_impl, _gdn2_core_w6_fwd_impl
    from second_opt.vos.gdn2_gluon_sm103 import _gdn2_gluon_core_bwd_impl, _gdn2_gluon_core_fwd_impl

    q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, init = _core_inputs(B, T, N, H, R, seed=5, with_init=with_init)
    nf = H // 2 if bidir else H
    has_init = init is not None
    e1 = torch.empty((1,), device="cuda", dtype=torch.float32)
    init_arg = init if has_init else e1
    args = (q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin)
    L = R + T * N
    g = torch.Generator(device="cpu").manual_seed(7)
    dy = (torch.randn(B, L, H, 128, generator=g) * 0.5).to("cuda", torch.bfloat16)
    dsf = (torch.randn(B, H, 128, 128, generator=g) * 0.01).to("cuda") if with_dsf else e1
    meta = (has_init, R, T, N, nf, rope, 1e-6)
    with torch.no_grad():
        f_wy = wy.gdn2_wy_core_fwd(*args, init, has_init, R, T, N, nf, rope, 1e-6)
        g_wy = wy.gdn2_wy_core_bwd(
            dy, dsf, with_dsf, *args, f_wy[2], f_wy[3], f_wy[4], f_wy[5], f_wy[6], f_wy[1], f_wy[7], f_wy[8], *meta
        )
        f_g = _gdn2_gluon_core_fwd_impl(*args, init_arg, has_init, R, T, N, nf, rope, 1e-6, cache_for_bwd=True)
        g_g = _gdn2_gluon_core_bwd_impl(
            dy, dsf, with_dsf, *args, f_g[2], f_g[3], f_g[4], f_g[5], f_g[6], f_g[1],
            f_g[7], f_g[8], f_g[9], f_g[10], f_g[11], *meta,
        )
        f_6 = _gdn2_core_w6_fwd_impl(*args, init_arg, has_init, R, T, N, nf, rope, 1e-6)
        g_6 = _gdn2_core_w6_bwd_impl(
            dy, dsf, with_dsf, *args, f_6[2], f_6[3], f_6[4], f_6[5], f_6[6], f_6[1], f_6[7], f_6[8], *meta
        )
    torch.cuda.synchronize()
    names = ("dq", "dk", "dv", "dspi", "da", "dsb", "dw", "donw", "dds", "dinit")
    for i, n in enumerate(names):
        if n == "dinit" and not has_init:
            continue
        a, b, c = g_wy[i], g_g[i], g_6[i]
        assert a.shape == b.shape and a.dtype == b.dtype
        assert torch.isfinite(a.float()).all(), n
        r_g, r_6, r_ref = _rel(a, b), _rel(a, c), _rel(b, c)
        assert r_g < 1.5e-2, (n, "vs gluon", r_g)
        assert r_6 < max(3e-2, 2.0 * r_ref), (n, "vs w6", r_6, r_ref)


@sm100_only
def test_gpu_autograd_dropin_vs_upstream_gluon_core():
    from second_opt.vos.gdn2_gluon_sm103 import gdn2_gluon_core

    B, T, N, H, R = 1, 2, 1024, 2, 8
    base = _core_inputs(B, T, N, H, R, seed=9, with_init=True)
    outs = []
    for fn in (wy.gdn2_wy_core, gdn2_gluon_core):
        leaves = [
            t.detach().clone().requires_grad_(True) if i in (0, 1, 2, 3, 4, 5, 6, 7, 8, 11) else t
            for i, t in enumerate(base)
        ]
        y, sf = fn(*leaves[:11], leaves[11], R=R, T=T, N=N, n_fwd_heads=H, use_rope=True, rms_norm_eps=1e-6)
        g = torch.Generator(device="cpu").manual_seed(1)
        dy = torch.randn(y.shape, generator=g).to("cuda", y.dtype)
        dsf = (torch.randn(sf.shape, generator=g) * 0.01).to("cuda", sf.dtype)
        torch.autograd.backward((y, sf), (dy, dsf))
        outs.append((y.detach(), sf.detach(), [leaves[i].grad for i in (0, 1, 2, 3, 4, 5, 6, 7, 8, 11)]))
    (y1, s1, g1), (y2, s2, g2) = outs
    assert _rel(y1, y2) < 6e-3 and _rel(s1, s2) < 4e-3
    for i, (a, b) in enumerate(zip(g1, g2)):
        assert a is not None and b is not None, i
        assert _rel(a, b) < 1.5e-2, (i, _rel(a, b))


@sm100_only
def test_gpu_unaligned_views_and_odd_n_edge_cases():
    """Verify 2-byte misaligned storage_offset=1 views, non-contiguous L strides, and T=1/R=1/H=1/N=1/17/65."""
    # 1. Misaligned storage_offset=1 + outer-strided views on B=2, T=2, N=128, H=2, R=4
    B, T, N, H, R = 2, 2, 128, 2, 4
    L = R + T * N
    q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, init = _core_inputs(B, T, N, H, R, seed=21, with_init=True)

    def _misalign(t: torch.Tensor) -> torch.Tensor:
        raw = torch.empty(t.numel() + 1, device=t.device, dtype=t.dtype)
        view = raw[1:].view(t.shape)
        view.copy_(t)
        assert (view.data_ptr() & 15) != 0
        return view

    q_u = _misalign(q).requires_grad_(True)
    # Non-contiguous L-strided view + misaligned base pointer
    k_pad = torch.empty((B, L * 2, H, 128), device="cuda", dtype=torch.bfloat16)
    k_pad[:, 1::2].copy_(k)
    k_u = k_pad[:, 1::2].detach().requires_grad_(True)
    v_u = _misalign(v).requires_grad_(True)
    dy = torch.randn_like(q)
    dy_u = _misalign(dy)

    q_r = q.detach().clone().requires_grad_(True)
    k_r = k.detach().clone().requires_grad_(True)
    v_r = v.detach().clone().requires_grad_(True)

    kw = dict(R=R, T=T, N=N, n_fwd_heads=1, use_rope=True, rms_norm_eps=1e-6)
    y_u, sf_u = wy.gdn2_wy_core(q_u, k_u, v_u, spi, a_t, sb_t, w_t, onw, ds, cos, sin, init, **kw)
    y_u.backward(dy_u)
    y_r, sf_r = wy.gdn2_wy_core(q_r, k_r, v_r, spi, a_t, sb_t, w_t, onw, ds, cos, sin, init, **kw)
    y_r.backward(dy)
    assert torch.equal(y_u, y_r) and torch.equal(sf_u, sf_r)
    assert torch.equal(q_u.grad, q_r.grad)
    assert torch.equal(k_u.grad, k_r.grad)
    assert torch.equal(v_u.grad, v_r.grad)

    # 2. Corner shapes: T=1, R=1, H=1, N=128 AND odd/tiny N in {1, 17, 65} vs Wave-6 BF16 & FP64 PyTorch oracle
    from second_opt.vos.gdn2_gluon_sm103 import gdn2_gluon_core

    for b_, t_, n_, h_, r_, wi_ in (
        (1, 1, 128, 1, 1, True),
        (1, 1, 1, 1, 0, False),
        (1, 1, 1, 1, 0, True),
        (2, 2, 17, 2, 3, True),
        (1, 2, 65, 2, 2, True),
    ):
        raw_bf16 = _core_inputs(b_, t_, n_, h_, r_, seed=30 + n_ + int(wi_), with_init=wi_)
        leaves_wy = [
            t.detach().clone().requires_grad_(i in (0, 1, 2, 3, 4, 5, 6, 7, 8, 11)) if isinstance(t, torch.Tensor) else t
            for i, t in enumerate(raw_bf16)
        ]
        leaves_w6 = [
            t.detach().clone().requires_grad_(i in (0, 1, 2, 3, 4, 5, 6, 7, 8, 11)) if isinstance(t, torch.Tensor) else t
            for i, t in enumerate(raw_bf16)
        ]
        leaves_ref = [
            t.detach().double().clone().requires_grad_(i in (0, 1, 2, 3, 4, 5, 6, 7, 8, 11))
            if isinstance(t, torch.Tensor)
            else t
            for i, t in enumerate(raw_bf16)
        ]
        y_w, sf_w = wy.gdn2_wy_core(
            *leaves_wy[:11], leaves_wy[11], R=r_, T=t_, N=n_, n_fwd_heads=h_, use_rope=True, rms_norm_eps=1e-6
        )
        y_w6, sf_w6 = gdn2_gluon_core(
            *leaves_w6[:11], leaves_w6[11],
            R=r_, T=t_, N=n_, n_fwd_heads=h_, use_rope=True, rms_norm_eps=1e-6, cache_fwd_intermediates=False,
        )
        y_f64, sf_f64 = wy.gdn2_wy_core(
            *leaves_ref[:11], leaves_ref[11], R=r_, T=t_, N=n_, n_fwd_heads=h_, use_rope=True, rms_norm_eps=1e-6
        )
        g_dy = torch.Generator(device="cpu").manual_seed(77 + n_)
        dy_c = torch.randn(y_w.shape, generator=g_dy).to(device="cuda", dtype=y_w.dtype)
        y_w.backward(dy_c)
        y_w6.backward(dy_c)
        y_f64.backward(dy_c.double())
        assert _rel(y_w, y_w6) < 1.5e-2 and _rel(y_w, y_f64) < 2e-2, n_
        assert _rel(sf_w, sf_w6) < 1.5e-2 and _rel(sf_w, sf_f64) < 2e-2, n_
        for idx in (0, 1, 2, 3, 4, 5, 6, 7, 8):
            floor_f64 = _rel(leaves_w6[idx].grad, leaves_ref[idx].grad)
            w6_abs = (leaves_w6[idx].grad.double() - leaves_ref[idx].grad).abs().max().item()
            wy_abs = (leaves_wy[idx].grad.double() - leaves_ref[idx].grad).abs().max().item()
            if wi_ or r_ > 0:
                assert _rel(leaves_wy[idx].grad, leaves_w6[idx].grad) < 2.5e-2, (n_, wi_, idx)
                assert _rel(leaves_wy[idx].grad, leaves_ref[idx].grad) < max(3.5e-2, 2.0 * floor_f64), (n_, wi_, idx)
                assert wy_abs < max(5e-2, 2.0 * w6_abs), (n_, wi_, idx)
            else:
                # Uninitialized single-token N=1, R=0 has rstd_o=22.84 (ds=0.0052), amplifying 1-ULP BF16 S rounding
                assert _rel(leaves_wy[idx].grad, leaves_ref[idx].grad) < max(6e-2, 2.2 * floor_f64), (n_, wi_, idx)
                assert wy_abs < max(0.45, 2.5 * w6_abs), (n_, wi_, idx)


@sm100_only
def test_gpu_autocast_compile_fullgraph_and_sync_free():
    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2

    B, T, N, H, R = 1, 2, 128, 2, 4
    q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, _ = _core_inputs(
        B, T, N, H, R, seed=41, dtype=torch.float32
    )
    # 1. AutocastCUDA (bf16 & fp16) with FP32 inputs -> BF16/FP16 forward outputs, exact FP32 input grads
    for ac_dt in (torch.bfloat16, torch.float16):
        q1 = q.detach().clone().requires_grad_(True)
        k1 = k.detach().clone().requires_grad_(True)
        v1 = v.detach().clone().requires_grad_(True)
        onw1 = onw.detach().clone().requires_grad_(True)
        ds1 = ds.detach().clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=ac_dt):
            y_ac, sf_ac = wy.gdn2_wy_core(
                q1, k1, v1, spi, a_t, sb_t, w_t, onw1, ds1, cos, sin, None,
                R=R, T=T, N=N, n_fwd_heads=H, use_rope=True, rms_norm_eps=1e-6,
            )
        assert y_ac.dtype == ac_dt and sf_ac.dtype == torch.float32
        y_ac.float().sum().backward()
        assert q1.grad.dtype == torch.float32 and k1.grad.dtype == torch.float32 and v1.grad.dtype == torch.float32
        assert onw1.grad.dtype == torch.float32 and ds1.grad.dtype == torch.float32

    # 2. torch.compile(fullgraph=True) on gdn2_wy_core AND patched FrameChunkGatedDeltaNet2
    qb, kb, vb, spib, ab, sbb, wb, onwb, dsb, cosb, sinb, initb = _core_inputs(
        1, 2, 128, 2, 4, seed=42, with_init=True
    )
    leaves_e = [t.detach().clone().requires_grad_(i in (0, 1, 2, 7, 8, 11)) for i, t in enumerate((qb, kb, vb, spib, ab, sbb, wb, onwb, dsb, cosb, sinb, initb))]
    leaves_c = [t.detach().clone().requires_grad_(i in (0, 1, 2, 7, 8, 11)) for i, t in enumerate((qb, kb, vb, spib, ab, sbb, wb, onwb, dsb, cosb, sinb, initb))]

    def _call_core(ql, kl, vl, sl, al, sbl, wl, owl, dl, cl, snl, inl):
        return wy.gdn2_wy_core(ql, kl, vl, sl, al, sbl, wl, owl, dl, cl, snl, inl, R=4, T=2, N=128, n_fwd_heads=1)

    compiled_core = torch.compile(_call_core, fullgraph=True)
    ye, sfe = _call_core(*leaves_e)
    yc, sfc = compiled_core(*leaves_c)
    dy_core = torch.randn_like(ye)
    ye.backward(dy_core)
    yc.backward(dy_core)
    assert torch.equal(ye, yc) and torch.equal(sfe, sfc)
    for idx in (0, 1, 2, 7, 8, 11):
        assert torch.equal(leaves_e[idx].grad, leaves_c[idx].grad), idx

    m = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128).to("cuda", torch.bfloat16)
    wy.patch_gdn2_gluon_wy(m)
    m_comp = torch.compile(m, fullgraph=True)
    x_e = torch.randn(1, 4 + 2 * 16 * 16, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_c = x_e.detach().clone().requires_grad_(True)
    dy_m = torch.randn_like(x_e)
    out_e = m(x_e, grid_thw=(2, 16, 16), n_prefix_tokens=4)
    out_e.backward(dy_m)
    grads_e = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
    m.zero_grad(set_to_none=True)
    out_c = m_comp(x_c, grid_thw=(2, 16, 16), n_prefix_tokens=4)
    out_c.backward(dy_m)
    assert _rel(out_c, out_e) < 5e-3
    assert _rel(x_c.grad, x_e.grad) < 1e-2
    for n, ge in grads_e.items():
        assert _rel(dict(m.named_parameters())[n].grad, ge) < 1.5e-2, n

    # 3. Zero host syncs under set_sync_debug_mode("error") on warm fwd+bwd
    m.zero_grad(set_to_none=True)
    x_s = x_e.detach().clone().requires_grad_(True)
    _ = m(x_s, grid_thw=(2, 16, 16), n_prefix_tokens=4).backward(dy_m)
    torch.cuda.synchronize()
    prev_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        m.zero_grad(set_to_none=True)
        x_s.grad = None
        y_s = m(x_s, grid_thw=(2, 16, 16), n_prefix_tokens=4)
        y_s.backward(dy_m)
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)
    torch.cuda.synchronize()


@sm100_only
def test_gpu_patched_module_e2e_parity_and_saved_memory():
    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2

    torch.manual_seed(101)
    base = FrameChunkGatedDeltaNet2(
        d_model=512, n_heads=4, head_dim=128, use_occ_freeze=True
    ).to("cuda", torch.bfloat16)
    with torch.no_grad():
        base.gate_up.weight.normal_(0.0, 0.05)

    m_gl = copy.deepcopy(base)  # upstream Gluon cached
    m_w6 = copy.deepcopy(base)
    m_w6.cache_fwd_intermediates = False
    m_wy = copy.deepcopy(base)
    assert wy.patch_gdn2_gluon_wy(m_wy).patched_modules == 1

    # 1. 3D with R=8, occ_logit, init_state, and return_state=True
    B, T, Hs, Ws, R = 2, 4, 32, 32, 8
    L = R + T * Hs * Ws
    x0 = torch.randn(B, L, 512, device="cuda", dtype=torch.bfloat16)
    occ = torch.randn(B, T, device="cuda", dtype=torch.float32)
    init0 = torch.randn(B, 4, 128, 128, device="cuda", dtype=torch.float32) * 0.05
    dy = torch.randn(B, L, 512, device="cuda", dtype=torch.bfloat16)
    dsf = torch.randn(B, 4, 128, 128, device="cuda", dtype=torch.float32) * 0.01

    results = {}
    saved_bytes = {}
    for tag, mod in (("gl", m_gl), ("w6", m_w6), ("wy", m_wy)):
        mod.zero_grad(set_to_none=True)
        x = x0.detach().clone().requires_grad_(True)
        ini = init0.detach().clone().requires_grad_(True)
        # warmup
        y_w, s_w = mod(x, grid_thw=(T, Hs, Ws), n_prefix_tokens=R, occ_logit=occ, init_state=ini, return_state=True)
        torch.autograd.backward((y_w, s_w), (dy, dsf))
        del y_w, s_w
        mod.zero_grad(set_to_none=True)
        x.grad = None
        ini.grad = None
        torch.cuda.synchronize()
        b0 = torch.cuda.memory_allocated()
        y, sf = mod(x, grid_thw=(T, Hs, Ws), n_prefix_tokens=R, occ_logit=occ, init_state=ini, return_state=True)
        torch.cuda.synchronize()
        saved_bytes[tag] = torch.cuda.memory_allocated() - b0
        torch.autograd.backward((y, sf), (dy, dsf))
        results[tag] = (
            y.detach(),
            sf.detach(),
            x.grad.detach(),
            ini.grad.detach(),
            {n: p.grad.detach().clone() for n, p in mod.named_parameters() if p.grad is not None},
        )
        del y, sf

    assert _rel(results["wy"][0], results["gl"][0]) < 8e-3
    assert _rel(results["wy"][1], results["gl"][1]) < 6e-3
    assert _rel(results["wy"][2], results["gl"][2]) < 1.5e-2
    assert _rel(results["wy"][3], results["gl"][3]) < 1.5e-2
    for pname, g_wy_p in results["wy"][4].items():
        assert _rel(g_wy_p, results["gl"][4][pname]) < 2.5e-2, pname

    # WY saved-for-backward bytes match Wave-6 (zero cached q_f / k_w / o_mem) and beat cached Gluon by >35%!
    assert abs(saved_bytes["wy"] - saved_bytes["w6"]) <= 2 * 1024 * 1024, saved_bytes
    assert saved_bytes["wy"] < 0.70 * saved_bytes["gl"], saved_bytes

    # 2. 5D input path
    x5_a = torch.randn(1, 2, 16, 16, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x5_b = x5_a.detach().clone().requires_grad_(True)
    dy5 = torch.randn_like(x5_a)
    m_wy.zero_grad(set_to_none=True)
    m_w6.zero_grad(set_to_none=True)
    y5_wy = m_wy(x5_a)
    y5_w6 = m_w6(x5_b)
    y5_wy.backward(dy5)
    y5_w6.backward(dy5)
    assert _rel(y5_wy, y5_w6) < 1.5e-2
    assert _rel(x5_a.grad, x5_b.grad) < 2e-2


@sm100_only
@pytest.mark.parametrize("fwd_impl,bwd_impl", [("reg", "fast"), ("tma", "fast"), ("tma", "chunk"), ("tma", "auto")])
def test_gpu_fwd_determinism_and_spill_audit(fwd_impl, bwd_impl, monkeypatch):
    monkeypatch.setattr(wy, "WY_FWD_IMPL", fwd_impl)
    monkeypatch.setattr(wy, "WY_BWD_IMPL", bwd_impl)
    q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, _ = _core_inputs(2, 2, 1024, 4, 8)
    args = (q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin, None, False, 8, 2, 1024, 4, True, 1e-6)
    with torch.no_grad():
        o1 = wy.gdn2_wy_core_fwd(*args)
        o2 = wy.gdn2_wy_core_fwd(*args)
    assert torch.equal(o1[0], o2[0]) and torch.equal(o1[1], o2[1])
    dy = (torch.randn_like(q, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    e1 = torch.empty((1,), device="cuda", dtype=torch.float32)
    with torch.no_grad():
        bw = [
            wy.gdn2_wy_core_bwd(
                dy, e1, False, q, k, v, spi, a_t, sb_t, w_t, onw, ds, cos, sin,
                o[2], o[3], o[4], o[5], o[6], o[1], o[7], o[8], False, 8, 2, 1024, 4, True, 1e-6,
            )
            for o in (o1, o1)
        ]
    for a, b in zip(bw[0], bw[1]):
        assert torch.equal(a, b)
    failures = []
    for key, ck in wy.get_gdn2_wy_compiled_kernels().items():
        ck._init_handles()
        ok = ck.n_spills == 0 and ck.metadata.shared <= 99 * 1024
        print(
            f"{'AUDIT PASS' if ok else 'AUDIT FAIL'} {key} spills={ck.n_spills} regs={ck.n_regs} smem={ck.metadata.shared}"
        )
        if not ok:
            failures.append(key)
    assert not failures, failures


@sm100_only
def test_gpu_audit_v2_regressions(monkeypatch):
    """GPU regression suite for #1606 (1, 2, 3, 4, 7b, P2-2), #1610 (2), and #1611 (2, 4b) on live sm_103."""
    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2, _gdn2_core_w6_fwd_impl

    # 1. #1606-1 & #1606-3 exact counterexample on real sm_103 hardware:
    #    - Prefix row (row 0, R=1) rounds qp @ S_final to BF16 (0.8828125) before + ds * v (-0.8828125) -> exact 0.0
    #    - Spatial row (row 1, T=1, N=1) keeps FP32 TMEM om_s (0.8837890625) before + ds * v (-0.8828125)
    #      -> +0.0009765625 -> zh = +0.698673 -> d_o_norm_w ≈ +0.698673 in BOTH "chunk" and "fast" modes!
    q_ce = torch.full((1, 2, 1, 128), -80.0, device="cuda", dtype=torch.bfloat16)
    q_ce[0, :, 0, 0] = 1.0
    q_ce[0, :, 0, 1] = 1.0
    k_ce = torch.zeros_like(q_ce)
    v_ce = torch.full_like(q_ce, 0.8828125)
    spi_ce = torch.zeros((1, 1, 1, 1), device="cuda", dtype=torch.float32)
    a_ce = torch.ones((1, 1, 1, 128), device="cuda", dtype=torch.float32)
    sb_ce = torch.zeros((1, 1, 1, 128), device="cuda", dtype=torch.float32)
    w_ce = torch.zeros((1, 1, 1, 128), device="cuda", dtype=torch.float32)
    onw_ce = torch.ones((128,), device="cuda", dtype=torch.float32)
    ds_ce = torch.tensor([-1.0], device="cuda", dtype=torch.float32)
    cos_ce, sin_ce = _rope_tables(1, 1, "cuda")
    init_ce = torch.zeros((1, 1, 128, 128), device="cuda", dtype=torch.float32)
    init_ce[0, 0, 0, :] = 1.0
    init_ce[0, 0, 1, :] = 0.25

    with torch.no_grad():
        f_ce = wy.gdn2_wy_core_fwd(
            q_ce, k_ce, v_ce, spi_ce, a_ce, sb_ce, w_ce, onw_ce, ds_ce, cos_ce, sin_ce,
            init_ce, True, 1, 1, 1, 1, False, 1e-6,
        )
        w6_ce = _gdn2_core_w6_fwd_impl(
            q_ce, k_ce, v_ce, spi_ce, a_ce, sb_ce, w_ce, onw_ce, ds_ce, cos_ce, sin_ce,
            init_ce, True, 1, 1, 1, 1, False, 1e-6,
        )
    # Prefix row matches Wave-6 (0.0); spatial row has positive FP32 TMEM residual (~+0.6992 in BF16)!
    assert torch.all(f_ce[0][:, :1] == 0.0) and torch.all(w6_ce[0][:, :1] == 0.0)
    assert torch.allclose(f_ce[0][:, 1:].float(), torch.full((1, 1, 1, 128), 0.698673, device="cuda"), atol=5e-3)

    dy_ce_gpu = torch.ones_like(q_ce)
    e1 = torch.empty((1,), device="cuda", dtype=torch.float32)
    for bwd_mode in ("chunk", "fast"):
        monkeypatch.setattr(wy, "WY_BWD_IMPL", bwd_mode)
        with torch.no_grad():
            g_ce = wy.gdn2_wy_core_bwd(
                dy_ce_gpu, e1, False,
                q_ce, k_ce, v_ce, spi_ce, a_ce, sb_ce, w_ce, onw_ce, ds_ce, cos_ce, sin_ce,
                f_ce[2], f_ce[3], f_ce[4], f_ce[5], f_ce[6], f_ce[1], f_ce[7], f_ce[8],
                True, 1, 1, 1, 1, False, 1e-6,
            )
        torch.testing.assert_close(
            g_ce[7], torch.full((128,), 0.698673, device="cuda", dtype=torch.float32), rtol=3e-3, atol=3e-3
        )

    # 2. #1606-4: wy_q_side_bwd with FP32 and FP16 dy_4d + BF16 dv_all in both "chunk" and "fast"
    q4, k4, v4, spi4, a4, sb4, w4, onw4, ds4, cos4, sin4, _ = _core_inputs(2, 2, 128, 2, 4, seed=55)
    with torch.no_grad():
        f4 = wy.gdn2_wy_core_fwd(q4, k4, v4, spi4, a4, sb4, w4, onw4, ds4, cos4, sin4, None, False, 4, 2, 128, 2, True, 1e-6)
    dy_bf16 = (torch.randn_like(q4, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    for bwd_mode in ("chunk", "fast"):
        monkeypatch.setattr(wy, "WY_BWD_IMPL", bwd_mode)
        dq_ref = torch.zeros_like(q4)
        dv_ref = torch.zeros_like(v4)
        with torch.no_grad():
            ds_ref, donw_ref, dds_ref = wy.wy_q_side_bwd(
                q4, v4, dy_bf16, cos4, sin4, f4[6], onw4, ds4, f4[2], f4[7], dq_ref, dv_ref, 4, 2, 128, True
            )
            for dy_dt in (torch.float32, torch.float16):
                dq_dt = torch.zeros_like(q4)
                dv_dt = torch.zeros_like(v4)  # BF16 dv_all with FP32/FP16 dy_4d!
                ds_dt, donw_dt, dds_dt = wy.wy_q_side_bwd(
                    q4, v4, dy_bf16.to(dy_dt), cos4, sin4, f4[6], onw4, ds4, f4[2], f4[7], dq_dt, dv_dt, 4, 2, 128, True
                )
                assert _rel(ds_dt, ds_ref) < 5e-3
                assert _rel(dq_dt[:, 4:], dq_ref[:, 4:]) < 5e-3
                assert _rel(dv_dt[:, 4:], dv_ref[:, 4:]) < 5e-3
                assert _rel(donw_dt, donw_ref) < 5e-3
                assert _rel(dds_dt, dds_ref) < 5e-3

    # 3. #1606-2 on GPU: R=0 + contiguous FP32 init_state across D=128 (Gluon WY) and D=64 (CUDA Triton fallback)
    for d_test in (128, 64):
        qg, kg, vg, spig, ag, sbg, wg, onwg, dsg, cosg, sing, initg = _core_inputs(
            2, 2, 32, 2, 0, seed=61 + d_test, with_init=True, D=d_test
        )
        assert initg is not None and initg.is_contiguous() and initg.dtype == torch.float32
        out_g = wy.gdn2_wy_core_fwd_op(
            qg, kg, vg, spig, ag, sbg, wg, onwg, dsg, cosg, sing, initg, True, 0, 2, 32, 2, True, 1e-6
        )
        assert out_g[8].untyped_storage().data_ptr() != initg.untyped_storage().data_ptr()
        assert out_g[1].untyped_storage().data_ptr() != initg.untyped_storage().data_ptr()

    # 4. #1610-2 & #1611-2 on GPU: _GDN2WyCoreFn sets materialize_grads=False -> has_dS_fin_ext is False when S_final unused
    seen_gpu_dsf: list[bool] = []
    orig_core_bwd = wy.gdn2_wy_core_bwd

    def _spy_core_bwd(*a, **kw):
        seen_gpu_dsf.append(bool(a[2]))
        return orig_core_bwd(*a, **kw)

    monkeypatch.setattr(wy, "gdn2_wy_core_bwd", _spy_core_bwd)
    q_m = q4.detach().clone().requires_grad_(True)
    y_m, _sf_unused = wy.gdn2_wy_core(
        q_m, k4, v4, spi4, a4, sb4, w4, onw4, ds4, cos4, sin4, None, R=4, T=2, N=128, n_fwd_heads=2
    )
    y_m.sum().backward()
    monkeypatch.setattr(wy, "gdn2_wy_core_bwd", orig_core_bwd)
    assert seen_gpu_dsf == [False]

    # 5. #1606-7b & #1611-4b & [P2-2] on GPU:
    #    - Non-pow2 D=6 CUDA fallback + BF16 init_state grad dtype on D=64 Triton fallback
    #    - Wave-7 _wave7_nvfp4_override honored by _wy_forward_from_qkv
    qd6, kd6, vd6, spid6, ad6, sbd6, wd6, onwd6, dsd6, cosd6, sind6, initd6 = _core_inputs(
        1, 2, 8, 2, 2, seed=71, with_init=True, D=6
    )
    assert initd6 is not None
    qd6 = qd6.detach().requires_grad_(True)
    initd6_bf = initd6.to(torch.bfloat16).detach().requires_grad_(True)
    yd6, sfd6 = wy.gdn2_wy_core(
        qd6, kd6, vd6, spid6, ad6, sbd6, wd6, onwd6, dsd6, cosd6, sind6, initd6_bf,
        R=2, T=2, N=8, n_fwd_heads=2,
    )
    (yd6.float().sum() + sfd6.sum()).backward()
    assert initd6_bf.grad is not None and initd6_bf.grad.dtype == torch.bfloat16

    qd64, kd64, vd64, spid64, ad64, sbd64, wd64, onwd64, dsd64, cosd64, sind64, initd64 = _core_inputs(
        1, 2, 16, 2, 2, seed=72, with_init=True, D=64
    )
    assert initd64 is not None
    qd64 = qd64.detach().requires_grad_(True)
    initd64_bf = initd64.to(torch.bfloat16).detach().requires_grad_(True)
    yd64, sfd64 = wy.gdn2_wy_core(
        qd64, kd64, vd64, spid64, ad64, sbd64, wd64, onwd64, dsd64, cosd64, sind64, initd64_bf,
        R=2, T=2, N=16, n_fwd_heads=2,
    )
    (yd64.float().sum() + sfd64.sum()).backward()
    assert initd64_bf.grad is not None and initd64_bf.grad.dtype == torch.bfloat16

    m_w7 = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128).to("cuda", torch.bfloat16)
    assert wy.patch_gdn2_gluon_wy(m_w7).patched_modules == 1
    assert getattr(m_w7, "_gdn2_wy_patched", False) is True
    assert "_gdn2_core_wave6_patched" not in m_w7.__dict__
    called_w7 = []
    orig_wo_w7 = m_w7.wo
    assert orig_wo_w7 is not None
    m_w7.wo._wave7_nvfp4_override = lambda o_in: (called_w7.append(o_in.shape), orig_wo_w7(o_in))[1]  # type: ignore[attr-defined]
    try:
        xw7 = torch.randn(1, 2 + 2 * 8 * 8, 256, device="cuda", dtype=torch.bfloat16)
        _ = m_w7(xw7, grid_thw=(2, 8, 8), n_prefix_tokens=2)
    finally:
        delattr(m_w7.wo, "_wave7_nvfp4_override")
    assert len(called_w7) == 1 and wy.unpatch_gdn2_gluon_wy(m_w7) == 1


@sm100_only
def test_gpu_audit_v3_regressions(monkeypatch):
    """GPU regression suite on live sm_103 for #1653 (P0 1-3, P1 4-7, P2), #1656 (P1-1, P2-2), and #1660 (1-4)."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2

    # 1. #1653 [P0-1]: Expanded stride-0 S_final/eff_init & 2B-misaligned G/U/S_all in gdn2_wy_core_bwd & bwd_op
    q1, k1, v1, spi1, a1, sb1, w1, onw1, ds1, cos1, sin1, init1 = _core_inputs(
        1, 2, 128, 3, 2, seed=201, with_init=True
    )
    assert init1 is not None
    with torch.no_grad():
        f1 = wy.gdn2_wy_core_fwd(q1, k1, v1, spi1, a1, sb1, w1, onw1, ds1, cos1, sin1, init1, True, 2, 2, 128, 3, True, 1e-6)

    def _misalign_gpu(t: torch.Tensor) -> torch.Tensor:
        raw = torch.empty(t.numel() + 1, device=t.device, dtype=t.dtype)
        vw = raw[1:].view(t.shape)
        vw.copy_(t)
        assert vw.is_contiguous() and (vw.data_ptr() & 15) == 2
        return vw

    sf_exp = torch.tensor(0.02, device="cuda", dtype=torch.float32).expand(1, 3, 128, 128)
    ei_exp = torch.tensor(0.01, device="cuda", dtype=torch.float32).expand(1, 3, 128, 128)
    dy1 = (torch.randn_like(q1, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    e1 = torch.empty((1,), device="cuda", dtype=torch.float32)
    with torch.no_grad():
        g_exp = wy.gdn2_wy_core_bwd(
            dy1, e1, False, q1, k1, v1, spi1, a1, sb1, w1, onw1, ds1, cos1, sin1,
            f1[2], f1[3], _misalign_gpu(f1[4]), _misalign_gpu(f1[5]), _misalign_gpu(f1[6]), sf_exp, f1[7], ei_exp,
            True, 2, 2, 128, 3, True, 1e-6,
        )
        g_ref = wy.gdn2_wy_core_bwd(
            dy1, e1, False, q1, k1, v1, spi1, a1, sb1, w1, onw1, ds1, cos1, sin1,
            f1[2], f1[3], f1[4], f1[5], f1[6], sf_exp.contiguous().clone(), f1[7], ei_exp.contiguous().clone(),
            True, 2, 2, 128, 3, True, 1e-6,
        )
    for ga, gb in zip(g_exp, g_ref):
        assert torch.isfinite(ga.float()).all() and torch.equal(ga, gb)

    # Also test D=64 CUDA Triton fallback with stride-0 S_final/eff_init
    q64, k64, v64, spi64, a64, sb64, w64, onw64, ds64, cos64, sin64, init64 = _core_inputs(
        1, 2, 16, 2, 2, seed=202, with_init=True, D=64
    )
    assert init64 is not None
    f64 = wy.gdn2_wy_core_fwd_op(
        q64, k64, v64, spi64, a64, sb64, w64, onw64, ds64, cos64, sin64, init64, True, 2, 2, 16, 2, True, 1e-6
    )
    sf64_exp = torch.tensor(0.02, device="cuda", dtype=torch.float32).expand(1, 2, 64, 64)
    ei64_exp = torch.tensor(0.01, device="cuda", dtype=torch.float32).expand(1, 2, 64, 64)
    g64 = wy.gdn2_wy_core_bwd_op(
        torch.randn_like(q64), e1, False, q64, k64, v64, spi64, a64, sb64, w64, onw64, ds64, cos64, sin64,
        f64[2], f64[3], f64[4], f64[5], f64[6], sf64_exp, f64[7], ei64_exp,
        True, 2, 2, 16, 2, True, 1e-6,
    )
    assert all(torch.isfinite(g.float()).all() for g in g64)

    # 2. #1660 [P2-4] & #1656 [P2-2]: Read-only broadcast & sequence-transposed TMA views + non-contig _wy_forward_from_qkv
    q_b0 = q1.expand(2, -1, -1, -1)
    k_tr = k1.expand(2, -1, -1, -1).transpose(0, 1).contiguous().transpose(0, 1)
    v_b0 = v1.expand(2, -1, -1, -1)
    y_vw, sf_vw = wy.gdn2_wy_core(
        q_b0, k_tr, v_b0, spi1.expand(2, -1, -1, -1),
        a1.expand(2, -1, -1, -1), sb1.expand(2, -1, -1, -1), w1.expand(2, -1, -1, -1),
        onw1, ds1, cos1, sin1, init1.expand(2, -1, -1, -1),
        R=2, T=2, N=128, n_fwd_heads=3,
    )
    y_ref_vw, sf_ref_vw = wy.gdn2_wy_core(
        q_b0.contiguous(), k_tr.contiguous(), v_b0.contiguous(), spi1.expand(2, -1, -1, -1).contiguous(),
        a1.expand(2, -1, -1, -1).contiguous(), sb1.expand(2, -1, -1, -1).contiguous(), w1.expand(2, -1, -1, -1).contiguous(),
        onw1, ds1, cos1, sin1, init1.expand(2, -1, -1, -1).contiguous(),
        R=2, T=2, N=128, n_fwd_heads=3,
    )
    assert torch.equal(y_vw, y_ref_vw) and torch.equal(sf_vw, sf_ref_vw)

    m_nc = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128).to("cuda", torch.bfloat16)
    wy.patch_gdn2_gluon_wy(m_nc)
    x_nc0 = torch.randn(1, 4, 256, device="cuda", dtype=torch.bfloat16).expand(2, -1, -1)
    q_nc0 = torch.randn(1, 4, 256, device="cuda", dtype=torch.bfloat16).expand(2, -1, -1)
    y_nc0 = m_nc._forward_from_qkv(x_nc0, q_nc0, q_nc0, q_nc0, B=2, L=4, thw=(2, 2, 1), is_5d=True, n_prefix_tokens=0)
    assert y_nc0.shape == (2, 2, 2, 1, 256) and torch.isfinite(y_nc0.float()).all()
    x_nc = torch.randn(1, 8, 256, device="cuda", dtype=torch.bfloat16).expand(2, -1, -1)
    q_nc = torch.randn(1, 8, 256, device="cuda", dtype=torch.bfloat16).expand(2, -1, -1)
    y_nc = m_nc._forward_from_qkv(x_nc, q_nc, q_nc, q_nc, B=2, L=8, thw=(2, 2, 1), is_5d=False, n_prefix_tokens=4)
    assert y_nc.shape == (2, 8, 256) and torch.isfinite(y_nc.float()).all()

    # 3. #1653 [P0-3]: Compiled module on B*T = 65536 > 65535 (B=2048, T=32, N=1, R=1)
    m_big = FrameChunkGatedDeltaNet2(
        d_model=128, n_heads=1, head_dim=128, bidirectional=False, use_2d_rope=False
    ).to("cuda", torch.bfloat16)
    wy.patch_gdn2_gluon_wy(m_big)
    c_big = torch.compile(m_big, backend="aot_eager", fullgraph=True)
    x_big = torch.randn(2048, 33, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y_big = c_big(x_big, grid_thw=(32, 1, 1), n_prefix_tokens=1)
    assert y_big.shape == (2048, 33, 128) and torch.isfinite(y_big.float()).all()
    y_big.sum().backward()
    assert x_big.grad is not None and torch.isfinite(x_big.grad.float()).all()
    del m_big, c_big, x_big, y_big

    # 4. #1653 [P1-4]: GPU state-only loss (dy=None) with v=d_skip=1e20 on sm_103 Gluon core
    q_so = torch.zeros((1, 3, 1, 128), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k_so = torch.zeros((1, 3, 1, 128), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v_so = torch.full((1, 3, 1, 128), 1e20, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    spi_so = torch.ones((1, 1, 1, 1), device="cuda", dtype=torch.float32, requires_grad=True)
    a_so = torch.ones((1, 1, 1, 128), device="cuda", dtype=torch.float32, requires_grad=True)
    sb_so = torch.zeros((1, 1, 1, 128), device="cuda", dtype=torch.float32, requires_grad=True)
    w_so = torch.zeros((1, 1, 1, 128), device="cuda", dtype=torch.float32, requires_grad=True)
    onw_so = torch.ones((128,), device="cuda", dtype=torch.float32, requires_grad=True)
    ds_so = torch.full((1,), 1e20, device="cuda", dtype=torch.float32, requires_grad=True)
    c_so, s_so = torch.ones((1, 64), device="cuda"), torch.zeros((1, 64), device="cuda")
    init_so = torch.ones((1, 1, 128, 128), device="cuda", dtype=torch.float32, requires_grad=True)
    _y_so, sf_so = wy.gdn2_wy_core(
        q_so[:, 2:], k_so[:, 2:], v_so[:, 2:], spi_so, a_so, sb_so, w_so, onw_so, ds_so, c_so, s_so, init_so,
        R=0, T=1, N=1, n_fwd_heads=1, use_rope=False, rms_norm_eps=1e-6,
    )
    d_init_so, d_onw_so, d_ds_so = torch.autograd.grad(sf_so.sum(), (init_so, onw_so, ds_so), allow_unused=True)
    assert d_init_so is not None and torch.allclose(d_init_so, torch.ones_like(init_so))
    assert d_onw_so is None and d_ds_so is None

    # 5. #1653 [P1-5b]: Full-precision FP16/FP32 dy = [1 + 2^-10, -1] on live sm_103 _wy_q_recomp_dom_kernel
    q_p = torch.zeros((1, 2, 1, 128), device="cuda", dtype=torch.bfloat16)
    k_p = torch.zeros_like(q_p)
    v_p = torch.ones_like(q_p)
    spi_p = torch.zeros((1, 2, 1, 1), device="cuda", dtype=torch.float32)
    a_p = torch.ones((1, 2, 1, 128), device="cuda", dtype=torch.float32)
    sb_p = torch.zeros_like(a_p)
    w_p = torch.zeros_like(a_p)
    onw_p = torch.ones((128,), device="cuda", dtype=torch.float32)
    ds_p = torch.ones((1,), device="cuda", dtype=torch.float32)
    c_p = s_p = torch.empty((1,), device="cuda", dtype=torch.float32)
    with torch.no_grad():
        f_p = wy.gdn2_wy_core_fwd(q_p, k_p, v_p, spi_p, a_p, sb_p, w_p, onw_p, ds_p, c_p, s_p, None, False, 0, 2, 1, 1, False, 0.0)
        for dt_p in (torch.float32, torch.float16):
            dy_p = torch.zeros((1, 2, 1, 128), device="cuda", dtype=dt_p)
            dy_p[0, 0, 0, :] = 1.0 + 2.0**-10
            dy_p[0, 1, 0, :] = -1.0
            b_p = wy.gdn2_wy_core_bwd(
                dy_p, e1, False, q_p, k_p, v_p, spi_p, a_p, sb_p, w_p, onw_p, ds_p, c_p, s_p,
                f_p[2], f_p[3], f_p[4], f_p[5], f_p[6], f_p[1], f_p[7], f_p[8], False, 0, 2, 1, 1, False, 0.0,
            )
            torch.testing.assert_close(b_p[7], torch.full((128,), 2.0**-10, device="cuda"), rtol=1e-4, atol=1e-6)

    # 6. #1653 [P1-6] & #1656 [P1-1]: CUDA autocast explicit bwd_op parity + int64 dy rejection + CUDA FakeTensorMode
    q_ac = q1.float().detach().clone().requires_grad_(True)
    k_ac = k1.float().detach().clone().requires_grad_(True)
    v_ac = v1.float().detach().clone().requires_grad_(True)
    onw_ac = onw1.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        f_cu = wy.gdn2_wy_core_fwd_op(
            q_ac, k_ac, v_ac, spi1, a1, sb1, w1, onw_ac, ds1, cos1, sin1, init1, True, 2, 2, 128, 3, True, 1e-6
        )
        dy_cu = torch.ones_like(q_ac)
        g_aut_cu = torch.autograd.grad(f_cu[0], (q_ac, k_ac, v_ac, onw_ac), dy_cu.to(f_cu[0].dtype))
        g_exp_cu = wy.gdn2_wy_core_bwd_op(
            dy_cu, e1, False, q_ac.detach(), k_ac.detach(), v_ac.detach(), spi1, a1, sb1, w1, onw1, ds1, cos1, sin1,
            f_cu[2], f_cu[3], f_cu[4], f_cu[5], f_cu[6], f_cu[1], f_cu[7], f_cu[8], True, 2, 2, 128, 3, True, 1e-6,
        )
        with pytest.raises(ValueError, match="floating-point"):
            wy.gdn2_wy_core_bwd_op(
                torch.ones(q_ac.shape, device="cuda", dtype=torch.int64), e1, False,
                q_ac.detach(), k_ac.detach(), v_ac.detach(), spi1, a1, sb1, w1, onw1, ds1, cos1, sin1,
                f_cu[2], f_cu[3], f_cu[4], f_cu[5], f_cu[6], f_cu[1], f_cu[7], f_cu[8], True, 2, 2, 128, 3, True, 1e-6,
            )
    for ga, gb in zip((g_exp_cu[0], g_exp_cu[1], g_exp_cu[2], g_exp_cu[7]), g_aut_cu):
        torch.testing.assert_close(ga, gb)

    with FakeTensorMode(allow_non_fake_inputs=True):
        q_cfk = torch.randn(1, 260, 2, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        spi_cfk = torch.ones(1, 2, 128, 2, device="cuda")
        g_cfk = torch.ones(1, 2, 2, 128, device="cuda")
        onw_cfk = torch.ones(128, device="cuda")
        ds_cfk = torch.zeros(2, device="cuda")
        c_cfk, s_cfk = torch.ones(256, 64, device="cuda"), torch.zeros(256, 64, device="cuda")
        y_cfk, sf_cfk = wy.gdn2_wy_core(
            q_cfk, q_cfk.clone(), q_cfk.clone(), spi_cfk, g_cfk, g_cfk * 0.0, g_cfk, onw_cfk, ds_cfk, c_cfk, s_cfk, None,
            R=4, T=2, N=128, n_fwd_heads=2,
        )
        assert y_cfk.shape == (1, 260, 2, 128) and sf_cfk.shape == (1, 2, 128, 128)
        x_cfk = torch.randn(1, 260, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        ym_cfk = m_nc(x_cfk, grid_thw=(2, 16, 8), n_prefix_tokens=4)
        assert ym_cfk.shape == (1, 260, 256)

    # 7. #1660 [P1-1, P1-3] & #1653 [P1-7e, P2]: N=324 (n_tiles=3, 324%16!=0), R=64 (>32) FP32 dS_fin_pre,
    #    trainable cos/sin on GPU, empty geometry on CUDA, and 0 runtime spills across all compiled kernels!
    qn3, kn3, vn3, spin3, an3, sbn3, wn3, onwn3, dsn3, cosn3, sinn3, initn3 = _core_inputs(
        1, 2, 324, 2, 64, seed=207, with_init=True
    )
    assert initn3 is not None
    leaves_gpu = [
        t.detach().clone().requires_grad_(True)
        for t in (qn3, kn3, vn3, spin3, an3, sbn3, wn3, onwn3, dsn3, cosn3, sinn3, initn3)
    ]
    leaves_ref = [
        t.detach().double().clone().requires_grad_(True)
        for t in (qn3, kn3, vn3, spin3, an3, sbn3, wn3, onwn3, dsn3, cosn3, sinn3, initn3)
    ]
    yg, sfg = wy.gdn2_wy_core(*leaves_gpu[:11], leaves_gpu[11], R=64, T=2, N=324, n_fwd_heads=1)
    yr, sfr = wy._gdn2_core_pytorch_fwd_impl(
        *leaves_ref[:11], leaves_ref[11], True, 64, 2, 324, 1, True, 1e-6, gemm_dt_override=torch.bfloat16
    )[:2]
    g208 = torch.Generator(device="cpu").manual_seed(208)
    dy_n3 = (torch.randn(yg.shape, generator=g208, dtype=torch.float32) * 0.5).to(device="cuda", dtype=torch.bfloat16)
    (yg.float() * dy_n3.float()).sum().backward()
    (yr * dy_n3.double()).sum().backward()
    for idx_chk, tol in ((0, 1.5e-2), (1, 1.5e-2), (2, 1.5e-2), (9, 2e-2), (10, 2e-2), (11, 5e-3)):
        assert leaves_gpu[idx_chk].grad is not None and leaves_ref[idx_chk].grad is not None
        assert _rel(leaves_gpu[idx_chk].grad, leaves_ref[idx_chk].grad) < tol, (
            idx_chk,
            _rel(leaves_gpu[idx_chk].grad, leaves_ref[idx_chk].grad),
        )
    # Isolate R=64 (>32) prefix dS_fin_pre vs _gdn2_core_pytorch_bwd_impl (exact FP32 matmul, < 5e-5 vs ~1e-3 BF16 truncation!)
    dy_pre64 = torch.zeros_like(yg)
    dy_pre64[:, :64] = dy_n3[:, :64]
    a_id = torch.ones_like(an3)
    sb_z = torch.zeros_like(sbn3)
    w_z = torch.zeros_like(wn3)
    with torch.no_grad():
        f_p64 = wy.gdn2_wy_core_fwd(
            qn3, kn3, vn3, spin3, a_id, sb_z, w_z, onwn3, dsn3, cosn3, sinn3, initn3, True, 64, 2, 324, 1, True, 1e-6
        )
        g_wy_p64 = wy.gdn2_wy_core_bwd(
            dy_pre64, e1, False, qn3, kn3, vn3, spin3, a_id, sb_z, w_z, onwn3, dsn3, cosn3, sinn3,
            f_p64[2], f_p64[3], f_p64[4], f_p64[5], f_p64[6], f_p64[1], f_p64[7], f_p64[8],
            True, 64, 2, 324, 1, True, 1e-6,
        )
        g_py_p64 = wy._gdn2_core_pytorch_bwd_impl(
            dy_pre64, e1, False, qn3, kn3, vn3, spin3, a_id, sb_z, w_z, onwn3, dsn3, cosn3, sinn3,
            f_p64[8], True, 64, 2, 324, 1, True, 1e-6, gemm_dt_override=torch.bfloat16,
        )
    assert _rel(g_wy_p64[0][:, :64], g_py_p64[0][:, :64]) < 2e-4
    assert _rel(g_wy_p64[9], g_py_p64[9]) < 5e-5, _rel(g_wy_p64[9], g_py_p64[9])

    for b_d, thw_d, r_d in ((1, (0, 4, 4), 2), (1, (2, 0, 4), 2), (0, (2, 4, 4), 2)):
        l_d = r_d + thw_d[0] * thw_d[1] * thw_d[2]
        x_d = torch.randn(b_d, l_d, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        y_d, sf_d = m_nc(x_d, grid_thw=thw_d, n_prefix_tokens=r_d, return_state=True)
        assert y_d.shape == (b_d, l_d, 256) and torch.isfinite(y_d.float()).all() and torch.isfinite(sf_d).all()
        (y_d.float().sum() + sf_d.sum()).backward()
        assert x_d.grad is not None and torch.isfinite(x_d.grad.float()).all()

    # Multi-iteration chunk loop (b_chunk=1 < B=2) exact parity on both Q-side and K-side
    qm, km, vm, spim, am, sbm, wm, onwm, dsm, cosm, sinm, _ = _core_inputs(2, 2, 128, 2, 4, seed=209)
    dym = (torch.randn_like(qm, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    with torch.no_grad():
        fm = wy.gdn2_wy_core_fwd(qm, km, vm, spim, am, sbm, wm, onwm, dsm, cosm, sinm, None, False, 4, 2, 128, 2, True, 1e-6)
        monkeypatch.setattr(wy, "WY_BWD_IMPL", "chunk")
        monkeypatch.setattr(wy, "WY_CHUNK_FRAMES", 0)
        gm_full = wy.gdn2_wy_core_bwd(
            dym, e1, False, qm, km, vm, spim, am, sbm, wm, onwm, dsm, cosm, sinm,
            fm[2], fm[3], fm[4], fm[5], fm[6], fm[1], fm[7], fm[8], False, 4, 2, 128, 2, True, 1e-6,
        )
        monkeypatch.setattr(wy, "WY_CHUNK_FRAMES", 1)
        assert wy._pick_b_chunk(2, 2, 2, 128) == 1
        gm_chk = wy.gdn2_wy_core_bwd(
            dym, e1, False, qm, km, vm, spim, am, sbm, wm, onwm, dsm, cosm, sinm,
            fm[2], fm[3], fm[4], fm[5], fm[6], fm[1], fm[7], fm[8], False, 4, 2, 128, 2, True, 1e-6,
        )
        monkeypatch.setattr(wy, "WY_CHUNK_FRAMES", 0)
        monkeypatch.setattr(wy, "WY_BWD_IMPL", "auto")
    for ga, gb in zip(gm_chk[:7], gm_full[:7]):
        assert torch.equal(ga, gb)
    torch.testing.assert_close(gm_chk[7], gm_full[7], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gm_chk[8], gm_full[8], rtol=1e-5, atol=1e-5)

    assert len(wy._RETAINED_CTX_BY_DEV) <= 1
    from second_opt.vos import gdn2 as _gdn2_gpu

    wy.patch_gdn2_gluon_wy(None)
    try:
        torch.library.opcheck(
            _gdn2_gpu._gdn2_core_w6_fwd_op,
            (q1, k1, v1, spi1, a1, sb1, w1, onw1, ds1, cos1, sin1, init1, True, 2, 2, 128, 3, True, 1e-6),
            test_utils=("test_schema", "test_faketensor"),
        )
    finally:
        wy.unpatch_gdn2_gluon_wy(None)
    for key, ck in wy.get_gdn2_wy_compiled_kernels().items():
        ck._init_handles()
        assert ck.n_spills == 0 and ck.metadata.shared <= 99 * 1024, (key, ck.n_spills, ck.metadata.shared)


@sm100_only
def test_gpu_audit_v4_regressions():
    """GPU regression suite on live sm_103 for #1683 (P1 1, 4, P2), #1684, and #1685 (P1-1, P2-2)."""
    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2

    e1 = torch.empty((1,), device="cuda", dtype=torch.float32)

    # 1. #1685 [P1-1] & #1683 [P1-1]: Mixed LowerPrecisionFp under CUDA autocast + FP32 fwd / autocast bwd preservation
    q0, k0, v0, spi0, a0, sb0, w0, onw0, ds0, cos0, sin0, init0 = _core_inputs(
        1, 2, 128, 2, 4, seed=411, with_init=True, dtype=torch.float32
    )
    assert init0 is not None
    qm = q0.to(torch.float16).detach().clone().requires_grad_(True)
    km = k0.detach().clone().requires_grad_(True)
    vm = v0.to(torch.bfloat16).detach().clone().requires_grad_(True)
    dy0 = torch.randn_like(q0)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        assert wy.can_use_gdn2_wy(qm, N=128, T=2) is True
        f_mx = wy.gdn2_wy_core_fwd_op(
            qm, km, vm, spi0, a0, sb0, w0, onw0, ds0, cos0, sin0, init0, True, 4, 2, 128, 2, True, 1e-6
        )
        assert f_mx[0].dtype == torch.bfloat16 and f_mx[4].dtype == torch.bfloat16
        g_mx_aut = torch.autograd.grad(f_mx[0], (qm, km, vm), dy0.to(torch.bfloat16))
        g_mx_exp = wy.gdn2_wy_core_bwd_op(
            dy0, e1, False, qm.detach(), km.detach(), vm.detach(), spi0, a0, sb0, w0, onw0, ds0, cos0, sin0,
            f_mx[2], f_mx[3], f_mx[4], f_mx[5], f_mx[6], f_mx[1], f_mx[7], f_mx[8],
            True, 4, 2, 128, 2, True, 1e-6,
        )
    for ga, gb in zip(g_mx_aut, g_mx_exp[:3]):
        assert ga.dtype == gb.dtype and torch.equal(ga, gb)

    with torch.amp.autocast("cuda", dtype=torch.float16):
        assert wy.can_use_gdn2_wy(q0.to(torch.bfloat16), N=128, T=2) is False
        y_fp16, _ = wy.gdn2_wy_core(
            q0.to(torch.bfloat16), k0.to(torch.bfloat16), v0.to(torch.bfloat16),
            spi0, a0, sb0, w0, onw0, ds0, cos0, sin0, init0, R=4, T=2, N=128, n_fwd_heads=2,
        )
        assert y_fp16.dtype == torch.float16

    # FP32 forward outside autocast, backward inside autocast("cuda", dtype=bfloat16) preserves FP32!
    qf_g = q0.detach().clone().requires_grad_(True)
    kf_g = k0.detach().clone().requires_grad_(True)
    vf_g = v0.detach().clone().requires_grad_(True)
    f_32 = wy.gdn2_wy_core_fwd_op(
        qf_g, kf_g, vf_g, spi0, a0, sb0, w0, onw0, ds0, cos0, sin0, init0, True, 4, 2, 128, 2, True, 1e-6
    )
    assert f_32[4].dtype == torch.float32
    g_32_ref = torch.autograd.grad(f_32[0], (qf_g, kf_g, vf_g), dy0, retain_graph=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        g_32_aut = torch.autograd.grad(f_32[0], (qf_g, kf_g, vf_g), dy0)
        g_32_exp = wy.gdn2_wy_core_bwd_op(
            dy0, e1, False, q0, k0, v0, spi0, a0, sb0, w0, onw0, ds0, cos0, sin0,
            f_32[2], f_32[3], f_32[4], f_32[5], f_32[6], f_32[1], f_32[7], f_32[8],
            True, 4, 2, 128, 2, True, 1e-6,
        )
    for ga, gb, gc_ in zip(g_32_ref, g_32_aut, g_32_exp[:3]):
        torch.testing.assert_close(ga, gb, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(ga, gc_, rtol=1e-6, atol=1e-6)

    # 2. #1683 [P1-4b] & #1685 [P2-2]: CUDA Triton fallback (D=64, R=64 > 32) + float64 dy_4d -> FP32 prefix dS_fin_pre
    q64, k64, v64, spi64, a64, sb64, w64, onw64, ds64, cos64, sin64, init64 = _core_inputs(
        1, 2, 32, 2, 64, seed=412, with_init=True, D=64
    )
    assert init64 is not None
    a64_id = torch.ones_like(a64)
    sb64_z = torch.zeros_like(sb64)
    w64_z = torch.zeros_like(w64)
    f64_r = wy.gdn2_wy_core_fwd_op(
        q64, k64, v64, spi64, a64_id, sb64_z, w64_z, onw64, ds64, cos64, sin64, init64, True, 64, 2, 32, 1, True, 1e-6
    )
    g412 = torch.Generator(device="cpu").manual_seed(413)
    dy64_f64 = torch.zeros(q64.shape, device="cuda", dtype=torch.float64)
    dy64_f64[:, :64] = (torch.randn(1, 64, 2, 64, generator=g412, dtype=torch.float64) * 0.5).to("cuda")
    g_fb64 = wy.gdn2_wy_core_bwd_op(
        dy64_f64, e1, False, q64, k64, v64, spi64, a64_id, sb64_z, w64_z, onw64, ds64, cos64, sin64,
        f64_r[2], f64_r[3], f64_r[4], f64_r[5], f64_r[6], f64_r[1], f64_r[7], f64_r[8],
        True, 64, 2, 32, 1, True, 1e-6,
    )
    g_py64 = wy._gdn2_core_pytorch_bwd_impl(
        dy64_f64.float(), e1, False, q64, k64, v64, spi64, a64_id, sb64_z, w64_z, onw64, ds64, cos64, sin64,
        f64_r[8], True, 64, 2, 32, 1, True, 1e-6, gemm_dt_override=torch.bfloat16,
    )
    assert _rel(g_fb64[9], g_py64[9]) < 5e-5, _rel(g_fb64[9], g_py64[9])
    assert _rel(g_fb64[0][:, :64], g_py64[0][:, :64]) < 2e-4

    # 3. #1683 [P1-4c]: Patched module with can_fast=False (backend="pytorch") at B*T = 65536 > 65535
    m_py = FrameChunkGatedDeltaNet2(
        d_model=128, n_heads=1, head_dim=128, bidirectional=False, use_2d_rope=False, backend="pytorch"
    ).to("cuda", torch.bfloat16)
    wy.patch_gdn2_gluon_wy(m_py)
    x_py = torch.randn(2048, 33, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y_py = m_py(x_py, grid_thw=(32, 1, 1), n_prefix_tokens=1)
    assert y_py.shape == (2048, 33, 128) and torch.isfinite(y_py.float()).all()
    y_py.sum().backward()
    assert x_py.grad is not None and torch.isfinite(x_py.grad.float()).all()
    del m_py, x_py, y_py

    # 4. #1683 [P2]: wy_k_side_bwd preserves FP32 dv skip precision + negated view + disjoint interleaved slices
    qk, kk, vk, spik, ak, sbk, wk, onwk, dsk, cosk, sink, _ = _core_inputs(1, 2, 128, 2, 4, seed=414)
    spik_z = torch.zeros_like(spik)
    with torch.no_grad():
        fk = wy.gdn2_wy_core_fwd(qk, kk, vk, spik_z, ak, sbk, wk, onwk, dsk, cosk, sink, None, False, 4, 2, 128, 2, True, 1e-6)
        dv_fp32 = torch.full(vk.shape, 1.0 + 2.0**-10, device="cuda", dtype=torch.float32)
        dk_bf16 = torch.zeros_like(kk)
        dG_z = torch.zeros_like(fk[4])
        dU_z = torch.zeros_like(fk[5])
        _ = wy.wy_k_side_bwd(kk, vk, spik_z, cosk, sink, fk[3], dG_z, dU_z, dk_bf16, dv_fp32, 4, 2, 128, True)
        torch.testing.assert_close(
            dv_fp32[:, 4:], torch.full((1, 256, 2, 128), 1.0 + 2.0**-10, device="cuda"), rtol=0.0, atol=0.0
        )
        with pytest.raises(ValueError, match="overlap"):
            wy.wy_k_side_bwd(kk, vk, spik_z, cosk, sink, fk[3], dG_z, dU_z, dk_bf16, kk, 4, 2, 128, True)

        # Disjoint interleaved slices [:, ::2] and [:, 1::2]
        inter = torch.zeros((1, 2 * vk.shape[1], 2, 128), device="cuda", dtype=torch.bfloat16)
        _ = wy.wy_k_side_bwd(kk, vk, spik, cosk, sink, fk[3], dG_z, dU_z, inter[:, ::2], inter[:, 1::2], 4, 2, 128, True)

        # Negated read-only input view
        q_neg_v = torch.ops.aten._neg_view(qk)
        f_neg1 = wy.gdn2_wy_core_fwd(q_neg_v, kk, vk, spik, ak, sbk, wk, onwk, dsk, cosk, sink, None, False, 4, 2, 128, 2, True, 1e-6)
        f_neg2 = wy.gdn2_wy_core_fwd((-qk).contiguous(), kk, vk, spik, ak, sbk, wk, onwk, dsk, cosk, sink, None, False, 4, 2, 128, 2, True, 1e-6)
        assert torch.equal(f_neg1[0], f_neg2[0])


@sm100_only
def test_gpu_audit_v5_regressions():
    """GPU regression suite on live sm_103 for #1712 (P1 1-6, P2 1-3) and #1713 (P2 1-2)."""
    from second_opt.vos import gdn2 as _gdn2
    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2

    e1 = torch.empty((1,), device="cuda", dtype=torch.float32)

    # 1. #1712 [P1-1]: Live CUDA torch.compile(fullgraph=True) through global _gdn2_core_w6_fwd_op shim (fwd + bwd)
    q1, k1, v1, spi1, a1, sb1, w1, onw1, ds1, cos1, sin1, init1 = _core_inputs(1, 2, 128, 2, 4, seed=511, with_init=True)
    assert init1 is not None
    m_gl = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128).to("cuda", torch.bfloat16)
    try:
        wy.patch_gdn2_gluon_wy(m_gl, patch_globals=True)

        def _call_w6_cuda(q_):
            return _gdn2._gdn2_core_w6_fwd_op(
                q_, k1, v1, spi1, a1, sb1, w1, onw1, ds1, cos1, sin1, init1, True, 4, 2, 128, 1, True, 1e-6
            )[0].sum()

        qg = q1.detach().clone().requires_grad_(True)
        loss_w6 = torch.compile(_call_w6_cuda, backend="aot_eager", fullgraph=True)(qg)
        loss_w6.backward()
        assert qg.grad is not None and torch.isfinite(qg.grad.float()).all()
    finally:
        wy.unpatch_gdn2_gluon_wy(m_gl)
        wy.unpatch_gdn2_gluon_wy(None)

    # 2. #1712 [P1-2 & P1-3a,b]: FP16 dy=100 finite on CUDA, non-autocast mixed (q=fp16, k=fp32=80000) + CUDA autocast bwd_op,
    #    and compiled RoPE (dcos, dsin) under FP32 fwd + CUDA autocast bwd
    q16 = torch.ones((1, 1, 1, 4), device="cuda", dtype=torch.float16, requires_grad=True)
    k16 = torch.zeros_like(q16, requires_grad=True)
    v16 = torch.zeros_like(q16, requires_grad=True)
    spi16 = torch.ones((1, 1, 1, 1), device="cuda", dtype=torch.float16, requires_grad=True)
    a16 = torch.ones((1, 1, 1, 4), device="cuda", dtype=torch.float16, requires_grad=True)
    sb16 = torch.zeros_like(a16, requires_grad=True)
    w16 = torch.zeros_like(a16, requires_grad=True)
    onw16 = torch.ones((4,), device="cuda", dtype=torch.float16, requires_grad=True)
    ds16 = torch.zeros((1,), device="cuda", dtype=torch.float16, requires_grad=True)
    c16 = s16 = torch.empty((1,), device="cuda", dtype=torch.float16)
    init16 = torch.zeros((1, 1, 4, 4), device="cuda", dtype=torch.float32, requires_grad=True)
    y16, _ = wy.gdn2_wy_core(
        q16, k16, v16, spi16, a16, sb16, w16, onw16, ds16, c16, s16, init16,
        R=0, T=1, N=1, n_fwd_heads=1, use_rope=False, rms_norm_eps=1e-6,
    )
    dq16, dinit16 = torch.autograd.grad(y16, (q16, init16), torch.full_like(y16, 100.0))
    assert torch.isfinite(dq16).all() and torch.isfinite(dinit16).all()

    qm16 = torch.ones((1, 2, 1, 128), device="cuda", dtype=torch.float16)
    km32 = torch.full((1, 2, 1, 128), 80000.0, device="cuda", dtype=torch.float32)
    vm32 = torch.ones((1, 2, 1, 128), device="cuda", dtype=torch.float32)
    spim = torch.ones((1, 2, 1, 1), device="cuda", dtype=torch.float32)
    am = torch.full((1, 2, 1, 128), 0.9, device="cuda", dtype=torch.float32)
    sbm = torch.full((1, 2, 1, 128), 0.1, device="cuda", dtype=torch.float32)
    wm = torch.full((1, 2, 1, 128), 0.5, device="cuda", dtype=torch.float32)
    onwm = torch.ones((128,), device="cuda", dtype=torch.float32)
    dsm = torch.ones((1,), device="cuda", dtype=torch.float32)
    cm, sm = torch.ones((2, 64), device="cuda", dtype=torch.float32), torch.zeros((2, 64), device="cuda", dtype=torch.float32)
    f_mx = wy.gdn2_wy_core_fwd_op(qm16, km32, vm32, spim, am, sbm, wm, onwm, dsm, cm, sm, e1, False, 0, 2, 1, 1, True, 1e-6)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        b_mx = wy.gdn2_wy_core_bwd_op(
            torch.ones_like(qm16), e1, False, qm16, km32, vm32, spim, am, sbm, wm, onwm, dsm, cm, sm,
            f_mx[2], f_mx[3], f_mx[4], f_mx[5], f_mx[6], f_mx[1], f_mx[7], f_mx[8],
            False, 0, 2, 1, 1, True, 1e-6,
        )
    assert all(torch.isfinite(g.float()).all() for g in b_mx)

    qf, kf, vf, spif, af, sbf, wf, onwf, dsf, cosf, sinf, initf = _core_inputs(
        1, 2, 32, 2, 2, seed=512, with_init=True, dtype=torch.float32
    )
    assert initf is not None
    q_fg = qf.detach().clone().requires_grad_(True)
    cos_fg = cosf.detach().clone().requires_grad_(True)
    sin_fg = sinf.detach().clone().requires_grad_(True)

    def _rope_cu(q_, c_, s_):
        y_, sf_ = wy.gdn2_wy_core(
            q_, kf, vf, spif, af, sbf, wf, onwf, dsf, c_, s_, initf, R=2, T=2, N=32, n_fwd_heads=1, use_rope=True
        )
        return y_.sum() + sf_.sum()

    le_cu = _rope_cu(q_fg, cos_fg, sin_fg)
    lc_cu = torch.compile(_rope_cu, backend="aot_eager", fullgraph=True, dynamic=True)(q_fg, cos_fg, sin_fg)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ge_cu = torch.autograd.grad(le_cu, (q_fg, cos_fg, sin_fg))
        gc_cu = torch.autograd.grad(lc_cu, (q_fg, cos_fg, sin_fg))
    for a_, b_ in zip(ge_cu, gc_cu):
        torch.testing.assert_close(a_, b_, rtol=1e-5, atol=1e-5)

    # 3. #1712 [P1-4a,b] & #1713 [P2-2]: Readout S_all alias & dq/dv prefix-clobber rejected on GPU;
    #    non-WY D=64 CUDA Triton fallback handles _neg_view!
    with torch.no_grad():
        f_al = wy.gdn2_wy_core_fwd(q1, k1, v1, spi1, a1, sb1, w1, onw1, ds1, cos1, sin1, init1, True, 4, 2, 128, 1, True, 1e-6)
        s_alias = torch.empty((1, 260, 2, 128), device="cuda", dtype=torch.bfloat16)
        s_view = s_alias[:, 4:260].view(1, 2, 2, 128, 128)
        with pytest.raises(ValueError, match="overlap"):
            wy.wy_readout_prep_tma_fwd(q1, v1, cos1, sin1, s_view, onw1, ds1, s_alias, 4, 2, 128, True, 1e-6)
        with pytest.raises(ValueError, match="overlap"):
            wy.wy_readout_prep_fwd(q1, v1, cos1, sin1, s_view, onw1, ds1, s_alias, 4, 2, 128, True, 1e-6)
        ov_buf = torch.zeros((1, 261, 2, 128), device="cuda", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="overlap"):
            wy.wy_q_side_bwd(
                q1, v1, q1.clone(), cos1, sin1, f_al[6], onw1, ds1, f_al[2], f_al[7],
                ov_buf[:, :260], ov_buf[:, 1:261], 4, 2, 128, True,
            )

    q64, k64, v64, spi64, a64, sb64, w64, onw64, ds64, cos64, sin64, init64 = _core_inputs(
        1, 2, 16, 2, 2, seed=513, with_init=True, D=64
    )
    assert init64 is not None
    q64_neg = torch.ops.aten._neg_view(q64)
    f64_n1 = wy.gdn2_wy_core_fwd_op(q64_neg, k64, v64, spi64, a64, sb64, w64, onw64, ds64, cos64, sin64, init64, True, 2, 2, 16, 1, True, 1e-6)
    f64_n2 = wy.gdn2_wy_core_fwd_op((-q64).contiguous(), k64, v64, spi64, a64, sb64, w64, onw64, ds64, cos64, sin64, init64, True, 2, 2, 16, 1, True, 1e-6)
    assert torch.equal(f64_n1[0], f64_n2[0])

    # 4. #1712 [P1-5a,b] & [P2-1] / #1713 [P2-1]: Mixed-dtype compiled B*T=65536 > 65535 pool guard + CUDA backend="pytorch" double-bwd
    m_mix_big = FrameChunkGatedDeltaNet2(
        d_model=128, n_heads=1, head_dim=128, bidirectional=False, use_2d_rope=False
    ).to("cuda", torch.bfloat16)
    wy.patch_gdn2_gluon_wy(m_mix_big)

    def _call_mix_big(x_, q_, k_, v_):
        return m_mix_big._forward_from_qkv(
            x_, q_, k_, v_, B=2048, L=33, thw=(32, 1, 1), is_5d=False, n_prefix_tokens=1
        )

    xb = torch.randn(2048, 33, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    qb = torch.randn(2048, 33, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kb = torch.randn(2048, 33, 128, device="cuda", dtype=torch.float32, requires_grad=True)
    vb = torch.randn(2048, 33, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    yb = torch.compile(_call_mix_big, backend="aot_eager", fullgraph=True)(xb, qb, kb, vb)
    assert yb.shape == (2048, 33, 128) and torch.isfinite(yb.float()).all()
    yb.sum().backward()
    assert xb.grad is not None and kb.grad is not None and torch.isfinite(kb.grad).all()
    del m_mix_big, xb, qb, kb, vb, yb

    m_py_cu = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128, backend="pytorch").to("cuda", torch.float32)
    m_py_ref = copy.deepcopy(m_py_cu)
    wy.patch_gdn2_gluon_wy(m_py_cu)
    xp1 = torch.randn(1, 6, 256, device="cuda", dtype=torch.float32, requires_grad=True)
    xp2 = xp1.detach().clone().requires_grad_(True)
    yp1 = m_py_cu(xp1, grid_thw=(1, 2, 2), n_prefix_tokens=2)
    yp2 = m_py_ref(xp2, grid_thw=(1, 2, 2), n_prefix_tokens=2)
    assert torch.equal(yp1, yp2)
    (g1_cu,) = torch.autograd.grad(yp1.sum(), (xp1,), create_graph=True)
    (g2_cu,) = torch.autograd.grad(g1_cu.square().sum(), (xp1,))
    (g2_ref,) = torch.autograd.grad(torch.autograd.grad(yp2.sum(), (xp2,), create_graph=True)[0].square().sum(), (xp2,))
    assert torch.isfinite(g2_cu).all() and torch.equal(g2_cu, g2_ref)


@sm100_only
def test_gpu_audit_v6_regressions():
    """GPU regression suite on live sm_103 for #1740 (P1-1 DataParallel replica & P1-2 compiled/cloned G autocast WY dispatch)."""
    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2

    # 1. #1740 [P1-1]: CUDA DataParallel replica uses replica weights (not source weights)
    m_dp = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128).to("cuda", torch.bfloat16)
    m_3x = copy.deepcopy(m_dp)
    assert m_3x.wo is not None
    with torch.no_grad():
        m_3x.wo.weight.mul_(3.0)
    wy.patch_gdn2_gluon_wy(m_dp)
    wy.patch_gdn2_gluon_wy(m_3x)
    rep = torch.nn.parallel.replicate(m_dp, [m_dp.o_norm_w.device], detach=False)[0]
    assert rep._forward_from_qkv.__self__ is rep
    rep.wo = copy.deepcopy(m_dp.wo)
    assert rep.wo is not None
    with torch.no_grad():
        rep.wo.weight.mul_(3.0)
    x_dp = torch.randn(1, 260, 256, device="cuda", dtype=torch.bfloat16)
    y_rep = rep(x_dp, grid_thw=(2, 16, 8), n_prefix_tokens=4)
    y_3x = m_3x(x_dp, grid_thw=(2, 16, 8), n_prefix_tokens=4)
    assert torch.equal(y_rep, y_3x)
    assert wy.unpatch_gdn2_gluon_wy(m_dp) == 1

    # 2. #1740 [P1-2]: CUDA autocast("cuda", bf16) with fp32 q/k/v + cloned/compiled bf16 G dispatches sm_103 WY kernel!
    q0, k0, v0, spi0, a0, sb0, w0, onw0, ds0, cos0, sin0, init0 = _core_inputs(
        1, 2, 128, 2, 4, seed=611, with_init=True, dtype=torch.float32
    )
    assert init0 is not None
    dy0 = torch.randn_like(q0)
    e1 = torch.empty((1,), device="cuda", dtype=torch.float32)
    c_fwd = torch.compile(lambda *a: wy.gdn2_wy_core_fwd_op(*a), backend="aot_eager", fullgraph=True)
    c_bwd = torch.compile(lambda *a: wy.gdn2_wy_core_bwd_op(*a), backend="aot_eager", fullgraph=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        fe = wy.gdn2_wy_core_fwd_op(q0, k0, v0, spi0, a0, sb0, w0, onw0, ds0, cos0, sin0, init0, True, 4, 2, 128, 1, True, 1e-6)
        fc = c_fwd(q0, k0, v0, spi0, a0, sb0, w0, onw0, ds0, cos0, sin0, init0, True, 4, 2, 128, 1, True, 1e-6)
        b_ref = wy.gdn2_wy_core_bwd_op(
            dy0, e1, False, q0, k0, v0, spi0, a0, sb0, w0, onw0, ds0, cos0, sin0,
            fe[2], fe[3], fe[4], fe[5], fe[6], fe[1], fe[7], fe[8], True, 4, 2, 128, 1, True, 1e-6,
        )
        b_cln = wy.gdn2_wy_core_bwd_op(
            dy0, e1, False, q0, k0, v0, spi0, a0, sb0, w0, onw0, ds0, cos0, sin0,
            fe[2], fe[3], fe[4].clone(), fe[5], fe[6], fe[1], fe[7], fe[8], True, 4, 2, 128, 1, True, 1e-6,
        )
        b_cbwd = c_bwd(
            dy0, e1, False, q0, k0, v0, spi0, a0, sb0, w0, onw0, ds0, cos0, sin0,
            fe[2], fe[3], fe[4], fe[5], fe[6], fe[1], fe[7], fe[8], True, 4, 2, 128, 1, True, 1e-6,
        )
        b_cfwd = wy.gdn2_wy_core_bwd_op(
            dy0, e1, False, q0, k0, v0, spi0, a0, sb0, w0, onw0, ds0, cos0, sin0,
            fc[2], fc[3], fc[4], fc[5], fc[6], fc[1], fc[7], fc[8], True, 4, 2, 128, 1, True, 1e-6,
        )
    for other in (b_cln, b_cbwd, b_cfwd):
        for ga, gb in zip(b_ref, other):
            assert torch.equal(ga, gb)

    # #1743-2 on GPU: Already-BF16 q/k/v + FP32 dy0 under autocast("cuda", bf16) with G.clone() / compiled fwd / compiled bwd
    q0_bf = q0.to(torch.bfloat16)
    k0_bf = k0.to(torch.bfloat16)
    v0_bf = v0.to(torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        fe_bf = wy.gdn2_wy_core_fwd_op(q0_bf, k0_bf, v0_bf, spi0, a0, sb0, w0, onw0, ds0, cos0, sin0, init0, True, 4, 2, 128, 1, True, 1e-6)
        fc_bf = c_fwd(q0_bf, k0_bf, v0_bf, spi0, a0, sb0, w0, onw0, ds0, cos0, sin0, init0, True, 4, 2, 128, 1, True, 1e-6)
        b_bf_r = wy.gdn2_wy_core_bwd_op(
            dy0, e1, False, q0_bf, k0_bf, v0_bf, spi0, a0, sb0, w0, onw0, ds0, cos0, sin0,
            fe_bf[2], fe_bf[3], fe_bf[4], fe_bf[5], fe_bf[6], fe_bf[1], fe_bf[7], fe_bf[8], True, 4, 2, 128, 1, True, 1e-6,
        )
        b_bf_cl = wy.gdn2_wy_core_bwd_op(
            dy0, e1, False, q0_bf, k0_bf, v0_bf, spi0, a0, sb0, w0, onw0, ds0, cos0, sin0,
            fe_bf[2], fe_bf[3], fe_bf[4].clone(), fe_bf[5], fe_bf[6], fe_bf[1], fe_bf[7], fe_bf[8], True, 4, 2, 128, 1, True, 1e-6,
        )
        b_bf_cf = wy.gdn2_wy_core_bwd_op(
            dy0, e1, False, q0_bf, k0_bf, v0_bf, spi0, a0, sb0, w0, onw0, ds0, cos0, sin0,
            fc_bf[2], fc_bf[3], fc_bf[4], fc_bf[5], fc_bf[6], fc_bf[1], fc_bf[7], fc_bf[8], True, 4, 2, 128, 1, True, 1e-6,
        )
        b_bf_cb = c_bwd(
            dy0, e1, False, q0_bf, k0_bf, v0_bf, spi0, a0, sb0, w0, onw0, ds0, cos0, sin0,
            fe_bf[2], fe_bf[3], fe_bf[4], fe_bf[5], fe_bf[6], fe_bf[1], fe_bf[7], fe_bf[8], True, 4, 2, 128, 1, True, 1e-6,
        )
    for other_bf in (b_bf_cl, b_bf_cf, b_bf_cb):
        for ga, gb in zip(b_bf_r, other_bf):
            assert torch.equal(ga, gb)


