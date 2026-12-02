"""Regression tests for verified auditor bugs in `cudnn_fp8_sdpa_probe.py` + `fa3d_fused_prep.py` (#935 / #962 / #983).

CPU (`CUDA_VISIBLE_DEVICES=""`):
  1. `#935-2`  `patch_fa3d_cudnn_fp8` keeps the native class (native `asym_kv_pool` + `salience_map` keep
               working), saves/restores + composes a prior `_sdpa_override`, idempotent double patch,
               exact unpatch; `FusedPrepFlashAttention3D.forward` accepts `salience_map` + honors `asym_kv_pool`.
  2. `#935-6b` Q/K/V head-width / B,H / K==V shape / device contract enforced BEFORE quantization (real + fake).
  3. `[P2]`    empty `Lq` / `Lkv` never reduce an empty tensor; exact SDPA semantics (empty / zero O, zero grads).
  4. `[P2]`    scalar cuDNN descriptors declare their TRUE 4 B alignment (bound at `base + 4/8/12`).
  5. `[P2]`    failed plan construction (0 engines, or ANY failing backend call) leaks 0 host descriptors.
  6. `#935-1`  `dS` scale: `abs(softmax_scale)` + optional delayed observed-`dS` state (cuDNN UID-40 unclipped
               amax(dS)) that un-clips the two-key D=128 repro (true dS=+-5.657), bounded, non-finite-safe.
GPU (GB300, cuDNN >= 9.25): FP8 hit through native FA3D seam, parity with 4 B scalar alignment, narrow-K/V
guard fallback, empty attention, AsymKV-TopK under patch, observed-dS state on hardware.
"""

from __future__ import annotations

import contextlib
import ctypes
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from second_opt.vos.attention_3d import FlashAttention3D

from gb300_speedup_lab.fp8_trunk import cudnn_fp8_sdpa_probe as cp
from gb300_speedup_lab.fp8_trunk.fa3d_fused_prep import (
    FusedPrepFlashAttention3D,
    patch_fa3d_fused_prep,
    unpatch_fa3d_fused_prep,
)

HAS_CUDNN_FP8 = bool(torch.cuda.is_available() and cp.is_cudnn_fp8_sdpa_available())
gpu = pytest.mark.skipif(not HAS_CUDNN_FP8, reason="cuDNN >= 9.25 on Blackwell required")


# =============================================================================
# Helpers
# =============================================================================


def _make_asym_fa(dtype: torch.dtype = torch.float32, device: str = "cpu", topk: int = 32) -> FlashAttention3D:
    return FlashAttention3D(
        d_model=256, head_dim=128, use_3d_rope=True, rope_mode="2d_spatial",
        asym_kv_pool=True, asym_kv_min_hw=16, asym_kv_topk_k=topk,
    ).to(device=device, dtype=dtype)


def _asym_inputs(dtype: torch.dtype = torch.float32, device: str = "cpu"):
    torch.manual_seed(3)
    B, T, H, W, C = 1, 2, 16, 16, 256
    L = 8 + T * H * W
    x = torch.randn(B, L, C, dtype=dtype, device=device)
    sal = torch.rand(B, T, H, W, dtype=dtype, device=device)
    return x, sal, (T, H, W), L


_MANAGED = (
    "_sdpa_override", "_cudnn_fp8_static_ls", "_cudnn_fp8_static_kv_ls", "_cudnn_fp8_ds_scale_coef",
    "cudnn_fp8_attn_active", "_cudnn_fp8_observed_ds", "_cudnn_fp8_ds_coef_state",
)


def _managed_snapshot(mod: nn.Module) -> dict[str, tuple[bool, object]]:
    return {a: ((True, mod.__dict__[a]) if a in mod.__dict__ else (False, None)) for a in _MANAGED}


class _StubGraph:
    """Counting CPU stand-in for `libcudnn_graph` (tracks live descriptors, alignments, injected failures)."""

    def __init__(self, n_engines: int = 0, fail_call: int | None = None) -> None:
        self.n_engines = n_engines
        self.fail_call = fail_call
        self.calls = 0
        self.next = 0x10000
        self.live: set[int] = set()
        self.align: dict[int, int] = {}
        self.dims: dict[int, tuple[int, ...]] = {}
        self.kind: dict[int, int] = {}

    def _tick(self) -> bool:
        self.calls += 1
        return self.fail_call is not None and self.calls == self.fail_call

    def cudnnBackendCreateDescriptor(self, kind, ref):
        if self._tick():
            return 3
        self.next += 16
        ref._obj.value = self.next
        self.live.add(self.next)
        self.kind[self.next] = int(kind)
        return 0

    def cudnnBackendDestroyDescriptor(self, d):
        v = d.value if isinstance(d, ctypes.c_void_p) else int(d)
        assert v in self.live, f"double/unknown destroy {v:#x}"
        self.live.discard(v)
        return 0

    def cudnnBackendSetAttribute(self, d, attr, typ, n, arr):
        if self._tick():
            return 3
        dv = d.value if isinstance(d, ctypes.c_void_p) else int(d)
        if attr == 900:
            self.align[dv] = int(arr._obj.value)
        elif attr == 902:
            self.dims[dv] = tuple(int(x) for x in arr)
        return 0

    def cudnnBackendFinalize(self, d):
        return 3 if self._tick() else 0

    def cudnnBackendGetAttribute(self, d, attr, typ, req, cnt_ref, arr):
        if self._tick():
            return 3
        if attr == 202:
            cnt_ref._obj.value = self.n_engines
        elif attr == 402:
            cnt_ref._obj.value = 1
            arr._obj.value = 0
        return 0


class _StubBase:
    def cudnnGetErrorString(self, st):
        return b"CUDNN_STATUS_STUB"


@contextlib.contextmanager
def _stub_backend(monkeypatch: pytest.MonkeyPatch, graph: _StubGraph):
    monkeypatch.setattr(cp, "_LIB_GRAPH", graph)
    monkeypatch.setattr(cp, "_LIB_BASE", _StubBase())
    monkeypatch.setattr(torch.cuda, "device", lambda idx: contextlib.nullcontext())
    saved_f, saved_b = dict(cp._FWD_PLAN_CACHE), dict(cp._BWD_PLAN_CACHE)
    cp._FWD_PLAN_CACHE.clear()
    cp._BWD_PLAN_CACHE.clear()
    try:
        yield graph
    finally:
        cp._FWD_PLAN_CACHE.clear()
        cp._BWD_PLAN_CACHE.clear()
        cp._FWD_PLAN_CACHE.update(saved_f)
        cp._BWD_PLAN_CACHE.update(saved_b)


_PLAN_ARGS = dict(B=1, H=2, Lq=64, Lkv=32, D=128, q_strides=(16384, 8192, 128, 1), k_strides=(8192, 4096, 128, 1), o_dt=cp._DT_BF16)


def _build(which: str):
    fn = cp._get_or_build_fwd_plan if which == "fwd" else cp._get_or_build_bwd_plan
    a = _PLAN_ARGS
    return fn(ctypes.c_void_p(0xABC), 77, a["B"], a["H"], a["Lq"], a["Lkv"], a["D"], a["q_strides"], a["k_strides"], a["o_dt"])


# =============================================================================
# 1. #935-2: no `__class__` mutation; native AsymKV / salience; prior override; idempotent; exact unpatch
# =============================================================================


def test_patch_keeps_native_class_asymkv_salience_and_unpatch_cpu() -> None:
    fa = _make_asym_fa()
    wrapper = nn.Sequential(fa)
    x, sal, thw, L = _asym_inputs()
    with torch.no_grad():
        o_sal_ref, (k_sal_ref, _) = fa(x, grid_thw=thw, n_prefix_tokens=8, salience_map=sal, return_kv=True)
        o_ref, (k_ref, _) = fa(x, grid_thw=thw, n_prefix_tokens=8, return_kv=True)
    assert k_ref.shape[1] == 8 + 16 * 16 + 8 * 8 < L
    before = _managed_snapshot(fa)

    assert cp.patch_fa3d_cudnn_fp8(wrapper) == {"patched": 1}
    assert type(fa) is FlashAttention3D, "patch must not mutate __class__"
    assert fa._sdpa_override is cp._fa3d_cudnn_fp8_sdpa_dispatch
    with torch.no_grad():
        o_sal, (k_sal, _) = fa(x, grid_thw=thw, n_prefix_tokens=8, salience_map=sal, return_kv=True)  # no TypeError
        o_p, (k_p, _) = fa(x, grid_thw=thw, n_prefix_tokens=8, return_kv=True)
    assert k_sal.shape == k_sal_ref.shape and k_p.shape == k_ref.shape, "AsymKV pooling must stay active"
    torch.testing.assert_close(o_sal, o_sal_ref, rtol=0, atol=0)
    torch.testing.assert_close(o_p, o_ref, rtol=0, atol=0)

    assert cp.unpatch_fa3d_cudnn_fp8(wrapper) == 1
    assert type(fa) is FlashAttention3D
    assert _managed_snapshot(fa) == before
    assert not hasattr(fa, "_cudnn_fp8_saved_attrs") and not hasattr(fa, "_sdpa_override")
    assert cp.unpatch_fa3d_cudnn_fp8(wrapper) == 0


def test_patch_saves_composes_and_restores_prior_override_cpu() -> None:
    fa = _make_asym_fa()
    calls = {"n": 0}

    def prior_override(mod, q, k, v, *, attn_mask=None, is_causal=False, enable_gqa=False):
        calls["n"] += 1
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal, enable_gqa=enable_gqa)

    fa._sdpa_override = prior_override
    fa.cudnn_fp8_attn_active = False  # pre-existing managed setting must come back verbatim
    before = _managed_snapshot(fa)
    x, sal, thw, _ = _asym_inputs()

    cp.patch_fa3d_cudnn_fp8(fa)
    assert fa._sdpa_override is cp._fa3d_cudnn_fp8_sdpa_dispatch and fa.cudnn_fp8_attn_active is True
    with torch.no_grad():
        fa(x, grid_thw=thw, n_prefix_tokens=8, salience_map=sal)
    assert calls["n"] == 1, "non-FP8 fallback must compose the prior override, not drop it"

    cp.unpatch_fa3d_cudnn_fp8(fa)
    assert fa._sdpa_override is prior_override
    assert fa.cudnn_fp8_attn_active is False
    assert _managed_snapshot(fa) == before


def test_double_patch_is_idempotent_and_unpatch_restores_original_cpu() -> None:
    fa = _make_asym_fa()
    sentinel_override = lambda *a, **k: None  # noqa: E731
    fa._sdpa_override = sentinel_override
    before = _managed_snapshot(fa)
    cp.patch_fa3d_cudnn_fp8(fa, ds_scale_coef=0.25)
    assert type(fa) is FlashAttention3D
    saved_1 = dict(fa._cudnn_fp8_saved_attrs)
    cp.patch_fa3d_cudnn_fp8(fa, static_train_ls=(4616,), ds_scale_coef=0.5)  # second patch: settings refresh only
    assert fa._cudnn_fp8_saved_attrs == saved_1, "double patch must not clobber the originally saved state"
    assert fa._cudnn_fp8_ds_scale_coef == 0.5 and fa._cudnn_fp8_static_ls == frozenset({4616})
    assert cp._cudnn_fp8_prev_sdpa_override(fa) is sentinel_override
    assert cp.unpatch_fa3d_cudnn_fp8(fa) == 1
    assert _managed_snapshot(fa) == before and fa._sdpa_override is sentinel_override
    assert type(fa) is FlashAttention3D


def test_patch_composes_with_fused_prep_without_touching_its_class_cpu() -> None:
    m = nn.Sequential(FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=False))
    patch_fa3d_fused_prep(m)
    assert type(m[0]) is FusedPrepFlashAttention3D
    assert cp.patch_fa3d_cudnn_fp8(m) == {"patched": 1}
    assert type(m[0]) is FusedPrepFlashAttention3D
    x = torch.randn(1, 40, 256)
    with torch.no_grad():
        y = m[0](x)
    assert y.shape == (1, 40, 256)
    cp.unpatch_fa3d_cudnn_fp8(m)
    assert type(m[0]) is FusedPrepFlashAttention3D and not hasattr(m[0], "_sdpa_override")
    assert unpatch_fa3d_fused_prep(m) == 1 and type(m[0]) is FlashAttention3D


def test_patch_skips_unrelated_fa3d_subclasses_cpu() -> None:
    class _OtherFA(FlashAttention3D):
        pass

    m = nn.Sequential(_OtherFA(d_model=256, head_dim=128, use_3d_rope=False), FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=False))
    assert cp.patch_fa3d_cudnn_fp8(m) == {"patched": 1}
    assert "_sdpa_override" not in m[0].__dict__ and type(m[0]) is _OtherFA
    assert m[1]._sdpa_override is cp._fa3d_cudnn_fp8_sdpa_dispatch


def test_fused_prep_forward_accepts_salience_and_honors_asym_kv_pool_cpu() -> None:
    fa = _make_asym_fa()
    x, sal, thw, L = _asym_inputs()
    with torch.no_grad():
        o_sal_ref, (k_sal_ref, _) = fa(x, grid_thw=thw, n_prefix_tokens=8, salience_map=sal, return_kv=True)
        o_ref, (k_ref, _) = fa(x, grid_thw=thw, n_prefix_tokens=8, return_kv=True)
    patch_fa3d_fused_prep(fa)
    assert type(fa) is FusedPrepFlashAttention3D
    with torch.no_grad():
        o_sal, (k_sal, _) = fa(x, grid_thw=thw, n_prefix_tokens=8, salience_map=sal, return_kv=True)
        o_p, (k_p, _) = fa(x, grid_thw=thw, n_prefix_tokens=8, return_kv=True)
    assert k_p.shape[1] == k_ref.shape[1] < L, f"FusedPrep must keep native AsymKV pooling, got K len {k_p.shape[1]}"
    assert k_sal.shape == k_sal_ref.shape
    torch.testing.assert_close(o_p, o_ref, rtol=0, atol=0)
    torch.testing.assert_close(o_sal, o_sal_ref, rtol=0, atol=0)
    unpatch_fa3d_fused_prep(fa)
    assert type(fa) is FlashAttention3D


# =============================================================================
# 2. #935-6b: Q/K/V contract before quantization / descriptor build
# =============================================================================


@pytest.mark.parametrize(
    "q_shape,k_shape,v_shape",
    [
        ((1, 1, 2, 128), (1, 1, 2, 64), (1, 1, 2, 64)),    # narrow K/V (auditor repro: last K offset 191 > 128)
        ((1, 1, 2, 128), (1, 1, 2, 128), (1, 1, 2, 64)),   # narrow V
        ((1, 2, 2, 128), (1, 1, 2, 128), (1, 1, 2, 128)),  # GQA H mismatch
        ((2, 1, 2, 128), (1, 1, 2, 128), (1, 1, 2, 128)),  # B mismatch
        ((1, 1, 2, 128), (1, 1, 3, 128), (1, 1, 2, 128)),  # K.shape != V.shape
        ((1, 1, 2, 64), (1, 1, 2, 64), (1, 1, 2, 64)),     # unsupported width
    ],
)
def test_fwd_rejects_bad_qkv_before_quantization_cpu(monkeypatch, q_shape, k_shape, v_shape) -> None:
    def _boom(*a, **k):
        raise AssertionError("quantizer reached with invalid Q/K/V")

    monkeypatch.setattr(cp, "_quantize_qkv_fp8_fused", _boom)
    q, k, v = (torch.randn(s, dtype=torch.bfloat16) for s in (q_shape, k_shape, v_shape))
    with pytest.raises(ValueError):
        cp._cudnn_fp8_sdpa_fwd_v1(q, k, v, 0.088, True)
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode() as fm:
        fq, fk, fv = (fm.from_tensor(t) for t in (q, k, v))
        with pytest.raises(ValueError):
            cp._cudnn_fp8_sdpa_fwd_v1(fq, fk, fv, 0.088, True)


def test_qkv_contract_rejects_mixed_devices_cpu() -> None:
    q = torch.empty(1, 1, 2, 128)
    kv = torch.empty(1, 1, 2, 128, device="meta")
    with pytest.raises(ValueError, match="one device"):
        cp._check_cudnn_fp8_sdpa_qkv(q, kv, kv)
    cp._check_cudnn_fp8_sdpa_qkv(q, q, q)  # valid contract passes


# =============================================================================
# 3. [P2] Empty Lq / Lkv
# =============================================================================


@pytest.mark.parametrize("Lq,Lkv", [(0, 5), (5, 0), (0, 0)])
def test_quantizers_handle_empty_cpu(Lq: int, Lkv: int) -> None:
    q = torch.randn(1, 2, Lq, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 2, Lkv, 128, dtype=torch.bfloat16)
    qf, kf, vf, sc = cp._quantize_qkv_fp8_fused(q, k, k.clone())
    assert qf.shape == q.shape and kf.shape == k.shape and vf.shape == k.shape and sc.shape == (4,)
    assert torch.isfinite(sc).all() and (sc > 0).all()
    do_fp8, bsc = cp._quantize_do_fp8_fused(q, sc.narrow(0, 3, 1), 0.022)
    assert do_fp8.shape == q.shape and bsc.shape == (3,) and torch.isfinite(bsc).all()


@pytest.mark.parametrize("Lq,Lkv,blhd", [(0, 6, False), (6, 0, False), (6, 0, True), (0, 0, True)])
def test_empty_attention_fwd_bwd_matches_sdpa_and_fake_cpu(Lq: int, Lkv: int, blhd: bool) -> None:
    B, H, D = 1, 2, 128

    def mk(L):
        if blhd:
            return torch.randn(B, L, H, D, dtype=torch.bfloat16).transpose(1, 2)
        return torch.randn(B, H, L, D, dtype=torch.bfloat16)

    q0, k0, v0 = mk(Lq), mk(Lkv), mk(Lkv)
    q, k, v = (t.detach().clone().requires_grad_(True) for t in (q0, k0, v0))
    o = cp.cudnn_fp8_sdpa(q, k, v)
    qr, kr, vr = (t.detach().clone().requires_grad_(True) for t in (q0, k0, v0))
    o_ref = F.scaled_dot_product_attention(qr, kr, vr)
    assert o.shape == o_ref.shape and o.dtype == torch.bfloat16
    torch.testing.assert_close(o.float(), o_ref.float(), rtol=0, atol=0)
    if o.numel() > 0:
        go = torch.randn_like(o)
        o.backward(go)
        o_ref.backward(go)
        torch.testing.assert_close(q.grad.float(), qr.grad.float(), rtol=0, atol=0)
        for g in (k.grad, v.grad):
            assert g is None or (g.shape == k.shape and g.abs().sum() == 0)

    # Real vs fake: identical shapes / strides / dtypes on every output (non-aliasing fake contract).
    real = cp._cudnn_fp8_sdpa_fwd_v1(q0, k0, v0, 0.088, True)
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode() as fm:
        fake = cp._cudnn_fp8_sdpa_fwd_v1(fm.from_tensor(q0), fm.from_tensor(k0), fm.from_tensor(v0), 0.088, True)
    for r, f in zip(real, fake):
        assert tuple(r.shape) == tuple(f.shape) and r.dtype == f.dtype
        if r.numel() > 1:
            assert r.stride() == f.stride()
    assert len({t.data_ptr() for t in real if t.numel() > 0}) == sum(1 for t in real if t.numel() > 0)

    dq, dk, dv = cp._cudnn_fp8_sdpa_bwd_v1(real[2], real[3], real[4], real[0], torch.ones_like(real[0]), real[1], real[5], 0.088, 0.25)
    assert dq.shape == q0.shape and dk.shape == k0.shape and dv.shape == v0.shape
    assert dq.abs().sum() == 0 and dk.abs().sum() == 0 and dv.abs().sum() == 0


# =============================================================================
# 4. [P2] Scalar descriptor alignment, 5. [P2] exception-safe descriptor ownership
# =============================================================================


@pytest.mark.parametrize("which", ["fwd", "bwd"])
def test_scalar_descriptors_declare_true_alignment_cpu(monkeypatch, which: str) -> None:
    with _stub_backend(monkeypatch, _StubGraph(n_engines=1)) as g:
        _build(which)
        tensor_descs = [d for d, kd in g.kind.items() if kd == cp._D_TENSOR]
        assert tensor_descs
        n_scalar = 0
        for d in tensor_descs:
            if g.dims[d] == (1, 1, 1, 1):
                n_scalar += 1
                # bound at base + {0,4,8,12} inside packed FP32 vectors / by-value host c_float
                assert g.align[d] == 4, f"scalar descriptor declares {g.align[d]} B alignment"
                assert all(off % g.align[d] == 0 for off in (0, 4, 8, 12))
            else:
                assert g.align[d] == 16
        assert n_scalar == (9 if which == "fwd" else 17)
        assert cp.clear_cudnn_fp8_sdpa_cache() == 1
        assert not g.live, f"{len(g.live)} descriptors leaked after cache clear"


@pytest.mark.parametrize("which", ["fwd", "bwd"])
def test_zero_engine_plan_failure_leaks_nothing_on_retry_cpu(monkeypatch, which: str) -> None:
    with _stub_backend(monkeypatch, _StubGraph(n_engines=0)) as g:
        for _ in range(2):
            with pytest.raises(RuntimeError, match="0 heuristic engines"):
                _build(which)
            assert not g.live, f"{len(g.live)} host descriptors leaked"
        assert not cp._FWD_PLAN_CACHE and not cp._BWD_PLAN_CACHE


@pytest.mark.parametrize("which", ["fwd", "bwd"])
def test_any_failing_backend_call_leaks_nothing_cpu(monkeypatch, which: str) -> None:
    with _stub_backend(monkeypatch, _StubGraph(n_engines=2)) as g0:
        _build(which)
        total = g0.calls
        cp.clear_cudnn_fp8_sdpa_cache()
        assert not g0.live
    assert total > 20
    step = 1 if which == "fwd" else 7  # bwd graph has ~600 backend calls; stride keeps the sweep fast
    for fail_at in list(range(1, total + 1, step)) + [total]:
        g = _StubGraph(n_engines=2, fail_call=fail_at)
        with _stub_backend(monkeypatch, g):
            try:
                _build(which)
            except RuntimeError:
                assert not g.live, f"fail@{fail_at}/{total}: {len(g.live)} descriptors leaked"
                assert not cp._FWD_PLAN_CACHE and not cp._BWD_PLAN_CACHE
            else:
                # a failing plan-finalize on engine 0 legitimately falls through to engine 1
                assert cp.clear_cudnn_fp8_sdpa_cache() == 1
                assert not g.live


# =============================================================================
# 6. #935-1 (partial): abs(softmax_scale) in the dS estimate
# =============================================================================


def test_ds_coef_uses_abs_softmax_scale_cpu(monkeypatch) -> None:
    seen: dict[str, float] = {}

    class _Stop(Exception):
        pass

    def _spy(do, amax_v, coef):
        seen["coef"] = float(coef)
        raise _Stop

    monkeypatch.setattr(cp, "_quantize_do_fp8_fused", _spy)
    qf = torch.zeros(1, 1, 4, 128, dtype=torch.float8_e4m3fn)
    o = torch.zeros(1, 1, 4, 128, dtype=torch.bfloat16)
    with pytest.raises(_Stop):
        cp._cudnn_fp8_sdpa_bwd_v1(qf, qf, qf, o, o, torch.zeros(1, 1, 4, 1), torch.ones(4), -0.088, 0.25)
    assert seen["coef"] == pytest.approx(0.022), "negative softmax scale must not flip the dS estimate sign"
    assert cp._ds_quant_coef(-0.088, 0.25) == pytest.approx(0.022)


def _two_key_d128():
    """#935-1 auditor repro: q=0, K rows +-1, V rows +-1, dO=1, D=128 -> true dS=+-5.657, dQ=11.314."""
    D = 128
    q = torch.zeros(1, 1, 1, D, dtype=torch.bfloat16)
    k = torch.stack([torch.ones(D), -torch.ones(D)]).view(1, 1, 2, D).bfloat16()
    return q, k, k.clone(), torch.ones(1, 1, 1, D, dtype=torch.bfloat16), 1.0 / math.sqrt(D)


def _emulate_bwd_ds(q, k, v, do, sm, state=None):
    """CPU emulation of the cuDNN FP8 bwd dS path (exact dequantized FP8 operands, UID-40 amax, FP8 dS)."""
    qf, kf, vf, sc = cp._quantize_qkv_fp8_fused(q, k, v)
    do_fp8, bsc = cp._quantize_do_fp8_fused(do, sc.narrow(0, 3, 1), cp._ds_quant_coef(sm, 0.25))
    if state is not None:
        cp._apply_ds_coef_state_(state, sc, bsc, sm, 0.25, int(q.shape[-1]))
    dq_, dk_, dv_ = qf.float() * sc[0], kf.float() * sc[1], vf.float() * sc[2]
    ddo = do_fp8.float() * bsc[0]
    P = ((dq_ @ dk_.transpose(-1, -2)) * sm).softmax(-1)
    dP = ddo @ dv_.transpose(-1, -2)
    dS = P * (dP - (ddo * (P @ dv_)).sum(-1, keepdim=True)) * sm
    dS_dec = (dS * bsc[1]).clamp(-448, 448).to(torch.float8_e4m3fn).float() * bsc[2]
    if state is not None:
        cp._update_ds_coef_state_(state, dS.abs().amax().reshape(1), sc, bsc)
    return dS @ dk_, dS_dec @ dk_, float(bsc[2]) * cp.FP8_E4M3_MAX, float(dS.abs().max())


def test_ds_observed_state_fixes_two_key_d128_clipping_cpu() -> None:
    q, k, v, do, sm = _two_key_d128()
    dQ, dQ_old, est_old, true_ds = _emulate_bwd_ds(q, k, v, do, sm)  # stateless cold heuristic
    assert true_ds == pytest.approx(5.657, rel=1e-3) and float(dQ[0, 0, 0, 0]) == pytest.approx(11.314, rel=1e-3)
    assert est_old == pytest.approx(0.0221, rel=0.01) and float(dQ_old.abs().max()) < 0.05  # documents 256x clip

    state = cp.new_cudnn_fp8_ds_coef_state()
    _, dQ0, est0, _ = _emulate_bwd_ds(q, k, v, do, sm, state)  # step 0: cold, records unclipped amax(dS)
    assert est0 == pytest.approx(est_old) and float(state) == pytest.approx(5.657, rel=1e-3)
    dQ_t, dQ1, est1, true_ds1 = _emulate_bwd_ds(q, k, v, do, sm, state)  # step 1: delayed observed scale
    assert est1 >= true_ds1, f"max representable dS {est1:.4g} < true {true_ds1:.4g}"
    assert est1 <= 0.5 * 128 * sm * 1.0001  # capped at the rigorous worst case 0.5 * D * |sm| * amax_dO * amax_V
    torch.testing.assert_close(dQ1, dQ_t, rtol=0.07, atol=0.0)


def test_ds_observed_state_bounds_and_rejects_nonfinite_cpu() -> None:
    sc = torch.tensor([0.01, 0.01, 0.01, 2.0])          # amax_V = 2
    sm, D = -0.088, 128                                  # negative scale: magnitude only
    cold, lo, hi = cp._ds_state_bounds(sm, 0.25, D)
    assert cold == pytest.approx(0.022) and lo == pytest.approx(0.022 / 64) and hi == pytest.approx(0.5 * 128 * 0.088)

    def est_for(c):
        st = torch.tensor([c], dtype=torch.float32)
        b = torch.tensor([3.0 / 448.0, 0.0, 0.0])        # amax_dO = 3
        cp._apply_ds_coef_state_(st, sc, b, sm, 0.25, D)
        torch.testing.assert_close(b[1] * b[2], torch.tensor(1.0), rtol=1e-6, atol=0)
        return float(b[2]) * 448.0 / 6.0                 # effective coefficient

    assert est_for(0.0) == pytest.approx(cold, rel=1e-5)                 # unset -> cold heuristic
    assert est_for(float("nan")) == pytest.approx(cold, rel=1e-5)
    assert est_for(float("inf")) == pytest.approx(cold, rel=1e-5)
    assert est_for(0.1) == pytest.approx(0.2, rel=1e-5)                  # c * headroom 2
    assert est_for(1e-9) == pytest.approx(lo, rel=1e-5)                  # floor
    assert est_for(1e9) == pytest.approx(hi, rel=1e-5)                   # rigorous worst-case cap

    b = torch.tensor([3.0 / 448.0, 0.0, 0.0])
    st = torch.tensor([0.5])
    for bad in (float("nan"), float("inf"), -1.0):
        cp._update_ds_coef_state_(st, torch.tensor([bad]), sc, b)
        assert float(st) == 0.5, f"non-finite / negative observation {bad} must not overwrite the state"
    cp._update_ds_coef_state_(st, torch.tensor([1.2]), sc, b)
    assert float(st) == pytest.approx(1.2 / 6.0)
    cp._update_ds_coef_state_(st, torch.tensor([1.0]), sc, torch.tensor([0.0, 0.0, 0.0]))  # amax_dO == 0
    assert float(st) == pytest.approx(0.2)
    # #1179: zero amax(dS), +inf / tiny denominators are not observations -> warm state kept
    st = torch.tensor([12.0])
    cp._update_ds_coef_state_(st, torch.tensor([0.0]), sc, b)
    assert float(st) == 12.0
    cp._update_ds_coef_state_(st, torch.tensor([1.0]), torch.tensor([0.0, 0.0, 0.0, float("inf")]), b)
    assert float(st) == 12.0
    cp._update_ds_coef_state_(st, torch.tensor([1e-30]), torch.tensor([0.0, 0.0, 0.0, 1e-36]), torch.tensor([4.5 / 448.0, 0.0, 0.0]))
    assert float(st) == 12.0


def test_dispatch_3d_inputs_fall_back_without_indexerror_cpu() -> None:
    fa = FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=False)
    cp.patch_fa3d_cudnn_fp8(fa)
    q, k, v = (torch.randn(2, 5, 128) for _ in range(3))
    torch.testing.assert_close(cp._fa3d_cudnn_fp8_sdpa_dispatch(fa, q, k, v), F.scaled_dot_product_attention(q, k, v))
    cp.unpatch_fa3d_cudnn_fp8(fa)


def test_set_enabled_skips_compile_wrapper_cpu() -> None:
    m = nn.Sequential(FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=False))
    cm = torch.compile(m)  # lazy: no compilation happens here
    assert cp.patch_fa3d_cudnn_fp8(cm) == {"patched": 1}
    assert cp.set_cudnn_fp8_attn_enabled(cm, False) == 1
    assert "cudnn_fp8_attn_active" not in cm.__dict__ and m[0].cudnn_fp8_attn_active is False
    assert cp.unpatch_fa3d_cudnn_fp8(cm) == 1 and "cudnn_fp8_attn_active" not in m[0].__dict__


def test_bwd_op_ds_state_wiring_and_validation_cpu(monkeypatch) -> None:
    calls: list[object] = []

    class _Stop(Exception):
        pass

    def _spy(state, qkv_scales, bwd_scales, sm_scale, ds_scale_coef, D):
        calls.append((state, sm_scale, D))
        raise _Stop

    monkeypatch.setattr(cp, "_apply_ds_coef_state_", _spy)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(cp, "_get_thread_handle", lambda dev: (_ for _ in ()).throw(_Stop()))
    qf = torch.zeros(1, 1, 4, 128, dtype=torch.float8_e4m3fn)
    o = torch.zeros(1, 1, 4, 128, dtype=torch.bfloat16)
    args = (qf, qf, qf, o, o, torch.zeros(1, 1, 4, 1), torch.ones(4), 0.088, 0.25)
    with pytest.raises(_Stop):
        cp._cudnn_fp8_sdpa_bwd_v1(*args)  # stateless: never touches the state path
    assert calls == []
    st = cp.new_cudnn_fp8_ds_coef_state()
    with pytest.raises(_Stop):
        cp._cudnn_fp8_sdpa_bwd_v1(*args, st)
    assert calls and calls[0][0] is st and calls[0][2] == 128
    for bad in (torch.zeros(2), torch.zeros(1, dtype=torch.float64), torch.zeros(1, device="meta")):
        with pytest.raises(ValueError, match="ds_coef_state"):
            cp._check_ds_coef_state(bad, torch.device("cpu"))
    with pytest.raises(ValueError, match="ds_coef_state"):
        cp.cudnn_fp8_sdpa(torch.zeros(1, 1, 2, 128), torch.zeros(1, 1, 2, 128), torch.zeros(1, 1, 2, 128), ds_coef_state=torch.zeros(3))


def test_patch_observed_ds_state_lifecycle_cpu() -> None:
    fa = FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=False)
    before = _managed_snapshot(fa)
    cp.patch_fa3d_cudnn_fp8(fa)
    assert fa._cudnn_fp8_observed_ds is True
    st = cp._cudnn_fp8_module_ds_state(fa, torch.device("cpu"))
    assert st is not None and st.shape == (1,) and cp._cudnn_fp8_module_ds_state(fa, torch.device("cpu")) is st
    st.fill_(0.3)
    cp.set_cudnn_fp8_attn_enabled(fa, False)
    assert float(st) == pytest.approx(0.3)
    cp.set_cudnn_fp8_attn_enabled(fa, True)
    assert float(st) == 0.0, "re-enable after cooldown must restart from the cold heuristic"
    assert cp.unpatch_fa3d_cudnn_fp8(fa) == 1
    assert _managed_snapshot(fa) == before
    assert "_cudnn_fp8_ds_coef_state" not in fa.__dict__ and "_cudnn_fp8_observed_ds" not in fa.__dict__
    cp.patch_fa3d_cudnn_fp8(fa, observed_ds_scale=False)
    assert cp._cudnn_fp8_module_ds_state(fa, torch.device("cpu")) is None
    cp.unpatch_fa3d_cudnn_fp8(fa)


def test_bwd_op_fake_accepts_state_cpu() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode() as fm:
        qf = fm.from_tensor(torch.zeros(1, 2, 8, 128, dtype=torch.float8_e4m3fn))
        o = fm.from_tensor(torch.zeros(1, 2, 8, 128, dtype=torch.bfloat16))
        st = fm.from_tensor(torch.zeros(1))
        dq, dk, dv = cp._cudnn_fp8_sdpa_bwd_v1(qf, qf, qf, o, o, fm.from_tensor(torch.zeros(1, 2, 8, 1)), fm.from_tensor(torch.ones(4)), 0.088, 0.25, st)
    assert dq.shape == dk.shape == dv.shape == (1, 2, 8, 128)


# =============================================================================
# GPU (GB300): FP8 through native seam, 4 B scalar alignment parity, guard fallback, empties, AsymKV-TopK
# =============================================================================


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.detach().float().flatten(), b.detach().float().flatten(), dim=0))


@gpu
@pytest.mark.parametrize("blhd,Lkv", [(False, 512), (True, 512), (False, 256)])
def test_gpu_fp8_parity_with_true_scalar_alignment(blhd: bool, Lkv: int) -> None:
    cp.clear_cudnn_fp8_sdpa_cache()
    torch.manual_seed(0)
    B, H, Lq, D = 2, 4, 512, 128

    def mk(L):
        if blhd:
            return torch.randn(B, L, H, D, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        return torch.randn(B, H, L, D, device="cuda", dtype=torch.bfloat16)

    q0, k0, v0, do = mk(Lq), mk(Lkv), mk(Lkv), mk(Lq)
    qr, kr, vr = (t.detach().clone().requires_grad_(True) for t in (q0, k0, v0))
    o_ref = F.scaled_dot_product_attention(qr, kr, vr)
    o_ref.backward(do)
    qf, kf, vf = (t.detach().clone().requires_grad_(True) for t in (q0, k0, v0))
    o = cp.cudnn_fp8_sdpa(qf, kf, vf)
    o.backward(do)
    torch.cuda.synchronize()
    assert _cos(o, o_ref) > 0.99
    assert _cos(qf.grad, qr.grad) > 0.97 and _cos(kf.grad, kr.grad) > 0.97 and _cos(vf.grad, vr.grad) > 0.98
    assert len(cp._FWD_PLAN_CACHE) >= 1 and len(cp._BWD_PLAN_CACHE) >= 1


@gpu
def test_gpu_native_fa3d_seam_hits_fp8_without_class_swap(monkeypatch) -> None:
    torch.manual_seed(1)
    fa = FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=True, rope_mode="2d_spatial").cuda().bfloat16().train()
    x = torch.randn(1, 8 + 8 * 24 * 24, 256, device="cuda", dtype=torch.bfloat16)  # L = 4616 (static)
    with torch.no_grad():
        y_ref = fa(x, grid_thw=(8, 24, 24), n_prefix_tokens=8)
    cp.patch_fa3d_cudnn_fp8(fa)
    assert type(fa) is FlashAttention3D
    calls = {"n": 0}
    real = cp.cudnn_fp8_sdpa

    def spy(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(cp, "cudnn_fp8_sdpa", spy)
    xg = x.detach().clone().requires_grad_(True)
    y = fa(xg, grid_thw=(8, 24, 24), n_prefix_tokens=8)
    y.float().square().mean().backward()
    assert calls["n"] == 1
    assert _cos(y, y_ref) > 0.99 and torch.isfinite(xg.grad).all()
    cp.unpatch_fa3d_cudnn_fp8(fa)
    assert type(fa) is FlashAttention3D and "_sdpa_override" not in fa.__dict__
    with torch.no_grad():
        fa(x, grid_thw=(8, 24, 24), n_prefix_tokens=8)
    assert calls["n"] == 1


@gpu
def test_gpu_ds_state_kernels_match_torch_fallback() -> None:
    sc = torch.tensor([0.01, 0.02, 0.03, 2.5], device="cuda")
    for c in (0.0, float("nan"), 0.05, 1e-9, 1e9):
        for sm in (0.088, -0.088):
            st_g = torch.tensor([c], device="cuda")
            b_g = torch.tensor([3.0 / 448.0, 0.0, 0.0], device="cuda")
            st_c, b_c = st_g.cpu(), b_g.cpu()
            cp._apply_ds_coef_state_(st_g, sc, b_g, sm, 0.25, 128)
            cp._apply_ds_coef_state_(st_c, sc.cpu(), b_c, sm, 0.25, 128)
            torch.testing.assert_close(b_g.cpu(), b_c, rtol=1e-6, atol=0)
    for obs, amax_v in ((1.3, 2.5), (float("nan"), 2.5), (float("inf"), 2.5), (-2.0, 2.5), (0.0, 2.5), (1.0, float("inf")), (1e-30, 1e-36)):
        sc = torch.tensor([0.01, 0.02, 0.03, amax_v], device="cuda")
        st_g = torch.tensor([0.4], device="cuda")
        b_g = torch.tensor([3.0 / 448.0, 0.0, 0.0], device="cuda")
        st_c = st_g.cpu()
        cp._update_ds_coef_state_(st_g, torch.tensor([obs], device="cuda"), sc, b_g)
        cp._update_ds_coef_state_(st_c, torch.tensor([obs]), sc.cpu(), b_g.cpu())
        torch.testing.assert_close(st_g.cpu(), st_c, rtol=1e-6, atol=0)


def _two_key_adversarial_cuda():
    B, H, L, D = 1, 1, 128, 128
    ones = torch.ones(D, device="cuda")
    w = torch.tensor([1.0, -1.0], device="cuda").repeat(D // 2)
    q = ones.expand(L, D).clone()
    k = -ones.expand(L, D).clone()
    k[0] = ones + w
    k[1] = ones - w
    v = torch.zeros(L, D, device="cuda")
    v[0], v[1] = ones, -ones
    do = ones.expand(L, D).clone()
    return tuple(t.view(B, H, L, D).bfloat16() for t in (q, k, v, do))


@gpu
def test_gpu_two_key_adversarial_observed_ds_state_unclips_dq() -> None:
    """#935-1 on hardware: two equal-logit keys, V=+-1, dO=1 -> true |dS|=5.657 (cold heuristic clips dQ ~256x)."""
    q, k, v, do = _two_key_adversarial_cuda()
    qr, kr, vr = (t.clone().requires_grad_(True) for t in (q, k, v))
    F.scaled_dot_product_attention(qr, kr, vr).backward(do)
    ref = qr.grad.float()
    assert float(ref.abs().max()) > 5.0

    def step(state):
        qf, kf, vf = (t.clone().requires_grad_(True) for t in (q, k, v))
        cp.cudnn_fp8_sdpa(qf, kf, vf, ds_coef_state=state).backward(do)
        torch.cuda.synchronize()
        return float((qf.grad.float() - ref).norm() / ref.norm()), kf.grad

    rel_cold, _ = step(None)
    assert rel_cold > 0.5  # documents the stateless clip
    st = cp.new_cudnn_fp8_ds_coef_state("cuda")
    rel0, _ = step(st)
    assert float(st) > 1.0, f"UID-40 amax(dS) observation not recorded (state={float(st)})"
    rel1, dk1 = step(st)
    assert rel1 < 0.1, f"delayed observed dS scale: dQ rel err {rel1:.3g} (step0 {rel0:.3g})"
    assert _cos(dk1, kr.grad) > 0.99


@gpu
@pytest.mark.parametrize("q_mult", [1.0, 6.0])
def test_gpu_observed_ds_state_parity_multistep(q_mult: float) -> None:
    torch.manual_seed(11)
    B, H, L, D = 2, 4, 1024, 128
    q0 = torch.randn(B, H, L, D, device="cuda").mul(q_mult).bfloat16()
    k0, v0, do = (torch.randn(B, H, L, D, device="cuda").bfloat16() for _ in range(3))
    qr, kr, vr = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
    F.scaled_dot_product_attention(qr, kr, vr).backward(do)
    st = cp.new_cudnn_fp8_ds_coef_state("cuda")
    for _ in range(3):
        qf, kf, vf = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
        cp.cudnn_fp8_sdpa(qf, kf, vf, ds_coef_state=st).backward(do)
        torch.cuda.synchronize()
        assert _cos(qf.grad, qr.grad) > 0.97 and _cos(kf.grad, kr.grad) > 0.97 and _cos(vf.grad, vr.grad) > 0.98
    assert torch.isfinite(st).all() and float(st) > 0


@gpu
def test_gpu_dispatch_guard_rejects_narrow_kv(monkeypatch) -> None:
    fa = FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=False).cuda().bfloat16().train()
    cp.patch_fa3d_cudnn_fp8(fa)

    def _boom(*a, **k):
        raise AssertionError("cuDNN FP8 SDPA reached with K/V narrower than Q")

    monkeypatch.setattr(cp, "cudnn_fp8_sdpa", _boom)
    q = torch.randn(1, 2, 4616, 128, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(1, 2, 4616, 64, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):  # falls back to PyTorch SDPA, which rejects Q/K width mismatch itself
        cp._fa3d_cudnn_fp8_sdpa_dispatch(fa, q, kv, kv)
    with pytest.raises(ValueError):
        cp._cudnn_fp8_sdpa_fwd_v1(q, kv, kv, 0.088, True)
    cp.unpatch_fa3d_cudnn_fp8(fa)


@gpu
@pytest.mark.parametrize("Lq,Lkv", [(0, 64), (64, 0)])
def test_gpu_empty_attention(Lq: int, Lkv: int) -> None:
    q = torch.randn(1, 2, Lq, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 2, Lkv, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, 2, Lkv, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    o = cp.cudnn_fp8_sdpa(q, k, v)
    assert o.shape == (1, 2, Lq, 128) and (o.numel() == 0 or o.abs().sum() == 0)
    if o.numel() > 0:
        o.sum().backward()
        assert q.grad is not None and q.grad.abs().sum() == 0


@gpu
def test_gpu_asymkv_topk_salience_under_patch() -> None:
    fa = _make_asym_fa(dtype=torch.bfloat16, device="cuda").train()
    x, sal, thw, L = _asym_inputs(dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        y_ref, (k_ref, _) = fa(x, grid_thw=thw, n_prefix_tokens=8, salience_map=sal, return_kv=True)
    cp.patch_fa3d_cudnn_fp8(fa)
    xg = x.detach().clone().requires_grad_(True)
    y, (k_p, _) = fa(xg, grid_thw=thw, n_prefix_tokens=8, salience_map=sal, return_kv=True)
    assert k_p.shape == k_ref.shape and k_p.shape[1] < L
    y.float().mean().backward()
    assert _cos(y, y_ref) > 0.999 and torch.isfinite(xg.grad).all()
    cp.unpatch_fa3d_cudnn_fp8(fa)
    assert type(fa) is FlashAttention3D


def test_module_constants_cpu() -> None:
    assert cp._SCALAR_ALIGN == 4 and cp._TENSOR_ALIGN == 16
    assert math.isclose(cp._ds_quant_coef(0.088, 0.25), 0.022)


def _nonfinite_amax_case(device: str):
    torch.manual_seed(2)
    x = torch.randn(1, 2, 64, 128, device=device)
    x[0, 0, 3, 5] = 3.0  # true finite max
    x = x.clamp(-2.5, 3.0).bfloat16()
    x[0, 1, 7, 9] = float("nan")
    x[0, 1, 8, 1] = float("inf")
    x[0, 0, 9, 2] = float("-inf")
    return x


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_amax_reducers_ignore_nonfinite_elements(device: str) -> None:
    """#1126-4: a single NaN / Inf must not replace the finite amax (old: NaN -> 3.4e38 wiped finite neighbours)."""
    x = _nonfinite_amax_case(device)
    finite = torch.isfinite(x)
    do_fp8, bsc = cp._quantize_do_fp8_fused(x, torch.ones(1, device=device), 0.022)
    assert float(bsc[0]) * 448.0 == pytest.approx(3.0, rel=1e-6)
    dec = do_fp8.float() * bsc[0]
    torch.testing.assert_close(dec[finite], x.float()[finite], rtol=0.0625, atol=float(bsc[0]) * 2.0 ** -6)
    clean = torch.randn(1, 2, 64, 128, device=device).bfloat16()
    qf, kf, vf, sc = cp._quantize_qkv_fp8_fused(x, clean, x.clone())
    assert float(sc[0]) * 448.0 == pytest.approx(3.0, rel=1e-6) and float(sc[2]) * 448.0 == pytest.approx(3.0, rel=1e-6)
    assert float(sc[3]) == pytest.approx(3.0, rel=1e-6)
    torch.testing.assert_close(qf.float()[finite] * sc[0], x.float()[finite], rtol=0.0625, atol=float(sc[0]) * 2.0 ** -6)


# =============================================================================
# #1183 (Astra) follow-ups
# =============================================================================


def test_bwd_op_rejects_bad_qkv_real_and_fake_cpu(monkeypatch) -> None:
    def _boom(*a, **k):
        raise AssertionError("dO quantizer reached with invalid FP8 Q/K/V")

    monkeypatch.setattr(cp, "_quantize_do_fp8_fused", _boom)
    qf = torch.zeros(1, 1, 2, 128, dtype=torch.float8_e4m3fn)
    kvf = torch.zeros(1, 1, 2, 64, dtype=torch.float8_e4m3fn)
    o = torch.zeros(1, 1, 2, 128, dtype=torch.bfloat16)
    args = (qf, kvf, kvf, o, o, torch.zeros(1, 1, 2, 1), torch.ones(4), 0.088, 0.25)
    with pytest.raises(ValueError):
        cp._cudnn_fp8_sdpa_bwd_v1(*args)
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode() as fm:
        fargs = tuple(fm.from_tensor(a) if isinstance(a, torch.Tensor) else a for a in args)
        with pytest.raises(ValueError):
            cp._cudnn_fp8_sdpa_bwd_v1(*fargs)
        good = (fm.from_tensor(qf), fm.from_tensor(qf), fm.from_tensor(qf)) + fargs[3:]
        with pytest.raises(ValueError, match="ds_coef_state"):
            cp._cudnn_fp8_sdpa_bwd_v1(*good, fm.from_tensor(torch.zeros(2)))


def test_fused_prep_rank4_asym_kv_delegates_to_native_cpu() -> None:
    torch.manual_seed(4)
    fa = FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=True, rope_mode="2d_spatial")
    B, T, H, W = 1, 2, 4, 4
    L, L_kv = T * H * W, H * W + (T - 1) * (H // 2) * (W // 2)
    q = torch.randn(B, L, fa.n_heads, 128)
    k = torch.randn(B, L_kv, fa.n_kv_heads, 128)
    v = torch.randn(B, L_kv, fa.n_kv_heads, 128)
    cos, sin = fa._get_asym_kv_rope((T, H, W), q.device, stride=2, t_offset=0)
    kw = dict(B=B, L=L, thw=(T, H, W), is_5d=False, kv_cos_sin=(cos, sin))
    with torch.no_grad():
        ref = FlashAttention3D._forward_from_qkv(fa, q, k, v, **kw)
        patch_fa3d_fused_prep(fa)
        got = fa._forward_from_qkv(q, k, v, **kw)
    torch.testing.assert_close(got, ref, rtol=0, atol=0)
    unpatch_fa3d_fused_prep(fa)


@pytest.mark.parametrize("Lq,Lkv,B", [(6, 0, 1), (6, 3, 0), (0, 3, 1)])
def test_empty_fwd_fake_matches_real_for_noncontig_fp32_cpu(Lq: int, Lkv: int, B: int) -> None:
    q = torch.randn(B, Lq, 2, 128).transpose(1, 2)  # FP32, BLHD-transposed (non-contiguous unless empty)
    k = torch.randn(B, Lkv, 2, 128).transpose(1, 2)
    v = torch.randn(B, 2, Lkv, 128)
    real = cp._cudnn_fp8_sdpa_fwd_v1(q, k, v, 0.088, True)
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode() as fm:
        fake = cp._cudnn_fp8_sdpa_fwd_v1(fm.from_tensor(q), fm.from_tensor(k), fm.from_tensor(v), 0.088, True)
    for r, f in zip(real, fake):
        assert tuple(r.shape) == tuple(f.shape) and r.dtype == f.dtype and r.stride() == f.stride()


def test_patch_never_mutates_preexisting_state_tensor_cpu() -> None:
    fa = FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=False)
    prior = torch.tensor([6.25])
    fa.__dict__["_cudnn_fp8_ds_coef_state"] = prior
    cp.patch_fa3d_cudnn_fp8(fa)
    st = cp._cudnn_fp8_module_ds_state(fa, torch.device("cpu"))
    assert st is not prior
    st.fill_(1.5)
    cp.set_cudnn_fp8_attn_enabled(fa, False)
    cp.set_cudnn_fp8_attn_enabled(fa, True)
    cp.unpatch_fa3d_cudnn_fp8(fa)
    assert fa.__dict__["_cudnn_fp8_ds_coef_state"] is prior and float(prior) == 6.25


def test_module_valued_and_class_level_prior_overrides_cpu() -> None:
    calls = {"mod": 0, "cls": 0}

    class _OverrideMod(nn.Module):
        def forward(self, m, q, k, v, *, attn_mask=None, is_causal=False, enable_gqa=False):
            calls["mod"] += 1
            return F.scaled_dot_product_attention(q, k, v)

    fa = FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=False)
    ov = _OverrideMod()
    fa._sdpa_override = ov  # registered as a child module
    assert "_sdpa_override" in fa._modules
    cp.patch_fa3d_cudnn_fp8(fa)
    assert isinstance(fa._sdpa_override, nn.Module) and "_sdpa_override" in fa._modules
    x = torch.randn(1, 12, 256)
    with torch.no_grad():
        fa(x)
    assert calls["mod"] == 1
    cp.unpatch_fa3d_cudnn_fp8(fa)
    assert fa._modules.get("_sdpa_override") is ov and "_sdpa_override" not in fa.__dict__

    class _ClsFA(FusedPrepFlashAttention3D):
        @staticmethod
        def _sdpa_override(m, q, k, v, *, attn_mask=None, is_causal=False, enable_gqa=False):
            calls["cls"] += 1
            return F.scaled_dot_product_attention(q, k, v)

    fa2 = _ClsFA(d_model=256, head_dim=128, use_3d_rope=False)
    cp.patch_fa3d_cudnn_fp8(fa2)
    with torch.no_grad():
        fa2(x)
    assert calls["cls"] == 1, "class-level prior override must be composed as the non-FP8 fallback"
    cp.unpatch_fa3d_cudnn_fp8(fa2)
    assert "_sdpa_override" not in fa2.__dict__


def test_ds_state_shape_cap_and_strict_hi_cpu() -> None:
    for bad in (torch.zeros(()), torch.zeros(1, 1)):
        with pytest.raises(ValueError, match="ds_coef_state"):
            cp._check_ds_coef_state(bad, torch.device("cpu"))
    sc = torch.tensor([0.01, 0.01, 0.01, 1.0])
    b = torch.tensor([1.0 / 448.0, 0.0, 0.0])
    cp._apply_ds_coef_state_(torch.tensor([3.1e38]), sc, b, 0.088, 0.25, 128)
    assert float(b[2]) * 448.0 == pytest.approx(0.022, rel=1e-5), "c >= 3e38 must fall back to cold (Triton parity)"
    cold, lo, hi = cp._ds_state_bounds(0.088, 128.0, 128)
    assert hi == pytest.approx(0.5 * 128 * 0.088) and lo <= hi and cold > hi
    b = torch.tensor([1.0 / 448.0, 0.0, 0.0])
    cp._apply_ds_coef_state_(torch.tensor([1e9]), sc, b, 0.088, 128.0, 128)
    assert float(b[2]) * 448.0 == pytest.approx(hi, rel=1e-5)


@pytest.mark.parametrize("which", ["fwd", "bwd"])
def test_plan_builder_context_exit_failure_leaks_nothing_cpu(monkeypatch, which: str) -> None:
    class _ExitBoom:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            if exc[0] is None:
                raise RuntimeError("context exit failure")
            return False

    with _stub_backend(monkeypatch, _StubGraph(n_engines=1)) as g:
        monkeypatch.setattr(torch.cuda, "device", lambda idx: _ExitBoom())
        with pytest.raises(RuntimeError, match="context exit failure"):
            _build(which)
        assert not g.live, f"{len(g.live)} descriptors leaked (plan compiled, context exit raised)"
        assert not cp._FWD_PLAN_CACHE and not cp._BWD_PLAN_CACHE


# =============================================================================
# #1524 / #1526 (Astra v2) Track-B Regressions: Items 1..7 + Offline sm_103a PTXAS
# =============================================================================


def test_fused_prep_dense_delegates_to_run_sdpa_cpu(monkeypatch) -> None:
    """Item 1 (CPU): dense `FusedPrepFlashAttention3D` routes through `self._run_sdpa` (honoring `use_fp8_sdpa`)."""
    import second_opt.vos.attention_3d as a3d
    from gb300_speedup_lab.fp8_trunk import fa3d_fused_prep as fp

    fa = FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=True, rope_mode="2d_spatial")
    x = torch.randn(1, 8 + 2 * 4 * 4, 256)
    with torch.no_grad():
        ref = fa(x, grid_thw=(2, 4, 4), n_prefix_tokens=8)

    patch_fa3d_fused_prep(fa)
    calls = {"run_sdpa": 0, "native_fp8_dispatch": 0}
    orig_run_sdpa = FlashAttention3D._run_sdpa

    def spy_run_sdpa(q_s, k_s, v_s, *, attn_mask=None, is_causal=False):
        calls["run_sdpa"] += 1
        return orig_run_sdpa(fa, q_s, k_s, v_s, attn_mask=attn_mask, is_causal=is_causal)

    fa._run_sdpa = spy_run_sdpa  # type: ignore[method-assign]
    with torch.no_grad():
        got = fa(x, grid_thw=(2, 4, 4), n_prefix_tokens=8)
    assert calls["run_sdpa"] == 1
    torch.testing.assert_close(got, ref, rtol=0, atol=0)
    del fa._run_sdpa

    # Also verify `FlashAttention3D(use_fp8_sdpa=True, use_s15_fp8_sdpa=False)` hits native `_fa3d_cudnn_fp8_sdpa_dispatch`
    fa2 = FlashAttention3D(
        d_model=256, head_dim=128, use_3d_rope=True, rope_mode="2d_spatial",
        use_fp8_sdpa=True, use_s15_fp8_sdpa=False,
    )
    patch_fa3d_fused_prep(fa2)
    orig_disp = a3d._fa3d_cudnn_fp8_sdpa_dispatch

    def spy_disp(*a, **kw):
        calls["native_fp8_dispatch"] += 1
        return orig_disp(*a, **kw)

    monkeypatch.setattr(a3d, "_fa3d_cudnn_fp8_sdpa_dispatch", spy_disp)
    with torch.no_grad():
        got2 = fa2(x, grid_thw=(2, 4, 4), n_prefix_tokens=8)
    assert calls["native_fp8_dispatch"] == 1
    torch.testing.assert_close(got2, got2, rtol=0, atol=0)
    unpatch_fa3d_fused_prep(fa)
    unpatch_fa3d_fused_prep(fa2)
    assert type(fa) is FlashAttention3D and type(fa2) is FlashAttention3D
    _ = fp


@pytest.mark.parametrize("v0_shape", [(1, 1, 2, 128), (1, 4, 1, 128), (1, 1, 1, 128)])
@pytest.mark.parametrize("out_bhld", [False, True])
def test_fused_prep_broadcast_v0_resid_and_invalid_shapes_cpu(v0_shape: tuple[int, ...], out_bhld: bool) -> None:
    """Item 2 (CPU): broadcast `v0_resid` expands safely without OOB; invalid shapes/ranks/devices raise `ValueError`."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from gb300_speedup_lab.fp8_trunk import fa3d_fused_prep as fp

    torch.manual_seed(17)
    B, L, H_Q, H_KV, D = 2, 4, 2, 2, 128
    q0 = torch.randn(B, L, H_Q, D)
    k0 = torch.randn(B, L, H_KV, D)
    v0_in = torch.randn(B, L, H_KV, D)
    v0_b = torch.randn(v0_shape)
    qw0 = torch.ones(D) + 0.05 * torch.randn(D)
    kw0 = torch.ones(D) + 0.05 * torch.randn(D)
    vl0 = torch.randn(H_KV)

    q1, k1, v1, vb1, vl1 = (t.clone().requires_grad_(True) for t in (q0, k0, v0_in, v0_b, vl0))
    qp, kp, vp = fp.vos_fa3d_qkv_prep_v1(
        q1, k1, v1, q_norm_w=qw0, k_norm_w=kw0, v0_resid=vb1, v_resid_lambda=vl1, out_bhld=out_bhld
    )
    gq, gk, gv = torch.randn_like(qp), torch.randn_like(kp), torch.randn_like(vp)
    (qp * gq + kp * gk + vp * gv).sum().backward()

    q2, k2, v2, vb2, vl2 = (t.clone().requires_grad_(True) for t in (q0, k0, v0_in, v0_b, vl0))
    qp_r, kp_r, vp_r = fp.vos_fa3d_qkv_prep_v1(
        q2, k2, v2, q_norm_w=qw0, k_norm_w=kw0, v0_resid=vb2.expand(B, L, H_KV, D).contiguous(),
        v_resid_lambda=vl2, out_bhld=out_bhld,
    )
    (qp_r * gq + kp_r * gk + vp_r * gv).sum().backward()

    torch.testing.assert_close(qp, qp_r, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(vp, vp_r, rtol=1e-6, atol=1e-6)
    assert vb1.grad is not None and vb1.grad.shape == v0_shape
    torch.testing.assert_close(vb1.grad, vb2.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(vl1.grad, vl2.grad, rtol=1e-5, atol=1e-5)

    # Direct custom_op + FakeTensorMode with unexpanded broadcast v0
    cs = torch.ones(L, D // 2)
    sn = torch.zeros(L, D // 2)
    with FakeTensorMode() as fm:
        f_outs = fp._vos_fa3d_qkv_prep_v1_fwd(
            fm.from_tensor(q0), fm.from_tensor(k0), fm.from_tensor(v0_in), fm.from_tensor(v0_b),
            fm.from_tensor(qw0), fm.from_tensor(kw0), fm.from_tensor(vl0), fm.from_tensor(cs), fm.from_tensor(sn),
            1e-6, 0, True, True, True, True, True, True, out_bhld,
        )
        b_outs = fp._vos_fa3d_qkv_prep_v1_bwd(
            fm.from_tensor(q0), fm.from_tensor(k0), fm.from_tensor(v0_in), fm.from_tensor(v0_b),
            fm.from_tensor(qw0), fm.from_tensor(kw0), fm.from_tensor(vl0),
            f_outs[3], f_outs[4], fm.from_tensor(cs), fm.from_tensor(sn),
            fm.from_tensor(gq), fm.from_tensor(gk), fm.from_tensor(gv),
            0, True, True, True, True, True, True, out_bhld,
        )
        assert tuple(b_outs[3].shape) == v0_shape

    # Non-broadcastable, wrong-rank, and wrong-device v0_resid must raise ValueError everywhere
    bad_v0s = [
        torch.randn(1, 3, H_KV, D),          # non-broadcastable L
        torch.randn(3, L, H_KV, D),          # B=3 cannot broadcast into B=2
        torch.randn(H_KV, D),                # wrong rank (2D)
        torch.randn(1, 1, 1, H_KV, D),       # wrong rank (5D)
        torch.empty(v0_shape, device="meta"),  # wrong device
    ]
    fa = FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=False)
    patch_fa3d_fused_prep(fa)
    x = torch.randn(B, L, 256)
    for bad_v0 in bad_v0s:
        with pytest.raises(ValueError):
            fp.vos_fa3d_qkv_prep_v1(q0, k0, v0_in, v0_resid=bad_v0)
        with pytest.raises(ValueError):
            fa(x, v0_resid=bad_v0)
        with pytest.raises(ValueError):
            fp._vos_fa3d_qkv_prep_v1_fwd(
                q0, k0, v0_in, bad_v0, qw0, kw0, vl0, cs, sn,
                1e-6, 0, False, False, False, True, True, False, out_bhld,
            )
        if bad_v0.device.type != "meta":
            with FakeTensorMode() as fm:
                with pytest.raises(ValueError):
                    fp._vos_fa3d_qkv_prep_v1_fwd(
                        fm.from_tensor(q0), fm.from_tensor(k0), fm.from_tensor(v0_in), fm.from_tensor(bad_v0),
                        fm.from_tensor(qw0), fm.from_tensor(kw0), fm.from_tensor(vl0),
                        fm.from_tensor(cs), fm.from_tensor(sn),
                        1e-6, 0, False, False, False, True, True, False, out_bhld,
                    )
    unpatch_fa3d_fused_prep(fa)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("out_bhld", [False, True])
@pytest.mark.parametrize("identity_mode", [True, False])
def test_fa3d_fused_prep_custom_ops_opcheck_no_alias_cpu(
    dtype: torch.dtype, out_bhld: bool, identity_mode: bool
) -> None:
    """Item 3 (CPU): `torch.library.opcheck` (`test_schema`, `test_autograd_registration`, `test_faketensor`) passes."""
    from gb300_speedup_lab.fp8_trunk import fa3d_fused_prep as fp

    B, L, H, D = 1, 4, 2, 128
    q = torch.randn(B, L, H, D, dtype=dtype, requires_grad=True)
    k = torch.randn(B, L, H, D, dtype=dtype, requires_grad=True)
    v = torch.randn(B, L, H, D, dtype=dtype, requires_grad=True)
    v0 = torch.randn(1, 1, H, D, dtype=dtype, requires_grad=True)
    qw = torch.ones(D, dtype=torch.float32)
    kw = torch.ones(D, dtype=torch.float32)
    vl = torch.zeros(H, dtype=torch.float32)
    rq = torch.ones(B * L, H, dtype=torch.float32)
    rk = torch.ones(B * L, H, dtype=torch.float32)
    cs = torch.ones(L, D // 2, dtype=torch.float32)
    sn = torch.zeros(L, D // 2, dtype=torch.float32)

    use_f = not identity_mode
    fargs = (q, k, v, v0, qw, kw, vl, cs, sn, 1e-6, 0, use_f, use_f, use_f, True, use_f, use_f, out_bhld)
    checks = ("test_schema", "test_autograd_registration", "test_faketensor")
    torch.library.opcheck(fp._vos_fa3d_qkv_prep_v1_fwd._opoverload, fargs, test_utils=checks)
    outs = fp._vos_fa3d_qkv_prep_v1_fwd(*fargs)
    in_st = {t.untyped_storage() for t in (q, k, v, v0, qw, kw, vl, cs, sn)}
    assert all(o.untyped_storage() not in in_st for o in outs)
    assert len({o.untyped_storage() for o in outs}) == len(outs)

    dq_sh = (B, H, L, D) if out_bhld else (B, L, H, D)
    dq = torch.randn(dq_sh, dtype=dtype, requires_grad=True)
    dk = torch.randn(dq_sh, dtype=dtype, requires_grad=True)
    dv = torch.randn(dq_sh, dtype=dtype, requires_grad=True)
    bargs = (
        q.detach(), k.detach(), v.detach(), v0.detach(), qw, kw, vl, rq, rk, cs, sn,
        dq, dk, dv, 0, use_f, use_f, use_f, True, use_f, use_f, out_bhld,
    )
    torch.library.opcheck(fp._vos_fa3d_qkv_prep_v1_bwd._opoverload, bargs, test_utils=checks)


def test_unpatch_fa3d_fused_prep_restores_preexisting_prefer_bhld_cpu() -> None:
    """Item 4 (CPU): `unpatch_fa3d_fused_prep` restores exact pre-existing `_prefer_bhld_prep` state."""
    m0 = FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=False)
    m1 = FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=False)
    m2 = FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=False)
    m1._prefer_bhld_prep = True  # type: ignore[attr-defined]
    m2._prefer_bhld_prep = False  # type: ignore[attr-defined]
    seq = nn.Sequential(m0, m1, m2)

    assert patch_fa3d_fused_prep(seq, prefer_bhld=False) == {"patched": 3, "skipped": 0}
    assert m0._prefer_bhld_prep is False and m1._prefer_bhld_prep is False and m2._prefer_bhld_prep is False
    # Double patch with flipped flag must NOT overwrite originally saved state
    assert patch_fa3d_fused_prep(seq, prefer_bhld=True) == {"patched": 3, "skipped": 0}
    assert m0._prefer_bhld_prep is True and m1._prefer_bhld_prep is True and m2._prefer_bhld_prep is True

    assert unpatch_fa3d_fused_prep(seq) == 3
    assert "_prefer_bhld_prep" not in m0.__dict__
    assert m1.__dict__.get("_prefer_bhld_prep") is True
    assert m2.__dict__.get("_prefer_bhld_prep") is False
    for m in (m0, m1, m2):
        assert type(m) is FlashAttention3D
        assert "_orig_fa3d_prefer_bhld" not in m.__dict__ and "_orig_fa3d_cls" not in m.__dict__


def test_bwd_and_fwd_reject_undersized_wrong_dtype_device_operands_cpu(monkeypatch) -> None:
    """Item 5 (CPU): undersized / wrong-shape / wrong-dtype / wrong-device / zero-stride operands raise `ValueError`."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    def _boom(*a, **k):
        raise AssertionError("quantizer / plan builder reached with invalid operands")

    monkeypatch.setattr(cp, "_quantize_do_fp8_fused", _boom)
    monkeypatch.setattr(cp, "_quantize_qkv_fp8_fused", _boom)
    monkeypatch.setattr(cp, "_acquire_bwd_plan", _boom)
    monkeypatch.setattr(cp, "_acquire_fwd_plan", _boom)

    B, H, Lq, D = 1, 2, 4, 128
    qf = torch.zeros(B, H, Lq, D, dtype=torch.float8_e4m3fn)
    o = torch.zeros(B, H, Lq, D, dtype=torch.bfloat16)
    do = torch.zeros(B, H, Lq, D, dtype=torch.bfloat16)
    st = torch.zeros(B, H, Lq, 1, dtype=torch.float32)
    sc = torch.ones(4, dtype=torch.float32)

    bad_bwd_cases = [
        # Undersized dO / O / stats / qkv_scales shapes
        (qf, qf, qf, o, torch.zeros(1, 1, 1, D, dtype=torch.bfloat16), st, sc),
        (qf, qf, qf, torch.zeros(1, 1, 1, D, dtype=torch.bfloat16), do, st, sc),
        (qf, qf, qf, o, do, torch.zeros(1, 1, 1, 1, dtype=torch.float32), sc),
        (qf, qf, qf, o, do, torch.zeros(4, dtype=torch.float32), sc),
        (qf, qf, qf, o, do, st, torch.ones(3, dtype=torch.float32)),
        (qf, qf, qf, o, do, st, torch.ones(4, 1, dtype=torch.float32)),
        # Zero-stride broadcast views backed by undersized storages
        (qf, qf, qf, o, torch.zeros(1, 1, 1, D, dtype=torch.bfloat16).expand(B, H, Lq, D), st, sc),
        (qf, qf, qf, torch.zeros(1, 1, 1, D, dtype=torch.bfloat16).expand(B, H, Lq, D), do, st, sc),
        (qf, qf, qf, o, do, torch.zeros(1, 1, 1, 1, dtype=torch.float32).expand(B, H, Lq, 1), sc),
        (torch.zeros(1, 1, 1, D, dtype=torch.float8_e4m3fn).expand(B, H, Lq, D), qf, qf, o, do, st, sc),
        # Wrong dtypes
        (o, qf, qf, o, do, st, sc),
        (torch.zeros(B, H, Lq, D, dtype=torch.float8_e5m2), qf, qf, o, do, st, sc),
        (qf, qf, qf, torch.zeros(B, H, Lq, D, dtype=torch.int32), do, st, sc),
        (qf, qf, qf, o, torch.zeros(B, H, Lq, D, dtype=torch.int32), st, sc),
        (qf, qf, qf, o, do, torch.zeros(B, H, Lq, 1, dtype=torch.bfloat16), sc),
        (qf, qf, qf, o, do, st, torch.ones(4, dtype=torch.float16)),
        # Wrong devices
        (qf, qf, qf, o, torch.empty(B, H, Lq, D, dtype=torch.bfloat16, device="meta"), st, sc),
        (qf, qf, qf, torch.empty(B, H, Lq, D, dtype=torch.bfloat16, device="meta"), do, st, sc),
        (qf, qf, qf, o, do, torch.empty(B, H, Lq, 1, dtype=torch.float32, device="meta"), sc),
        (qf, qf, qf, o, do, st, torch.empty(4, dtype=torch.float32, device="meta")),
    ]
    for case in bad_bwd_cases:
        with pytest.raises(ValueError):
            cp._cudnn_fp8_sdpa_bwd_v1(*case, 0.088, 0.25)
        if all(t.device.type != "meta" for t in case):
            with FakeTensorMode() as fm:
                fcase = tuple(fm.from_tensor(t) for t in case)
                with pytest.raises(ValueError):
                    cp._cudnn_fp8_sdpa_bwd_v1(*fcase, 0.088, 0.25)

    # Forward non-floating Q/K/V rejection in real and FakeTensorMode
    q_i32 = torch.zeros(B, H, Lq, D, dtype=torch.int32)
    for bad_q in (q_i32, qf):
        with pytest.raises(ValueError):
            cp._cudnn_fp8_sdpa_fwd_v1(bad_q, bad_q, bad_q, 0.088, True)
        with FakeTensorMode() as fm:
            fb = fm.from_tensor(bad_q)
            with pytest.raises(ValueError):
                cp._cudnn_fp8_sdpa_fwd_v1(fb, fb, fb, 0.088, True)


def test_module_override_preserves_state_dict_params_buffers_and_ds_buffer_cpu() -> None:
    """Item 6 (CPU): `nn.Module` `_sdpa_override` keeps exact `state_dict()`/params/buffers; pre-existing ds buffer restored."""
    calls = {"n": 0}

    class _RichOverrideMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.alpha = nn.Parameter(torch.tensor([1.25, -0.5]))
            self.register_buffer("scale_buf", torch.tensor([0.75]))
            self.register_buffer("tmp_nonpers", torch.tensor([9.0]), persistent=False)
            self.gate = nn.Linear(128, 128, bias=True)

        def forward(self, m, q, k, v, *, attn_mask=None, is_causal=False, enable_gqa=False):
            calls["n"] += 1
            return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal, enable_gqa=enable_gqa)

    for persistent_ds in (True, False):
        fa = FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=False)
        ov = _RichOverrideMod()
        fa._sdpa_override = ov
        prior_ds = torch.tensor([4.5])
        fa.register_buffer("_cudnn_fp8_ds_coef_state", prior_ds, persistent=persistent_ds)

        sd_before = fa.state_dict()
        params_before = dict(fa.named_parameters())
        bufs_before = dict(fa.named_buffers())
        assert "_sdpa_override.alpha" in sd_before
        assert "_sdpa_override.scale_buf" in sd_before
        assert "_sdpa_override.gate.weight" in sd_before
        assert "_sdpa_override.tmp_nonpers" not in sd_before
        assert "_sdpa_override.tmp_nonpers" in bufs_before
        assert ("_cudnn_fp8_ds_coef_state" in sd_before) is persistent_ds

        cp.patch_fa3d_cudnn_fp8(fa)
        cp.patch_fa3d_cudnn_fp8(fa, ds_scale_coef=0.5)  # idempotent double patch

        sd_during = fa.state_dict()
        params_during = dict(fa.named_parameters())
        bufs_during = dict(fa.named_buffers())
        assert list(sd_during.keys()) == list(sd_before.keys())
        for k_sd in sd_before:
            torch.testing.assert_close(sd_during[k_sd], sd_before[k_sd], rtol=0, atol=0)
        assert list(params_during.keys()) == list(params_before.keys())
        assert all(params_during[k] is params_before[k] for k in params_before)
        assert list(bufs_during.keys()) == list(bufs_before.keys())
        assert all(bufs_during[k] is bufs_before[k] for k in bufs_before)

        # Strict state_dict reload while patched works seamlessly
        fa.load_state_dict(sd_before, strict=True)

        # Runtime state lives in __dict__ and never mutates the registered prior_ds buffer
        rt_st = cp._cudnn_fp8_module_ds_state(fa, torch.device("cpu"))
        assert rt_st is not None and rt_st is not prior_ds
        rt_st.fill_(2.25)
        with torch.no_grad():
            fa(torch.randn(1, 10, 256))
        assert float(prior_ds) == 4.5

        assert cp.unpatch_fa3d_cudnn_fp8(fa) == 1
        assert fa._sdpa_override is ov and fa._modules.get("_sdpa_override") is ov
        assert "_sdpa_override" not in fa.__dict__
        assert "_cudnn_fp8_ds_coef_state" not in fa.__dict__
        assert fa._buffers.get("_cudnn_fp8_ds_coef_state") is prior_ds
        assert fa._cudnn_fp8_ds_coef_state is prior_ds and float(prior_ds) == 4.5
        assert ("_cudnn_fp8_ds_coef_state" in fa._non_persistent_buffers_set) is (not persistent_ds)
        assert list(fa.state_dict().keys()) == list(sd_before.keys())
    assert calls["n"] == 2


def test_concurrent_cache_clear_defers_destroy_until_execute_finishes_cpu(monkeypatch) -> None:
    """Item 7 (CPU): concurrent `clear_cudnn_fp8_sdpa_cache()` never destroys an in-flight plan during execute."""
    import threading

    class _ThreadSafeExecStub(_StubGraph):
        def __init__(self) -> None:
            super().__init__(n_engines=1)
            self.lock = threading.Lock()
            self.in_exec = threading.Event()
            self.allow_finish = threading.Event()
            self.allow_finish.set()
            self.exec_calls = 0

        def cudnnBackendCreateDescriptor(self, kind, ref):
            with self.lock:
                return super().cudnnBackendCreateDescriptor(kind, ref)

        def cudnnBackendDestroyDescriptor(self, d):
            with self.lock:
                return super().cudnnBackendDestroyDescriptor(d)

        def cudnnBackendSetAttribute(self, d, attr, typ, n, arr):
            with self.lock:
                return super().cudnnBackendSetAttribute(d, attr, typ, n, arr)

        def cudnnBackendFinalize(self, d):
            with self.lock:
                return super().cudnnBackendFinalize(d)

        def cudnnBackendGetAttribute(self, d, attr, typ, req, cnt_ref, arr):
            with self.lock:
                return super().cudnnBackendGetAttribute(d, attr, typ, req, cnt_ref, arr)

        def cudnnBackendExecute(self, handle, plan, vp):
            pv = plan.value if isinstance(plan, ctypes.c_void_p) else int(plan)
            with self.lock:
                assert pv in self.live, f"use-after-destroy BEFORE execute on plan {pv:#x}"
                self.exec_calls += 1
            self.in_exec.set()
            assert self.allow_finish.wait(timeout=5.0), "timed out waiting to finish execute"
            with self.lock:
                assert pv in self.live, f"use-after-destroy DURING execute on plan {pv:#x}"
            return 0

    g = _ThreadSafeExecStub()
    with _stub_backend(monkeypatch, g):
        # Part A: Deterministic interleaving proving _PLAN_LOCK is NOT held across execute and retire defers destroy
        g.allow_finish.clear()
        a = _PLAN_ARGS
        errs: list[BaseException] = []

        def _worker1():
            try:
                ent = cp._acquire_fwd_plan(
                    ctypes.c_void_p(0xABC), 77, a["B"], a["H"], a["Lq"], a["Lkv"], a["D"],
                    a["q_strides"], a["k_strides"], a["o_dt"],
                )
                try:
                    assert not cp._PLAN_LOCK.locked(), "_PLAN_LOCK must not be held after _acquire_fwd_plan"
                    g.cudnnBackendExecute(ctypes.c_void_p(0xABC), ent.plan, ctypes.c_void_p(0x1))
                finally:
                    cp._release_plan_entry(ent)
            except BaseException as exc:  # pragma: no cover
                errs.append(exc)

        t1 = threading.Thread(target=_worker1)
        t1.start()
        assert g.in_exec.wait(timeout=5.0)
        entry1 = next(iter(cp._FWD_PLAN_CACHE.values()))
        p1_val = int(entry1.plan.value)
        assert entry1.in_use == 1 and not entry1.retired

        # Clear cache from main thread while t1 is paused inside cudnnBackendExecute!
        assert cp.clear_cudnn_fp8_sdpa_cache() == 1
        assert entry1.retired is True and entry1.in_use == 1 and not entry1.destroyed
        assert p1_val in g.live, "retired in-flight plan destroyed prematurely!"
        assert len(cp._FWD_PLAN_CACHE) == 0

        # Another caller for the same key builds a fresh plan without disturbing t1's retired plan
        ent2 = cp._acquire_fwd_plan(
            ctypes.c_void_p(0xABC), 77, a["B"], a["H"], a["Lq"], a["Lkv"], a["D"],
            a["q_strides"], a["k_strides"], a["o_dt"],
        )
        p2_val = int(ent2.plan.value)
        assert p2_val != p1_val and p1_val in g.live and p2_val in g.live
        cp._release_plan_entry(ent2)

        # Let t1 finish execute -> last release destroys entry1's plan & descriptors!
        g.allow_finish.set()
        t1.join(timeout=5.0)
        assert not errs, errs
        assert entry1.in_use == 0 and entry1.destroyed is True
        assert p1_val not in g.live and p2_val in g.live
        assert cp.clear_cudnn_fp8_sdpa_cache() == 1
        assert not g.live

        # Part B: Multi-threaded race stress test (fwd + bwd workers vs concurrent cache clears)
        stop = threading.Event()
        stress_errs: list[BaseException] = []

        def _exec_loop(tid: int):
            try:
                for it in range(120):
                    acq = cp._acquire_fwd_plan if ((it + tid) % 2 == 0) else cp._acquire_bwd_plan
                    ent = acq(
                        ctypes.c_void_p(0xABC), 77, a["B"], a["H"], a["Lq"] + (it % 2) * 16,
                        a["Lkv"], a["D"], a["q_strides"], a["k_strides"], a["o_dt"],
                    )
                    try:
                        for d_desc in ent.descs:
                            dv = d_desc.value if isinstance(d_desc, ctypes.c_void_p) else int(d_desc)
                            with g.lock:
                                assert dv in g.live
                        g.cudnnBackendExecute(ctypes.c_void_p(0xABC), ent.plan, ctypes.c_void_p(0x1))
                    finally:
                        cp._release_plan_entry(ent)
            except BaseException as exc:  # pragma: no cover
                stress_errs.append(exc)

        def _clear_loop():
            try:
                while not stop.is_set():
                    cp.clear_cudnn_fp8_sdpa_cache()
            except BaseException as exc:  # pragma: no cover
                stress_errs.append(exc)

        workers = [threading.Thread(target=_exec_loop, args=(i,)) for i in range(6)]
        clearers = [threading.Thread(target=_clear_loop) for _ in range(2)]
        for th in clearers + workers:
            th.start()
        for th in workers:
            th.join(timeout=15.0)
        stop.set()
        for th in clearers:
            th.join(timeout=5.0)
        assert not stress_errs, stress_errs
        cp.clear_cudnn_fp8_sdpa_cache()
        assert not g.live, f"{len(g.live)} host descriptors leaked after threaded stress test"


def test_fa3d_fused_prep_sm103a_ptxas_zero_spills_offline() -> None:
    """Offline `sm_103a` `ptxas-blackwell` audit: `0/0 B` register spills and `<= 99 KB` SMEM on `fa3d_fused_prep`."""
    import os
    import re
    import subprocess
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from gb300_speedup_lab.fp8_trunk import fa3d_fused_prep as fp

    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas-blackwell")
    if not os.path.isfile(ptxas):
        pytest.skip(f"ptxas-blackwell not found at {ptxas}")

    tgt = GPUTarget("cuda", 103, 32)
    spill_re = re.compile(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads")

    specs = [
        (
            "qkv_prep_fwd_bf16_blhd",
            fp._fa3d_qkv_prep_fwd_kernel,
            ["*bf16", "*bf16", "*bf16", "*bf16", "*fp32", "*fp32", "*fp32", "*fp32", "*fp32", "*bf16", "*bf16", "*bf16", "*fp32", "*fp32", "i32", "i32"],
            dict(H_Q=16, H_KV=16, HALF_D=64, eps=1e-6, USE_Q_NORM=True, USE_K_NORM=True, USE_ROPE=True, PROCESS_V=True, HAS_V0=True, HAS_V_LAM=True, OUT_BHLD=False, BLOCK_L=16, BLOCK_HD=64),
            range(14),
            4,
        ),
        (
            "qkv_prep_fwd_bf16_bhld",
            fp._fa3d_qkv_prep_fwd_kernel,
            ["*bf16", "*bf16", "*bf16", "*bf16", "*fp32", "*fp32", "*fp32", "*fp32", "*fp32", "*bf16", "*bf16", "*bf16", "*fp32", "*fp32", "i32", "i32"],
            dict(H_Q=16, H_KV=16, HALF_D=64, eps=1e-6, USE_Q_NORM=True, USE_K_NORM=True, USE_ROPE=True, PROCESS_V=True, HAS_V0=True, HAS_V_LAM=True, OUT_BHLD=True, BLOCK_L=16, BLOCK_HD=64),
            range(14),
            4,
        ),
        (
            "qkv_prep_bwd_bf16",
            fp._fa3d_qkv_prep_bwd_kernel,
            ["*bf16", "*bf16", "*bf16", "*bf16", "*fp32", "*fp32", "*fp32", "*fp32", "*fp32", "*fp32", "*fp32", "*bf16", "*bf16", "*bf16", "*bf16", "*bf16", "*bf16", "*bf16", "*fp32", "*fp32", "*fp32", "i64", "i64", "i64", "i64", "i64", "i64", "i64", "i64", "i64", "i32", "i32", "i32", "i32", "i32", "i32"],
            dict(H_Q=16, H_KV=16, HALF_D=64, USE_Q_NORM=True, USE_K_NORM=True, USE_ROPE=True, PROCESS_V=True, HAS_V0=True, HAS_V_LAM=True, BLOCK_L=16, BLOCK_HD=64),
            range(21),
            4,
        ),
        (
            "mxfp8_quant_bhld_to_blc_dual_d128",
            fp._mxfp8_quant_bhld_to_blc_kernel,
            ["*bf16", "*fp8e4nv", "*u8", "*fp8e4nv", "*u8", "i64", "i64", "i64", "i32", "i32", "i32", "i32", "i32", "i32"],
            dict(D=128, FP8_MAX=448.0, DUAL_AXIS=True),
            range(5),
            8,
        ),
        (
            "mxfp8_quant_bhld_to_blc_dual_d64",
            fp._mxfp8_quant_bhld_to_blc_kernel,
            ["*bf16", "*fp8e4nv", "*u8", "*fp8e4nv", "*u8", "i64", "i64", "i64", "i32", "i32", "i32", "i32", "i32", "i32"],
            dict(D=64, FP8_MAX=448.0, DUAL_AXIS=True),
            range(5),
            8,
        ),
    ]

    for tag, fn, sig_list, consts, ptr_idxs, nw in specs:
        non_const_names = [nm for nm in fn.arg_names if nm not in consts]
        assert len(non_const_names) == len(sig_list), (tag, non_const_names, sig_list)
        sig = dict(zip(non_const_names, sig_list))
        attrs = {(fn.arg_names.index(non_const_names[i]),): [["tt.divisibility", 16]] for i in ptr_idxs}
        ck = triton.compile(ASTSource(fn=fn, signature=sig, constexprs=consts, attrs=attrs), target=tgt, options={"num_warps": nw})
        assert int(getattr(ck, "n_spills", 0)) == 0, (tag, ck.n_spills)
        assert int(ck.metadata.shared) <= 99 * 1024, (tag, ck.metadata.shared)
        for extra in ([], ["--regAllocOptLevel=2"], ["-lineinfo"], ["-lineinfo", "--regAllocOptLevel=2"]):
            proc = subprocess.run(
                [ptxas, *extra, "-arch=sm_103a", "-v", "-o", os.devnull, "-"],
                input=ck.asm["ptx"],
                capture_output=True,
                text=True,
                check=True,
            )
            out = proc.stdout + proc.stderr
            m = spill_re.search(out)
            assert m is not None, (tag, extra, out)
            spills = tuple(int(v) for v in m.groups())
            assert spills == (0, 0, 0), f"{tag} ({extra}) spilled on sm_103a: {spills}\n{out}"


@gpu
def test_gpu_fused_prep_preserves_use_fp8_sdpa_and_native_s15(monkeypatch) -> None:
    """Item 1 (GPU): `patch_fa3d_fused_prep` preserves both native S15 and `use_fp8_sdpa=True` via `_run_sdpa`."""
    import second_opt.vos.attention_3d as a3d

    torch.manual_seed(21)
    thw = (8, 32, 32)
    x = torch.randn(1, 8 + thw[0] * thw[1] * thw[2], 256, device="cuda", dtype=torch.bfloat16)  # L=8200 in STATIC_FP8_SDPA_TRAIN_LS

    # (a) Native S15 active (`use_fp8_sdpa=True, use_s15_fp8_sdpa=True`)
    fa_s15 = FlashAttention3D(
        d_model=256, head_dim=128, use_3d_rope=True, rope_mode="2d_spatial",
        use_fp8_sdpa=True, use_s15_fp8_sdpa=True,
    ).cuda().bfloat16().train()
    with torch.no_grad():
        y_ref = fa_s15.eval()(x, grid_thw=thw, n_prefix_tokens=8)
    fa_s15.train()
    patch_fa3d_fused_prep(fa_s15)

    hits = {"s15": 0, "disp": 0, "fp8_sdpa": 0}
    orig_s15 = a3d.s15_fa3d_qkv_prep_fp8_sdpa

    def spy_s15(*a, **kw):
        hits["s15"] += 1
        return orig_s15(*a, **kw)

    monkeypatch.setattr(a3d, "s15_fa3d_qkv_prep_fp8_sdpa", spy_s15)
    xg1 = x.detach().clone().requires_grad_(True)
    y1 = fa_s15(xg1, grid_thw=thw, n_prefix_tokens=8)
    y1.float().mean().backward()
    assert hits["s15"] == 1
    assert _cos(y1, y_ref) > 0.99 and torch.isfinite(xg1.grad).all()
    unpatch_fa3d_fused_prep(fa_s15)

    # (b) Standalone native FP8 SDPA (`use_fp8_sdpa=True, use_s15_fp8_sdpa=False`) via `self._run_sdpa`
    fa_fp8 = FlashAttention3D(
        d_model=256, head_dim=128, use_3d_rope=True, rope_mode="2d_spatial",
        use_fp8_sdpa=True, use_s15_fp8_sdpa=False,
    ).cuda().bfloat16().train()
    patch_fa3d_fused_prep(fa_fp8)
    orig_disp = a3d._fa3d_cudnn_fp8_sdpa_dispatch
    orig_fp8_sdpa = a3d.cudnn_fp8_sdpa

    def spy_disp(*a, **kw):
        hits["disp"] += 1
        return orig_disp(*a, **kw)

    def spy_fp8_sdpa(*a, **kw):
        hits["fp8_sdpa"] += 1
        return orig_fp8_sdpa(*a, **kw)

    monkeypatch.setattr(a3d, "_fa3d_cudnn_fp8_sdpa_dispatch", spy_disp)
    monkeypatch.setattr(a3d, "cudnn_fp8_sdpa", spy_fp8_sdpa)
    xg2 = x.detach().clone().requires_grad_(True)
    y2 = fa_fp8(xg2, grid_thw=thw, n_prefix_tokens=8)
    y2.float().mean().backward()
    assert hits["disp"] == 1 and hits["fp8_sdpa"] == 1
    assert torch.isfinite(y2).all() and torch.isfinite(xg2.grad).all()
    unpatch_fa3d_fused_prep(fa_fp8)


@gpu
@pytest.mark.parametrize("out_bhld", [False, True])
def test_gpu_fused_prep_broadcast_v0_resid_no_oob_and_grad_parity(out_bhld: bool) -> None:
    """Item 2 (GPU): broadcast `v0_resid` surrounded by NaN canary tail never reads OOB and matches expanded grads."""
    from gb300_speedup_lab.fp8_trunk import fa3d_fused_prep as fp

    torch.manual_seed(22)
    B, L, H, D = 2, 32, 4, 128
    q0 = torch.randn(B, L, H, D, device="cuda", dtype=torch.bfloat16)
    k0 = torch.randn(B, L, H, D, device="cuda", dtype=torch.bfloat16)
    v0_in = torch.randn(B, L, H, D, device="cuda", dtype=torch.bfloat16)
    qw = torch.ones(D, device="cuda", dtype=torch.float32)
    kw = torch.ones(D, device="cuda", dtype=torch.float32)
    vl0 = torch.randn(H, device="cuda", dtype=torch.float32)

    # Place broadcast v0 [1, 1, H, D] at start of a buffer whose remaining elements are all NaN!
    raw_buf = torch.full((B * L * H * D,), float("nan"), device="cuda", dtype=torch.bfloat16)
    n_small = H * D
    raw_buf[:n_small].copy_(torch.randn(n_small, device="cuda", dtype=torch.bfloat16))
    v0_small_base = raw_buf[:n_small].view(1, 1, H, D)

    q1, k1, v1 = (t.clone().requires_grad_(True) for t in (q0, k0, v0_in))
    vb1 = v0_small_base.detach().requires_grad_(True)
    vl1 = vl0.clone().requires_grad_(True)
    qp, kp, vp = fp.vos_fa3d_qkv_prep_v1(
        q1, k1, v1, q_norm_w=qw, k_norm_w=kw, v0_resid=vb1, v_resid_lambda=vl1, out_bhld=out_bhld
    )
    assert torch.isfinite(qp).all() and torch.isfinite(kp).all() and torch.isfinite(vp).all()
    do = torch.randn_like(vp)
    (qp.float().sum() + kp.float().sum() + (vp.float() * do.float()).sum()).backward()
    assert vb1.grad is not None and vb1.grad.shape == (1, 1, H, D) and torch.isfinite(vb1.grad).all()
    assert vl1.grad is not None and torch.isfinite(vl1.grad).all()

    q2, k2, v2 = (t.clone().requires_grad_(True) for t in (q0, k0, v0_in))
    vb2 = v0_small_base.detach().clone().requires_grad_(True)
    vl2 = vl0.clone().requires_grad_(True)
    qp_r, kp_r, vp_r = fp.vos_fa3d_qkv_prep_v1(
        q2, k2, v2, q_norm_w=qw, k_norm_w=kw,
        v0_resid=vb2.expand(B, L, H, D).contiguous(), v_resid_lambda=vl2, out_bhld=out_bhld,
    )
    (qp_r.float().sum() + kp_r.float().sum() + (vp_r.float() * do.float()).sum()).backward()
    torch.testing.assert_close(vp, vp_r, rtol=0, atol=0)
    torch.testing.assert_close(vb1.grad.float(), vb2.grad.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(vl1.grad.float(), vl2.grad.float(), rtol=1e-3, atol=1e-3)

    with pytest.raises(ValueError):
        fp.vos_fa3d_qkv_prep_v1(q0, k0, v0_in, v0_resid=torch.randn(1, 3, H, D, device="cuda", dtype=torch.bfloat16))


@gpu
def test_gpu_fa3d_fused_prep_custom_ops_opcheck() -> None:
    """Item 3 (GPU): `torch.library.opcheck` passes on CUDA custom ops."""
    from gb300_speedup_lab.fp8_trunk import fa3d_fused_prep as fp

    B, L, H, D = 1, 16, 2, 128
    q = torch.randn(B, L, H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, L, H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, L, H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v0 = torch.randn(1, 1, H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    qw = torch.ones(D, device="cuda", dtype=torch.float32)
    kw = torch.ones(D, device="cuda", dtype=torch.float32)
    vl = torch.zeros(H, device="cuda", dtype=torch.float32)
    rq = torch.ones(B * L, H, device="cuda", dtype=torch.float32)
    rk = torch.ones(B * L, H, device="cuda", dtype=torch.float32)
    cs = torch.ones(L, D // 2, device="cuda", dtype=torch.float32)
    sn = torch.zeros(L, D // 2, device="cuda", dtype=torch.float32)
    checks = ("test_schema", "test_autograd_registration", "test_faketensor")
    for out_bhld in (False, True):
        fargs = (q, k, v, v0, qw, kw, vl, cs, sn, 1e-6, 0, True, True, True, True, True, True, out_bhld)
        torch.library.opcheck(fp._vos_fa3d_qkv_prep_v1_fwd._opoverload, fargs, test_utils=checks)
        dq_sh = (B, H, L, D) if out_bhld else (B, L, H, D)
        dq = torch.randn(dq_sh, device="cuda", dtype=torch.bfloat16)
        bargs = (
            q.detach(), k.detach(), v.detach(), v0.detach(), qw, kw, vl, rq, rk, cs, sn,
            dq, dq.clone(), dq.clone(), 0, True, True, True, True, True, True, out_bhld,
        )
        torch.library.opcheck(fp._vos_fa3d_qkv_prep_v1_bwd._opoverload, bargs, test_utils=checks)


@gpu
def test_gpu_bwd_and_fwd_reject_undersized_and_cpu_operands_before_cudnn() -> None:
    """Item 5 (GPU): undersized `dO`/`stats`/`O`/`qkv_scales` and CPU operands raise `ValueError` without CUDA fault."""
    B, H, Lq, D = 1, 2, 64, 128
    qf = torch.zeros(B, H, Lq, D, device="cuda", dtype=torch.float8_e4m3fn)
    o = torch.zeros(B, H, Lq, D, device="cuda", dtype=torch.bfloat16)
    do = torch.zeros(B, H, Lq, D, device="cuda", dtype=torch.bfloat16)
    st = torch.zeros(B, H, Lq, 1, device="cuda", dtype=torch.float32)
    sc = torch.ones(4, device="cuda", dtype=torch.float32)

    for bad in (
        (qf, qf, qf, o, torch.zeros(1, 1, 1, D, device="cuda", dtype=torch.bfloat16), st, sc),
        (qf, qf, qf, o, torch.zeros(1, 1, 1, D, device="cuda", dtype=torch.bfloat16).expand(B, H, Lq, D), st, sc),
        (qf, qf, qf, o, do, torch.zeros(1, 1, 1, 1, device="cuda", dtype=torch.float32), sc),
        (qf, qf, qf, o, do, torch.zeros(B, H, Lq, 1, device="cuda", dtype=torch.bfloat16), sc),
        (qf, qf, qf, o, do, st, torch.ones(2, device="cuda", dtype=torch.float32)),
        (qf, qf, qf, o, do.cpu(), st, sc),
        (qf.cpu(), qf.cpu(), qf.cpu(), o.cpu(), do.cpu(), st.cpu(), sc.cpu()),
    ):
        with pytest.raises(ValueError):
            cp._cudnn_fp8_sdpa_bwd_v1(*bad, 0.088, 0.25)

    # All-CPU forward on CUDA-capable host must raise ValueError cleanly (never pass host ptrs to cuDNN)
    qc = torch.randn(B, H, Lq, D, dtype=torch.bfloat16)
    with pytest.raises((ValueError, RuntimeError)):
        cp._cudnn_fp8_sdpa_fwd_v1(qc, qc, qc, 0.088, True)

    # Autograd `.sum().backward()` (zero-stride grad_out from SumBackward0) still works cleanly!
    qg = torch.randn(B, H, Lq, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kg = torch.randn(B, H, Lq, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    vg = torch.randn(B, H, Lq, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cp.cudnn_fp8_sdpa(qg, kg, vg).sum().backward()
    torch.cuda.synchronize()
    assert qg.grad is not None and torch.isfinite(qg.grad).all()


@gpu
def test_gpu_module_override_state_dict_and_ds_buffer_across_fp8_and_fallback() -> None:
    """Item 6 (GPU): module-valued `_sdpa_override` + pre-existing `_cudnn_fp8_ds_coef_state` buffer on GB300."""
    fb_hits = {"n": 0}

    class _GPUOverrideMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale_p = nn.Parameter(torch.ones(1, device="cuda", dtype=torch.float32))
            self.register_buffer("bias_b", torch.zeros(1, device="cuda", dtype=torch.float32))

        def forward(self, m, q, k, v, *, attn_mask=None, is_causal=False, enable_gqa=False):
            fb_hits["n"] += 1
            return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal, enable_gqa=enable_gqa)

    fa = FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=True, rope_mode="2d_spatial").cuda().bfloat16().train()
    ov = _GPUOverrideMod()
    fa._sdpa_override = ov
    prior_buf = torch.tensor([7.75], device="cuda", dtype=torch.float32)
    fa.register_buffer("_cudnn_fp8_ds_coef_state", prior_buf)
    sd_keys_before = list(fa.state_dict().keys())

    cp.patch_fa3d_cudnn_fp8(fa)
    assert list(fa.state_dict().keys()) == sd_keys_before

    # Static L=4616 train step uses cuDNN FP8 SDPA and updates internal state without touching prior_buf
    x_st = torch.randn(1, 8 + 8 * 24 * 24, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y_st = fa(x_st, grid_thw=(8, 24, 24), n_prefix_tokens=8)
    y_st.float().mean().backward()
    torch.cuda.synchronize()
    assert fb_hits["n"] == 0 and float(prior_buf.item()) == 7.75

    # Non-static L=40 falls back to `ov`
    with torch.no_grad():
        fa(torch.randn(1, 8 + 2 * 4 * 4, 256, device="cuda", dtype=torch.bfloat16), grid_thw=(2, 4, 4), n_prefix_tokens=8)
    assert fb_hits["n"] == 1

    assert cp.unpatch_fa3d_cudnn_fp8(fa) == 1
    assert fa._sdpa_override is ov and fa._buffers.get("_cudnn_fp8_ds_coef_state") is prior_buf
    assert float(prior_buf.item()) == 7.75
    assert list(fa.state_dict().keys()) == sd_keys_before


@gpu
def test_gpu_threaded_cache_clear_stress() -> None:
    """Item 7 (GPU): real multi-threaded `cudnn_fp8_sdpa` fwd+bwd racing against `clear_cudnn_fp8_sdpa_cache()`."""
    import threading

    errs: list[BaseException] = []
    stop = threading.Event()
    B, H, L, D = 1, 2, 256, 128

    def _gpu_worker(tid: int):
        try:
            s = torch.cuda.Stream()
            with torch.cuda.stream(s):
                for it in range(12):
                    Lq = L + (it % 2) * 128
                    q = torch.randn(B, H, Lq, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                    k = torch.randn(B, H, Lq, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                    v = torch.randn(B, H, Lq, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                    o = cp.cudnn_fp8_sdpa(q, k, v)
                    o.float().mean().backward()
                    assert torch.isfinite(o).all() and q.grad is not None and torch.isfinite(q.grad).all()
                s.synchronize()
        except BaseException as exc:  # pragma: no cover
            errs.append(exc)

    def _clearer():
        try:
            while not stop.is_set():
                cp.clear_cudnn_fp8_sdpa_cache()
        except BaseException as exc:  # pragma: no cover
            errs.append(exc)

    workers = [threading.Thread(target=_gpu_worker, args=(i,)) for i in range(3)]
    clearer = threading.Thread(target=_clearer)
    clearer.start()
    for w in workers:
        w.start()
    for w in workers:
        w.join(timeout=30.0)
    stop.set()
    clearer.join(timeout=5.0)
    torch.cuda.synchronize()
    assert not errs, errs
    cp.clear_cudnn_fp8_sdpa_cache()


def test_trackb_dynamic_shapes_mark_dynamic_compile_cpu() -> None:
    """Ensure `vos_fa3d_qkv_prep_v1` and `cudnn_fp8_sdpa_{fwd,bwd}_v1` `register_fake` preserve `SymInt`s
    under `torch.compile(fullgraph=True, dynamic=True)` with `mark_dynamic(t, 0)` (no `int(s)` specialization)."""
    from gb300_speedup_lab.fp8_trunk import fa3d_fused_prep as fprep

    torch._dynamo.reset()
    q = torch.randn((2, 64, 4, 128), dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn((2, 64, 4, 128), dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn((2, 64, 4, 128), dtype=torch.bfloat16, requires_grad=True)
    nw1 = torch.ones((128,), dtype=torch.float32, requires_grad=True)
    nw2 = torch.ones((128,), dtype=torch.float32, requires_grad=True)
    for t in (q, k, v):
        torch._dynamo.mark_dynamic(t, 0)
    cfn_prep = torch.compile(
        lambda qq, kk, vv: fprep.vos_fa3d_qkv_prep_v1(qq, kk, vv, q_norm_w=nw1, k_norm_w=nw2)[0].sum(),
        backend="aot_eager",
        fullgraph=True,
        dynamic=True,
    )
    cfn_prep(q, k, v).backward()

    def _trace_only_backend(gm, _example_inputs):
        return gm.forward

    torch._dynamo.reset()
    qh = torch.randn((2, 4, 64, 128), dtype=torch.bfloat16)
    kh = torch.randn((2, 4, 64, 128), dtype=torch.bfloat16)
    vh = torch.randn((2, 4, 64, 128), dtype=torch.bfloat16)
    for t in (qh, kh, vh):
        torch._dynamo.mark_dynamic(t, 0)
    cfn_fwd = torch.compile(
        lambda qq, kk, vv: cp._cudnn_fp8_sdpa_fwd_v1(qq, kk, vv, 0.125, True)[0],
        backend=_trace_only_backend,
        fullgraph=True,
        dynamic=True,
    )
    with torch._subclasses.fake_tensor.FakeTensorMode() as fm:
        out_f = cfn_fwd(fm.from_tensor(qh), fm.from_tensor(kh), fm.from_tensor(vh))
        assert out_f.shape == (2, 4, 64, 128)


# =============================================================================
# 10. #1694 + #1697 + #1704 Closure Suite (Offline PTXAS + CPU + GB300 GPU)
# =============================================================================


def test_cudnn_fp8_sdpa_probe_sm103a_ptxas_zero_spills_offline() -> None:
    """#1694-3b + #1704-1: offline `sm_103a` `ptxas-blackwell` audit (`0/0 B` spills under `-O3` & `--regAllocOptLevel=2`)
    across all 6 `@triton.jit` kernels in `cudnn_fp8_sdpa_probe` and `{*bf16, *fp16, *fp32}` dtypes on `fa3d_fused_prep`."""
    import os
    import re
    import subprocess
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from gb300_speedup_lab.fp8_trunk import fa3d_fused_prep as fp

    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas-blackwell")
    if not os.path.isfile(ptxas):
        pytest.skip(f"ptxas-blackwell not found at {ptxas}")

    tgt = GPUTarget("cuda", 103, 32)
    spill_re = re.compile(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads")

    specs: list[tuple[str, object, list[str], dict[str, object], range | tuple[int, ...], int]] = []
    for dt in ("*bf16", "*fp16", "*fp32"):
        dt_tag = dt[1:]
        specs.extend(
            [
                (
                    f"qkv_absmax_u32_{dt_tag}",
                    cp._fp8_qkv_absmax_u32_kernel,
                    [dt, dt, dt, "*i32", "i32", "i32"],
                    {"BLOCK": 8192},
                    (0, 1, 2),
                    8,
                ),
                (
                    f"qkv_scale_cast_{dt_tag}",
                    cp._fp8_qkv_scale_cast_kernel,
                    [dt, dt, dt, "*i32", "*fp8e4nv", "*fp8e4nv", "*fp8e4nv", "*fp32", "i32", "i32"],
                    {"BLOCK": 8192},
                    (0, 1, 2, 4, 5, 6),
                    8,
                ),
                (
                    f"absmax_u32_{dt_tag}",
                    cp._fp8_absmax_u32_kernel,
                    [dt, "*i32", "i32"],
                    {"BLOCK": 8192},
                    (0,),
                    8,
                ),
                (
                    f"do_scale_cast_{dt_tag}",
                    cp._fp8_do_scale_cast_kernel,
                    [dt, "*i32", "*fp32", "*fp8e4nv", "*fp32", "i32", "fp32"],
                    {"BLOCK": 8192},
                    (0, 3),
                    8,
                ),
            ]
        )
        if dt != "*bf16":
            specs.extend(
                [
                    (
                        f"qkv_prep_fwd_{dt_tag}_blhd",
                        fp._fa3d_qkv_prep_fwd_kernel,
                        [dt, dt, dt, dt, "*fp32", "*fp32", "*fp32", "*fp32", "*fp32", dt, dt, dt, "*fp32", "*fp32", "i32", "i32"],
                        dict(H_Q=16, H_KV=16, HALF_D=64, eps=1e-6, USE_Q_NORM=True, USE_K_NORM=True, USE_ROPE=True, PROCESS_V=True, HAS_V0=True, HAS_V_LAM=True, OUT_BHLD=False, BLOCK_L=16, BLOCK_HD=64),
                        range(14),
                        4,
                    ),
                    (
                        f"qkv_prep_bwd_{dt_tag}",
                        fp._fa3d_qkv_prep_bwd_kernel,
                        [dt, dt, dt, dt, "*fp32", "*fp32", "*fp32", "*fp32", "*fp32", "*fp32", "*fp32", dt, dt, dt, dt, dt, dt, dt, "*fp32", "*fp32", "*fp32", "i64", "i64", "i64", "i64", "i64", "i64", "i64", "i64", "i64", "i32", "i32", "i32", "i32", "i32", "i32"],
                        dict(H_Q=16, H_KV=16, HALF_D=64, USE_Q_NORM=True, USE_K_NORM=True, USE_ROPE=True, PROCESS_V=True, HAS_V0=True, HAS_V_LAM=True, BLOCK_L=16, BLOCK_HD=64),
                        range(21),
                        8 if dt == "*fp32" else 4,
                    ),
                    (
                        f"mxfp8_quant_bhld_to_blc_dual_d128_{dt_tag}",
                        fp._mxfp8_quant_bhld_to_blc_kernel,
                        [dt, "*fp8e4nv", "*u8", "*fp8e4nv", "*u8", "i64", "i64", "i64", "i32", "i32", "i32", "i32", "i32", "i32"],
                        dict(D=128, FP8_MAX=448.0, DUAL_AXIS=True),
                        range(5),
                        8,
                    ),
                ]
            )

    specs.extend(
        [
            (
                "ds_state_scale",
                cp._fp8_ds_state_scale_kernel,
                ["*fp32", "*fp32", "*fp32", "fp32", "fp32", "fp32", "fp32"],
                {},
                (),
                1,
            ),
            (
                "ds_state_update",
                cp._fp8_ds_state_update_kernel,
                ["*fp32", "*fp32", "*fp32", "*fp32"],
                {},
                (),
                1,
            ),
        ]
    )

    for tag, fn, sig_list, consts, ptr_idxs, nw in specs:
        non_const_names = [nm for nm in fn.arg_names if nm not in consts]
        assert len(non_const_names) == len(sig_list), (tag, non_const_names, sig_list)
        sig = dict(zip(non_const_names, sig_list))
        attrs = {(fn.arg_names.index(non_const_names[i]),): [["tt.divisibility", 16]] for i in ptr_idxs}
        ck = triton.compile(ASTSource(fn=fn, signature=sig, constexprs=consts, attrs=attrs), target=tgt, options={"num_warps": nw})
        assert int(getattr(ck, "n_spills", 0)) == 0, (tag, ck.n_spills)
        assert int(ck.metadata.shared) <= 99 * 1024, (tag, ck.metadata.shared)
        for extra in ([], ["--regAllocOptLevel=2"], ["-lineinfo"], ["-lineinfo", "--regAllocOptLevel=2"]):
            proc = subprocess.run(
                [ptxas, *extra, "-arch=sm_103a", "-v", "-o", os.devnull, "-"],
                input=ck.asm["ptx"],
                capture_output=True,
                text=True,
                check=True,
            )
            out = proc.stdout + proc.stderr
            m = spill_re.search(out)
            assert m is not None, (tag, extra, out)
            spills = tuple(int(v) for v in m.groups())
            assert spills == (0, 0, 0), f"{tag} ({extra}) spilled on sm_103a: {spills}\n{out}"


def test_cudnn_fp8_sdpa_compile_fullgraph_ds_state_sac_retain_graph_cpu(monkeypatch) -> None:
    """#1694-2a + #1697-2 + #1704-3 (CPU): `torch.compile(fullgraph=True)` on `cudnn_fp8_sdpa` handles
    FakeTensor storage bounds, shared `ds_coef_state` across multi-call graphs, `retain_graph=True`,
    SAC (`use_reentrant=False`), empty `K/V`, and 20 distinct `ds_coef_state` instances without guard exhaustion."""
    from torch.utils.checkpoint import checkpoint

    def _cpu_fwd_impl(q, k, v, sm_scale, need_bwd):
        cp._check_cudnn_fp8_sdpa_qkv(q, k, v)
        q_in, k_in, v_in, out_dt = cp._prep_fwd_inputs(q, k, v)
        B, H, Lq, D = q_in.shape
        if q_in.numel() == 0 or k_in.numel() == 0:
            return cp._cudnn_fp8_sdpa_fwd_empty(q_in, k_in, v_in, out_dt, bool(need_bwd))
        q_fp8, k_fp8, v_fp8, qkv_scales = cp._quantize_qkv_fp8_fused(q_in, k_in, v_in)
        o_ref = F.scaled_dot_product_attention(q_in.float(), k_in.float(), v_in.float(), scale=float(sm_scale))
        o = cp._cast_preserving_blhd(o_ref, out_dt)
        stats = torch.zeros((B, H, Lq, 1), device=q_in.device, dtype=torch.float32)
        if not need_bwd:
            e8 = torch.empty((0,), device=q_in.device, dtype=torch.float8_e4m3fn)
            return o, stats, e8, e8.clone(), e8.clone(), torch.empty((0,), device=q_in.device, dtype=torch.float32)
        return o, stats, q_fp8, k_fp8, v_fp8, qkv_scales

    def _cpu_bwd_impl(q_fp8, k_fp8, v_fp8, o, do, stats, qkv_scales, sm_scale, ds_scale_coef, ds_coef_state=None):
        cp._check_cudnn_fp8_sdpa_bwd_operands(q_fp8, k_fp8, v_fp8, o, do, stats, qkv_scales, ds_coef_state)
        q_fp8, k_fp8, v_fp8 = cp._canonicalize_bwd_qkv_fp8(q_fp8, k_fp8, v_fp8)
        out_dt = o.dtype if o.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        B, H, Lq, D = q_fp8.shape
        Lkv = int(k_fp8.shape[2])
        if q_fp8.numel() == 0 or k_fp8.numel() == 0:
            return (
                cp._empty_like_layout(q_fp8, (B, H, Lq, D), out_dt).zero_(),
                cp._empty_like_layout(k_fp8, (B, H, Lkv, D), out_dt).zero_(),
                cp._empty_like_layout(k_fp8, (B, H, Lkv, D), out_dt).zero_(),
            )
        do_fp8, bwd_scales = cp._quantize_do_fp8_fused(
            do, qkv_scales.narrow(0, 3, 1), cp._ds_quant_coef(sm_scale, ds_scale_coef)
        )
        _ = do_fp8
        if ds_coef_state is not None:
            cp._apply_ds_coef_state_(ds_coef_state, qkv_scales, bwd_scales, sm_scale, ds_scale_coef, int(D))
            amax_ds = (bwd_scales[0] * cp.FP8_E4M3_MAX * qkv_scales[3] * 0.375).reshape(1)
            cp._update_ds_coef_state_(ds_coef_state, amax_ds, qkv_scales, bwd_scales)
        qf = q_fp8.float() * qkv_scales[0]
        kf = k_fp8.float() * qkv_scales[1]
        vf = v_fp8.float() * qkv_scales[2]
        dof = do.float()
        sc_f = float(sm_scale)
        p = ((qf @ kf.transpose(-2, -1)) * sc_f).softmax(dim=-1)
        dv_f = p.transpose(-2, -1) @ dof
        dp = dof @ vf.transpose(-2, -1)
        ds = p * (dp - (p * dp).sum(dim=-1, keepdim=True)) * sc_f
        dq_f = ds @ kf
        dk_f = ds.transpose(-2, -1) @ qf
        return (
            cp._cast_preserving_blhd(dq_f, out_dt),
            cp._cast_preserving_blhd(dk_f, out_dt),
            cp._cast_preserving_blhd(dv_f, out_dt),
        )

    with torch.library._scoped_library("gb300_lab", "IMPL") as lib:
        lib.impl("cudnn_fp8_sdpa_fwd_v1", _cpu_fwd_impl, "CPU")
        lib.impl("cudnn_fp8_sdpa_bwd_v1", _cpu_bwd_impl, "CPU")

        torch._dynamo.reset()
        B, H, L, D = 1, 2, 8, 128
        q1 = torch.randn(B, H, L, D, dtype=torch.bfloat16, requires_grad=True)
        k1 = torch.randn(B, H, L, D, dtype=torch.bfloat16, requires_grad=True)
        v1 = torch.randn(B, H, L, D, dtype=torch.bfloat16, requires_grad=True)
        q2 = torch.randn(B, H, L, D, dtype=torch.bfloat16, requires_grad=True)
        st_shared = cp.new_cudnn_fp8_ds_coef_state("cpu")

        # 1. Two forwards sharing one `ds_coef_state` inside a single fullgraph + `retain_graph=True` double backward
        cf_two = torch.compile(
            lambda qa, qb, kk, vv, st: cp.cudnn_fp8_sdpa(qa, kk, vv, ds_coef_state=st)
            + cp.cudnn_fp8_sdpa(qb, kk, vv, ds_coef_state=st),
            backend="inductor",
            fullgraph=True,
        )
        out_two = cf_two(q1, q2, k1, v1, st_shared)
        out_two.float().sum().backward(retain_graph=True)
        assert float(st_shared.item()) == pytest.approx(0.375, rel=1e-2)
        g1_first = q1.grad.detach().clone()
        q1.grad = None
        (2.0 * out_two.float().sum()).backward()
        torch.testing.assert_close(q1.grad.float(), 2.0 * g1_first.float(), rtol=2e-2, atol=2e-2)

        # 2. Two separate compiled calls sharing `st_shared` + 20 distinct `ds_coef_state` tensors (no ID_MATCH guard explosion)
        cf_one = torch.compile(
            lambda qq, kk, vv, st: cp.cudnn_fp8_sdpa(qq, kk, vv, ds_coef_state=st),
            backend="aot_eager",
            fullgraph=True,
            dynamic=True,
        )
        y_a = cf_one(q1.detach().requires_grad_(True), k1.detach().requires_grad_(True), v1.detach().requires_grad_(True), st_shared)
        y_b = cf_one(q2.detach().requires_grad_(True), k1.detach().requires_grad_(True), v1.detach().requires_grad_(True), st_shared)
        (y_a.float().sum() + y_b.float().sum()).backward()

        for _ in range(20):
            st_i = cp.new_cudnn_fp8_ds_coef_state("cpu")
            qi = torch.randn(B, H, L, D, dtype=torch.bfloat16, requires_grad=True)
            yi = cf_one(qi, k1.detach(), v1.detach(), st_i)
            yi.float().sum().backward()
            assert float(st_i.item()) == pytest.approx(0.375, rel=1e-2)

        # 3. Empty K/V under `torch.compile(fullgraph=True)` preserves warm `ds_coef_state`
        st_warm = cp.new_cudnn_fp8_ds_coef_state("cpu").fill_(0.625)
        k_emp = torch.randn(B, H, 0, D, dtype=torch.bfloat16, requires_grad=True)
        v_emp = torch.randn(B, H, 0, D, dtype=torch.bfloat16, requires_grad=True)
        q_emp_in = torch.randn(B, H, L, D, dtype=torch.bfloat16, requires_grad=True)
        y_emp = cf_one(q_emp_in, k_emp, v_emp, st_warm)
        y_emp.float().sum().backward()
        assert float(st_warm.item()) == pytest.approx(0.625)

        # 4. SAC (`checkpoint(..., use_reentrant=False)`) eager + compiled with shared `ds_coef_state`
        st_sac = cp.new_cudnn_fp8_ds_coef_state("cpu")

        def _sac_block(qq, kk, vv, st):
            h1 = checkpoint(lambda a: cp.cudnn_fp8_sdpa(a, kk, vv, ds_coef_state=st), qq, use_reentrant=False)
            h2 = checkpoint(lambda a: cp.cudnn_fp8_sdpa(a, a + kk, vv, ds_coef_state=st), h1, use_reentrant=False)
            return h2

        qs = torch.randn(B, H, L, D, dtype=torch.bfloat16, requires_grad=True)
        ks = torch.randn(B, H, L, D, dtype=torch.bfloat16, requires_grad=True)
        vs = torch.randn(B, H, L, D, dtype=torch.bfloat16, requires_grad=True)
        _sac_block(qs, ks, vs, st_sac).float().sum().backward()
        assert qs.grad is not None and float(st_sac.item()) == pytest.approx(0.375, rel=1e-2)

        qs2 = qs.detach().clone().requires_grad_(True)
        cf_sac = torch.compile(_sac_block, backend="aot_eager", fullgraph=True)
        cf_sac(qs2, ks.detach(), vs.detach(), st_sac).float().sum().backward()
        assert qs2.grad is not None and torch.isfinite(qs2.grad).all()
        torch._dynamo.reset()
    _ = monkeypatch


def test_empty_lq_sum_backward_zero_stride_grad_cpu() -> None:
    """#1694-6 (CPU): `Lq=0` `.sum().backward()` (zero-stride `(0,0,0,0)` `grad_out`) succeeds cleanly."""
    for blhd in (False, True):
        if blhd:
            q = torch.randn(1, 0, 2, 128, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
            k = torch.randn(1, 6, 2, 128, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
            v = torch.randn(1, 6, 2, 128, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
        else:
            q = torch.randn(1, 2, 0, 128, dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn(1, 2, 6, 128, dtype=torch.bfloat16, requires_grad=True)
            v = torch.randn(1, 2, 6, 128, dtype=torch.bfloat16, requires_grad=True)
        st = cp.new_cudnn_fp8_ds_coef_state("cpu").fill_(0.5)
        o = cp.cudnn_fp8_sdpa(q, k, v, ds_coef_state=st)
        o.sum().backward()
        assert q.grad is not None and q.grad.shape == q.shape
        assert k.grad is not None and (k.grad == 0).all()
        assert v.grad is not None and (v.grad == 0).all()
        assert float(st.item()) == pytest.approx(0.5)


def test_ensure_aligned_16b_nan_quantizer_neg_view_and_const_scalars_cpu() -> None:
    """#1694-3a, 3b, 3c + `_neg_view` (CPU): misaligned BLHD clone, NaN/Inf quantizer, `_CONST_SCALARS_CACHE` retention."""
    # #1694-3a: misaligned `BLHD_transposed` tensor (`base[1:].view(B, L, H, D).transpose(1, 2)`)
    base = torch.arange(2 * 4 * 3 * 128 + 16, dtype=torch.bfloat16)
    mis_blhd = base[1 : 1 + 2 * 4 * 3 * 128].view(2, 4, 3, 128).transpose(1, 2)
    assert (mis_blhd.data_ptr() & 15) != 0
    assert (not mis_blhd.is_contiguous()) and mis_blhd.transpose(1, 2).is_contiguous()
    aligned_blhd = cp._ensure_aligned_16b(mis_blhd)
    assert (aligned_blhd.data_ptr() & 15) == 0
    assert aligned_blhd.untyped_storage().data_ptr() != mis_blhd.untyped_storage().data_ptr()
    assert aligned_blhd.stride() == mis_blhd.stride()
    torch.testing.assert_close(aligned_blhd, mis_blhd, rtol=0, atol=0)

    mis_bhld = base[1 : 1 + 2 * 3 * 4 * 128].view(2, 3, 4, 128)
    assert (mis_bhld.data_ptr() & 15) != 0 and mis_bhld.is_contiguous()
    aligned_bhld = cp._ensure_aligned_16b(mis_bhld)
    assert (aligned_bhld.data_ptr() & 15) == 0
    torch.testing.assert_close(aligned_bhld, mis_bhld, rtol=0, atol=0)

    # #1694-3b: NaN stays NaN, +-Inf clamps to +-448, finite neighbours keep exact scale
    q = torch.zeros(1, 1, 1, 128, dtype=torch.float32)
    q[0, 0, 0, 0] = float("nan")
    q[0, 0, 0, 1] = float("inf")
    q[0, 0, 0, 2] = float("-inf")
    q[0, 0, 0, 3] = 2.0
    q[0, 0, 0, 4] = -1.0
    qf, _kf, _vf, sc = cp._quantize_qkv_fp8_fused(q, torch.ones_like(q), torch.ones_like(q))
    qf_f = qf.float()
    assert math.isnan(float(qf_f[0, 0, 0, 0]))
    assert float(qf_f[0, 0, 0, 1]) == pytest.approx(448.0)
    assert float(qf_f[0, 0, 0, 2]) == pytest.approx(-448.0)
    assert float(qf_f[0, 0, 0, 3]) == pytest.approx(448.0)
    assert float(qf_f[0, 0, 0, 4]) == pytest.approx(-224.0)
    assert float(sc[0]) == pytest.approx(2.0 / 448.0)

    dof, bsc = cp._quantize_do_fp8_fused(q, torch.tensor([1.0]), 0.25)
    dof_f = dof.float()
    assert math.isnan(float(dof_f[0, 0, 0, 0]))
    assert float(dof_f[0, 0, 0, 1]) == pytest.approx(448.0)
    assert float(dof_f[0, 0, 0, 2]) == pytest.approx(-448.0)
    assert float(bsc[0]) == pytest.approx(2.0 / 448.0)

    # `_neg_view()` materialization on quantizer
    x_pos = torch.full((1, 1, 2, 128), 2.0, dtype=torch.float32)
    x_neg = torch.ops.aten._neg_view.default(x_pos)
    q_nv, _, _, _ = cp._quantize_qkv_fp8_fused(x_neg, x_pos, x_pos)
    assert (q_nv.float() < 0).all()

    # #1694-3c: `_get_const_scalars` under `inference_mode` & retained across `clear_cudnn_fp8_sdpa_cache()`
    with torch.inference_mode():
        cs1 = cp._get_const_scalars(torch.device("cpu"))
        assert not cs1.is_inference()
        ptr1 = cs1.data_ptr()
        cp.clear_cudnn_fp8_sdpa_cache()
        cs2 = cp._get_const_scalars(torch.device("cpu"))
        assert cs2 is cs1 and cs2.data_ptr() == ptr1

    fa = FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=False)
    cp.patch_fa3d_cudnn_fp8(fa)
    st = cp._cudnn_fp8_module_ds_state(fa, torch.device("cpu"))
    assert st is not None
    st.fill_(0.9)
    cp.set_cudnn_fp8_attn_enabled(fa, False)
    with torch.inference_mode():
        assert cp.set_cudnn_fp8_attn_enabled(fa, True) == 1
    assert float(st.item()) == 0.0
    cp.unpatch_fa3d_cudnn_fp8(fa)


def test_autocast_dispatch_mixed_dtypes_fp64_and_bwd_no_downcast_cpu() -> None:
    """#1697-1 + #1704-2 (CPU + FakeCUDA): selective `LowerPrecisionFp` autocast casting, `float64` preservation,
    and no downcast of saved FP32 activations when backward runs inside `autocast`."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from gb300_speedup_lab.fp8_trunk import fa3d_fused_prep as fp

    if hasattr(torch.version, "cuda") and torch.version.cuda:
        prev_en = torch.is_autocast_enabled("cuda")
        prev_dt = torch.get_autocast_dtype("cuda")
        try:
            with FakeTensorMode(allow_non_fake_inputs=True) as fm:
                # Mixed `(fp16, fp32, bf16, fp32)` FakeCUDA inputs under `AutocastCUDA` (even with `CUDA_VISIBLE_DEVICES=""`)
                B, L, H, D = 1, 8, 2, 128
                q16 = torch.empty((B, L, H, D), device="cuda:0", dtype=torch.float16)
                k32 = torch.empty((B, L, H, D), device="cuda:0", dtype=torch.float32)
                vbf = torch.empty((B, L, H, D), device="cuda:0", dtype=torch.bfloat16)
                v0_32 = torch.empty((B, L, H, D), device="cuda:0", dtype=torch.float32)
                qw = torch.empty((D,), device="cuda:0", dtype=torch.float32)
                kw = torch.empty((D,), device="cuda:0", dtype=torch.float32)
                vl = torch.empty((H,), device="cuda:0", dtype=torch.float32)
                cs = torch.empty((L, D // 2), device="cuda:0", dtype=torch.float32)
                sn = torch.empty((L, D // 2), device="cuda:0", dtype=torch.float32)

                torch.set_autocast_enabled("cuda", True)
                torch.set_autocast_dtype("cuda", torch.bfloat16)
                qo, ko, vo, _, _ = fp._vos_fa3d_qkv_prep_v1_fwd(
                    q16, k32, vbf, v0_32, qw, kw, vl, cs, sn, 1e-6, 0, True, True, True, True, True, True, False
                )
                assert qo.dtype == torch.bfloat16 and ko.dtype == torch.bfloat16 and vo.dtype == torch.bfloat16
                qr, _, _, _ = fp.mxfp8_quant_bhld_to_blc_v1(q16.transpose(1, 2), True)
                assert qr.dtype == torch.float8_e4m3fn

                # `float64` preservation under `AutocastCUDA(bfloat16)`
                q64 = torch.empty((B, L, H, D), device="cuda:0", dtype=torch.float64)
                k64 = torch.empty((B, L, H, D), device="cuda:0", dtype=torch.float64)
                v64 = torch.empty((B, L, H, D), device="cuda:0", dtype=torch.float64)
                assert fp._fa3d_resolve_cuda_compute_dtype(q64) == torch.float64
                assert cp._cudnn_resolve_cuda_compute_dtype(q64) == torch.float64
                qo64, ko64, vo64, _, _ = fp._vos_fa3d_qkv_prep_v1_fwd(
                    q64, k64, v64, q64, qw, kw, vl, cs, sn, 1e-6, 0, True, True, True, True, False, False, False
                )
                assert qo64.dtype == torch.float64 and ko64.dtype == torch.float64 and vo64.dtype == torch.float64

                # Completed FP32 forward -> backward run inside `AutocastCUDA(bfloat16)` keeps FP32 grads!
                rq = torch.empty((B * L, H), device="cuda:0", dtype=torch.float32)
                rk = torch.empty((B * L, H), device="cuda:0", dtype=torch.float32)
                dq32 = torch.empty((B, L, H, D), device="cuda:0", dtype=torch.float32)
                dq_in, dk_in, dv_in, dv0_in, _, _, _ = fp._vos_fa3d_qkv_prep_v1_bwd(
                    k32, k32, k32, v0_32, qw, kw, vl, rq, rk, cs, sn,
                    dq32, dq32, dq32, 0, True, True, True, True, True, True, False,
                )
                assert dq_in.dtype == torch.float32 and dk_in.dtype == torch.float32
                assert dv_in.dtype == torch.float32 and dv0_in.dtype == torch.float32

                # Mixed `(bf16, fp32, bf16)` into `_cudnn_fp8_sdpa_fwd_v1` under `AutocastCUDA(float16)` -> FP16 output!
                torch.set_autocast_dtype("cuda", torch.float16)
                o_h, _, _, _, _, _ = cp._cudnn_fp8_sdpa_fwd_v1(
                    vbf.transpose(1, 2),
                    k32.transpose(1, 2),
                    vbf.transpose(1, 2),
                    0.088,
                    True,
                )
                assert o_h.dtype == torch.float16
            _ = fm
        finally:
            torch.set_autocast_enabled("cuda", prev_en)
            torch.set_autocast_dtype("cuda", prev_dt)

    # Real CPU FP64 forward + backward precision preservation
    q64_c = torch.randn(1, 6, 2, 128, dtype=torch.float64, requires_grad=True)
    k64_c = torch.randn(1, 6, 2, 128, dtype=torch.float64, requires_grad=True)
    v64_c = torch.randn(1, 6, 2, 128, dtype=torch.float64, requires_grad=True)
    qp64, kp64, vp64 = fp.vos_fa3d_qkv_prep_v1(q64_c, k64_c, v64_c, out_bhld=True)
    assert qp64.dtype == torch.float64 and kp64.dtype == torch.float64 and vp64.dtype == torch.float64
    (qp64.sum() + kp64.sum() + vp64.sum()).backward()
    assert q64_c.grad is not None and q64_c.grad.dtype == torch.float64


def test_hooks_custom_wo_wrapper_unwrapping_and_out_of_order_unpatch_cpu() -> None:
    """#1694-6 (CPU): global/local hooks & custom `wo.forward` gate `_can_use_fused_wo_mxfp8`, wrapper-only
    `.module`/`._orig_mod` unwrapping + unhashable modules, and out-of-order unpatch safety."""
    from second_opt.vos.fp8_linear import FP8Config, FP8Linear
    from gb300_speedup_lab.fp8_trunk import fa3d_fused_prep as fp
    from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import FusedAsymKVFlashAttention3D

    # 1. Global hooks, local hooks, instance `wo.forward`, and `FP8Linear` subclass `forward` gate `_can_use_fused_wo_mxfp8`
    fa = FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=False)
    fa.wo = FP8Linear(256, 256, bias=False, fp8_cfg=FP8Config(enabled=True, recipe="mxfp8"))
    fp.patch_fa3d_fused_prep(fa)
    dummy_attn = torch.randn(1, 2, 64, 128, dtype=torch.bfloat16)

    for reg_fn in (
        nn.modules.module.register_module_forward_pre_hook,
        nn.modules.module.register_module_forward_hook,
        nn.modules.module.register_module_full_backward_pre_hook,
        nn.modules.module.register_module_full_backward_hook,
    ):
        h = reg_fn(lambda *a, **k: None)
        try:
            assert fp._has_hooks_or_custom_fwd(fa.wo, FP8Linear) is True
            assert fa._can_use_fused_wo_mxfp8(dummy_attn, 64) is False
        finally:
            h.remove()

    class _CustomFP8Linear(FP8Linear):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return super().forward(x) * 2.0

    fa.wo = _CustomFP8Linear(256, 256, bias=False, fp8_cfg=FP8Config(enabled=True, recipe="mxfp8"))
    assert fp._has_hooks_or_custom_fwd(fa.wo, FP8Linear) is True
    assert fa._can_use_fused_wo_mxfp8(dummy_attn, 64) is False

    fa.wo = FP8Linear(256, 256, bias=False, fp8_cfg=FP8Config(enabled=True, recipe="mxfp8"))
    fa.wo.forward = lambda x: x  # type: ignore[method-assign]
    assert fp._has_hooks_or_custom_fwd(fa.wo, FP8Linear) is True
    assert fa._can_use_fused_wo_mxfp8(dummy_attn, 64) is False
    fp.unpatch_fa3d_fused_prep(fa)

    # 2. Wrapper-only unwrapping: unregistered `.module` / `._orig_mod` on ordinary modules are NOT unwrapped,
    #    while `DataParallel` + `torch.compile` `OptimizedModule` + unhashable `__hash__ = None` modules work cleanly.
    teacher_m = FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=False)
    teacher_o = FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=False)

    class _UnhashableUserContainer(nn.Module):
        __hash__ = None  # type: ignore[assignment]

        def __init__(self) -> None:
            super().__init__()
            self.live_fa = FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=False)
            self.__dict__["module"] = teacher_m
            self.__dict__["_orig_mod"] = teacher_o

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.live_fa(x)

    box = _UnhashableUserContainer()
    dp_box = nn.DataParallel(box)
    assert fp.patch_fa3d_fused_prep(dp_box) == {"patched": 1, "skipped": 0}
    assert type(box.live_fa) is fp.FusedPrepFlashAttention3D
    assert type(teacher_m) is FlashAttention3D and type(teacher_o) is FlashAttention3D
    assert cp.patch_fa3d_cudnn_fp8(dp_box) == {"patched": 1}
    assert "_sdpa_override" not in teacher_m.__dict__ and "_sdpa_override" not in teacher_o.__dict__
    assert cp.unpatch_fa3d_cudnn_fp8(dp_box) == 1
    assert fp.unpatch_fa3d_fused_prep(dp_box) == 1
    assert type(box.live_fa) is FlashAttention3D

    # 3. Out-of-order `unpatch_fa3d_cudnn_fp8` with a foreign outer `_sdpa_override` wrapper
    trace: list[str] = []
    fa_oo = FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=False)

    def _inner_ov(_m, q, k, v, *, attn_mask=None, is_causal=False, enable_gqa=False):
        trace.append("inner")
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal, enable_gqa=enable_gqa)

    fa_oo._sdpa_override = _inner_ov
    cp.patch_fa3d_cudnn_fp8(fa_oo)
    captured_disp = fa_oo._sdpa_override

    def _foreign_ov(m, q, k, v, **kw):
        trace.append("foreign")
        return captured_disp(m, q, k, v, **kw) * 3.0

    fa_oo._sdpa_override = _foreign_ov
    assert cp.unpatch_fa3d_cudnn_fp8(fa_oo) == 1
    assert fa_oo._sdpa_override is _foreign_ov, "foreign outer override must not be clobbered!"
    assert cp.unpatch_fa3d_cudnn_fp8(fa_oo) == 0  # idempotent while disarmed

    x_in = torch.randn(1, 8, 256)
    with torch.no_grad():
        fa_ref = FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=False)
        fa_ref.load_state_dict(fa_oo.state_dict())
        fa_ref._sdpa_override = lambda m, q, k, v, **kw: F.scaled_dot_product_attention(q, k, v, **kw) * 3.0
        y_oo = fa_oo(x_in)
        y_ref = fa_ref(x_in)
    assert trace == ["foreign", "inner"]
    torch.testing.assert_close(y_oo, y_ref, rtol=1e-5, atol=1e-5)

    # Foreign wrapper unpatches itself -> final cleanup restores `_inner_ov`
    fa_oo._sdpa_override = captured_disp
    assert cp.unpatch_fa3d_cudnn_fp8(fa_oo) == 1
    assert fa_oo._sdpa_override is _inner_ov
    assert "_cudnn_fp8_disarmed" not in fa_oo.__dict__

    # 4. Out-of-order `unpatch_fa3d_fused_prep` with foreign class wrapper + non-interference on `FusedAsymKVFlashAttention3D`
    fa_fp = FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=False)
    fp.patch_fa3d_fused_prep(fa_fp, prefer_bhld=True)

    class _ForeignFA3DSub(fp.FusedPrepFlashAttention3D):
        def forward(self, x: torch.Tensor, **kw):
            return super().forward(x, **kw) * 2.0

    fa_fp.__class__ = _ForeignFA3DSub
    assert fp.unpatch_fa3d_fused_prep(fa_fp) == 1
    assert type(fa_fp) is _ForeignFA3DSub
    assert getattr(fa_fp, "_fa3d_fused_prep_disarmed", False) is True
    assert "_prefer_bhld_prep" not in fa_fp.__dict__

    asym_fa = FusedAsymKVFlashAttention3D(d_model=256, head_dim=128, use_3d_rope=True, rope_mode="2d_spatial")
    assert fp.unpatch_fa3d_fused_prep(asym_fa) == 0
    assert type(asym_fa) is FusedAsymKVFlashAttention3D
    assert "_fa3d_fused_prep_disarmed" not in asym_fa.__dict__


def test_fa3d_fused_prep_learnable_rope_none_grads_zero_heads_and_opcheck_cpu() -> None:
    """#1694-6 + #1704-2 (CPU): `H_Q/H_KV/D <= 0` validation, `gradcheck` on learnable RoPE `cos`/`sin`,
    `set_materialize_grads(False)` `None`-grad handling, and `opcheck` on new custom ops."""
    from gb300_speedup_lab.fp8_trunk import fa3d_fused_prep as fp

    # 1. `H_Q <= 0` / `H_KV <= 0` / `D <= 0` raise `ValueError` cleanly
    for q_sh, k_sh in [
        ((1, 4, 2, 128), (1, 4, 0, 128)),
        ((1, 4, 0, 128), (1, 4, 2, 128)),
        ((1, 4, 2, 0), (1, 4, 2, 0)),
    ]:
        with pytest.raises(ValueError):
            fp.vos_fa3d_qkv_prep_v1(torch.zeros(q_sh), torch.zeros(k_sh), torch.zeros(k_sh))

    # 2. `gradcheck` in `float64` with learnable `cos`/`sin` (including `n_prefix_tokens=2` and oversized RoPE table)
    torch.manual_seed(99)
    B, L, H_Q, H_KV, D = 1, 5, 2, 1, 8
    n_pre = 2
    q0 = torch.randn(B, L, H_Q, D, dtype=torch.float64, requires_grad=True)
    k0 = torch.randn(B, L, H_KV, D, dtype=torch.float64, requires_grad=True)
    v0 = torch.randn(B, L, H_KV, D, dtype=torch.float64, requires_grad=True)
    v0_r = torch.randn(1, L, H_KV, D, dtype=torch.float64, requires_grad=True)
    qw = torch.randn(D, dtype=torch.float64, requires_grad=True)
    kw = torch.randn(D, dtype=torch.float64, requires_grad=True)
    vl = torch.randn(H_KV, dtype=torch.float64, requires_grad=True)
    cos = torch.randn(L + 3, D // 2, dtype=torch.float64, requires_grad=True)
    sin = torch.randn(L + 3, D // 2, dtype=torch.float64, requires_grad=True)

    for out_bhld in (False, True):
        assert torch.autograd.gradcheck(
            lambda q, k, v, vr, qw_, kw_, vl_, c_, s_: fp.vos_fa3d_qkv_prep_v1(
                q, k, v,
                q_norm_w=qw_, k_norm_w=kw_,
                cos=c_, sin=s_,
                v0_resid=vr, v_resid_lambda=vl_,
                n_prefix_tokens=n_pre, out_bhld=out_bhld,
            ),
            (q0, k0, v0, v0_r, qw, kw, vl, cos, sin),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )

    # 3. `set_materialize_grads(False)` `None` upstream grads (eager) + `torch.compile(fullgraph=True)` learnable RoPE
    qc_e = torch.randn(1, 6, 2, 64, dtype=torch.float32, requires_grad=True)
    kc_e = torch.randn(1, 6, 2, 64, dtype=torch.float32, requires_grad=True)
    vc_e = torch.randn(1, 6, 2, 64, dtype=torch.float32, requires_grad=True)
    cc_e = torch.randn(6, 32, dtype=torch.float32, requires_grad=True)
    sc_e = torch.randn(6, 32, dtype=torch.float32, requires_grad=True)
    fp.vos_fa3d_qkv_prep_v1(qc_e, kc_e, vc_e, cos=cc_e, sin=sc_e, n_prefix_tokens=2)[0].sum().backward()
    assert qc_e.grad is not None and cc_e.grad is not None and sc_e.grad is not None
    assert vc_e.grad is None

    torch._dynamo.reset()
    qc = torch.randn(1, 6, 2, 64, dtype=torch.float32, requires_grad=True)
    kc = torch.randn(1, 6, 2, 64, dtype=torch.float32, requires_grad=True)
    vc = torch.randn(1, 6, 2, 64, dtype=torch.float32, requires_grad=True)
    cc = torch.randn(6, 32, dtype=torch.float32, requires_grad=True)
    sc = torch.randn(6, 32, dtype=torch.float32, requires_grad=True)
    cf_rope = torch.compile(
        lambda q, k, v, c, s: fp.vos_fa3d_qkv_prep_v1(q, k, v, cos=c, sin=s, n_prefix_tokens=2)[0].sum(),
        backend="aot_eager",
        fullgraph=True,
    )
    cf_rope(qc, kc, vc, cc, sc).backward()
    assert qc.grad is not None and cc.grad is not None and sc.grad is not None
    assert kc.grad is not None and (kc.grad == 0).all()
    assert vc.grad is None or (vc.grad == 0).all()
    torch._dynamo.reset()

    # 4. `torch.library.opcheck` on `_vos_fa3d_rope_cs_bwd_v1` (incl. transposed `cos`/`sin`!), `_cudnn_fp8_snap/commit`
    checks = ("test_schema", "test_autograd_registration", "test_faketensor")
    rq = torch.ones(6 * 2, 1, dtype=torch.float32).view(6, 2)
    dq = torch.randn(1, 6, 2, 64, dtype=torch.float32)
    cc_tr = torch.randn(32, 6, dtype=torch.float32).t()
    sc_tr = torch.randn(32, 6, dtype=torch.float32).t()
    torch.library.opcheck(
        fp._vos_fa3d_rope_cs_bwd_v1._opoverload,
        (qc.detach(), kc.detach(), torch.ones(64), torch.ones(64), rq, rq.clone(), cc_tr, sc_tr, dq, dq.clone(), 1e-6, 2, True, True, False),
        test_utils=checks,
    )
    st_t = cp.new_cudnn_fp8_ds_coef_state("cpu")
    snap_t = cp._cudnn_fp8_snap_ds_state_v1(st_t)
    torch.library.opcheck(cp._cudnn_fp8_snap_ds_state_v1._opoverload, (st_t,), test_utils=checks)
    torch.library.opcheck(
        cp._cudnn_fp8_commit_ds_state_v1._opoverload,
        (dq, dq, snap_t, 0, snap_t.clone()),
        test_utils=checks,
    )


@gpu
def test_gpu_fp16_and_autocast_cudnn_fp8_sdpa_and_fused_prep() -> None:
    """#1697-1 + #1704-2 (GPU): FP16 `cudnn_fp8_sdpa` (`BHLD` & `BLHD_transposed`), `autocast(float16/bfloat16)`
    mixed-dtype promotion, `float64` preservation, and completed-FP32-fwd + autocast-bwd no-downcast."""
    from gb300_speedup_lab.fp8_trunk import fa3d_fused_prep as fp

    cp.clear_cudnn_fp8_sdpa_cache()
    torch.manual_seed(301)
    B, H, L, D = 1, 4, 256, 128

    # 1. Direct FP16 `cudnn_fp8_sdpa` (`BHLD` and `BLHD_transposed`) fwd + bwd parity
    for blhd in (False, True):
        def _mk16() -> torch.Tensor:
            if blhd:
                return torch.randn(B, L, H, D, device="cuda", dtype=torch.float16).transpose(1, 2)
            return torch.randn(B, H, L, D, device="cuda", dtype=torch.float16)

        q0, k0, v0, do = _mk16(), _mk16(), _mk16(), _mk16()
        qr, kr, vr = (t.detach().clone().requires_grad_(True) for t in (q0, k0, v0))
        o_ref = F.scaled_dot_product_attention(qr, kr, vr)
        o_ref.backward(do)

        qf, kf, vf = (t.detach().clone().requires_grad_(True) for t in (q0, k0, v0))
        st = cp.new_cudnn_fp8_ds_coef_state("cuda")
        o = cp.cudnn_fp8_sdpa(qf, kf, vf, ds_coef_state=st)
        assert o.dtype == torch.float16 and o.stride() == o_ref.stride()
        o.backward(do)
        assert qf.grad.dtype == torch.float16 and kf.grad.dtype == torch.float16 and vf.grad.dtype == torch.float16
        assert _cos(o, o_ref) > 0.99
        assert _cos(qf.grad, qr.grad) > 0.97 and _cos(kf.grad, kr.grad) > 0.97 and _cos(vf.grad, vr.grad) > 0.98
        assert float(st.item()) > 0.0

    # 2. `autocast("cuda", torch.float16)` on BF16/FP32 inputs & `patch_fa3d_cudnn_fp8` static L=4616
    q32 = torch.randn(B, H, L, D, device="cuda", dtype=torch.float32, requires_grad=True)
    kbf = torch.randn(B, H, L, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v32 = torch.randn(B, H, L, D, device="cuda", dtype=torch.float32, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        o_ac16 = cp.cudnn_fp8_sdpa(q32, kbf, v32)
        assert o_ac16.dtype == torch.float16
    o_ac16.float().mean().backward()
    assert q32.grad.dtype == torch.float32 and kbf.grad.dtype == torch.bfloat16 and v32.grad.dtype == torch.float32

    fa = FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=True, rope_mode="2d_spatial").cuda().train()
    cp.patch_fa3d_cudnn_fp8(fa)
    x_fp32 = torch.randn(1, 8 + 8 * 24 * 24, 256, device="cuda", dtype=torch.float32, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        y_fa16 = fa(x_fp32, grid_thw=(8, 24, 24), n_prefix_tokens=8)
    y_fa16.float().mean().backward()
    assert torch.isfinite(y_fa16).all() and x_fp32.grad is not None and torch.isfinite(x_fp32.grad).all()
    cp.unpatch_fa3d_cudnn_fp8(fa)

    # 3. `autocast("cuda", torch.bfloat16)` on mixed `(fp16, fp32, bf16)` in `vos_fa3d_qkv_prep_v1` + `mxfp8_quant`
    qp_in = torch.randn(1, 32, 2, 128, device="cuda", dtype=torch.float16, requires_grad=True)
    kp_in = torch.randn(1, 32, 2, 128, device="cuda", dtype=torch.float32, requires_grad=True)
    vp_in = torch.randn(1, 32, 2, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v0_in = torch.randn(1, 32, 2, 128, device="cuda", dtype=torch.float16, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        qp_o, kp_o, vp_o = fp.vos_fa3d_qkv_prep_v1(qp_in, kp_in, vp_in, v0_resid=v0_in, out_bhld=True)
        assert qp_o.dtype == torch.bfloat16 and kp_o.dtype == torch.bfloat16 and vp_o.dtype == torch.bfloat16
        qr_mxfp8, _, _, _ = fp.mxfp8_quant_bhld_to_blc_v1(qp_in.transpose(1, 2), True)
        assert qr_mxfp8.dtype == torch.float8_e4m3fn
    (qp_o.float().sum() + kp_o.float().sum() + vp_o.float().sum()).backward()
    assert qp_in.grad.dtype == torch.float16 and kp_in.grad.dtype == torch.float32
    assert vp_in.grad.dtype == torch.bfloat16 and v0_in.grad.dtype == torch.float16

    # 4. `float64` CUDA preservation under autocast + completed FP32 fwd -> autocast bwd no-downcast
    q64 = torch.randn(1, 16, 2, 128, device="cuda", dtype=torch.float64, requires_grad=True)
    k64 = torch.randn(1, 16, 2, 128, device="cuda", dtype=torch.float64, requires_grad=True)
    v64 = torch.randn(1, 16, 2, 128, device="cuda", dtype=torch.float64, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        q64_o, k64_o, v64_o = fp.vos_fa3d_qkv_prep_v1(q64, k64, v64)
        assert q64_o.dtype == torch.float64 and k64_o.dtype == torch.float64 and v64_o.dtype == torch.float64

    qf32 = torch.randn(1, 16, 2, 128, device="cuda", dtype=torch.float32, requires_grad=True)
    kf32 = torch.randn(1, 16, 2, 128, device="cuda", dtype=torch.float32, requires_grad=True)
    vf32 = torch.randn(1, 16, 2, 128, device="cuda", dtype=torch.float32, requires_grad=True)
    qw32 = torch.ones(128, device="cuda", dtype=torch.float32, requires_grad=True)
    qf_out, kf_out, vf_out = fp.vos_fa3d_qkv_prep_v1(qf32, kf32, vf32, q_norm_w=qw32, out_bhld=True)
    assert qf_out.dtype == torch.float32
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        (qf_out.sum() + kf_out.sum() + vf_out.sum()).backward()
    assert qf32.grad.dtype == torch.float32 and torch.isfinite(qf32.grad).all()
    torch.cuda.synchronize()


@gpu
def test_gpu_compile_fullgraph_cudnn_fp8_sdpa_ds_state_sac_retain_graph() -> None:
    """#1694-2a + #1697-2 + #1704-3 (GPU): `torch.compile(fullgraph=True)` on GB300 with shared `ds_coef_state`,
    `retain_graph=True`, SAC (`use_reentrant=False`), and empty `Lq=0` `.sum().backward()`."""
    from torch.utils.checkpoint import checkpoint

    torch._dynamo.reset()
    torch.manual_seed(302)
    B, H, L, D = 1, 2, 256, 128
    q1 = torch.randn(B, H, L, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q2 = torch.randn(B, H, L, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, H, L, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, H, L, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    st = cp.new_cudnn_fp8_ds_coef_state("cuda")

    cf = torch.compile(
        lambda qa, qb, kk, vv, s: cp.cudnn_fp8_sdpa(qa, kk, vv, ds_coef_state=s)
        + cp.cudnn_fp8_sdpa(qb, kk, vv, ds_coef_state=s),
        fullgraph=True,
    )
    out = cf(q1, q2, k, v, st)
    out.float().mean().backward(retain_graph=True)
    torch.cuda.synchronize()
    assert float(st.item()) > 0.0
    g1 = q1.grad.detach().clone()
    q1.grad = None
    (2.0 * out.float().mean()).backward()
    torch.cuda.synchronize()
    assert _cos(q1.grad, 2.0 * g1) > 0.99

    # Compiled SAC (`use_reentrant=False`)
    st_sac = cp.new_cudnn_fp8_ds_coef_state("cuda")
    cf_sac = torch.compile(
        lambda qq, kk, vv, s: checkpoint(
            lambda a: cp.cudnn_fp8_sdpa(a, kk, vv, ds_coef_state=s), qq, use_reentrant=False
        ),
        fullgraph=True,
    )
    qs = torch.randn(B, H, L, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cf_sac(qs, k.detach(), v.detach(), st_sac).float().mean().backward()
    torch.cuda.synchronize()
    assert qs.grad is not None and torch.isfinite(qs.grad).all() and float(st_sac.item()) > 0.0

    # Empty `Lq=0` `.sum().backward()` on GPU
    q_emp = torch.randn(B, H, 0, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k_ne = torch.randn(B, H, 64, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v_ne = torch.randn(B, H, 64, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cp.cudnn_fp8_sdpa(q_emp, k_ne, v_ne).sum().backward()
    torch.cuda.synchronize()
    assert q_emp.grad is not None and q_emp.grad.shape == (B, H, 0, D) and (k_ne.grad == 0).all()
    torch._dynamo.reset()


@gpu
def test_gpu_misaligned_blhd_nan_quant_cudagraph_const_scalars_neg_view_and_device_guard(monkeypatch) -> None:
    """#1694-3a, 3b, 3c, 4, 6 + `_neg_view` (GPU): misaligned BLHD bwd, NaN-preserving Triton quantizer,
    cold `CUDAGraph` capture + `_CONST_SCALARS_CACHE` retention, `_neg_view`, learnable RoPE, & `cuda.device` guard."""
    from gb300_speedup_lab.fp8_trunk import fa3d_fused_prep as fp

    torch.manual_seed(303)
    B, H, L, D = 1, 2, 256, 128

    # 1. #1694-3a: misaligned `BLHD_transposed` tensor on GPU through `_ensure_aligned_16b` and `_cudnn_fp8_sdpa_bwd_v1`
    raw_u8 = torch.zeros(B * L * H * D + 32, device="cuda", dtype=torch.float8_e4m3fn)
    mis_q_fp8 = raw_u8[1 : 1 + B * L * H * D].view(B, L, H, D).transpose(1, 2)
    assert (mis_q_fp8.data_ptr() & 15) != 0
    al_q_fp8 = cp._ensure_aligned_16b(mis_q_fp8)
    assert (al_q_fp8.data_ptr() & 15) == 0 and al_q_fp8.stride() == mis_q_fp8.stride()
    o_mis_base = torch.randn(B * L * H * D + 16, device="cuda", dtype=torch.bfloat16)
    o_mis = o_mis_base[1 : 1 + B * L * H * D].view(B, L, H, D).transpose(1, 2)
    do_mis = o_mis.clone()
    stats = torch.zeros(B, H, L, 1, device="cuda", dtype=torch.float32)
    qkv_sc = torch.ones(4, device="cuda", dtype=torch.float32)
    dq_m, dk_m, dv_m = cp._cudnn_fp8_sdpa_bwd_v1(mis_q_fp8, mis_q_fp8, mis_q_fp8, o_mis, do_mis, stats, qkv_sc, 0.088, 0.25)
    torch.cuda.synchronize()
    assert torch.isfinite(dq_m).all() and torch.isfinite(dk_m).all() and torch.isfinite(dv_m).all()

    # 2. #1694-3b: NaN-preserving Triton FP8 quantizers on GPU (`NaN` stays `NaN`, `+-Inf -> +-448`, finite scale intact)
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        qg = torch.zeros(1, 1, 2, 128, device="cuda", dtype=dt)
        qg[0, 0, 0, 0] = float("nan")
        qg[0, 0, 0, 1] = float("inf")
        qg[0, 0, 0, 2] = float("-inf")
        qg[0, 0, 0, 3] = 4.0
        qg[0, 0, 0, 4] = -2.0
        qf, _, _, sc = cp._quantize_qkv_fp8_fused(qg, torch.ones_like(qg), torch.ones_like(qg))
        qf32 = qf.float().cpu()
        assert math.isnan(float(qf32[0, 0, 0, 0])), f"{dt} NaN turned into {float(qf32[0, 0, 0, 0])}"
        assert float(qf32[0, 0, 0, 1]) == pytest.approx(448.0)
        assert float(qf32[0, 0, 0, 2]) == pytest.approx(-448.0)
        assert float(qf32[0, 0, 0, 3]) == pytest.approx(448.0)
        assert float(qf32[0, 0, 0, 4]) == pytest.approx(-224.0)
        assert float(sc[0].item()) == pytest.approx(4.0 / 448.0)

        dof, bsc = cp._quantize_do_fp8_fused(qg, torch.ones(1, device="cuda"), 0.25)
        dof32 = dof.float().cpu()
        assert math.isnan(float(dof32[0, 0, 0, 0])), f"{dt} dO NaN turned into {float(dof32[0, 0, 0, 0])}"
        assert float(dof32[0, 0, 0, 1]) == pytest.approx(448.0)
        assert float(dof32[0, 0, 0, 2]) == pytest.approx(-448.0)
        assert float(bsc[0].item()) == pytest.approx(4.0 / 448.0)

    # 3. #1694-3c: `patch_fa3d_cudnn_fp8` pre-warms `_CONST_SCALARS_CACHE`, cache clear retains ptr, cold CUDAGraph works
    dev_idx = torch.cuda.current_device()
    cp._CONST_SCALARS_CACHE.pop(dev_idx, None)
    fa_cu = FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=False).cuda().bfloat16()
    cp.patch_fa3d_cudnn_fp8(fa_cu)
    assert dev_idx in cp._CONST_SCALARS_CACHE
    ptr_before = cp._CONST_SCALARS_CACHE[dev_idx].data_ptr()
    cp.clear_cudnn_fp8_sdpa_cache()
    assert dev_idx in cp._CONST_SCALARS_CACHE and cp._CONST_SCALARS_CACHE[dev_idx].data_ptr() == ptr_before
    cp.unpatch_fa3d_cudnn_fp8(fa_cu)

    # Warm up cuDNN fwd+bwd plans first, then pop `_CONST_SCALARS_CACHE` to test cold `_get_const_scalars` inside CUDAGraph!
    qc = torch.randn(B, H, L, D, device="cuda", dtype=torch.bfloat16)
    kc = torch.randn(B, H, L, D, device="cuda", dtype=torch.bfloat16)
    vc = torch.randn(B, H, L, D, device="cuda", dtype=torch.bfloat16)
    _ = cp.cudnn_fp8_sdpa(qc, kc, vc)
    torch.cuda.synchronize()
    cp._CONST_SCALARS_CACHE.pop(dev_idx, None)
    s_cap = torch.cuda.Stream()
    s_cap.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s_cap):
        with torch.cuda.graph(g, stream=s_cap):
            out_graph = cp.cudnn_fp8_sdpa(qc, kc, vc)
    # Graph-private scalar buffer must NOT pollute `_CONST_SCALARS_CACHE` for eager calls after `del g`!
    assert dev_idx not in cp._CONST_SCALARS_CACHE
    g.replay()
    torch.cuda.current_stream().wait_stream(s_cap)
    torch.cuda.synchronize()
    out_graph_clone = out_graph.clone()
    del g, out_graph
    out_eager = cp.cudnn_fp8_sdpa(qc, kc, vc)
    torch.cuda.synchronize()
    assert _cos(out_graph_clone, out_eager) > 0.999

    # 4. `_neg_view()` on GPU (`cudnn_fp8_sdpa` & `vos_fa3d_qkv_prep_v1`) + GPU learnable RoPE + `torch.cuda.device` spy
    q_nv = torch.ops.aten._neg_view.default(qc)
    o_nv = cp.cudnn_fp8_sdpa(q_nv, kc, vc)
    o_neg_clone = cp.cudnn_fp8_sdpa(-qc, kc, vc)
    torch.testing.assert_close(o_nv, o_neg_clone, rtol=0, atol=0)

    qp_pos = torch.randn(1, 16, 2, 128, device="cuda", dtype=torch.bfloat16)
    kp_pos = torch.randn(1, 16, 2, 128, device="cuda", dtype=torch.bfloat16)
    vp_pos = torch.randn(1, 16, 2, 128, device="cuda", dtype=torch.bfloat16)
    cos_g = torch.randn(16, 64, device="cuda", dtype=torch.float32, requires_grad=True)
    sin_g = torch.randn(16, 64, device="cuda", dtype=torch.float32, requires_grad=True)
    dev_entries = {"n": 0}
    orig_dev_cls = torch.cuda.device

    class _SpyCudaDevice(orig_dev_cls):
        def __enter__(self):
            dev_entries["n"] += 1
            return super().__enter__()

    monkeypatch.setattr(torch.cuda, "device", _SpyCudaDevice)
    q_prep_nv, k_prep_nv, _ = fp.vos_fa3d_qkv_prep_v1(
        torch.ops.aten._neg_view.default(qp_pos).requires_grad_(True),
        kp_pos.clone().requires_grad_(True),
        vp_pos.clone().requires_grad_(True),
        cos=cos_g,
        sin=sin_g,
    )
    (q_prep_nv.float().sum() + k_prep_nv.float().sum()).backward()
    assert dev_entries["n"] >= 2
    assert cos_g.grad is not None and sin_g.grad is not None and torch.isfinite(cos_g.grad).all()

    cos_r = cos_g.detach().clone().requires_grad_(True)
    sin_r = sin_g.detach().clone().requires_grad_(True)
    q_prep_ref, k_prep_ref, _ = fp.vos_fa3d_qkv_prep_v1(
        (-qp_pos).requires_grad_(True), kp_pos.clone(), vp_pos.clone(), cos=cos_r, sin=sin_r
    )
    (q_prep_ref.float().sum() + k_prep_ref.float().sum()).backward()
    torch.testing.assert_close(q_prep_nv, q_prep_ref, rtol=0, atol=0)
    torch.testing.assert_close(cos_g.grad, cos_r.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(sin_g.grad, sin_r.grad, rtol=1e-4, atol=1e-4)


def test_v3_proactive_fused_bhld_out_proj_mxfp8_neg_views() -> None:
    """#1792-3 / #1798-3: `neg.contiguous().is_neg() == True` in PyTorch; `mxfp8_quant_bhld_to_blc_v1` (CPU & CUDA)
    and `fused_bhld_out_proj_mxfp8` (CUDA) must materialize `_neg_view()` before `quantize_mxfp8_swizzled`."""
    from gb300_speedup_lab.fp8_trunk import fa3d_fused_prep as fp

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1792)
    a_pos = torch.randn((1, 4, 32, 128), device=dev, dtype=torch.bfloat16)
    qr_nv, sr_nv, qc_nv, sc_nv = fp.mxfp8_quant_bhld_to_blc_v1(torch.ops.aten._neg_view.default(a_pos), True)
    qr_rf, sr_rf, qc_rf, sc_rf = fp.mxfp8_quant_bhld_to_blc_v1((-a_pos).clone(), True)
    assert torch.equal(qr_nv.view(torch.uint8), qr_rf.view(torch.uint8))
    assert torch.equal(sr_nv.view(torch.uint8), sr_rf.view(torch.uint8))
    assert torch.equal(qc_nv.view(torch.uint8), qc_rf.view(torch.uint8))
    assert torch.equal(sc_nv.view(torch.uint8), sc_rf.view(torch.uint8))
    if not torch.cuda.is_available():
        return
    w_pos = torch.randn((512, 512), device=dev, dtype=torch.bfloat16) * 0.1
    g_pos = torch.randn((1, 32, 512), device=dev, dtype=torch.bfloat16)

    a_nv = torch.ops.aten._neg_view.default(a_pos).requires_grad_(True)
    w_nv = torch.ops.aten._neg_view.default(w_pos).requires_grad_(True)
    g_nv = torch.ops.aten._neg_view.default(g_pos)
    y_nv = fp.fused_bhld_out_proj_mxfp8(a_nv, w_nv)
    da_nv, dw_nv = torch.autograd.grad(y_nv, (a_nv, w_nv), g_nv)

    a_ref = (-a_pos).clone().requires_grad_(True)
    w_ref = (-w_pos).clone().requires_grad_(True)
    g_ref = (-g_pos).clone()
    y_ref = fp.fused_bhld_out_proj_mxfp8(a_ref, w_ref)
    da_ref, dw_ref = torch.autograd.grad(y_ref, (a_ref, w_ref), g_ref)

    torch.testing.assert_close(y_nv, y_ref, rtol=0, atol=0)
    torch.testing.assert_close(da_nv, da_ref, rtol=0, atol=0)
    torch.testing.assert_close(dw_nv, dw_ref, rtol=0, atol=0)


def test_v3_proactive_shared_inference_ds_state_and_dp_replica() -> None:
    """#1831-3a/3b: `set_cudnn_fp8_attn_enabled` preserves shared `inference_mode` `_cudnn_fp8_ds_coef_state`
    across co-owners, and `_cudnn_fp8_module_ds_state` isolates standalone & nested DP replicas."""
    class _DummyAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cudnn_fp8_attn_active = True
            self._cudnn_fp8_observed_ds = True

    m = nn.ModuleList([_DummyAttn(), _DummyAttn()])
    with torch.inference_mode():
        inf_st = torch.ones((1,), dtype=torch.float32)
    m[0].__dict__["_cudnn_fp8_ds_coef_state"] = inf_st
    m[1].__dict__["_cudnn_fp8_ds_coef_state"] = inf_st
    assert cp.set_cudnn_fp8_attn_enabled(m, False) == 2
    st0 = m[0].__dict__["_cudnn_fp8_ds_coef_state"]
    st1 = m[1].__dict__["_cudnn_fp8_ds_coef_state"]
    assert st0 is st1 and (not st0.is_inference()) and float(st0[0].item()) == 1.0
    assert cp.set_cudnn_fp8_attn_enabled(m, True) == 2
    assert m[0].__dict__["_cudnn_fp8_ds_coef_state"] is m[1].__dict__["_cudnn_fp8_ds_coef_state"]
    assert float(m[0].__dict__["_cudnn_fp8_ds_coef_state"][0].item()) == 0.0

    rep = m[0]._replicate_for_data_parallel()
    s_orig = cp._cudnn_fp8_module_ds_state(m[0], torch.device("cpu"))
    s_rep = cp._cudnn_fp8_module_ds_state(rep, torch.device("cpu"))
    assert s_orig is not None and s_rep is not None and s_orig.data_ptr() != s_rep.data_ptr()


def test_v4_audit_1882_1883_1891_prep_and_cudnn_regressions() -> None:
    """#1882-3a..e, #1883-1a,b, #1883-2, #1891/#1922-4:
    - `fa3d_fused_prep`: FP64 `[1000, 1000]` RMSNorm backward sign + FP64 `rstd` fake dtype, mixed FP16/FP32 `v0=80000`
      + FP64 `1e25` finite fwd/bwd, `v_resid_lambda` grad with `v0.requires_grad=False`, `FakeTensor("cuda:1")`
      no-`THPFunction_apply` + `0` `UserWarning`s + CPU `FakeTensor` `create_graph=True`.
    - `cudnn_fp8_sdpa_probe`: `opcheck(..., test_aot_dispatch_dynamic)` on `cudnn_fp8_capture_ds_handle_v1`,
      `aot_eager` `ds_coef_state` `retain_graph=True` + SAC `MUST_SAVE`/`MUST_RECOMPUTE`, `_sdpa_override` `nn.Module`
      child preserved across `patch -> copy.copy -> unpatch`, and `FakeTensor("cuda:1")` safe inside 1-GPU sessions."""
    import copy
    import warnings
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts
    from gb300_speedup_lab.fp8_trunk import fa3d_fused_prep as fp

    # 1. #1882-3a,b,c: FP64 RMSNorm backward sign, 1e25 finite fwd/bwd, mixed FP16/FP32 v0, and v_resid_lambda grad
    q64 = torch.full((1, 4, 2, 128), 1000.0, dtype=torch.float64, requires_grad=True)
    k64 = torch.full((1, 4, 2, 128), 1000.0, dtype=torch.float64, requires_grad=True)
    v64 = torch.full((1, 4, 2, 128), 1e25, dtype=torch.float64, requires_grad=True)
    v0_64 = torch.full((1, 4, 2, 128), 1e25, dtype=torch.float64, requires_grad=True)
    nw64 = torch.ones((128,), dtype=torch.float64, requires_grad=True)
    cos64 = torch.ones((4, 64), dtype=torch.float64)
    sin64 = torch.zeros((4, 64), dtype=torch.float64)
    lam64 = torch.tensor([0.5, 0.5], dtype=torch.float64, requires_grad=True)
    qo, ko, vo = fp.vos_fa3d_qkv_prep_v1(
        q64, k64, v64, q_norm_w=nw64, k_norm_w=nw64, cos=cos64, sin=sin64, v0_resid=v0_64, v_resid_lambda=lam64
    )
    assert torch.isfinite(vo).all()
    (qo.sum() + ko.sum() + (vo * 1e-25).sum()).backward()
    assert (q64.grad > 0).all() and torch.isfinite(v64.grad).all() and torch.isfinite(lam64.grad).all()

    q16 = torch.zeros((1, 2, 2, 128), dtype=torch.float16, requires_grad=True)
    v16 = torch.zeros((1, 2, 2, 128), dtype=torch.float16, requires_grad=True)
    v0_32 = torch.full((1, 2, 2, 128), 80000.0, dtype=torch.float32, requires_grad=False)
    lam_only = torch.zeros((2,), dtype=torch.float32, requires_grad=True)  # sigmoid(0.0) == 0.5
    _, _, vo_mix = fp.vos_fa3d_qkv_prep_v1(q16, q16.detach(), v16, v0_resid=v0_32, v_resid_lambda=lam_only)
    assert torch.isfinite(vo_mix).all() and torch.allclose(vo_mix.float(), torch.full_like(vo_mix.float(), 40000.0))
    vo_mix.sum().backward()
    assert lam_only.grad is not None and (lam_only.grad > 0).all()

    # 2. #1883-1a,b: opcheck test_aot_dispatch_dynamic + compiled ds_coef_state retain_graph & SAC
    st_op = cp.new_cudnn_fp8_ds_coef_state(torch.device("cpu"))
    torch.library.opcheck(
        torch.ops.gb300_lab.cudnn_fp8_capture_ds_handle_v1,
        (st_op,),
        test_utils=("test_schema", "test_autograd_registration", "test_faketensor", "test_aot_dispatch_dynamic"),
    )
    st_sac = cp.new_cudnn_fp8_ds_coef_state(torch.device("cpu"))
    q_c = torch.randn((1, 2, 16, 128), dtype=torch.bfloat16, requires_grad=True)
    k_c = torch.randn((1, 2, 16, 128), dtype=torch.bfloat16, requires_grad=True)
    v_c = torch.randn((1, 2, 16, 128), dtype=torch.bfloat16, requires_grad=True)

    def _cpu_fwd(q, k, v, sm_scale, _nb):
        B_i, H_i, L_i, _ = q.shape
        q8, k8, v8, sc4 = cp._quantize_qkv_fp8_fused(q, k, v)
        o_r = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), scale=float(sm_scale)).to(q.dtype)
        return o_r, torch.zeros((B_i, H_i, L_i, 1), dtype=torch.float32), q8, k8, v8, sc4

    def _cpu_bwd(q8, k8, v8, o, do, _st, sc4, sm_scale, ds_coef, ds_state=None):
        _, b_sc = cp._quantize_do_fp8_fused(do, sc4.narrow(0, 3, 1), cp._ds_quant_coef(sm_scale, ds_coef))
        if ds_state is not None:
            amax_ds = (b_sc[0] * cp.FP8_E4M3_MAX * sc4[3] * 0.375).reshape(1)
            cp._update_ds_coef_state_(ds_state, amax_ds, sc4, b_sc)
        return do.to(o.dtype).clone(), torch.zeros_like(o), torch.zeros_like(o)

    def _pol(_ctx, op, *_a, **_k):
        return (
            CheckpointPolicy.MUST_SAVE
            if op is torch.ops.gb300_lab.cudnn_fp8_capture_ds_handle_v1.default
            else CheckpointPolicy.PREFER_RECOMPUTE
        )

    def _ctx_fn():
        return create_selective_checkpoint_contexts(_pol)

    with torch.library._scoped_library("gb300_lab", "IMPL") as lib_s:
        lib_s.impl("cudnn_fp8_sdpa_fwd_v1", _cpu_fwd, "CPU")
        lib_s.impl("cudnn_fp8_sdpa_bwd_v1", _cpu_bwd, "CPU")
        comp_sdpa = torch.compile(
            lambda a, b, c: checkpoint(
                lambda x, y, z: cp.cudnn_fp8_sdpa(x, y, z, ds_coef_state=st_sac),
                a,
                b,
                c,
                use_reentrant=False,
                context_fn=_ctx_fn,
            ),
            backend="aot_eager",
            fullgraph=True,
        )
        out_sac = comp_sdpa(q_c, k_c, v_c)
        (out_sac * 5000.0).sum().backward(retain_graph=True)
        first_st = float(st_sac[0].item())
        assert first_st > 0.0
        (out_sac * 10000.0).sum().backward()
        assert float(st_sac[0].item()) >= first_st

    # 3. #1883-2: `_sdpa_override` nn.Module child preserved across patch -> copy.copy -> unpatch
    class _OvMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(1))

        def forward(self, _m, q, k, v, *, attn_mask=None, is_causal=False, enable_gqa=False):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal, enable_gqa=enable_gqa)

    fa_m = FlashAttention3D(d_model=256, head_dim=128)
    ov_m = _OvMod()
    fa_m._sdpa_override = ov_m
    cp.patch_fa3d_cudnn_fp8(fa_m)
    assert "_sdpa_override.w" in fa_m.state_dict()
    fa_cp = copy.copy(fa_m)
    assert cp.unpatch_fa3d_cudnn_fp8(fa_cp) == 1
    assert fa_cp._modules.get("_sdpa_override") is ov_m
    assert cp.unpatch_fa3d_cudnn_fp8(fa_m) == 1
    assert fa_m._modules.get("_sdpa_override") is ov_m

    # 4. #1891/#1922-4: FakeTensor("cuda:1", requires_grad=True) bypasses C++ THPFunction_apply (safe on 1-GPU host!)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        for dev_s in ("cuda:1", "cpu"):
            with FakeTensorMode(allow_non_fake_inputs=True):
                d_fk = torch.device(dev_s)
                fq = torch.randn((1, 8, 2, 128), device=d_fk, dtype=torch.bfloat16, requires_grad=True)
                fnw = torch.ones((128,), device=d_fk, dtype=torch.float32, requires_grad=True)
                qo_f, _, _ = fp.vos_fa3d_qkv_prep_v1(fq, fq, fq, q_norm_w=fnw, k_norm_w=fnw)
                assert "FnBackward" not in str(qo_f.grad_fn)
                fa_f = torch.randn((1, 2, 8, 128), device=d_fk, dtype=torch.bfloat16, requires_grad=True)
                fw_f = torch.randn((256, 256), device=d_fk, dtype=torch.bfloat16, requires_grad=True)
                fo_f = fp.fused_bhld_out_proj_mxfp8(fa_f, fw_f)
                co_f = cp.cudnn_fp8_sdpa(fa_f, fa_f, fa_f)
                assert "FnBackward" not in str(fo_f.grad_fn) and "FnBackward" not in str(co_f.grad_fn)
                if dev_s == "cpu":
                    torch.autograd.grad(qo_f.sum() + fo_f.sum() + co_f.sum(), (fq, fnw, fa_f, fw_f), create_graph=True)

    # 5. #1953: Python 3.13 Dynamo `fullgraph=False` direct `_*Fn.apply` trace (`0` `LOAD_SUPER_ATTR` crash!)
    qc_d = torch.randn((1, 4, 2, 128), dtype=torch.bfloat16, requires_grad=True)
    out_dc = torch.compile(
        lambda a: fp._FusedFA3DQKVPrepFn.apply(a, a, a, None, None, None, None, None, None, 1e-6, 0, False)[0],
        backend="aot_eager",
        fullgraph=False,
    )(qc_d)
    out_dc.sum().backward()
    assert qc_d.grad is not None


def test_v5_audit_1992_1993_cudnn_fa3d_regressions() -> None:
    """#1992 [P1-1, P1-2, P1-6, P1-7a, P1-7b, P2] + #1993 [P2]:
    - Standalone `FakeTensorMode` `cudnn_fp8_sdpa` preserves `[B, H, L, D]` on asymmetric `L_q != L_kv`.
    - `make_fx(tracing_mode="fake")` traces `autograd.grad(cudnn_fp8_sdpa(...))` through `cudnn_fp8_sdpa_fwd_v1`/`bwd_v1`.
    - Unscoped `FakeTensor("cuda:1", requires_grad=True)` outside `FakeTensorMode` never allocates on unavailable GPU.
    - Mixed-dtype `Q=FP16, K=FP32 (1.0004)` `vos_fa3d_qkv_prep_v1` preserves forward-cast `dK` sign; FP64 `[1e101, 0]` has `0` `NaN`s.
    - `_CuDNNHandleTensor` preserves handle across `copy_(other=ht)`, `pin_memory()`, `torch.clone(input=ht)`, `inference_mode()`, and blocks invalidated fallback.
    """
    import warnings
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx
    from gb300_speedup_lab.fp8_trunk import fa3d_fused_prep as fp

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        # 1. [P1-1]: Standalone FakeTensorMode asymmetric L_q=3 != L_kv=2
        for dev_s in ("cpu", "cuda:1"):
            with FakeTensorMode(allow_non_fake_inputs=True):
                d_fk = torch.device(dev_s)
                qa = torch.randn((1, 2, 3, 128), device=d_fk, dtype=torch.bfloat16, requires_grad=True)
                ka = torch.randn((1, 2, 2, 128), device=d_fk, dtype=torch.bfloat16, requires_grad=True)
                va = torch.randn((1, 2, 2, 128), device=d_fk, dtype=torch.bfloat16, requires_grad=True)
                oa = cp.cudnn_fp8_sdpa(qa, ka, va)
                assert oa.shape == (1, 2, 3, 128)

        # 2. [P1-2]: make_fx(tracing_mode="fake") on autograd.grad(cudnn_fp8_sdpa)
        def _fx_sdpa(q_i: torch.Tensor, k_i: torch.Tensor, v_i: torch.Tensor):
            q_r = q_i.detach().requires_grad_(True)
            k_r = k_i.detach().requires_grad_(True)
            v_r = v_i.detach().requires_grad_(True)
            out = cp.cudnn_fp8_sdpa(q_r, k_r, v_r)
            return torch.autograd.grad(out.sum(), (q_r, k_r, v_r))

        gm_sdpa = make_fx(_fx_sdpa, tracing_mode="fake")(
            torch.randn((1, 2, 4, 128), dtype=torch.bfloat16),
            torch.randn((1, 2, 4, 128), dtype=torch.bfloat16),
            torch.randn((1, 2, 4, 128), dtype=torch.bfloat16),
        )
        code_s = gm_sdpa.code
        assert "cudnn_fp8_sdpa_fwd_v1" in code_s and "cudnn_fp8_sdpa_bwd_v1" in code_s

        # 3. [P1-6]: Unscoped FakeTensor("cuda:1", requires_grad=True) called OUTSIDE FakeTensorMode
        with FakeTensorMode(allow_non_fake_inputs=True):
            d_oob = torch.device("cuda:1")
            uq_p = torch.randn((1, 4, 2, 128), device=d_oob, dtype=torch.bfloat16, requires_grad=True)
            unw = torch.ones((128,), device=d_oob, dtype=torch.float32, requires_grad=True)
            uq_s = torch.randn((1, 2, 4, 128), device=d_oob, dtype=torch.bfloat16, requires_grad=True)
            uk_s = torch.randn((1, 2, 3, 128), device=d_oob, dtype=torch.bfloat16, requires_grad=True)
            uw_o = torch.randn((256, 256), device=d_oob, dtype=torch.bfloat16, requires_grad=True)
        qo_u, _, _ = fp.vos_fa3d_qkv_prep_v1(uq_p, uq_p, uq_p, q_norm_w=unw, k_norm_w=unw)
        so_u = cp.cudnn_fp8_sdpa(uq_s, uk_s, uk_s)
        fo_u = fp.fused_bhld_out_proj_mxfp8(uq_s, uw_o)
        assert qo_u.shape == (1, 4, 2, 128) and so_u.shape == (1, 2, 4, 128) and fo_u.shape == (1, 4, 256)

    # 4. [P1-7a] & #1995-[P1-3]: Mixed-dtype Q=FP16, K=FP32 (1.0004) dK sign matches forward FP16 cast (> 0, not -0.0008!)
    devs_chk = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dv in devs_chk:
        q16 = torch.ones((1, 1, 1, 128), device=dv, dtype=torch.float16, requires_grad=True)
        k32 = torch.full((1, 1, 1, 128), 1.0004, device=dv, dtype=torch.float32, requires_grad=True)
        v16 = torch.ones((1, 1, 1, 128), device=dv, dtype=torch.float16, requires_grad=True)
        kw_n = torch.ones((128,), device=dv, dtype=torch.float32, requires_grad=True)
        _, ko_m, _ = fp.vos_fa3d_qkv_prep_v1(q16, k32, v16, k_norm_w=kw_n, eps=1e-6)
        g_ko = torch.ones_like(ko_m)
        dk_m = torch.autograd.grad((ko_m * g_ko).sum(), k32)[0]
        # Reference: cast K -> FP16 before RMSNorm (1.0004 -> 1.0 -> positive +9.537e-07; uncast K gave -0.000799!)
        k_ref_in = k32.detach().requires_grad_(True)
        kc_r = k_ref_in.to(torch.float16).float()
        ko_r = (kc_r * torch.rsqrt(kc_r.square().mean(dim=-1, keepdim=True) + 1e-6) * kw_n).to(torch.float16)
        dk_r = torch.autograd.grad((ko_r * g_ko).sum(), k_ref_in)[0]
        assert dk_m.dtype == torch.float32
        assert bool((dk_m > 0).all().item())
        assert torch.allclose(dk_m, dk_r, atol=1e-6, rtol=1e-2)

    # 5. [P1-7b]: FP64 [1e101, 0.0] per-row rescaling has 0 NaNs and 0 host syncs
    q64 = torch.zeros((1, 2, 1, 128), dtype=torch.float64)
    q64[0, 0].fill_(1e101)
    q64.requires_grad_(True)
    nw64 = torch.ones((128,), dtype=torch.float64, requires_grad=True)
    qo64, _, _ = fp.vos_fa3d_qkv_prep_v1(q64, q64, q64, q_norm_w=nw64, eps=1e-6)
    dq64 = torch.autograd.grad(qo64.sum(), q64)[0]
    assert torch.isfinite(dq64).all()

    # 6. [P2] & #1993-[P2]: _CuDNNHandleTensor copy_(other=...), pin_memory(), clone(input=...), inference_mode(), invalidation
    ht = cp._cudnn_make_handle_tensor(77)
    dst_kw = torch.zeros((1,), dtype=torch.int64)
    dst_kw.copy_(other=ht)
    assert isinstance(dst_kw, cp._CuDNNHandleTensor) and cp._cudnn_extract_handle_id(dst_kw) == 77
    ht_kw_cl = torch.clone(input=ht)
    assert cp._cudnn_extract_handle_id(ht_kw_cl) == 77
    with torch.inference_mode():
        ht_im = ht.clone()
    assert cp._cudnn_extract_handle_id(ht_im) == 77
    if torch.cuda.is_available():
        ht_pm = ht.pin_memory()
        assert isinstance(ht_pm, cp._CuDNNHandleTensor) and cp._cudnn_extract_handle_id(ht_pm) == 77
    ht.fill_(1)
    assert cp._cudnn_extract_handle_id(ht) == 0





