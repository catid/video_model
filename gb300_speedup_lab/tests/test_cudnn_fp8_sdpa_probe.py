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
    assert fa._sdpa_override is cp._fa3d_cudnn_fp8_sdpa_dispatch and "_sdpa_override" not in fa._modules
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
