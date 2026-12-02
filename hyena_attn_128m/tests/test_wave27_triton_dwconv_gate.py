"""Wave-27 CPU verification suite for `wave27_triton_dwconv_gate.patch` (#1045 / #1046).

Verifies:
1. Cached `DISTILL_VOS_TRITON_DWCONV` (`auto|1|0`) toggle keeps `FusedGNGELU` ON while defaulting
   `TritonDWConv2d` / `dwconv2d_s18` OFF in `auto` mode on `PyTorch >= 2.14` (and ON on `< 2.14`),
   unlocking native `F.conv2d` speed (`2.6x-3.2x` faster than `TritonDWConv2d` on `PyTorch 2.14+cu132`)
   while keeping `FusedGNGELU` (`-26 ms/step`, `-1.28G` VRAM on `CL=1`) active.
2. Master kill-switch `DISTILL_VOS_TRITON_SM120=0` (or `set_triton_sm120_enabled(False)`) always
   disables BOTH `FusedGNGELU` and `TritonDWConv2d` regardless of `DISTILL_VOS_TRITON_DWCONV`.
3. `TritonDWConv2d.forward` and `dwconv2d_s18` route cleanly through `is_triton_dwconv_enabled()`
   (with `force_custom_op=True` still working unconditionally for unit tests), while `fused_groupnorm`
   / `fused_groupnorm_gelu` / `maybe_fused_groupnorm*` remain independently controlled by
   `is_triton_sm120_enabled()`.
4. Zero `os.environ` calls inside `is_triton_dwconv_enabled()` / `forward()` -> `0` graph breaks
   under `torch.compile(backend="aot_eager", fullgraph=True)` for both gate OFF and gate ON.
"""

from __future__ import annotations

import inspect
from typing import Any, List, Tuple

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models import triton_sm120_ops as t_ops
from src.models.triton_sm120_ops import (
    FusedGNGELUSequential,
    TritonDWConv2d,
    _default_triton_dwconv_auto,
    _parse_torch_major_minor,
    dwconv2d_s18,
    is_triton_dwconv_enabled,
    is_triton_sm120_enabled,
    refresh_triton_sm120_env,
    set_triton_dwconv_enabled,
    set_triton_sm120_enabled,
)


@pytest.mark.parametrize(
    ("ver", "expected_mm", "expected_auto"),
    [
        ("2.14.0+cu132", (2, 14), False),
        ("2.14.0.dev20260101+cu132", (2, 14), False),
        ("2.14.0a0+gitabcdef", (2, 14), False),
        ("2.14", (2, 14), False),
        ("2.15.1+cu132", (2, 15), False),
        ("3.0.0+cu132", (3, 0), False),
        ("2.13.9+cu128", (2, 13), True),
        ("2.13.0", (2, 13), True),
        ("2.9.0+cu126", (2, 9), True),  # numeric tuple comparison, NOT lexical string comparison!
        ("2.0.1", (2, 0), True),
        ("", (0, 0), False),            # malformed -> safe fallback to native F.conv2d
        ("dev", (0, 0), False),
        ("2", (0, 0), False),
        ("abc.def", (0, 0), False),
    ],
)
def test_parse_torch_major_minor_and_auto_policy(
    ver: str, expected_mm: Tuple[int, int], expected_auto: bool
) -> None:
    assert _parse_torch_major_minor(ver) == expected_mm
    assert _default_triton_dwconv_auto(ver) is expected_auto


def test_env_tri_state_matrix_and_master_kill_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        set_triton_sm120_enabled(None)
        set_triton_dwconv_enabled(None)

        # 1. PyTorch 2.14+cu132: auto defaults FusedGNGELU ON and TritonDWConv2d OFF!
        monkeypatch.setattr(torch, "__version__", "2.14.0+cu132")
        monkeypatch.delenv("DISTILL_VOS_TRITON_SM120", raising=False)
        for dw_val in (None, "", "auto", "AUTO", " auto ", "0", "false", "off", "no", "disabled", "bogus"):
            if dw_val is None:
                monkeypatch.delenv("DISTILL_VOS_TRITON_DWCONV", raising=False)
            else:
                monkeypatch.setenv("DISTILL_VOS_TRITON_DWCONV", dw_val)
            refresh_triton_sm120_env()
            assert is_triton_sm120_enabled() is True
            assert is_triton_dwconv_enabled() is False, f"Expected OFF for DWCONV={dw_val!r} on 2.14"

        # Explicit opt-in on 2.14+ enables TritonDWConv2d while keeping FusedGNGELU ON
        for dw_val in ("1", "true", "on", "yes", "enabled", "TRUE"):
            monkeypatch.setenv("DISTILL_VOS_TRITON_DWCONV", dw_val)
            refresh_triton_sm120_env()
            assert is_triton_sm120_enabled() is True
            assert is_triton_dwconv_enabled() is True, f"Expected ON for DWCONV={dw_val!r} on 2.14"

        # 2. PyTorch < 2.14 (2.13.1): auto defaults BOTH ON; explicit 0 turns ONLY DWConv OFF!
        monkeypatch.setattr(torch, "__version__", "2.13.1+cu128")
        for dw_val in (None, "", "auto", "1", "bogus"):
            if dw_val is None:
                monkeypatch.delenv("DISTILL_VOS_TRITON_DWCONV", raising=False)
            else:
                monkeypatch.setenv("DISTILL_VOS_TRITON_DWCONV", dw_val)
            refresh_triton_sm120_env()
            assert is_triton_sm120_enabled() is True
            assert is_triton_dwconv_enabled() is True
        monkeypatch.setenv("DISTILL_VOS_TRITON_DWCONV", "0")
        refresh_triton_sm120_env()
        assert is_triton_sm120_enabled() is True
        assert is_triton_dwconv_enabled() is False

        # 3. Master kill-switch DISTILL_VOS_TRITON_SM120=0 ALWAYS disables TritonDWConv2d too!
        monkeypatch.setenv("DISTILL_VOS_TRITON_SM120", "0")
        monkeypatch.setenv("DISTILL_VOS_TRITON_DWCONV", "1")
        refresh_triton_sm120_env()
        assert is_triton_sm120_enabled() is False
        assert is_triton_dwconv_enabled() is False

        # Even explicit runtime override set_triton_dwconv_enabled(True) obeys master kill-switch!
        set_triton_dwconv_enabled(True)
        assert is_triton_dwconv_enabled() is False
        set_triton_sm120_enabled(True)
        assert is_triton_dwconv_enabled() is True
        set_triton_dwconv_enabled(False)
        assert is_triton_sm120_enabled() is True
        assert is_triton_dwconv_enabled() is False
        set_triton_sm120_enabled(False)
        assert is_triton_dwconv_enabled() is False

        # Resetting overrides to None restores cached env flags cleanly
        set_triton_sm120_enabled(None)
        set_triton_dwconv_enabled(None)
        monkeypatch.setattr(torch, "__version__", "2.14.0+cu132")
        monkeypatch.setenv("DISTILL_VOS_TRITON_SM120", "auto")
        monkeypatch.setenv("DISTILL_VOS_TRITON_DWCONV", "auto")
        refresh_triton_sm120_env()
        assert is_triton_sm120_enabled() is True
        assert is_triton_dwconv_enabled() is False
    finally:
        set_triton_sm120_enabled(None)
        set_triton_dwconv_enabled(None)
        monkeypatch.undo()
        refresh_triton_sm120_env()


def test_dispatch_routing_and_fused_gn_independence_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify TritonDWConv2d & dwconv2d_s18 obey `is_triton_dwconv_enabled()` while FusedGNGELU stays independent."""
    # Static check: GroupNorm helpers remain gated solely on `is_triton_sm120_enabled()`,
    # while `dwconv2d_s18` and `TritonDWConv2d.forward` gate on `is_triton_dwconv_enabled()`.
    for fn in (
        t_ops.fused_groupnorm,
        t_ops.fused_groupnorm_gelu,
        t_ops.maybe_fused_groupnorm,
        t_ops.maybe_fused_groupnorm_gelu,
    ):
        src = inspect.getsource(fn)
        assert "is_triton_sm120_enabled()" in src
        assert "is_triton_dwconv_enabled()" not in src
    for fn in (t_ops.dwconv2d_s18, TritonDWConv2d.forward):
        src = inspect.getsource(fn)
        assert "is_triton_dwconv_enabled()" in src
        assert "is_triton_sm120_enabled()" not in src

    # Pure cached-bool read (zero os.environ calls in hot path!)
    assert "environ" not in inspect.getsource(is_triton_dwconv_enabled)
    assert "environ" not in inspect.getsource(is_triton_sm120_enabled)

    # Spy on `_dwconv2d_s18_fwd_op` using a CPU-only Tensor subclass advertising `is_cuda=True`
    # so we test BOTH gate=False (native fallback) AND gate=True (custom-op path) with ZERO GPU use!
    calls: List[int] = []
    orig_op = t_ops._dwconv2d_s18_fwd_op

    def _spy_dw_op(
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Any,
        padding: int,
        out_dtype_code: int,
    ) -> torch.Tensor:
        calls.append(int(padding))
        return F.conv2d(x.as_subclass(torch.Tensor), weight, bias, stride=1, padding=int(padding), groups=int(x.shape[1]))

    class _PseudoCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    try:
        monkeypatch.setattr(t_ops, "_HAS_TRITON", True)
        monkeypatch.setattr(t_ops, "_dwconv2d_s18_fwd_op", _spy_dw_op)

        conv = TritonDWConv2d(16, 16, kernel_size=3, padding=1, groups=16, bias=True)
        x_raw = torch.randn(2, 16, 8, 8)
        x_pseudo = x_raw.as_subclass(_PseudoCudaTensor)
        y_ref = F.conv2d(x_raw, conv.weight, conv.bias, stride=1, padding=1, groups=16)

        # Gate OFF (default on PyTorch >= 2.14): MUST bypass custom op and match F.conv2d!
        set_triton_sm120_enabled(True)
        set_triton_dwconv_enabled(False)
        calls.clear()
        y_off_mod = conv(x_pseudo)
        y_off_fn = dwconv2d_s18(x_pseudo, conv.weight, conv.bias, padding=1, force_custom_op=False)
        assert calls == [], f"Expected 0 custom-op calls with DWCONV=False, got {calls}"
        torch.testing.assert_close(y_off_mod.as_subclass(torch.Tensor), y_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(y_off_fn.as_subclass(torch.Tensor), y_ref, rtol=1e-5, atol=1e-5)

        # `force_custom_op=True` still hits custom op even when DWCONV=False (preserves Wave-26 unit tests!)
        y_forced = dwconv2d_s18(x_pseudo, conv.weight, conv.bias, padding=1, force_custom_op=True)
        assert calls == [1]
        torch.testing.assert_close(y_forced.as_subclass(torch.Tensor), y_ref, rtol=1e-5, atol=1e-5)

        # Gate ON (DISTILL_VOS_TRITON_DWCONV=1): BOTH TritonDWConv2d & dwconv2d_s18 hit custom op!
        set_triton_dwconv_enabled(True)
        calls.clear()
        y_on_mod = conv(x_pseudo)
        y_on_fn = dwconv2d_s18(x_pseudo, conv.weight, conv.bias, padding=1, force_custom_op=False)
        assert calls == [1, 1]
        torch.testing.assert_close(y_on_mod.as_subclass(torch.Tensor), y_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(y_on_fn.as_subclass(torch.Tensor), y_ref, rtol=1e-5, atol=1e-5)

        # Master SM120=False overrides DWCONV=True -> 0 custom-op calls!
        set_triton_sm120_enabled(False)
        calls.clear()
        _ = conv(x_pseudo)
        _ = dwconv2d_s18(x_pseudo, conv.weight, conv.bias, padding=1, force_custom_op=False)
        assert calls == []
    finally:
        monkeypatch.setattr(t_ops, "_dwconv2d_s18_fwd_op", orig_op)
        set_triton_sm120_enabled(None)
        set_triton_dwconv_enabled(None)
        refresh_triton_sm120_env()


def test_compile_fullgraph_zero_breaks_with_dwconv_gate_off_and_on() -> None:
    """Verify `0` Dynamo graph breaks under `torch.compile(fullgraph=True)` with DWConv gate OFF and ON."""
    class _Probe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dw = TritonDWConv2d(32, 32, kernel_size=3, padding=1, groups=32, bias=True)
            self.seq = FusedGNGELUSequential(
                nn.Conv2d(32, 32, kernel_size=1, bias=False),
                nn.GroupNorm(8, 32),
                nn.GELU(),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.dw(x)
            h = dwconv2d_s18(h, self.dw.weight, self.dw.bias, padding=1)
            return self.seq(h)

    torch.manual_seed(1046)
    probe = _Probe()
    x0 = torch.randn(2, 32, 11, 13)
    outs = []
    try:
        set_triton_sm120_enabled(True)
        for dw_en in (False, True):
            torch._dynamo.reset()
            set_triton_dwconv_enabled(dw_en)
            compiled = torch.compile(probe, backend="aot_eager", fullgraph=True)
            x = x0.clone().requires_grad_(True)
            y = compiled(x)
            y.sum().backward()
            assert torch.isfinite(y).all() and x.grad is not None and torch.isfinite(x.grad).all()
            outs.append((y.detach().clone(), x.grad.detach().clone()))
        torch.testing.assert_close(outs[0][0], outs[1][0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(outs[0][1], outs[1][1], rtol=1e-5, atol=1e-5)
    finally:
        set_triton_sm120_enabled(None)
        set_triton_dwconv_enabled(None)
        refresh_triton_sm120_env()
