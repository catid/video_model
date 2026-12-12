#!/usr/bin/env python3
"""Wave G29 (`LiveKD-v2`): 128M `% 128`-End-Padded FP8 Staircase + Generalized N=64/128 TC-FFT + Multi-GA QM-K2 CG + 400M Fast Teacher v2 (`sm_103a`).

Strictly owned disjoint module (`gb300_speedup_lab/walnut_h4k4_lab/g29_128m_fp8_staircase_and_fast_teacher_v2_sm103.py`)
implementing all four Wave G29 pillars (`#3228`, hardened to `v2` across `#3262` / `#3264` / `#3267` / `#3268`)
with zero edits to any existing repository file:

  1. **Opt B1 — Generalized `sm_103a` Tensor-Core 2D FFT-Conv (`N_FFT in (64, 128)`, arbitrary even `GS = C // C_k`)
     + `hyena_nd` / `hyena_nvsubq_sm103` `BTCHW` & `G1` Seam-1 / `G26-B` `ts2` Unlock:**
     - Unblocks `nvsubq_fft2d_eligible`, `nvsubq_build_eval_kf`, `nvsubq_eval_fftconv2d_btchw`, and
       `nvsubq_fused_fftconv2d_btchw` on `walnut_fv3_src`.
     - Cleanroom unitary Tensor-Core DFT-as-GEMM (`_g29_tc_conv_n{64,128}_kernel`, `_g29_tc_dk_n{64,128}_kernel`)
       with `0/0/0 B` spills across `-O3`, `RA2`, and `--register-usage-level=2`.

  2. **Opt B2 — Dynamo-Traceable Strictly-Causal `% 128`-End-Padded `sm100_flash_{fprop,bprop}_f8` Staircase Attention:**
     - Stateless, `opcheck`-clean `g29::staircase_fp8_attn_{fwd,bwd}` custom ops with per-frame `Q/dO` + inclusive-prefix
       `cummax` `(K, V)` FP8 E4M3 quantization (`0.0` bitwise future-frame scale/activation/gradient leakage),
       refcounted cuDNN plan acquisition, adaptive `dS` scaling, FP32 repair of saturated or extreme prefixes, and 1-pass `[T, B, Lkv_p, H, D] -> [B, Lkv, H, D]` deterministic FP32 `dK/dV` staircase sum.

  3. **Opt B3 + Strict Causality Guard — `QM-K2` Multi-GA Autograd-Hook Grad-Stash & `0.0` Future-Frame Leakage:**
     - Restore private `qm_refiner` gradients on forward exit before DDP reduction, unscale and clipping.
     - Reversible strict-causality student guard closing all upstream causal leaks (`mfbank_causal_best=True`,
       dedicated `g29::causal_gdn2_core_{fwd,bwd}` custom ops matching exact `gdn2.py:84-91` recurrence in eager &
       `torch.compile(fullgraph=True)`, causal inclusive-prefix `FastIC2` `1..t`, block+mixer `asym_kv_topk_k > 0`
       rejection, and `b300_400m_scratch` flat-register causal mask synthesis).

  4. **Opt D — Frozen `400M Flagship v3` Teacher v2 (`G29FastFlagshipV3TeacherV2`) + `G29AsyncTeacherPrefetcher`:**
     - Extends `G28FastFlagshipV3Teacher` (`G28-A1 v8`) with static pre-quantized `MXFP8` `RoutedExperts`, shared `1x`
       `norm2 -> row-only MXFP8` activation quant, version-checked cached `G29` `N=64/128` `TC-FFT` eval `(kfh, sg)`,
       complete fast dirty-bit signature check, `forward_teacher_batched`, and `G29AsyncTeacherPrefetcher`.
"""

from __future__ import annotations

import collections
import contextlib
import copy
import ctypes
import dataclasses
import errno
import functools
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import types
from typing import Any, Callable, Iterator
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
if importlib.util.find_spec("gb300_speedup_lab") is None and str(_REPO) not in sys.path:
    sys.path.append(str(_REPO))
if importlib.util.find_spec("second_opt") is None and str(_REPO / "b300_400m_scratch" / "src") not in sys.path:
    sys.path.append(str(_REPO / "b300_400m_scratch" / "src"))

NS = "g29"
AUDITED_CC: tuple[int, int] = (10, 3)
FP8_E4M3_MAX: float = 448.0
MIN_OPTIN_SMEM_N128: int = 176 * 1024
MIN_OPTIN_SMEM_N64: int = 50 * 1024

OWN_FILES: tuple[str, ...] = (
    "g29_128m_fp8_staircase_and_fast_teacher_v2_sm103.py",
    "tests/test_g29_128m_fp8_staircase_and_fast_teacher_v2_sm103.py",
)

_LOCK = threading.RLock()
_TLS = threading.local()

G29_STATS: dict[str, int] = {
    "tc_fft_n64_fwd": 0,
    "tc_fft_n64_bwd": 0,
    "tc_fft_n64_eval": 0,
    "tc_fft_n128_fwd": 0,
    "tc_fft_n128_bwd": 0,
    "tc_fft_n128_eval": 0,
    "tc_fft_fallback": 0,
    "stair_fp8_fwd": 0,
    "stair_fp8_bwd": 0,
    "stair_bf16_fwd": 0,
    "stair_bf16_bwd": 0,
    "stair_fallback": 0,
    "qm_multiga_stashes": 0,
    "qm_multiga_flushes": 0,
    "causal_gdn2_prefix_fixes": 0,
    "causal_ic2_prefix_fixes": 0,
    "teacher_v2_mxfp8_experts_hits": 0,
    "teacher_v2_shared_x_quant_hits": 0,
    "teacher_v2_fast_depsig_hits": 0,
    "teacher_v2_async_prefetch_launches": 0,
    "teacher_v2_async_prefetch_waits": 0,
}

_COMPILED_KERNELS: dict[tuple[str, str], Any] = {}
_DEV_CAP_CACHE: dict[tuple[str, int], tuple[int, int]] = {}
_DEV_SMEM_CACHE: dict[tuple[str, int], int] = {}
_DEV_SMS_CACHE: dict[tuple[str, int], int] = {}
_DEAD_STUDENT_TOKS: collections.deque[tuple[object, int]] = collections.deque()

try:
    from gb300_speedup_lab.fp8_trunk import cudnn_fp8_sdpa_probe as _CPROBE_PREBOUND
except Exception:  # pragma: no cover
    _CPROBE_PREBOUND = None  # type: ignore[assignment]

try:
    from gb300_speedup_lab.walnut_h4k4_lab import g28_live_kd_loss_and_128m_causal_sm103 as _G28A2_PREBOUND
except Exception:  # pragma: no cover
    _G28A2_PREBOUND = None  # type: ignore[assignment]


def _prewarm_static_cuda_device_caps() -> tuple[int, bool]:
    """Populate static CUDA device capability/SMEM/SM caches without creating any GPU context (`cuDeviceGetAttribute` only)."""
    if not torch.cuda.is_available():
        return 0, False
    n_dev = 0
    with contextlib.suppress(Exception):
        n_dev = int(torch.cuda.device_count())
        for idx in range(n_dev):
            key = ("cuda", idx)
            if key not in _DEV_CAP_CACHE:
                _DEV_CAP_CACHE[key] = tuple(int(x) for x in torch.cuda.get_device_capability(idx))  # type: ignore[assignment]
            if key not in _DEV_SMEM_CACHE or key not in _DEV_SMS_CACHE:
                props = torch.cuda.get_device_properties(idx)
                _DEV_SMEM_CACHE[key] = int(getattr(props, "shared_memory_per_block_optin", 0))
                _DEV_SMS_CACHE[key] = int(getattr(props, "multi_processor_count", 152))
    if _CPROBE_PREBOUND is not None:
        with contextlib.suppress(Exception):
            return n_dev, bool(_CPROBE_PREBOUND._ensure_cudnn_loaded())
    return n_dev, False


_CUDA_DEV_COUNT, _HAS_CUDNN_GRAPH9 = _prewarm_static_cuda_device_caps()


def files_sha256(repo_root: Path | None = None) -> dict[str, str]:
    base = (repo_root / "gb300_speedup_lab" / "walnut_h4k4_lab") if repo_root is not None else _HERE
    return {
        rel: hashlib.sha256((base / rel).read_bytes()).hexdigest()
        for rel in OWN_FILES
        if (base / rel).exists()
    }


def validate_g29_parity_inputs(ref: dict[str, torch.Tensor], test: dict[str, torch.Tensor]) -> None:
    """Reject nonfinite benchmark inputs, including keys present on only one side."""
    for side, tensors in (("reference", ref), ("candidate", test)):
        for name, value in tensors.items():
            if not torch.isfinite(value).all().item():
                raise AssertionError(f"Nonfinite {side} tensor: {name}")


def g29_kd_benchmark_targets(logits: torch.Tensor, ignore: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mix normal, small and absent objects for both steps of the Live-KD benchmark."""
    mask = logits.detach().float()
    median = mask.flatten(3).median(dim=-1, keepdim=True).values.unsqueeze(-1)
    target = mask > median
    ignore = ignore.clone()
    # Frame zero is the prompt. Each five supervised frames include a
    # low-IoU visible object and a fully annotated absence (no void pixels).
    target[:, 4::5] = False
    target[:, 4::5, :, :max(1, mask.shape[-2] // 10), :max(1, mask.shape[-1] // 10)] = True
    target[:, 5::5] = False
    ignore[:, 4::5] = False
    ignore[:, 5::5] = False
    return target.to(torch.bfloat16), ignore


def _stat(key: str, inc: int = 1) -> None:
    if not torch.compiler.is_compiling():
        G29_STATS[key] = G29_STATS.get(key, 0) + int(inc)


def get_g29_stats() -> dict[str, int]:
    return dict(G29_STATS)


def reset_g29_stats() -> None:
    for k in list(G29_STATS.keys()):
        G29_STATS[k] = 0


def _ceil_div(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


def _is_fake_or_meta(t: torch.Tensor) -> bool:
    return bool(
        t.is_meta
        or torch._is_functional_tensor(t)
        or isinstance(t, torch._subclasses.FakeTensor)
    )


_CUDART_CAPTURE_INFO_FN: Any = None
_CUDART_CAPTURE_PROBED = False


def _is_capturing(device: torch.device | None = None) -> bool:
    if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
        return False
    if device is not None:
        if device.type != "cuda":
            return False
        idx = 0 if device.index is None else int(device.index)
        if idx < 0 or idx >= _CUDA_DEV_COUNT:
            return False
        with torch.cuda.device(idx):
            return bool(torch.cuda.is_current_stream_capturing())
    return bool(torch.cuda.is_current_stream_capturing())


def _stream_capture_id(stream_handle: int, *, device: torch.device | None = None) -> int | str | None:
    """Return `None` when eager, per-capture-session `int > 0` during active CUDA graph capture, or `-1` fail-closed."""
    global _CUDART_CAPTURE_INFO_FN, _CUDART_CAPTURE_PROBED
    if not _is_capturing(device):
        return None
    if not _CUDART_CAPTURE_PROBED:
        _CUDART_CAPTURE_PROBED = True
        try:
            lib = ctypes.CDLL(None)
            fn = getattr(lib, "cudaStreamGetCaptureInfo", None)
            if fn is not None:
                fn.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.POINTER(ctypes.c_ulonglong),
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                ]
                fn.restype = ctypes.c_int
                _CUDART_CAPTURE_INFO_FN = fn
        except Exception:
            _CUDART_CAPTURE_INFO_FN = None
    if _CUDART_CAPTURE_INFO_FN is None:
        return "mock_cap" if not (torch.cuda.is_available() and torch.cuda.is_initialized()) else -1
    status = ctypes.c_int(0)
    cap_id = ctypes.c_ulonglong(0)
    rc = int(
        _CUDART_CAPTURE_INFO_FN(
            ctypes.c_void_p(int(stream_handle)),
            ctypes.byref(status),
            ctypes.byref(cap_id),
            None,
            None,
            None,
            None,
        )
    )
    if rc != 0 or int(status.value) != 1:  # 1 == cudaStreamCaptureStatusActive
        return -1
    return int(cap_id.value)


def _canonical_dev_key(dev: torch.device) -> tuple[str, int]:
    if dev.type != "cuda":
        return (dev.type, -1 if dev.index is None else int(dev.index))
    if dev.index is not None:
        return ("cuda", int(dev.index))
    if torch.compiler.is_compiling():
        return ("cuda", 0)
    return ("cuda", int(torch.cuda.current_device()))


def _device_capability(dev: torch.device) -> tuple[int, int]:
    if dev.type != "cuda" or _CUDA_DEV_COUNT <= 0:
        return (0, 0)
    key = _canonical_dev_key(dev)
    cap = _DEV_CAP_CACHE.get(key)
    if cap is not None:
        return cap
    if key[1] < 0 or key[1] >= _CUDA_DEV_COUNT or torch.compiler.is_compiling():
        return (0, 0)
    cap = tuple(int(x) for x in torch.cuda.get_device_capability(key[1]))  # type: ignore[assignment]
    if not _is_capturing(dev):
        _DEV_CAP_CACHE[key] = cap
    return cap


def _device_is_sm103(dev: torch.device) -> bool:
    return _device_capability(dev) == AUDITED_CC


def _device_optin_smem(dev: torch.device) -> int:
    if dev.type != "cuda" or _CUDA_DEV_COUNT <= 0:
        return 0
    key = _canonical_dev_key(dev)
    val = _DEV_SMEM_CACHE.get(key)
    if val is not None:
        return val
    if key[1] < 0 or key[1] >= _CUDA_DEV_COUNT or torch.compiler.is_compiling():
        return 0
    props = torch.cuda.get_device_properties(key[1])
    val = int(getattr(props, "shared_memory_per_block_optin", 0))
    if not _is_capturing(dev):
        _DEV_SMEM_CACHE[key] = val
    return val


def _num_sms(dev: torch.device) -> int:
    if dev.type != "cuda" or _CUDA_DEV_COUNT <= 0:
        return 152
    key = _canonical_dev_key(dev)
    val = _DEV_SMS_CACHE.get(key)
    if val is not None:
        return val
    if key[1] < 0 or key[1] >= _CUDA_DEV_COUNT or torch.compiler.is_compiling():
        return 152
    val = _DEV_SMS_CACHE.get(key)
    if val is None:
        val = int(torch.cuda.get_device_properties(key[1]).multi_processor_count)
        if not torch.compiler.is_compiling() and not _is_capturing(dev):
            _DEV_SMS_CACHE[key] = val
    return val


def _safe_version(t: torch.Tensor) -> int:
    if _is_fake_or_meta(t) or t.is_inference():
        return -1
    return int(t._version)


def _clean_special_tensor(t: torch.Tensor) -> torch.Tensor:
    """Materialize `ZeroTensor` (`data_ptr() == 0`), `is_neg()`, and `is_conj()` views safely."""
    if not isinstance(t, torch.Tensor):
        return t
    is_zt = bool(torch._is_zerotensor(t))
    if is_zt:
        return torch.zeros(t.shape, device=t.device, dtype=t.dtype)
    if t.is_conj() or t.is_neg():
        return t.resolve_conj().resolve_neg().clone(memory_format=torch.contiguous_format)
    if (
        t.numel() > 0
        and (not torch.compiler.is_compiling())
        and (not _is_fake_or_meta(t))
        and int(t.data_ptr()) == 0
    ):
        return torch.zeros(t.shape, device=t.device, dtype=t.dtype)
    return t


def _align16_contig(t: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Return a 16-byte-aligned contiguous tensor (cloning misaligned storage slices)."""
    t = _clean_special_tensor(t)
    if dtype is not None and t.dtype != dtype:
        t = t.to(dtype=dtype)
    if not t.is_contiguous():
        t = t.contiguous()
    if (
        t.numel() > 0
        and t.is_cuda
        and (not torch.compiler.is_compiling())
        and (not _is_fake_or_meta(t))
        and (int(t.data_ptr()) & 15) != 0
    ):
        t = t.clone(memory_format=torch.contiguous_format)
    return t


def _maybe_record_stream(tensors: tuple[torch.Tensor | None, ...] | list[torch.Tensor | None], dev: torch.device, alloc_stream_id: int | None = None) -> None:
    """Protect cached/private CUDA tensors when consumed on a stream different from their allocation stream."""
    if dev.type != "cuda" or torch.compiler.is_compiling() or _is_capturing(dev):
        return
    cur_s = torch.cuda.current_stream(dev)
    if alloc_stream_id is not None and int(cur_s.cuda_stream) == int(alloc_stream_id):
        return
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.is_cuda and (not _is_fake_or_meta(t)):
            with contextlib.suppress(Exception):
                t.record_stream(cur_s)


def _check_storage_extent(t: torch.Tensor, name: str, *, dense: bool = False) -> None:
    """Check layout before physical bounds for kernels that use flat indexing."""
    if not isinstance(t, torch.Tensor) or t.numel() == 0:
        return
    if dense and (not t.is_contiguous() or 0 in t.stride()):
        raise ValueError(f"{name}: expected contiguous storage with positive strides, got {t.stride()}")
    if _is_fake_or_meta(t) or torch._is_zerotensor(t):
        return
    if any(int(s) < 0 for s in t.stride()):
        raise ValueError(f"{name}: negative strides are unsupported: stride={tuple(t.stride())}")
    off = int(t.storage_offset())
    if off < 0:
        raise ValueError(f"{name}: negative storage_offset={off}")
    max_elem_off = off
    for d, st in zip(t.shape, t.stride()):
        di = int(d)
        if di > 1:
            max_elem_off += (di - 1) * int(st)
    req_bytes = (max_elem_off + 1) * int(t.element_size())
    phys_bytes = int(t.untyped_storage().nbytes())
    if req_bytes > phys_bytes:
        raise ValueError(f"{name}: required storage {req_bytes} B exceeds physical {phys_bytes} B")


def _record_kernel(kernel_name: str, spec_tag: str, ck: Any, dev: torch.device | None = None) -> None:
    if ck is None or torch.compiler.is_compiling() or _is_capturing(dev):
        return
    asm = getattr(ck, "asm", {}) or {}
    ptx = asm.get("ptx", "")
    if ptx:
        sha8 = hashlib.sha256(ptx.encode("utf-8", errors="ignore")).hexdigest()[:8]
        existing = _COMPILED_KERNELS.get((kernel_name, spec_tag))
        if existing is not None:
            ex_ptx = (getattr(existing, "asm", {}) or {}).get("ptx", "")
            if ex_ptx == ptx:
                return
            _COMPILED_KERNELS[(kernel_name, f"{spec_tag}_{sha8}")] = ck
            return
    _COMPILED_KERNELS[(kernel_name, spec_tag)] = ck


def _unwrap_model(model: Any) -> Any:
    m = model
    for _ in range(8):
        mod_ch = getattr(m, "module", None)
        nxt = mod_ch if isinstance(mod_ch, nn.Module) else getattr(m, "_orig_mod", None)
        if not isinstance(nxt, nn.Module):
            break
        m = nxt
    return m


def _walk_unique_modules(root: nn.Module) -> list[nn.Module]:
    out: list[nn.Module] = []
    seen: set[int] = set()
    stack: list[nn.Module] = [root]
    while stack:
        cur = stack.pop()
        cid = id(cur)
        if cid in seen:
            continue
        seen.add(cid)
        out.append(cur)
        orig = getattr(cur, "_orig_mod", None)
        children = list(cur._modules.values())
        if isinstance(orig, nn.Module):
            children.append(orig)
        for ch in reversed(children):
            if isinstance(ch, nn.Module):
                stack.append(ch)
    return out


# =============================================================================
# Section 1 (`Opt B1`): Generalized `sm_103a` Tensor-Core 2D FFT-Conv (`N=64, 128`, even `GS`)
# =============================================================================

_TC_FWD_CFG_N64 = {"KB": 32, "num_warps": 8, "num_stages": 2}
_TC_DK_CFG_N64 = {"KWB": 64, "NSPLIT": 4, "num_warps": 4, "num_stages": 2}
_TC_FWD_CFG_N128 = {"KB": 32, "num_warps": 4, "num_stages": 2}
_TC_DK_CFG_N128 = {"KWB": 64, "NSPLIT": 4, "num_warps": 8, "num_stages": 3}

_DFT_MATS_CACHE: dict[tuple[str, int, int], tuple[dict[str, torch.Tensor], int]] = {}
_DT_CODE: dict[torch.dtype, int] = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}
_CODE_DT: dict[int, torch.dtype] = {v: k for k, v in _DT_CODE.items()}


def dft_mats_f64(n_fft: int) -> dict[str, torch.Tensor]:
    """Unitary float64 DFT matrix bundle for `n_fft in (64, 128)` (`hw = n_fft // 2`)."""
    n = int(n_fft)
    if n not in (64, 128):
        raise ValueError(f"Unsupported n_fft={n}; expected 64 or 128")
    hw = n // 2
    s = 1.0 / math.sqrt(float(n))
    sp = torch.arange(hw, dtype=torch.float64)
    fr = torch.arange(n, dtype=torch.float64)
    th = 2.0 * math.pi * sp[:, None] * fr[None, :] / float(n)
    c = torch.cos(th) * s
    si = torch.sin(th) * s
    b1 = torch.cat([c, si], dim=0)                              # [n (ab, w), n kw]
    s2 = torch.zeros((2, hw, n, 2), dtype=torch.float64)        # [ri_in, h, kh, ri_out]
    s2[0, :, :, 0], s2[1, :, :, 0], s2[0, :, :, 1], s2[1, :, :, 1] = c, si, -si, c
    t2 = torch.zeros((n, 2, hw, 2), dtype=torch.float64)        # [kh, ri_in, h, ri_out]
    t2[:, 0, :, 0], t2[:, 0, :, 1], t2[:, 1, :, 0], t2[:, 1, :, 1] = c.t(), si.t(), -si.t(), c.t()
    c1 = torch.cat([c.t(), si.t()], dim=1)                      # [n kw, n (ab, w)]
    c2 = torch.cat([-si.t(), c.t()], dim=1)
    return {
        "b1": b1,
        "b1t": b1.t(),
        "s2": s2.reshape(2 * hw, 2 * n),
        "ct": c.t(),
        "sit": si.t(),
        "t2": t2.reshape(2 * n, 2 * hw),
        "c1t": c1.t(),
        "c2t": c2.t(),
    }


def get_dft_mats(device: torch.device, n_fft: int) -> dict[str, torch.Tensor]:
    dev_t, dev_i = _canonical_dev_key(device)
    key = (dev_t, dev_i, int(n_fft))
    ent = _DFT_MATS_CACHE.get(key)
    if ent is not None:
        mats, alloc_sid = ent
        _maybe_record_stream(list(mats.values()), device, alloc_sid)
        return mats
    with torch.inference_mode(False), torch.no_grad():
        target_dev = torch.device(dev_t, dev_i) if (dev_t == "cuda" and dev_i >= 0) else device
        mats = {k: _align16_contig(v.to(device=target_dev, dtype=torch.float16)) for k, v in dft_mats_f64(n_fft).items()}
    sid = int(torch.cuda.current_stream(target_dev).cuda_stream) if target_dev.type == "cuda" else 0
    if not torch.compiler.is_compiling() and not _is_capturing(target_dev):
        _DFT_MATS_CACHE[key] = (mats, sid)
    return mats


def _circ_index(kh: int, kw: int, crop_h: int, crop_w: int, n_fft: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        (torch.arange(int(kh), device=dev) - int(crop_h)) % int(n_fft),
        (torch.arange(int(kw), device=dev) - int(crop_w)) % int(n_fft),
    )


def _validate_tc_fft_kernel_support(kh: int, kw: int, crop_h: int, crop_w: int, n_fft: int) -> None:
    """Enforce non-wrapping linear 2D FFT convolution support (`#3262 P2-5`, `#3264 P1-9`)."""
    n = int(n_fft)
    if n not in (64, 128):
        raise ValueError(f"Unsupported n_fft={n}; expected 64 or 128")
    hw = n // 2
    khi, kwi, chi, cwi = int(kh), int(kw), int(crop_h), int(crop_w)
    if not (0 <= chi < khi <= n and 0 <= cwi < kwi <= n):
        raise ValueError(
            f"Invalid TC-FFT kernel/crop bounds: kh={khi}, kw={kwi}, crop_h={chi}, crop_w={cwi}, n_fft={n}"
        )
    if (hw + chi > n) or (hw + khi - 1 - chi > n) or (hw + cwi > n) or (hw + kwi - 1 - cwi > n):
        raise ValueError(
            f"TC-FFT circular wrap rejected for hw={hw}, kh={khi}, kw={kwi}, crop=({chi}, {cwi}), n_fft={n}"
        )


def build_kf_hat_general(kern_hw: torch.Tensor, crop_h: int, crop_w: int, n_fft: int) -> tuple[torch.Tensor, torch.Tensor]:
    """`kern_hw [1, C_k, KH, KW]` -> `(kfh FP16 [C_k, 2, N, N], sg FP32 [C_k])`."""
    if not isinstance(kern_hw, torch.Tensor) or kern_hw.ndim != 4 or int(kern_hw.shape[0]) != 1:
        raise ValueError(f"build_kf_hat_general expects [1, C_k, KH, KW], got {getattr(kern_hw, 'shape', None)}")
    if kern_hw.dtype not in _DT_CODE:
        raise TypeError(f"build_kf_hat_general expects bf16/fp16/fp32 kern_hw, got {kern_hw.dtype}")
    _check_storage_extent(kern_hw, "kern_hw")
    n = int(n_fft)
    _, ck, kh, kw = kern_hw.shape
    if int(ck) <= 0 or int(ck) > 65535:
        raise ValueError(f"build_kf_hat_general requires 1 <= C_k <= 65535, got {int(ck)}")
    _validate_tc_fft_kernel_support(int(kh), int(kw), int(crop_h), int(crop_w), n)
    kern_hw = _clean_special_tensor(kern_hw)
    uh, uw = _circ_index(int(kh), int(kw), int(crop_h), int(crop_w), n, kern_hw.device)
    k_circ = torch.zeros((int(ck), n, n), device=kern_hw.device, dtype=torch.float32)
    k_circ[:, uh[:, None], uw[None, :]] = kern_hw[0].float()
    kf = torch.fft.fft2(k_circ)
    kri = torch.stack([kf.real, kf.imag], dim=1)
    sg = kri.abs().amax(dim=(1, 2, 3)).clamp_min(1e-30)
    kfh = _align16_contig((kri / sg[:, None, None, None]).to(torch.float16))
    return kfh, _align16_contig(sg)


if _HAS_TRITON:

    # Smaller Python literals promote Triton's log2 and dK accumulator to FP64.
    _FFT_FP32_TINY = tl.constexpr(2.0 ** -126)

    @triton.jit
    def _g29_tc_conv_n64_kernel(
        in_ptr,
        out_ptr,
        aux_ptr,
        dsc_ptr,
        kf_ptr,
        sg_ptr,
        sc_ptr,
        b1t_ptr,
        s2_ptr,
        t2_ptr,
        c1t_ptr,
        c2t_ptr,
        C,
        GS,
        HAS_SC: tl.constexpr,
        CONJ: tl.constexpr,
        DSC: tl.constexpr,
        KB: tl.constexpr,
    ):
        """`H=W=32, N_FFT=64` Tensor-Core DFT-as-GEMM conv (`1` channel pair per CTA, `0` atomics, `0` `div64`)."""
        pid = tl.program_id(0)
        half_c = C // 2
        bt = pid // half_c
        c0 = (pid % half_c) * 2
        grp = c0 // GS
        base = (bt.to(tl.int64) * C + c0) * 1024

        r32 = tl.arange(0, 32)
        r64 = tl.arange(0, 64)
        r2kb = tl.arange(0, 2 * KB)
        rkb = tl.arange(0, KB)
        m64 = r64[:, None] * 64 + r64[None, :]
        ab = r64 // 32
        ri = r64 // 32
        chan = ab[:, None] ^ ri[None, :]
        roff = chan * 1024 + (r64 % 32)[None, :] * 32 + (r64 % 32)[:, None]
        rv = tl.load(in_ptr + base + roff).to(tl.float32)

        av = tl.abs(rv)
        am_a = tl.max(tl.where(chan == 0, av, 0.0))
        am_b = tl.max(tl.where(chan == 1, av, 0.0))
        e_a = tl.ceil(tl.log2(tl.maximum(am_a, _FFT_FP32_TINY)))
        e_b = tl.ceil(tl.log2(tl.maximum(am_b, _FFT_FP32_TINY)))
        ps_a = tl.where(am_a > 0.0, tl.exp2(-e_a), 0.0)
        ps_b = tl.where(am_b > 0.0, tl.exp2(-e_b), 0.0)
        inv_a = tl.where(am_a > 0.0, tl.exp2(e_a), 0.0)
        inv_b = tl.where(am_b > 0.0, tl.exp2(e_b), 0.0)
        rv = tl.where((ab[:, None] & ri[None, :]) == 1, -rv, rv) * tl.where(chan == 0, ps_a, ps_b)
        wcat = tl.dot(tl.load(b1t_ptr + m64), rv.to(tl.float16)).to(tl.float16)     # [64 kw, 64 (ri, h)]

        qcat = tl.zeros((64, 64), dtype=tl.float32)                                  # [64 kw, 64 (h, ri)]
        kbase = grp.to(tl.int64) * 8192
        for kb0 in tl.range(0, 64, KB):
            s2b = tl.load(s2_ptr + r64[:, None] * 128 + (2 * kb0 + r2kb)[None, :])   # [64, 2*KB]
            o_r, o_i = tl.split(tl.reshape(tl.dot(wcat, s2b), (64, KB, 2)))
            k_off = (kb0 + rkb)[None, :] * 64 + r64[:, None]
            k_r = tl.load(kf_ptr + kbase + k_off).to(tl.float32)
            k_i = tl.load(kf_ptr + kbase + 4096 + k_off).to(tl.float32)
            if CONJ:
                k_i = -k_i
            pcat = tl.reshape(tl.join(o_r * k_r - o_i * k_i, o_r * k_i + o_i * k_r), (64, 2 * KB)).to(tl.float16)
            t2b = tl.load(t2_ptr + (2 * kb0 + r2kb)[:, None] * 64 + r64[None, :])    # [2*KB, 64]
            qcat = tl.dot(pcat, t2b, qcat)

        q_r, q_i = tl.split(tl.reshape(qcat, (64, 32, 2)))
        ypt = tl.dot(tl.load(c1t_ptr + m64), q_r.to(tl.float16))
        ypt = tl.dot(tl.load(c2t_ptr + m64), q_i.to(tl.float16), ypt)                # [64 (ab, w), 32 h]
        ypt = ypt * (tl.load(sg_ptr + grp) * tl.where(ab == 1, inv_b, inv_a))[:, None]
        yoff = base + (ab * 1024 + (r64 % 32))[:, None] + r32[None, :] * 32
        if HAS_SC or DSC:
            xin = tl.load(in_ptr + yoff).to(tl.float32)
        if HAS_SC:
            sc = tl.load(sc_ptr + c0 + ab).to(tl.float32)
            ypt = ypt + xin * sc[:, None]
        if DSC:
            prod = tl.sum(xin * tl.load(aux_ptr + yoff).to(tl.float32), axis=1)
            part = tl.sum(tl.reshape(prod, (2, 32)), axis=1)
            tl.store(dsc_ptr + (bt.to(tl.int64) * C + c0) + tl.arange(0, 2), part)
        tl.store(out_ptr + yoff, ypt.to(out_ptr.dtype.element_ty))

    @triton.jit
    def _g29_tc_dk_n64_kernel(
        x_ptr,
        g_ptr,
        acc_ptr,
        b1_ptr,
        ct_ptr,
        sit_ptr,
        C,
        GS,
        CK,
        BT,
        BTS,
        KWB: tl.constexpr,
    ):
        """`H=W=32, N_FFT=64` zero-atomic Tensor-Core spectral `dK` correlation kernel."""
        jb = tl.program_id(0)
        grp = tl.program_id(1)
        sp = tl.program_id(2)
        npair = GS // 2

        r32 = tl.arange(0, 32)
        r64 = tl.arange(0, 64)
        rkw = tl.arange(0, KWB)
        o32 = r32[:, None] * 32 + r32[None, :]
        boff = r32[:, None] * 64 + (jb * KWB + rkw)[None, :]
        c_b = tl.load(b1_ptr + boff)
        si_b = tl.load(b1_ptr + 32 * 64 + boff)
        nsi_b = -si_b
        toff = r64[:, None] * 32 + r32[None, :]
        ct = tl.load(ct_ptr + toff)
        sit = tl.load(sit_ptr + toff)
        nsit = -sit

        acc_r = tl.zeros((64, KWB), dtype=tl.float32)
        acc_i = tl.zeros((64, KWB), dtype=tl.float32)
        for it in tl.range(0, BTS * npair):
            bt = sp * BTS + it // npair
            c0 = grp * GS + 2 * (it % npair)
            ok = bt < BT
            base = (bt.to(tl.int64) * C + c0) * 1024
            xa = tl.load(x_ptr + base + o32, mask=ok, other=0.0).to(tl.float32)
            xb = tl.load(x_ptr + base + 1024 + o32, mask=ok, other=0.0).to(tl.float32)
            ga = tl.load(g_ptr + base + o32, mask=ok, other=0.0).to(tl.float32)
            gb = tl.load(g_ptr + base + 1024 + o32, mask=ok, other=0.0).to(tl.float32)

            am_xa = tl.max(tl.abs(xa))
            am_xb = tl.max(tl.abs(xb))
            am_ga = tl.max(tl.abs(ga))
            am_gb = tl.max(tl.abs(gb))
            act_a = (am_xa > 0.0) & (am_ga > 0.0)
            act_b = (am_xb > 0.0) & (am_gb > 0.0)
            e_xa = tl.ceil(tl.log2(tl.maximum(am_xa, _FFT_FP32_TINY)))
            e_ga = tl.ceil(tl.log2(tl.maximum(am_ga, _FFT_FP32_TINY)))
            e_xb = tl.ceil(tl.log2(tl.maximum(am_xb, _FFT_FP32_TINY)))
            e_gb = tl.ceil(tl.log2(tl.maximum(am_gb, _FFT_FP32_TINY)))
            d_a = tl.floor((e_xa - e_ga) * 0.5)
            d_b = tl.floor((e_xb - e_gb) * 0.5)
            e_tx = tl.maximum(tl.where(act_a, e_xa - d_a, -1e30), tl.where(act_b, e_xb - d_b, -1e30))
            e_tg = tl.maximum(tl.where(act_a, e_ga + d_a, -1e30), tl.where(act_b, e_gb + d_b, -1e30))
            any_act = act_a | act_b
            e_tx = tl.where(any_act, e_tx, 0.0)
            e_tg = tl.where(any_act, e_tg, 0.0)
            s_xa = tl.where(act_a, tl.exp2(-(d_a + e_tx)), 0.0)
            s_ga = tl.where(act_a, tl.exp2(d_a - e_tg), 0.0)
            s_xb = tl.where(act_b, tl.exp2(-(d_b + e_tx)), 0.0)
            s_gb = tl.where(act_b, tl.exp2(d_b - e_tg), 0.0)

            a16 = tl.reshape(tl.permute(tl.join((xa * s_xa).to(tl.float16), (ga * s_ga).to(tl.float16)), (2, 0, 1)), (64, 32))
            b16 = tl.reshape(tl.permute(tl.join((xb * s_xb).to(tl.float16), (gb * s_gb).to(tl.float16)), (2, 0, 1)), (64, 32))
            wr = tl.dot(a16, c_b)
            wr = tl.dot(b16, si_b, wr)
            wi = tl.dot(b16, c_b)
            wi = tl.dot(a16, nsi_b, wi)
            wr2 = tl.reshape(tl.permute(tl.reshape(wr.to(tl.float16), (2, 32, KWB)), (1, 2, 0)), (32, 2 * KWB))
            wi2 = tl.reshape(tl.permute(tl.reshape(wi.to(tl.float16), (2, 32, KWB)), (1, 2, 0)), (32, 2 * KWB))
            o_r = tl.dot(ct, wr2)
            o_r = tl.dot(sit, wi2, o_r)
            o_i = tl.dot(ct, wi2)
            o_i = tl.dot(nsit, wr2, o_i)
            x_r, g_r = tl.split(tl.reshape(o_r, (64, KWB, 2)))
            x_i, g_i = tl.split(tl.reshape(o_i, (64, KWB, 2)))
            inv = tl.where(any_act, tl.exp2(e_tx + e_tg), 0.0)
            acc_r += (g_r * x_r + g_i * x_i) * inv
            acc_i += (g_i * x_r - g_r * x_i) * inv

        obase = (sp.to(tl.int64) * CK + grp) * 8192
        ooff = r64[:, None] * 64 + (jb * KWB + rkw)[None, :]
        tl.store(acc_ptr + obase + ooff, acc_r)
        tl.store(acc_ptr + obase + 4096 + ooff, acc_i)

    @triton.jit
    def _g29_tc_conv_n128_kernel(
        in_ptr,
        out_ptr,
        aux_ptr,
        dsc_ptr,
        kf_ptr,
        sg_ptr,
        sc_ptr,
        b1t_ptr,
        s2_ptr,
        t2_ptr,
        c1t_ptr,
        c2t_ptr,
        C,
        GS,
        HAS_SC: tl.constexpr,
        CONJ: tl.constexpr,
        DSC: tl.constexpr,
        KB: tl.constexpr,
    ):
        """`H=W=64, N_FFT=128` Tensor-Core DFT-as-GEMM conv (`1` channel pair per CTA, `0` atomics, `0` `div64`)."""
        pid = tl.program_id(0)
        half_c = C // 2
        bt = pid // half_c
        c0 = (pid % half_c) * 2
        grp = c0 // GS
        base = (bt.to(tl.int64) * C + c0) * 4096

        r64 = tl.arange(0, 64)
        r128 = tl.arange(0, 128)
        r2kb = tl.arange(0, 2 * KB)
        rkb = tl.arange(0, KB)
        m128 = r128[:, None] * 128 + r128[None, :]
        ab = r128 // 64
        ri = r128 // 64
        chan = ab[:, None] ^ ri[None, :]
        roff = chan * 4096 + (r128 % 64)[None, :] * 64 + (r128 % 64)[:, None]
        rv = tl.load(in_ptr + base + roff).to(tl.float32)

        av = tl.abs(rv)
        am_a = tl.max(tl.where(chan == 0, av, 0.0))
        am_b = tl.max(tl.where(chan == 1, av, 0.0))
        e_a = tl.ceil(tl.log2(tl.maximum(am_a, _FFT_FP32_TINY)))
        e_b = tl.ceil(tl.log2(tl.maximum(am_b, _FFT_FP32_TINY)))
        ps_a = tl.where(am_a > 0.0, tl.exp2(-e_a), 0.0)
        ps_b = tl.where(am_b > 0.0, tl.exp2(-e_b), 0.0)
        inv_a = tl.where(am_a > 0.0, tl.exp2(e_a), 0.0)
        inv_b = tl.where(am_b > 0.0, tl.exp2(e_b), 0.0)
        rv = tl.where((ab[:, None] & ri[None, :]) == 1, -rv, rv) * tl.where(chan == 0, ps_a, ps_b)
        wcat = tl.dot(tl.load(b1t_ptr + m128), rv.to(tl.float16)).to(tl.float16)

        qcat = tl.zeros((128, 128), dtype=tl.float32)
        kbase = grp.to(tl.int64) * 32768
        for kb0 in tl.range(0, 128, KB):
            s2b = tl.load(s2_ptr + r128[:, None] * 256 + (2 * kb0 + r2kb)[None, :])
            o_r, o_i = tl.split(tl.reshape(tl.dot(wcat, s2b), (128, KB, 2)))
            k_off = (kb0 + rkb)[None, :] * 128 + r128[:, None]
            k_r = tl.load(kf_ptr + kbase + k_off).to(tl.float32)
            k_i = tl.load(kf_ptr + kbase + 16384 + k_off).to(tl.float32)
            if CONJ:
                k_i = -k_i
            pcat = tl.reshape(tl.join(o_r * k_r - o_i * k_i, o_r * k_i + o_i * k_r), (128, 2 * KB)).to(tl.float16)
            t2b = tl.load(t2_ptr + (2 * kb0 + r2kb)[:, None] * 128 + r128[None, :])
            qcat = tl.dot(pcat, t2b, qcat)

        q_r, q_i = tl.split(tl.reshape(qcat, (128, 64, 2)))
        ypt = tl.dot(tl.load(c1t_ptr + m128), q_r.to(tl.float16))
        ypt = tl.dot(tl.load(c2t_ptr + m128), q_i.to(tl.float16), ypt)
        ypt = ypt * (tl.load(sg_ptr + grp) * tl.where(ab == 1, inv_b, inv_a))[:, None]
        yoff = base + (ab * 4096 + (r128 % 64))[:, None] + r64[None, :] * 64
        if HAS_SC or DSC:
            xin = tl.load(in_ptr + yoff).to(tl.float32)
        if HAS_SC:
            sc = tl.load(sc_ptr + c0 + ab).to(tl.float32)
            ypt = ypt + xin * sc[:, None]
        if DSC:
            prod = tl.sum(xin * tl.load(aux_ptr + yoff).to(tl.float32), axis=1)
            part = tl.sum(tl.reshape(prod, (2, 64)), axis=1)
            tl.store(dsc_ptr + (bt.to(tl.int64) * C + c0) + tl.arange(0, 2), part)
        tl.store(out_ptr + yoff, ypt.to(out_ptr.dtype.element_ty))

    @triton.jit
    def _g29_tc_dk_n128_kernel(
        x_ptr,
        g_ptr,
        acc_ptr,
        b1_ptr,
        ct_ptr,
        sit_ptr,
        C,
        GS,
        CK,
        BT,
        BTS,
        KWB: tl.constexpr,
    ):
        """`H=W=64, N_FFT=128` zero-atomic Tensor-Core spectral `dK` correlation kernel."""
        jb = tl.program_id(0)
        grp = tl.program_id(1)
        sp = tl.program_id(2)
        npair = GS // 2

        r64 = tl.arange(0, 64)
        r128 = tl.arange(0, 128)
        rkw = tl.arange(0, KWB)
        o64 = r64[:, None] * 64 + r64[None, :]
        boff = r64[:, None] * 128 + (jb * KWB + rkw)[None, :]
        c_b = tl.load(b1_ptr + boff)
        si_b = tl.load(b1_ptr + 64 * 128 + boff)
        nsi_b = -si_b
        toff = r128[:, None] * 64 + r64[None, :]
        ct = tl.load(ct_ptr + toff)
        sit = tl.load(sit_ptr + toff)
        nsit = -sit

        acc_r = tl.zeros((128, KWB), dtype=tl.float32)
        acc_i = tl.zeros((128, KWB), dtype=tl.float32)
        for it in tl.range(0, BTS * npair):
            bt = sp * BTS + it // npair
            c0 = grp * GS + 2 * (it % npair)
            ok = bt < BT
            base = (bt.to(tl.int64) * C + c0) * 4096
            xa = tl.load(x_ptr + base + o64, mask=ok, other=0.0).to(tl.float32)
            xb = tl.load(x_ptr + base + 4096 + o64, mask=ok, other=0.0).to(tl.float32)
            ga = tl.load(g_ptr + base + o64, mask=ok, other=0.0).to(tl.float32)
            gb = tl.load(g_ptr + base + 4096 + o64, mask=ok, other=0.0).to(tl.float32)

            am_xa = tl.max(tl.abs(xa))
            am_xb = tl.max(tl.abs(xb))
            am_ga = tl.max(tl.abs(ga))
            am_gb = tl.max(tl.abs(gb))
            act_a = (am_xa > 0.0) & (am_ga > 0.0)
            act_b = (am_xb > 0.0) & (am_gb > 0.0)
            e_xa = tl.ceil(tl.log2(tl.maximum(am_xa, _FFT_FP32_TINY)))
            e_ga = tl.ceil(tl.log2(tl.maximum(am_ga, _FFT_FP32_TINY)))
            e_xb = tl.ceil(tl.log2(tl.maximum(am_xb, _FFT_FP32_TINY)))
            e_gb = tl.ceil(tl.log2(tl.maximum(am_gb, _FFT_FP32_TINY)))
            d_a = tl.floor((e_xa - e_ga) * 0.5)
            d_b = tl.floor((e_xb - e_gb) * 0.5)
            e_tx = tl.maximum(tl.where(act_a, e_xa - d_a, -1e30), tl.where(act_b, e_xb - d_b, -1e30))
            e_tg = tl.maximum(tl.where(act_a, e_ga + d_a, -1e30), tl.where(act_b, e_gb + d_b, -1e30))
            any_act = act_a | act_b
            e_tx = tl.where(any_act, e_tx, 0.0)
            e_tg = tl.where(any_act, e_tg, 0.0)
            s_xa = tl.where(act_a, tl.exp2(-(d_a + e_tx)), 0.0)
            s_ga = tl.where(act_a, tl.exp2(d_a - e_tg), 0.0)
            s_xb = tl.where(act_b, tl.exp2(-(d_b + e_tx)), 0.0)
            s_gb = tl.where(act_b, tl.exp2(d_b - e_tg), 0.0)

            a16 = tl.reshape(tl.permute(tl.join((xa * s_xa).to(tl.float16), (ga * s_ga).to(tl.float16)), (2, 0, 1)), (128, 64))
            b16 = tl.reshape(tl.permute(tl.join((xb * s_xb).to(tl.float16), (gb * s_gb).to(tl.float16)), (2, 0, 1)), (128, 64))
            wr = tl.dot(a16, c_b)
            wr = tl.dot(b16, si_b, wr)
            wi = tl.dot(b16, c_b)
            wi = tl.dot(a16, nsi_b, wi)
            wr2 = tl.reshape(tl.permute(tl.reshape(wr.to(tl.float16), (2, 64, KWB)), (1, 2, 0)), (64, 2 * KWB))
            wi2 = tl.reshape(tl.permute(tl.reshape(wi.to(tl.float16), (2, 64, KWB)), (1, 2, 0)), (64, 2 * KWB))
            o_r = tl.dot(ct, wr2)
            o_r = tl.dot(sit, wi2, o_r)
            o_i = tl.dot(ct, wi2)
            o_i = tl.dot(nsit, wr2, o_i)
            x_r, g_r = tl.split(tl.reshape(o_r, (128, KWB, 2)))
            x_i, g_i = tl.split(tl.reshape(o_i, (128, KWB, 2)))
            inv = tl.where(any_act, tl.exp2(e_tx + e_tg), 0.0)
            acc_r += (g_r * x_r + g_i * x_i) * inv
            acc_i += (g_i * x_r - g_r * x_i) * inv

        obase = (sp.to(tl.int64) * CK + grp) * 32768
        ooff = r128[:, None] * 128 + (jb * KWB + rkw)[None, :]
        tl.store(acc_ptr + obase + ooff, acc_r)
        tl.store(acc_ptr + obase + 16384 + ooff, acc_i)


def _validate_tc_fft_meta(
    x: torch.Tensor,
    ck: int,
    shortcut: torch.Tensor,
    n_fft: int,
) -> tuple[int, int, int, int, int]:
    if x.ndim != 5:
        raise ValueError(f"g29::hyena_tc_fft expects 5D [B, T, C, H, W], got shape={tuple(x.shape)}")
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"g29::hyena_tc_fft expects bf16/fp16/fp32 x, got {x.dtype}")
    if shortcut.dtype not in _DT_CODE:
        raise ValueError(f"g29::hyena_tc_fft expects bf16/fp16/fp32 shortcut, got {shortcut.dtype}")
    n = int(n_fft)
    if n not in (64, 128):
        raise ValueError(f"g29::hyena_tc_fft expects n_fft in (64, 128), got {n}")
    hw = n // 2
    B, T, C, H, W = (int(d) for d in x.shape)
    if B < 0 or T < 0:
        raise ValueError(f"g29::hyena_tc_fft invalid B={B}, T={T}")
    if (H, W) != (hw, hw):
        raise ValueError(f"g29::hyena_tc_fft expects H=W={hw} for n_fft={n}, got ({H}, {W})")
    if ck <= 0 or ck > 65535 or C <= 0 or C % ck != 0 or (C // ck) % 2 != 0:
        raise ValueError(f"g29::hyena_tc_fft requires 1 <= C_k <= 65535 and even group size C // C_k >= 2, got C={C}, C_k={ck}")
    if B * T * (C // 2) > (2**31 - 1):
        raise ValueError(f"g29::hyena_tc_fft grid overflow: B*T*C//2={B * T * (C // 2)} > 2^31-1")
    if shortcut.device != x.device:
        raise ValueError(f"g29::hyena_tc_fft shortcut device {shortcut.device} != x device {x.device}")
    if int(shortcut.numel()) not in (0, C):
        raise ValueError(f"g29::hyena_tc_fft expects shortcut.numel() in {{0, {C}}}, got {int(shortcut.numel())}")
    _check_storage_extent(x, "x")
    _check_storage_extent(shortcut, "shortcut")
    return B, T, C, C // ck, hw


def _can_run_tc_fft_triton(x: torch.Tensor, n_fft: int) -> bool:
    if (not _HAS_TRITON) or (not x.is_cuda) or x.dtype not in (torch.bfloat16, torch.float16):
        return False
    cap = _device_capability(x.device)
    if cap[0] != 10:
        return False
    min_smem = MIN_OPTIN_SMEM_N128 if int(n_fft) == 128 else MIN_OPTIN_SMEM_N64
    return _device_optin_smem(x.device) >= min_smem


def _tc_fft_ref_fwd(
    x: torch.Tensor,
    kfh: torch.Tensor,
    sg: torch.Tensor,
    shortcut: torch.Tensor,
    n_fft: int,
    *,
    conj: bool = False,
) -> torch.Tensor:
    """Exact FP32 `torch.fft` reference matching unitary `kfh * sg` spectrum."""
    x = _clean_special_tensor(x)
    kfh = _clean_special_tensor(kfh)
    sg = _clean_special_tensor(sg)
    shortcut = _clean_special_tensor(shortcut)
    B, T, C, H, W = x.shape
    ck = int(kfh.shape[0])
    if B == 0 or T == 0 or C == 0:
        return torch.empty(x.shape, device=x.device, dtype=x.dtype)
    gs = C // ck
    n = int(n_fft)
    kf_c = torch.complex(kfh[:, 0].float(), (-kfh[:, 1].float() if conj else kfh[:, 1].float())) * sg.float()[:, None, None]
    kf_exp = kf_c.repeat_interleave(gs, dim=0)                               # [C, N, N]
    xf = torch.zeros((B, T, C, n, n), device=x.device, dtype=torch.float32)
    xf[:, :, :, :H, :W] = x.float()
    yf = torch.fft.ifft2(torch.fft.fft2(xf, dim=(-2, -1)) * kf_exp[None, None], dim=(-2, -1)).real[:, :, :, :H, :W]
    if shortcut.numel() > 0:
        yf = yf + x.float() * shortcut.float().reshape(1, 1, C, 1, 1)
    return yf.to(dtype=x.dtype).contiguous()


def _tc_conv_launch(
    inp: torch.Tensor,
    kfh: torch.Tensor,
    sg: torch.Tensor,
    shortcut: torch.Tensor,
    n_fft: int,
    *,
    conj: bool,
    aux: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    n = int(n_fft)
    ck = int(kfh.shape[0])
    B, T, C, gs, _hw = _validate_tc_fft_meta(inp, ck, shortcut, n)
    if B == 0 or T == 0:
        dsc_z = torch.empty((0, C), device=inp.device, dtype=torch.float32) if aux is not None else None
        return torch.empty(inp.shape, device=inp.device, dtype=inp.dtype), dsc_z
    if not _can_run_tc_fft_triton(inp, n):
        y_ref = _tc_fft_ref_fwd(inp, kfh, sg, shortcut, n, conj=conj)
        dsc_ref = None
        if aux is not None:
            inp_c = _clean_special_tensor(inp).float()
            aux_c = _clean_special_tensor(aux).float()
            dsc_ref = (inp_c * aux_c).sum(dim=(-2, -1)).reshape(B * T, C)
        return y_ref, dsc_ref

    inp_a = _align16_contig(inp)
    kfh_a = _align16_contig(kfh)
    sg_a = _align16_contig(sg)
    aux_a = _align16_contig(aux) if aux is not None else None
    has_sc = int(shortcut.numel()) > 0
    sc_a = _align16_contig(shortcut.reshape(-1)) if has_sc else sg_a
    out = torch.empty(inp_a.shape, device=inp_a.device, dtype=inp_a.dtype)
    dsc = torch.empty((B * T, C), device=inp_a.device, dtype=torch.float32) if aux_a is not None else None
    mats = get_dft_mats(inp_a.device, n)
    cfg = _TC_FWD_CFG_N128 if n == 128 else _TC_FWD_CFG_N64
    kern = _g29_tc_conv_n128_kernel if n == 128 else _g29_tc_conv_n64_kernel
    kname = "_g29_tc_conv_n128_kernel" if n == 128 else "_g29_tc_conv_n64_kernel"
    with torch.cuda.device(inp_a.device):
        ck_tr = kern[(B * T * C // 2,)](
            inp_a,
            out,
            aux_a if aux_a is not None else inp_a,
            dsc if dsc is not None else sg_a,
            kfh_a,
            sg_a,
            sc_a,
            mats["b1t"],
            mats["s2"],
            mats["t2"],
            mats["c1t"],
            mats["c2t"],
            C,
            gs,
            HAS_SC=has_sc,
            CONJ=bool(conj),
            DSC=(aux_a is not None),
            KB=int(cfg["KB"]),
            num_warps=int(cfg["num_warps"]),
            num_stages=int(cfg["num_stages"]),
        )
    _record_kernel(kname, f"dt{inp_a.dtype}_gs{gs}_sc{int(has_sc)}_cj{int(conj)}_dsc{int(aux_a is not None)}", ck_tr, inp_a.device)
    return out, dsc


def _tc_dk_launch(x: torch.Tensor, dy: torch.Tensor, ck: int, n_fft: int) -> torch.Tensor:
    n = int(n_fft)
    B, T, C, gs, hw = _validate_tc_fft_meta(x, ck, torch.empty((0,), device=x.device, dtype=x.dtype), n)
    if B == 0 or T == 0:
        return torch.zeros((ck, n, n), device=x.device, dtype=torch.complex64)
    if not _can_run_tc_fft_triton(x, n):
        xc = _clean_special_tensor(x).float()
        gc = _clean_special_tensor(dy).float()
        xp = torch.zeros((B, T, C, n, n), device=x.device, dtype=torch.float32)
        gp = torch.zeros((B, T, C, n, n), device=x.device, dtype=torch.float32)
        xp[:, :, :, :hw, :hw] = xc
        gp[:, :, :, :hw, :hw] = gc
        Xf = torch.fft.fft2(xp, dim=(-2, -1)) / float(n)
        Gf = torch.fft.fft2(gp, dim=(-2, -1)) / float(n)
        prod = (Gf * torch.conj_physical(Xf)).view(B, T, ck, gs, n, n).sum(dim=(0, 1, 3))
        return prod.to(torch.complex64)

    xa = _align16_contig(x)
    ga = _align16_contig(dy, dtype=xa.dtype)
    bt = B * T
    cfg = _TC_DK_CFG_N128 if n == 128 else _TC_DK_CFG_N64
    nsplit = max(1, min(int(cfg["NSPLIT"]), bt))
    bts = _ceil_div(bt, nsplit)
    mats = get_dft_mats(xa.device, n)
    acc = torch.empty((nsplit, ck, 2, n, n), device=xa.device, dtype=torch.float32)
    kern = _g29_tc_dk_n128_kernel if n == 128 else _g29_tc_dk_n64_kernel
    kname = "_g29_tc_dk_n128_kernel" if n == 128 else "_g29_tc_dk_n64_kernel"
    kwb = int(cfg["KWB"])
    with torch.cuda.device(xa.device):
        ck_tr = kern[(n // kwb, ck, nsplit)](
            xa,
            ga,
            acc,
            mats["b1"],
            mats["ct"],
            mats["sit"],
            C,
            gs,
            ck,
            bt,
            bts,
            KWB=kwb,
            num_warps=int(cfg["num_warps"]),
            num_stages=int(cfg["num_stages"]),
        )
    _record_kernel(kname, f"dt{xa.dtype}_gs{gs}_kwb{kwb}_bt{bt}_bts{bts}", ck_tr, xa.device)
    a = acc.sum(dim=0)
    return torch.complex(a[:, 0], a[:, 1])


def _validate_tc_fft_fwd_inputs(
    x: torch.Tensor,
    kern_hw: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
    n_fft: int,
) -> tuple[int, int]:
    n = int(n_fft)
    if kern_hw.ndim != 4 or int(kern_hw.shape[0]) != 1:
        raise ValueError(f"g29::hyena_tc_fft_fwd expects kern_hw [1, C_k, KH, KW], got {tuple(kern_hw.shape)}")
    if kern_hw.device != x.device:
        raise ValueError(f"g29::hyena_tc_fft_fwd kern_hw device {kern_hw.device} != x device {x.device}")
    if kern_hw.dtype not in _DT_CODE:
        raise ValueError(f"g29::hyena_tc_fft_fwd unsupported kern_hw dtype {kern_hw.dtype}")
    _check_storage_extent(kern_hw, "kern_hw")
    ck, kh, kw = int(kern_hw.shape[1]), int(kern_hw.shape[2]), int(kern_hw.shape[3])
    _validate_tc_fft_meta(x, ck, shortcut, n)
    _validate_tc_fft_kernel_support(kh, kw, int(crop_h), int(crop_w), n)
    return n, ck


def _validate_tc_fft_bwd_inputs(
    x: torch.Tensor,
    dy: torch.Tensor,
    kfh: torch.Tensor,
    sg: torch.Tensor,
    shortcut: torch.Tensor,
    kh: int,
    kw: int,
    crop_h: int,
    crop_w: int,
    n_fft: int,
    k_dtype_code: int,
) -> tuple[int, int, torch.dtype]:
    n = int(n_fft)
    if int(k_dtype_code) not in _CODE_DT:
        raise ValueError(f"Invalid k_dtype_code={k_dtype_code}")
    k_dtype = _CODE_DT[int(k_dtype_code)]
    if dy.shape != x.shape or dy.device != x.device:
        raise ValueError("g29::hyena_tc_fft_bwd dy/x mismatch")
    if dy.dtype not in _DT_CODE:
        raise ValueError(f"g29::hyena_tc_fft_bwd expects bf16/fp16/fp32 dy, got {dy.dtype}")
    if kfh.ndim != 4 or int(kfh.shape[1]) != 2 or int(kfh.shape[2]) != n or int(kfh.shape[3]) != n:
        raise ValueError(f"g29::hyena_tc_fft_bwd invalid kfh shape {tuple(kfh.shape)}")
    if kfh.dtype != torch.float16:
        raise ValueError(f"g29::hyena_tc_fft_bwd requires float16 kfh, got {kfh.dtype}")
    ck = int(kfh.shape[0])
    if sg.shape != (ck,) or sg.dtype != torch.float32 or kfh.device != x.device or sg.device != x.device:
        raise ValueError("g29::hyena_tc_fft_bwd invalid sg/kfh metadata")
    _check_storage_extent(dy, "dy")
    _check_storage_extent(kfh, "kfh")
    _check_storage_extent(sg, "sg")
    _validate_tc_fft_meta(x, ck, shortcut, n)
    _validate_tc_fft_kernel_support(int(kh), int(kw), int(crop_h), int(crop_w), n)
    return n, ck, k_dtype


def _validate_tc_fft_eval_inputs(
    x: torch.Tensor,
    kfh: torch.Tensor,
    sg: torch.Tensor,
    shortcut: torch.Tensor,
    n_fft: int,
) -> tuple[int, int]:
    n = int(n_fft)
    if kfh.ndim != 4 or int(kfh.shape[1]) != 2 or int(kfh.shape[2]) != n or int(kfh.shape[3]) != n:
        raise ValueError(f"g29::hyena_tc_fft_eval_fwd invalid kfh shape {tuple(kfh.shape)}")
    if kfh.dtype != torch.float16:
        raise ValueError(f"g29::hyena_tc_fft_eval_fwd requires float16 kfh, got {kfh.dtype}")
    ck = int(kfh.shape[0])
    if sg.shape != (ck,) or sg.dtype != torch.float32 or kfh.device != x.device or sg.device != x.device:
        raise ValueError("g29::hyena_tc_fft_eval_fwd invalid sg/kfh metadata")
    _check_storage_extent(kfh, "kfh")
    _check_storage_extent(sg, "sg")
    _validate_tc_fft_meta(x, ck, shortcut, n)
    return n, ck


@torch.library.custom_op(f"{NS}::hyena_tc_fft_fwd", mutates_args=())
def g29_hyena_tc_fft_fwd_op(
    x: torch.Tensor,
    kern_hw: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
    n_fft: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, _ck = _validate_tc_fft_fwd_inputs(x, kern_hw, shortcut, crop_h, crop_w, n_fft)
    kfh, sg = build_kf_hat_general(kern_hw, int(crop_h), int(crop_w), n)
    y, _ = _tc_conv_launch(x, kfh, sg, shortcut, n, conj=False)
    _stat("tc_fft_n128_fwd" if n == 128 else "tc_fft_n64_fwd")
    return y, kfh, sg


@g29_hyena_tc_fft_fwd_op.register_fake
def _g29_hyena_tc_fft_fwd_fake(
    x: torch.Tensor,
    kern_hw: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
    n_fft: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, ck = _validate_tc_fft_fwd_inputs(x, kern_hw, shortcut, crop_h, crop_w, n_fft)
    return (
        torch.empty(x.shape, device=x.device, dtype=x.dtype),
        torch.empty((ck, 2, n, n), device=x.device, dtype=torch.float16),
        torch.empty((ck,), device=x.device, dtype=torch.float32),
    )


@torch.library.custom_op(f"{NS}::hyena_tc_fft_bwd", mutates_args=())
def g29_hyena_tc_fft_bwd_op(
    x: torch.Tensor,
    dy: torch.Tensor,
    kfh: torch.Tensor,
    sg: torch.Tensor,
    shortcut: torch.Tensor,
    kh: int,
    kw: int,
    crop_h: int,
    crop_w: int,
    n_fft: int,
    k_dtype_code: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, ck, k_dtype = _validate_tc_fft_bwd_inputs(x, dy, kfh, sg, shortcut, kh, kw, crop_h, crop_w, n_fft, k_dtype_code)
    dy_c = _clean_special_tensor(dy).to(dtype=x.dtype)
    dx, dsc_part = _tc_conv_launch(dy_c, kfh, sg, shortcut, n, conj=True, aux=x)
    dkf = _tc_dk_launch(x, dy_c, ck, n)
    dk_circ = torch.fft.ifft2(dkf * float(n * n)).real
    uh, uw = _circ_index(int(kh), int(kw), int(crop_h), int(crop_w), n, x.device)
    dk = dk_circ[:, uh[:, None], uw[None, :]].unsqueeze(0).to(dtype=k_dtype).contiguous()
    if int(shortcut.numel()) > 0 and dsc_part is not None:
        dsc = dsc_part.sum(dim=0).to(dtype=shortcut.dtype).reshape(shortcut.shape).contiguous()
    else:
        dsc = torch.empty(shortcut.shape, device=shortcut.device, dtype=shortcut.dtype)
    _stat("tc_fft_n128_bwd" if n == 128 else "tc_fft_n64_bwd")
    return dx, dk, dsc


@g29_hyena_tc_fft_bwd_op.register_fake
def _g29_hyena_tc_fft_bwd_fake(
    x: torch.Tensor,
    dy: torch.Tensor,
    kfh: torch.Tensor,
    sg: torch.Tensor,
    shortcut: torch.Tensor,
    kh: int,
    kw: int,
    crop_h: int,
    crop_w: int,
    n_fft: int,
    k_dtype_code: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _n, ck, k_dtype = _validate_tc_fft_bwd_inputs(x, dy, kfh, sg, shortcut, kh, kw, crop_h, crop_w, n_fft, k_dtype_code)
    return (
        torch.empty(x.shape, device=x.device, dtype=x.dtype),
        torch.empty((1, ck, int(kh), int(kw)), device=x.device, dtype=k_dtype),
        torch.empty(shortcut.shape, device=shortcut.device, dtype=shortcut.dtype),
    )


def _tc_fft_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    x, kern_hw, shortcut, crop_h, crop_w, n_fft = inputs
    _y, kfh, sg = output
    ctx.mark_non_differentiable(kfh, sg)
    ctx.set_materialize_grads(False)
    x_sv = x
    sc_sv = shortcut
    if (not _is_fake_or_meta(x)) and x.is_inference():
        with torch.inference_mode(False):
            x_sv = x.detach().clone()
    if (not _is_fake_or_meta(shortcut)) and shortcut.is_inference():
        with torch.inference_mode(False):
            sc_sv = shortcut.detach().clone()
    ctx.save_for_backward(x_sv, kfh, sg, sc_sv)
    ctx.meta = (
        int(kern_hw.shape[2]),
        int(kern_hw.shape[3]),
        int(crop_h),
        int(crop_w),
        int(n_fft),
        _DT_CODE[kern_hw.dtype],
    )


def _tc_fft_bwd_dispatch(ctx: Any, dy: torch.Tensor | None, _dkfh: Any, _dsg: Any) -> tuple[Any, ...]:
    if dy is None or not any(ctx.needs_input_grad[:3]):
        return (None, None, None, None, None, None)
    x, kfh, sg, shortcut = ctx.saved_tensors
    kh, kw, crop_h, crop_w, n_fft, code = ctx.meta
    dx, dk, dsc = g29_hyena_tc_fft_bwd_op(x, dy, kfh, sg, shortcut, kh, kw, crop_h, crop_w, n_fft, code)
    return (
        dx if ctx.needs_input_grad[0] else None,
        dk if ctx.needs_input_grad[1] else None,
        dsc if ctx.needs_input_grad[2] else None,
        None,
        None,
        None,
    )


g29_hyena_tc_fft_fwd_op.register_autograd(_tc_fft_bwd_dispatch, setup_context=_tc_fft_setup_ctx)


@torch.library.custom_op(f"{NS}::hyena_tc_fft_eval_fwd", mutates_args=())
def g29_hyena_tc_fft_eval_fwd_op(
    x: torch.Tensor,
    kfh: torch.Tensor,
    sg: torch.Tensor,
    shortcut: torch.Tensor,
    n_fft: int,
) -> torch.Tensor:
    n, _ck = _validate_tc_fft_eval_inputs(x, kfh, sg, shortcut, n_fft)
    y, _ = _tc_conv_launch(x, kfh, sg, shortcut, n, conj=False)
    _stat("tc_fft_n128_eval" if n == 128 else "tc_fft_n64_eval")
    return y


@g29_hyena_tc_fft_eval_fwd_op.register_fake
def _g29_hyena_tc_fft_eval_fwd_fake(
    x: torch.Tensor,
    kfh: torch.Tensor,
    sg: torch.Tensor,
    shortcut: torch.Tensor,
    n_fft: int,
) -> torch.Tensor:
    _validate_tc_fft_eval_inputs(x, kfh, sg, shortcut, n_fft)
    return torch.empty(x.shape, device=x.device, dtype=x.dtype)


_G29_AC_LIB = torch.library.Library(NS, "IMPL")


def _tc_fft_fwd_ac(x, kern_hw, shortcut, crop_h, crop_w, n_fft):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        xx = x.to(dt) if (x.is_cuda and x.dtype not in (torch.bfloat16, torch.float16)) else x
        return g29_hyena_tc_fft_fwd_op(xx, kern_hw, shortcut, crop_h, crop_w, n_fft)


def _tc_fft_bwd_ac(x, dy, kfh, sg, shortcut, kh, kw, crop_h, crop_w, n_fft, k_dtype_code):
    with torch.amp.autocast("cuda", enabled=False):
        return g29_hyena_tc_fft_bwd_op(x, dy, kfh, sg, shortcut, kh, kw, crop_h, crop_w, n_fft, k_dtype_code)


def _tc_fft_eval_ac(x, kfh, sg, shortcut, n_fft):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        xx = x.to(dt) if (x.is_cuda and x.dtype not in (torch.bfloat16, torch.float16)) else x
        return g29_hyena_tc_fft_eval_fwd_op(xx, kfh, sg, shortcut, n_fft)


_G29_AC_LIB.impl("hyena_tc_fft_fwd", _tc_fft_fwd_ac, "AutocastCUDA")
_G29_AC_LIB.impl("hyena_tc_fft_bwd", _tc_fft_bwd_ac, "AutocastCUDA")
_G29_AC_LIB.impl("hyena_tc_fft_eval_fwd", _tc_fft_eval_ac, "AutocastCUDA")


def g29_hyena_tc_conv(
    z: torch.Tensor,
    kern_hw: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
    n_fft: int,
) -> torch.Tensor:
    return g29_hyena_tc_fft_fwd_op(z, kern_hw, shortcut, int(crop_h), int(crop_w), int(n_fft))[0]


# Weakref side-table associating upstream 5-tuple `kf` tensor ->
# `(weakref.ref(kf), kf_ver, kf_ptr, kf_shape, kfh, sg, n_fft, alloc_sid, alloc_cap_id, ready_ev)`
# so `mixer._eval_filter_cache` ALWAYS holds the exact upstream 5-tuple `(kf, sc_f32, fft_size, Bk, C_k)`!
_EVAL_KF_TC_SIDE: dict[int, tuple[Any, ...]] = {}
_DEAD_EVAL_KF_IDS: collections.deque[int] = collections.deque()


def _drain_dead_eval_kf_locked() -> None:
    while _DEAD_EVAL_KF_IDS:
        try:
            kid = _DEAD_EVAL_KF_IDS.popleft()
        except IndexError:
            break
        cur = _EVAL_KF_TC_SIDE.get(kid)
        if cur is not None and cur[0]() is None:
            _EVAL_KF_TC_SIDE.pop(kid, None)


def _register_eval_kf_side(kf_orig: torch.Tensor, kfh: torch.Tensor, sg: torch.Tensor, n_fft: int) -> None:
    kid = id(kf_orig)
    ver = _safe_version(kf_orig)
    ptr = 0 if _is_fake_or_meta(kf_orig) else int(kf_orig.data_ptr())
    shp = tuple(int(d) for d in kf_orig.shape)
    ready_ev: Any = None
    if kfh.is_cuda:
        with torch.cuda.device(kfh.device):
            cur_s = torch.cuda.current_stream(kfh.device)
            sid = int(cur_s.cuda_stream)
            cap_id = _stream_capture_id(sid, device=kfh.device)
            if cap_id is None and (not torch.compiler.is_compiling()):
                ready_ev = torch.cuda.Event()
                ready_ev.record(cur_s)
    else:
        sid = 0
        cap_id = None

    def _evict(_r: Any, _kid: int = kid) -> None:
        _DEAD_EVAL_KF_IDS.append(_kid)

    with _LOCK:
        _drain_dead_eval_kf_locked()
        _EVAL_KF_TC_SIDE[kid] = (weakref.ref(kf_orig, _evict), ver, ptr, shp, kfh, sg, int(n_fft), sid, cap_id, ready_ev)


def _lookup_eval_kf_side(kf_t: torch.Tensor) -> tuple[Any, ...] | None:
    """Validate `_EVAL_KF_TC_SIDE` entry by `(identity, _version, data_ptr, shape)` (`#3262 P1-10`, `#3264 P1-13`)."""
    kid = id(kf_t)
    with _LOCK:
        _drain_dead_eval_kf_locked()
        side = _EVAL_KF_TC_SIDE.get(kid)
    if side is None or side[0]() is not kf_t:
        return None
    _, saved_ver, saved_ptr, saved_shp, kfh, sg, n_fft, alloc_sid, alloc_cap_id, ready_ev = side
    cur_ver = _safe_version(kf_t)
    cur_ptr = 0 if _is_fake_or_meta(kf_t) else int(kf_t.data_ptr())
    pinned_by_teacher = getattr(_TLS, "active_g29_teacher_v2", None) is not None
    ver_ok = (cur_ver >= 0 and cur_ver == saved_ver) or (cur_ver < 0 and saved_ver < 0 and pinned_by_teacher)
    if (not ver_ok) or (cur_ptr != saved_ptr) or (tuple(int(d) for d in kf_t.shape) != saved_shp):
        if not ver_ok and cur_ver >= 0:
            with _LOCK:
                if _EVAL_KF_TC_SIDE.get(kid) is side:
                    _EVAL_KF_TC_SIDE.pop(kid, None)
        return None
    return (kfh, sg, n_fft, alloc_sid, alloc_cap_id, ready_ev, pinned_by_teacher)


def tc_fft_eligible_shape_meta(
    h: int,
    w: int,
    kh: int,
    kw: int,
    crop_h: int,
    crop_w: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    channels: int = 0,
    bk: int = 1,
    allow_reduced_precision: bool = True,
) -> int | None:
    """Return `64` (for `32x32`) or `128` (for `64x64`) when G29 TC-FFT is eligible on `sm_100/sm_103`."""
    if not (allow_reduced_precision and int(bk) == 1 and dtype in (torch.bfloat16, torch.float16)):
        return None
    if device.type != "cuda" or (not _HAS_TRITON) or (not torch.cuda.is_available()):
        return None
    hi, wi, khi, kwi, chi, cwi = int(h), int(w), int(kh), int(kw), int(crop_h), int(crop_w)
    if (hi, wi) == (32, 32):
        tile = 64
        min_smem = MIN_OPTIN_SMEM_N64
    elif (hi, wi) == (64, 64):
        tile = 128
        min_smem = MIN_OPTIN_SMEM_N128
    else:
        return None
    if int(channels) > 0 and (int(channels) % 2 != 0):
        return None
    if not (0 <= chi < khi <= tile and 0 <= cwi < kwi <= tile):
        return None
    if (hi + chi > tile) or (hi + khi - 1 - chi > tile) or (wi + cwi > tile) or (wi + kwi - 1 - cwi > tile):
        return None
    cap = _device_capability(device)
    if cap[0] != 10 or _device_optin_smem(device) < min_smem:
        return None
    return tile


def tc_fft_tensor_eligible(
    z: torch.Tensor,
    kern_hw: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
    fft_size: int,
) -> bool:
    if not (
        isinstance(z, torch.Tensor)
        and isinstance(kern_hw, torch.Tensor)
        and isinstance(shortcut, torch.Tensor)
        and z.is_cuda
        and z.ndim == 5
        and z.dtype in (torch.bfloat16, torch.float16)
    ):
        return False
    B, T, C, H, W = (int(d) for d in z.shape)
    if B <= 0 or T <= 0 or C <= 0 or kern_hw.ndim != 4 or int(kern_hw.shape[0]) != 1:
        return False
    if kern_hw.device != z.device or kern_hw.dtype not in _DT_CODE:
        return False
    ck, kh, kw = int(kern_hw.shape[1]), int(kern_hw.shape[2]), int(kern_hw.shape[3])
    if ck <= 0 or C % ck != 0 or (C // ck) % 2 != 0:
        return False
    if int(shortcut.numel()) not in (0, C):
        return False
    if int(shortcut.numel()) > 0 and (shortcut.device != z.device or shortcut.dtype not in _DT_CODE):
        return False
    tile = tc_fft_eligible_shape_meta(
        H, W, kh, kw, int(crop_h), int(crop_w), z.dtype, z.device, channels=C, bk=1, allow_reduced_precision=True
    )
    return tile is not None and tile == int(fft_size)


def _make_g29_fn_shim(key: str, orig: Any, impl_fn: Callable[..., Any], refs_box: list[int]) -> Any:
    """Native `PyFunction_Type` `@functools.wraps(orig)` shim (`#3267 P1-C1`: `torch.compile(..., fullgraph=True)` safe)."""
    state_box = {"active": False}

    @functools.wraps(orig)
    def _shim(*args: Any, **kwargs: Any) -> Any:
        if (not state_box["active"]) or refs_box[0] <= 0:
            return orig(*args, **kwargs)
        return impl_fn(orig, *args, **kwargs)

    _shim._g29_is_fn_shim = True  # type: ignore[attr-defined]
    _shim.key = key  # type: ignore[attr-defined]
    _shim.orig = orig  # type: ignore[attr-defined]
    _shim.impl_fn = impl_fn  # type: ignore[attr-defined]
    _shim.refs_box = refs_box  # type: ignore[attr-defined]
    _shim._state_box = state_box  # type: ignore[attr-defined]
    return _shim


def _set_shim_active(shim: Any, active: bool) -> None:
    sb = getattr(shim, "_state_box", None)
    if isinstance(sb, dict):
        sb["active"] = bool(active)


def _is_shim_active(shim: Any) -> bool:
    sb = getattr(shim, "_state_box", None)
    return bool(sb.get("active", False)) if isinstance(sb, dict) else False


def _is_g29_fn_shim(obj: Any) -> bool:
    return bool(getattr(obj, "_g29_is_fn_shim", False))


_HYENA_SHIM_REFS: list[int] = [0]
_HYENA_GLOBAL_REFS: list[int] = [0]
_HYENA_SHIM_STATE: dict[str, Any] = {"shims": {}, "buried": {}, "targets": [], "nvsubq_mod": None}


def _hyena_caller_in_scope() -> bool:
    """When only a teacher holds `_HYENA_SHIM_REFS` (`_HYENA_GLOBAL_REFS[0] == 0`), restrict dispatch to that teacher's thread."""
    if _HYENA_GLOBAL_REFS[0] > 0:
        return True
    active_t = getattr(_TLS, "active_g29_teacher_v2", None)
    return active_t is not None and bool(getattr(active_t, "enable_hyena_tc_fft_eval", False))


def _shim_nvsubq_fft2d_eligible(
    orig: Any,
    h: int,
    w: int,
    kh: int,
    kw: int,
    crop_h: int,
    crop_w: int,
    batch_size: int,
    num_frames: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    channels: int = 0,
    bk: int = 1,
    allow_reduced_precision: bool = True,
    is_eval_cached: bool = False,
) -> int | None:
    res = orig(
        h, w, kh, kw, crop_h, crop_w, batch_size, num_frames, dtype, device,
        channels=channels, bk=bk, allow_reduced_precision=allow_reduced_precision, is_eval_cached=is_eval_cached,
    )
    if res is not None:
        return res
    if not _hyena_caller_in_scope():
        return None
    if not (int(batch_size) > 0 and int(num_frames) > 0):
        return None
    nv_mod = _HYENA_SHIM_STATE.get("nvsubq_mod")
    if nv_mod is not None and (not nv_mod.is_nvsubq_enabled()):
        return None
    return tc_fft_eligible_shape_meta(
        h, w, kh, kw, crop_h, crop_w, dtype, device,
        channels=channels, bk=bk, allow_reduced_precision=allow_reduced_precision,
    )


def _shim_nvsubq_build_eval_kf(
    orig: Any,
    kern_hw: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
    fft_size: int,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, int, int, int]:
    bundle = orig(kern_hw, shortcut, crop_h, crop_w, fft_size, out_dtype)
    if not _hyena_caller_in_scope():
        return bundle
    kf_t, sc_f32, fs_i, bk_i, ck_i = bundle
    _ = (sc_f32, ck_i)
    if (
        int(bk_i) == 1
        and int(fs_i) in (64, 128)
        and kern_hw.is_cuda
        and out_dtype in (torch.bfloat16, torch.float16)
        and _can_run_tc_fft_triton(torch.empty((0,), device=kern_hw.device, dtype=out_dtype), int(fs_i))
    ):
        kh, kw = int(kern_hw.shape[-2]), int(kern_hw.shape[-1])
        hw = int(fs_i) // 2
        if (
            0 <= int(crop_h) < kh <= int(fs_i)
            and 0 <= int(crop_w) < kw <= int(fs_i)
            and (hw + int(crop_h) <= int(fs_i))
            and (hw + kh - 1 - int(crop_h) <= int(fs_i))
            and (hw + int(crop_w) <= int(fs_i))
            and (hw + kw - 1 - int(crop_w) <= int(fs_i))
        ):
            with torch.inference_mode(False), torch.no_grad():
                kfh, sg = build_kf_hat_general(kern_hw.detach(), int(crop_h), int(crop_w), int(fs_i))
            _register_eval_kf_side(kf_t, kfh, sg, int(fs_i))
    return bundle


def _shim_nvsubq_eval_fftconv2d_btchw(
    orig: Any,
    z_btchw: torch.Tensor,
    kf_cached: tuple[torch.Tensor, torch.Tensor, int, int, int],
) -> torch.Tensor:
    if (not _hyena_caller_in_scope()) or not (isinstance(kf_cached, tuple) and len(kf_cached) == 5):
        return orig(z_btchw, kf_cached)
    kf_t, sc_f32, fs_i, bk_i, ck_i = kf_cached
    valid_side = _lookup_eval_kf_side(kf_t)
    if valid_side is not None:
        kfh, sg, n_fft, alloc_sid, alloc_cap_id, ready_ev, pinned_by_teacher = valid_side
        if (
            int(bk_i) == 1
            and int(fs_i) == n_fft
            and isinstance(z_btchw, torch.Tensor)
            and z_btchw.is_cuda
            and z_btchw.ndim == 5
            and z_btchw.dtype in (torch.bfloat16, torch.float16)
            and int(ck_i) > 0
            and int(z_btchw.shape[2]) % int(ck_i) == 0
            and (int(z_btchw.shape[2]) // int(ck_i)) % 2 == 0
            and (int(z_btchw.shape[3]), int(z_btchw.shape[4])) == (int(fs_i) // 2, int(fs_i) // 2)
            and _can_run_tc_fft_triton(z_btchw, int(fs_i))
        ):
            with torch.cuda.device(z_btchw.device):
                cur_s = torch.cuda.current_stream(z_btchw.device)
                cur_sid = int(cur_s.cuda_stream)
                cur_cap_id = _stream_capture_id(cur_sid, device=z_btchw.device)
            if cur_cap_id is not None:
                same_cap = (cur_cap_id != -1) and (alloc_cap_id == cur_cap_id) and (cur_sid == alloc_sid)
                teacher_prewarm_ok = (cur_cap_id != -1) and pinned_by_teacher and (alloc_cap_id is None) and (cur_sid == alloc_sid)
                if (not same_cap) and (not teacher_prewarm_ok):
                    return orig(z_btchw, kf_cached)
            elif alloc_cap_id is not None:
                return orig(z_btchw, kf_cached)
            elif cur_sid != alloc_sid and (not torch.compiler.is_compiling()):
                if ready_ev is not None:
                    with torch.cuda.device(z_btchw.device):
                        cur_s.wait_event(ready_ev)
                _maybe_record_stream((kfh, sg), z_btchw.device, alloc_sid)
            return g29_hyena_tc_fft_eval_fwd_op(z_btchw, kfh, sg, sc_f32, int(n_fft))
    return orig(z_btchw, kf_cached)


def _shim_nvsubq_fused_fftconv2d_btchw(
    orig: Any,
    z_btchw: torch.Tensor,
    kern_hw: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
    fft_size: int,
) -> torch.Tensor:
    if not _hyena_caller_in_scope():
        return orig(z_btchw, kern_hw, shortcut, crop_h, crop_w, fft_size)
    if tc_fft_tensor_eligible(z_btchw, kern_hw, shortcut, int(crop_h), int(crop_w), int(fft_size)):
        return g29_hyena_tc_conv(z_btchw, kern_hw, shortcut, int(crop_h), int(crop_w), int(fft_size))
    _stat("tc_fft_fallback")
    return orig(z_btchw, kern_hw, shortcut, crop_h, crop_w, fft_size)


def patch_g29_hyena_tc_fft_btchw(*, _teacher_scoped: bool = False) -> dict[str, Any]:
    """Install refcounted, buried-safe, resurfaced-safe G29 `N=64/128` TC-FFT + BTCHW shims."""
    from second_opt.vos import hyena_nd as hnd
    from second_opt.vos.sm103_speedups import hyena_nvsubq_sm103 as nvsubq

    spec = (
        ("nvsubq_fft2d_eligible", _shim_nvsubq_fft2d_eligible),
        ("nvsubq_build_eval_kf", _shim_nvsubq_build_eval_kf),
        ("nvsubq_eval_fftconv2d_btchw", _shim_nvsubq_eval_fftconv2d_btchw),
        ("nvsubq_fused_fftconv2d_btchw", _shim_nvsubq_fused_fftconv2d_btchw),
    )
    with _LOCK:
        _HYENA_SHIM_STATE["nvsubq_mod"] = nvsubq
        if _HYENA_SHIM_REFS[0] > 0:
            _HYENA_SHIM_REFS[0] += 1
            if not _teacher_scoped:
                _HYENA_GLOBAL_REFS[0] += 1
            return {"refs": _HYENA_SHIM_REFS[0], "patched": len(_HYENA_SHIM_STATE["targets"])}

        targets: list[tuple[Any, str, str]] = []
        for mod_tag, mod_obj in (("hnd", hnd), ("nvsubq", nvsubq)):
            for attr_nm, _ in spec:
                if hasattr(mod_obj, attr_nm):
                    targets.append((mod_obj, attr_nm, f"{mod_tag}.{attr_nm}"))

        impl_by_attr = dict(spec)
        undo: list[tuple[Any, str, Any, Any, bool, Any]] = []
        try:
            for mod_obj, attr_nm, key in targets:
                cur = getattr(mod_obj, attr_nm)
                old_shim = _HYENA_SHIM_STATE["shims"].get(key)
                old_buried = _HYENA_SHIM_STATE["buried"].get(key)
                was_act = _is_shim_active(old_shim) if old_shim is not None else False
                undo.append((mod_obj, attr_nm, cur, old_shim, was_act, old_buried))
                if old_shim is not None and (cur is old_shim or cur is old_buried):
                    shim = old_shim
                elif old_shim is not None and cur is old_shim.orig:
                    shim = old_shim
                    setattr(mod_obj, attr_nm, shim)
                elif _is_g29_fn_shim(cur):
                    shim = cur
                else:
                    shim = _make_g29_fn_shim(key, cur, impl_by_attr[attr_nm], _HYENA_SHIM_REFS)
                    setattr(mod_obj, attr_nm, shim)
                _set_shim_active(shim, True)
                _HYENA_SHIM_STATE["shims"][key] = shim
                _HYENA_SHIM_STATE["buried"].pop(key, None)
        except BaseException:
            for mod_obj, attr_nm, prev_v, old_s, was_a, old_b in reversed(undo):
                key = f"{'hnd' if mod_obj is hnd else 'nvsubq'}.{attr_nm}"
                live = _HYENA_SHIM_STATE["shims"].get(key)
                if live is not None and live is not old_s:
                    _set_shim_active(live, False)
                setattr(mod_obj, attr_nm, prev_v)
                if old_s is not None:
                    _set_shim_active(old_s, was_a)
                    _HYENA_SHIM_STATE["shims"][key] = old_s
                else:
                    _HYENA_SHIM_STATE["shims"].pop(key, None)
                if old_b is not None:
                    _HYENA_SHIM_STATE["buried"][key] = old_b
            raise

        _HYENA_SHIM_STATE["targets"] = targets
        _HYENA_SHIM_REFS[0] = 1
        _HYENA_GLOBAL_REFS[0] = 0 if _teacher_scoped else 1
        return {"refs": 1, "patched": len(targets)}


def unpatch_g29_hyena_tc_fft_btchw(*, _teacher_scoped: bool = False) -> dict[str, Any]:
    with _LOCK:
        if _HYENA_SHIM_REFS[0] <= 0:
            return {"refs": 0, "restored": 0, "buried": 0}
        if not _teacher_scoped:
            _HYENA_GLOBAL_REFS[0] = max(0, _HYENA_GLOBAL_REFS[0] - 1)
        if _HYENA_SHIM_REFS[0] > 1:
            _HYENA_SHIM_REFS[0] -= 1
            return {"refs": _HYENA_SHIM_REFS[0], "restored": 0, "buried": 0}

        targets: list[tuple[Any, str, str]] = list(_HYENA_SHIM_STATE["targets"])
        for _, _, key in targets:
            sh = _HYENA_SHIM_STATE["shims"].get(key)
            if sh is not None:
                _set_shim_active(sh, False)
        _HYENA_SHIM_REFS[0] = 0
        _HYENA_GLOBAL_REFS[0] = 0
        restored = 0
        buried = 0
        for mod_obj, attr_nm, key in reversed(targets):
            sh = _HYENA_SHIM_STATE["shims"].get(key)
            if sh is None:
                continue
            cur = getattr(mod_obj, attr_nm, None)
            if cur is sh:
                setattr(mod_obj, attr_nm, sh.orig)
                _HYENA_SHIM_STATE["buried"].pop(key, None)
                restored += 1
            else:
                _HYENA_SHIM_STATE["buried"][key] = cur
                buried += 1
        return {"refs": 0, "restored": restored, "buried": buried}


# =============================================================================
# Section 2 (`Opt B2`): Dynamo-Traceable `% 128`-End-Padded FP8 Staircase Attention
# =============================================================================


def _staircase_lkv(T: int, HW: int, khw: int, R: int) -> int:
    t, hw, khw_i, r = int(T), int(HW), int(khw), int(R)
    return (r + khw_i) if t == 1 else (r + hw + (t - 1) * khw_i)


@dataclasses.dataclass(frozen=True)
class G29StaircaseMask:
    """Symbolic `(T, HW, khw, R)` block-causal staircase mask descriptor (`0 B` dense mask VRAM)."""

    T: int
    HW: int
    khw: int
    R: int = 0

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return (1, 1, self.R + self.T * self.HW, _staircase_lkv(self.T, self.HW, self.khw, self.R))

    @property
    def ndim(self) -> int:
        return 4

    def dim(self) -> int:
        return 4


def make_g29_staircase_mask(T: int, HW: int, kv_hw: int | None = None, n_prefix_tokens: int = 0) -> G29StaircaseMask:
    t, hw, r = int(T), int(HW), int(n_prefix_tokens)
    khw = hw if kv_hw is None else int(kv_hw)
    if t < 1 or hw < 1 or khw < 1 or r < 0:
        raise ValueError(f"G29StaircaseMask requires T>=1, HW>=1, khw>=1, R>=0; got ({T}, {HW}, {kv_hw}, {n_prefix_tokens})")
    return G29StaircaseMask(t, hw, khw, r)


def is_staircase_descriptor(obj: Any) -> bool:
    if isinstance(obj, G29StaircaseMask):
        return True
    return (
        type(obj).__name__ == "StaircaseMask"
        and hasattr(obj, "T")
        and hasattr(obj, "HW")
        and hasattr(obj, "khw")
        and hasattr(obj, "R")
    )


def staircase_frame_ranges(T: int, HW: int, khw: int, R: int) -> list[tuple[int, int, int]]:
    t, hw, khw_i, r = int(T), int(HW), int(khw), int(R)
    if t < 1 or hw < 1 or khw_i < 1 or r < 0:
        raise ValueError(f"Invalid staircase geometry (T={T}, HW={HW}, khw={khw}, R={R})")
    if t == 1:
        return [(0, r + hw, r + khw_i)]
    out = [(0, r + hw, r + hw)]
    for ti in range(1, t):
        out.append((r + ti * hw, r + (ti + 1) * hw, r + hw + ti * khw_i))
    return out


def dense_staircase_mask(T: int, HW: int, khw: int, R: int, device: torch.device | str = "cpu") -> torch.Tensor:
    dev = torch.device(device)
    t, hw, khw_i, r = int(T), int(HW), int(khw), int(R)
    if t < 1 or hw < 1 or khw_i < 1 or r < 0:
        raise ValueError(f"Invalid staircase geometry (T={T}, HW={HW}, khw={khw}, R={R})")
    if t == 1:
        return torch.ones((1, 1, r + hw, r + khw_i), device=dev, dtype=torch.bool)
    t_q = torch.arange(t, device=dev).repeat_interleave(hw)
    if r > 0:
        t_q = torch.cat([torch.zeros(r, device=dev, dtype=t_q.dtype), t_q])
    parts = [torch.zeros(r + hw, device=dev, dtype=t_q.dtype)]
    if t > 1:
        parts.append(torch.arange(1, t, device=dev, dtype=t_q.dtype).repeat_interleave(khw_i))
    t_kv = torch.cat(parts)
    return (t_kv.unsqueeze(0) <= t_q.unsqueeze(1)).unsqueeze(0).unsqueeze(0)


def reconcile_staircase_desc(desc: Any, *, L_q: int, L_kv: int) -> G29StaircaseMask | None:
    """Reconcile `T == 1` `kv_hw != HW` (`#3267 P1-C3`) & odd-grid `floor(H/s)` vs `ceil(H/s)` pooled KV length."""
    if not is_staircase_descriptor(desc):
        return None
    t, hw, khw, r = int(desc.T), int(desc.HW), int(desc.khw), int(desc.R)
    if t < 1 or hw < 1 or khw < 1 or r < 0 or int(L_q) != r + t * hw:
        return None
    expected_kv = _staircase_lkv(t, hw, khw, r)
    if int(L_kv) == expected_kv:
        return G29StaircaseMask(t, hw, khw, r)
    if t == 1:
        rem1 = int(L_kv) - r
        if rem1 > 0:
            return G29StaircaseMask(1, hw, rem1, r)
    elif t > 1:
        rem = int(L_kv) - (r + hw)
        if rem > 0 and rem % (t - 1) == 0:
            return G29StaircaseMask(t, hw, rem // (t - 1), r)
    return None


if _HAS_TRITON:

    @triton.jit
    def _g29_fp8_chunk_amax_part_kernel(
        x_ptr,             # [B, L_tot, HD] contiguous BLHD
        part_ptr,          # [T_frames, n_parts] f32
        B_batch,
        L_tot,
        HD,
        First_end,         # R + HW (or R + khw when T==1 for K/V)
        Chunk_len,         # HW (for Q/dO) or khw (for K/V)
        BLOCK: tl.constexpr,
    ):
        """Zero-atomic per-frame finite-amax partial reduction (`0` `div64`, `0` atomics, `0` predicated barriers)."""
        pid_t = tl.program_id(0)
        pid_p = tl.program_id(1)
        n_parts = tl.num_programs(1)

        l_start = tl.where(pid_t == 0, 0, First_end + (pid_t - 1) * Chunk_len)
        l_len = tl.where(pid_t == 0, First_end, Chunk_len)
        chunk_elems = tl.cast(l_len, tl.int64) * HD
        b_stride = tl.cast(L_tot, tl.int64) * HD
        start_off = tl.cast(l_start, tl.int64) * HD

        offs = tl.arange(0, BLOCK).to(tl.int64)
        step = tl.cast(n_parts, tl.int64) * BLOCK
        acc = tl.full((), 0.0, dtype=tl.float32)

        for b in range(0, B_batch):
            row_base = x_ptr + tl.cast(b, tl.int64) * b_stride + start_off
            base = tl.cast(pid_p, tl.int64) * BLOCK
            while base < chunk_elems:
                idx = base + offs
                m = idx < chunk_elems
                v = tl.abs(tl.load(row_base + idx, mask=m, other=0.0).to(tl.float32))
                v = tl.where(v < float("inf"), v, 0.0)
                acc = tl.maximum(acc, tl.max(v, axis=0))
                base += step
        tl.store(part_ptr + pid_t * n_parts + pid_p, acc)

    @triton.jit
    def _g29_fp8_qkv_causal_scales_reduce_kernel(
        pq_ptr,            # [T_frames, nq] f32
        pk_ptr,            # [T_frames, nk] f32
        pv_ptr,            # [T_frames, nv] f32
        scales_out_ptr,    # [T_frames, 4] f32: [s_q[t], s_k[t], s_v[t], amax_v[t]]
        inv_out_ptr,       # [T_frames, 3] f32: [inv_sq[t], inv_sk[t], inv_sv[t]]
        T_frames,
        nq,
        nk,
        nv,
        BLOCK_P: tl.constexpr,
    ):
        """1-CTA 1-warp (`0` `bar.sync`) strictly causal prefix-max scale reduction (`0.0` future-frame leakage)."""
        offs = tl.arange(0, BLOCK_P)
        run_ak = tl.full((), 1e-12, dtype=tl.float32)
        run_av = tl.full((), 1e-12, dtype=tl.float32)
        for t in range(0, T_frames):
            aq_t = tl.maximum(tl.max(tl.load(pq_ptr + t * nq + offs, mask=offs < nq, other=0.0), axis=0), 1e-12)
            ak_c = tl.maximum(tl.max(tl.load(pk_ptr + t * nk + offs, mask=offs < nk, other=0.0), axis=0), 1e-12)
            av_c = tl.maximum(tl.max(tl.load(pv_ptr + t * nv + offs, mask=offs < nv, other=0.0), axis=0), 1e-12)
            run_ak = tl.maximum(run_ak, ak_c)
            run_av = tl.maximum(run_av, av_c)
            tl.store(scales_out_ptr + t * 4 + 0, aq_t * (1.0 / 448.0))
            tl.store(scales_out_ptr + t * 4 + 1, run_ak * (1.0 / 448.0))
            tl.store(scales_out_ptr + t * 4 + 2, run_av * (1.0 / 448.0))
            tl.store(scales_out_ptr + t * 4 + 3, run_av)
            tl.store(inv_out_ptr + t * 3 + 0, 448.0 / aq_t)
            tl.store(inv_out_ptr + t * 3 + 1, 448.0 / run_ak)
            tl.store(inv_out_ptr + t * 3 + 2, 448.0 / run_av)

    @triton.jit
    def _g29_fp8_do_causal_scales_reduce_kernel(
        pdo_ptr,           # [T_frames, ndo] f32
        qkv_scales_ptr,    # [T_frames, 4] f32 (`qkv_scales_ptr[t, 3] == amax_v[t]`)
        bwd_scales_ptr,    # [T_frames, 3] f32: [s_do[t], scale_ds[t], descale_ds[t]]
        inv_do_ptr,        # [T_frames] f32: [inv_sdo[t]]
        T_frames,
        ndo,
        First_kv_end,
        Khw,
        D_head,
        sm_scale,
        BLOCK_P: tl.constexpr,
    ):
        """1-CTA 1-warp (`0` `bar.sync`) per-frame `dO` + `kl_t`-adaptive `dS` scale reduction (`#3264 P1-3`)."""
        offs = tl.arange(0, BLOCK_P)
        d_f = tl.cast(D_head, tl.float32)
        hi_mul = 0.5 * d_f
        for t in range(0, T_frames):
            ado_t = tl.maximum(tl.max(tl.load(pdo_ptr + t * ndo + offs, mask=offs < ndo, other=0.0), axis=0), 1e-12)
            av_t = tl.load(qkv_scales_ptr + t * 4 + 3).to(tl.float32)
            kl_f = tl.maximum(tl.cast(First_kv_end + t * Khw, tl.float32), 1.0)
            ds_mul = tl.minimum(hi_mul, tl.maximum(1.0, d_f / tl.sqrt(kl_f)))
            s_do = ado_t * (1.0 / 448.0)
            est_ds = tl.clamp(ado_t * av_t * (sm_scale * ds_mul), 1e-20, 1e20)
            tl.store(bwd_scales_ptr + t * 3 + 0, s_do)
            tl.store(bwd_scales_ptr + t * 3 + 1, 448.0 / est_ds)
            tl.store(bwd_scales_ptr + t * 3 + 2, est_ds * (1.0 / 448.0))
            tl.store(inv_do_ptr + t, 448.0 / ado_t)

    @triton.jit
    def _g29_encode_e4m3(x):
        # Saturating casts may map even infinities to 448. E4M3FN has
        # no infinity, so emit the canonical NaN bit pattern explicitly.
        bits = tl.clamp(x, -448.0, 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        return tl.where(tl.abs(x) < float("inf"), bits, 0x7F).to(tl.uint8).to(tl.float8e4nv, bitcast=True)

    @triton.jit
    def _g29_fp8_quant_per_frame_q_kernel(
        x_ptr,             # [B, Lq, HD] contiguous BLHD
        inv_scale_ptr,     # [T_frames, Inv_stride] f32
        out_fp8_ptr,       # [B, Lq, HD] fp8e4m3
        B_batch,
        Lq,
        HD,
        First_end,         # R + HW
        Chunk_len,         # HW
        Inv_stride: tl.constexpr,
        Inv_col: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Zero-atomic per-frame `Q` / `dO` FP8 E4M3 quantizer (`0` `div64`, `0` atomics)."""
        pid_t = tl.program_id(0)
        pid_c = tl.program_id(1)
        n_ctas = tl.num_programs(1)

        l_start = tl.where(pid_t == 0, 0, First_end + (pid_t - 1) * Chunk_len)
        l_len = tl.where(pid_t == 0, First_end, Chunk_len)
        inv_s = tl.load(inv_scale_ptr + pid_t * Inv_stride + Inv_col).to(tl.float32)

        chunk_elems = tl.cast(l_len, tl.int64) * HD
        b_stride = tl.cast(Lq, tl.int64) * HD
        start_off = tl.cast(l_start, tl.int64) * HD
        offs = tl.arange(0, BLOCK).to(tl.int64)
        step = tl.cast(n_ctas, tl.int64) * BLOCK

        for b in range(0, B_batch):
            boff = tl.cast(b, tl.int64) * b_stride + start_off
            base = tl.cast(pid_c, tl.int64) * BLOCK
            while base < chunk_elems:
                idx = base + offs
                m = idx < chunk_elems
                xv = tl.load(x_ptr + boff + idx, mask=m, other=0.0).to(tl.float32)
                sv = xv * inv_s
                qv = _g29_encode_e4m3(sv)
                tl.store(out_fp8_ptr + boff + idx, qv, mask=m)
                base += step

    @triton.jit
    def _g29_fp8_quant_kv_causal_pad128_kernel(
        k_ptr,             # [B, Lkv, HD] contiguous BLHD
        v_ptr,             # [B, Lkv, HD] contiguous BLHD
        inv_scale_ptr,     # [T_frames, 3] f32
        k_out_fp8_ptr,     # [T_frames, B, Lkv_p, HD] fp8e4m3
        v_out_fp8_ptr,     # [T_frames, B, Lkv_p, HD] fp8e4m3
        B_batch,
        Lkv,
        Lkv_p,
        HD,
        Base_r_hw,         # R + HW (or R + khw when T==1)
        Khw,
        BLOCK: tl.constexpr,
    ):
        """1-pass causal-prefix `(K, V)` FP8 E4M3 quantizer initializing 100% of `Lkv_p` suffix (`0` uninitialized bytes)."""
        pid_t = tl.program_id(0)
        pid_c = tl.program_id(1)
        n_ctas = tl.num_programs(1)

        kv_e = Base_r_hw + pid_t * Khw
        valid_elems = tl.cast(kv_e, tl.int64) * HD
        full_elems = tl.cast(Lkv_p, tl.int64) * HD

        src_b_stride = tl.cast(Lkv, tl.int64) * HD
        dst_b_stride = tl.cast(Lkv_p, tl.int64) * HD
        dst_t_base = tl.cast(pid_t, tl.int64) * B_batch * dst_b_stride

        inv_sk = tl.load(inv_scale_ptr + pid_t * 3 + 1).to(tl.float32)
        inv_sv = tl.load(inv_scale_ptr + pid_t * 3 + 2).to(tl.float32)

        offs = tl.arange(0, BLOCK).to(tl.int64)
        step = tl.cast(n_ctas, tl.int64) * BLOCK

        for b in range(0, B_batch):
            src_boff = tl.cast(b, tl.int64) * src_b_stride
            dst_boff = dst_t_base + tl.cast(b, tl.int64) * dst_b_stride
            base = tl.cast(pid_c, tl.int64) * BLOCK
            while base < full_elems:
                idx = base + offs
                m_dst = idx < full_elems
                m_src = idx < valid_elems
                kv = tl.load(k_ptr + src_boff + idx, mask=m_src, other=0.0).to(tl.float32)
                vv = tl.load(v_ptr + src_boff + idx, mask=m_src, other=0.0).to(tl.float32)
                skv = tl.where(m_src, kv * inv_sk, 0.0)
                svv = tl.where(m_src, vv * inv_sv, 0.0)
                qkv = _g29_encode_e4m3(skv)
                qvv = _g29_encode_e4m3(svv)
                tl.store(k_out_fp8_ptr + dst_boff + idx, qkv, mask=m_dst)
                tl.store(v_out_fp8_ptr + dst_boff + idx, qvv, mask=m_dst)
                base += step

    @triton.jit
    def _g29_stair_repair_flags_kernel(
        LSE, Amax, Scales, Flags, Lq, R, HW, BLOCK: tl.constexpr,
    ):
        """cuDNN UID 40 is amax(dS) *before* FP8 conversion. Check every prefix."""
        t = tl.program_id(0)
        bh = tl.program_id(1)
        start = tl.where(t == 0, 0, R + t * HW)
        end = R + (t + 1) * HW
        peak = tl.load(Amax + t * 4)
        limit = 448.0 * tl.load(Scales + t * 3 + 2)
        repair = (peak != peak) | (peak >= limit)
        for i in range(start, end, BLOCK):
            rows = i + tl.arange(0, BLOCK)
            lse = tl.load(LSE + bh.to(tl.int64) * Lq + rows, rows < end, other=0.0)
            bad = (lse != lse) | (tl.abs(lse) >= 75.0)
            repair = repair | (tl.max(bad.to(tl.int32), 0) != 0)
        tl.store(Flags + bh * tl.num_programs(0) + t, repair.to(tl.int32))

    @triton.jit
    def _g29_stair_repair_kernel(
        Flags, Q, K, V, DO, Delta, Scales, Bwd, Max, Inv, DQ, DK, DV,
        H, Lq, Lkv_p, R, HW, First_kv, Khw, sm_scale, KV: tl.constexpr,
    ):
        """One warp per row, only on flagged prefixes. No atomics or padded keys.

        First pass computes stable normalization and dQ, second pass uses
        those same probabilities for dK and dV. All products are FP32.
        """
        bh = tl.program_id(1)
        t = tl.program_id(2)
        if tl.load(Flags + bh * tl.num_programs(2) + t) == 0:
            return
        b = bh // H
        h = bh % H
        q0 = tl.where(t == 0, 0, R + t * HW)
        q1 = R + (t + 1) * HW
        kl = First_kv + t * Khw
        hd = H * 128
        d = tl.arange(0, 128)
        q_base = (b.to(tl.int64) * Lq * H + h) * 128 + d
        kv_base = (t.to(tl.int64) * tl.num_programs(1) * Lkv_p + b.to(tl.int64) * Lkv_p * H + h) * 128 + d
        stat_base = bh.to(tl.int64) * Lq
        sq = tl.load(Scales + t * 4)
        sk = tl.load(Scales + t * 4 + 1)
        sv = tl.load(Scales + t * 4 + 2)
        sdo = tl.load(Bwd + t * 3)
        row = tl.program_id(0)
        step = tl.num_programs(0)
        if not KV:
            for i in tl.range(q0 + row, q1, step, num_stages=1):
                qi = q_base + tl.cast(i, tl.int64) * hd
                q = tl.load(Q + qi).to(tl.float32) * sq
                do = tl.load(DO + qi).to(tl.float32) * sdo
                # dQ is the softmax-weighted covariance of dP and K.
                # Update it with the FP32 means, avoiding the rounded output.
                delta = 0.0
                mean_k = tl.zeros((128,), tl.float32)
                m = -float("inf")
                denom = 0.0
                dq = tl.zeros((128,), tl.float32)
                for j in tl.range(0, kl, num_stages=1):
                    kj = kv_base + tl.cast(j, tl.int64) * hd
                    k = tl.load(K + kj).to(tl.float32) * sk
                    v = tl.load(V + kj).to(tl.float32) * sv
                    score = tl.sum(q * k, 0) * sm_scale
                    new_m = tl.maximum(m, score)
                    alpha = tl.exp(m - new_m)
                    weight = tl.exp(score - new_m)
                    old_mass = denom * alpha
                    denom = old_mass + weight
                    frac = weight / denom
                    diff = tl.sum(do * v, 0) - delta
                    dq = dq * alpha + old_mass * frac * diff * (k - mean_k)
                    mean_k += frac * (k - mean_k)
                    delta += frac * diff
                    m = new_m
                inv = 1.0 / denom
                tl.store(Max + stat_base + i, m)
                tl.store(Inv + stat_base + i, inv)
                tl.store(Delta + stat_base + i, delta)
                tl.store(DQ + qi, dq * inv * sm_scale)
        else:
            for j in tl.range(row, kl, step, num_stages=1):
                kj = kv_base + tl.cast(j, tl.int64) * hd
                k = tl.load(K + kj).to(tl.float32) * sk
                v = tl.load(V + kj).to(tl.float32) * sv
                dk = tl.zeros((128,), tl.float32)
                dv = tl.zeros((128,), tl.float32)
                for i in tl.range(q0, q1, num_stages=1):
                    qi = q_base + tl.cast(i, tl.int64) * hd
                    q = tl.load(Q + qi).to(tl.float32) * sq
                    do = tl.load(DO + qi).to(tl.float32) * sdo
                    delta = tl.load(Delta + stat_base + i)
                    score = tl.sum(q * k, 0) * sm_scale
                    prob = tl.exp(score - tl.load(Max + stat_base + i)) * tl.load(Inv + stat_base + i)
                    dk += prob * sm_scale * (tl.sum(do * v, 0) - delta) * q
                    dv += prob * do
                tl.store(DK + kj, dk)
                tl.store(DV + kj, dv)

    @triton.jit
    def _g29_stair_dkv_fixed_stride_sum_kernel(
        DK_all_ptr,        # [T_frames, B, Lkv_p, H, D] contiguous BLHD per frame
        DV_all_ptr,        # [T_frames, B, Lkv_p, H, D] contiguous BLHD per frame
        DK_out_ptr,        # [B, Lkv, H, D] BLHD
        DV_out_ptr,        # [B, Lkv, H, D] BLHD
        B_batch,
        Lkv,
        Lkv_p,
        T_frames,
        H_heads,
        Base_r_hw,         # R + HW
        Khw,
        D: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        """1-pass zero-host-table, CUDAGraph-safe `[T, B, Lkv_p, H, D] -> [B, Lkv, H, D]` staircase dK/dV sum (`0` `div64`)."""
        pid_l = tl.program_id(0)
        pid_bh = tl.program_id(1)
        pid_kv = tl.program_id(2)

        b = pid_bh // H_heads
        h = pid_bh % H_heads

        l_out = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
        m_out = l_out < Lkv
        l_tile0 = pid_l * BLOCK_L
        t_min = tl.maximum(tl.where(l_tile0 < Base_r_hw, 0, 1 + (l_tile0 - Base_r_hw) // Khw), 0)
        t_first_vec = tl.where(l_out < Base_r_hw, 0, 1 + (l_out - Base_r_hw) // Khw)

        d_offs = tl.arange(0, D)
        acc = tl.zeros([BLOCK_L, D], dtype=tl.float32)
        src_base_ptr = DK_all_ptr if pid_kv == 0 else DV_all_ptr
        out_ptr = DK_out_ptr if pid_kv == 0 else DV_out_ptr

        frame_stride = tl.full((), B_batch, tl.int64) * tl.full((), Lkv_p, tl.int64) * H_heads * D
        base_bh_l = ((tl.cast(b, tl.int64) * Lkv_p + tl.cast(l_out, tl.int64)) * H_heads + tl.cast(h, tl.int64)) * D

        for t in range(t_min, T_frames):
            kl_t = Base_r_hw + t * Khw
            row_ok = m_out & (t >= t_first_vec) & (l_out < kl_t)
            vals = tl.load(
                src_base_ptr + tl.cast(t, tl.int64) * frame_stride + base_bh_l[:, None] + d_offs[None, :],
                mask=row_ok[:, None],
                other=0.0,
            )
            acc += vals.to(tl.float32)

        out_off = ((tl.cast(b, tl.int64) * Lkv + tl.cast(l_out, tl.int64)) * H_heads + tl.cast(h, tl.int64)) * D
        tl.store(out_ptr + out_off[:, None] + d_offs[None, :], acc.to(out_ptr.dtype.element_ty), mask=m_out[:, None])


def _blhd_empty(B: int, L: int, H: int, D: int, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.empty((int(B), int(L), int(H), int(D)), dtype=dtype, device=device).transpose(1, 2)


def _as_blhd_ready(t: torch.Tensor) -> torch.Tensor:
    """Ensure `t [B, H, L, D]` is backed by 16B-aligned contiguous `[B, L, H, D]` storage."""
    t = _clean_special_tensor(t)
    base = t.transpose(1, 2)
    if (
        (not base.is_contiguous())
        or (
            base.numel() > 0
            and base.is_cuda
            and (not torch.compiler.is_compiling())
            and (not _is_fake_or_meta(base))
            and (int(base.data_ptr()) & 15) != 0
        )
    ):
        base = base.contiguous()
        if (
            base.numel() > 0
            and base.is_cuda
            and (not torch.compiler.is_compiling())
            and (not _is_fake_or_meta(base))
            and (int(base.data_ptr()) & 15) != 0
        ):
            base = base.clone(memory_format=torch.contiguous_format)
    return base.transpose(1, 2)


def _validate_staircase_fwd_meta(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    T: int,
    HW: int,
    khw: int,
    R: int,
) -> tuple[int, int, int, int, int]:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"staircase_fp8_attn expects 4D [B, H, L, D], got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}")
    if q.device != k.device or q.device != v.device:
        raise ValueError("staircase_fp8_attn q/k/v device mismatch")
    if q.dtype not in (torch.bfloat16, torch.float16, torch.float32) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError(f"staircase_fp8_attn requires matching bf16/fp16/fp32 q/k/v, got ({q.dtype}, {k.dtype}, {v.dtype})")
    B, H, Lq, D = (int(x) for x in q.shape)
    Lkv = int(k.shape[2])
    if tuple(k.shape) != tuple(v.shape) or int(k.shape[0]) != B or int(k.shape[1]) != H or int(k.shape[3]) != D:
        raise ValueError(f"staircase_fp8_attn k/v shape mismatch: q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}")
    t, hw, khw_i, r = int(T), int(HW), int(khw), int(R)
    if t < 1 or hw < 1 or khw_i < 1 or r < 0:
        raise ValueError(f"Invalid staircase geometry (T={T}, HW={HW}, khw={khw}, R={R})")
    exp_lkv = _staircase_lkv(t, hw, khw_i, r)
    if Lq != r + t * hw or Lkv != exp_lkv:
        raise ValueError(f"Staircase lengths ({Lq}, {Lkv}) != ({r + t * hw}, {exp_lkv})")
    if D <= 0 or D > 128 or D % 8 != 0:
        raise ValueError(f"staircase_fp8_attn expects 0 < D <= 128 and D % 8 == 0, got D={D}")
    if B < 0 or H < 0 or (B * H) > 65535:
        raise ValueError(f"staircase_fp8_attn requires 0 <= B*H <= 65535, got B={B}, H={H}")
    _check_storage_extent(q, "q")
    _check_storage_extent(k, "k")
    _check_storage_extent(v, "v")
    return B, H, Lq, Lkv, D


def _validate_staircase_bwd_meta(
    dout: torch.Tensor,
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    qkv_scales: torch.Tensor,
    T: int,
    HW: int,
    khw: int,
    R: int,
) -> tuple[int, int, int, int, int, int]:
    """Shared strict validator across eager & fake `g29::staircase_fp8_attn_bwd` (`#3262 P0-3`, `#3264 P1-4`)."""
    if dout.ndim != 4 or out.ndim != 4 or q_fp8.ndim != 4 or k_fp8.ndim != 5 or v_fp8.ndim != 5:
        raise ValueError("g29::staircase_fp8_attn_bwd expects 4D dout/out/q_fp8 and 5D [T, B, Lkv_p, H, D] k_fp8/v_fp8")
    if dout.dtype not in (torch.bfloat16, torch.float16, torch.float32) or out.dtype != dout.dtype:
        raise ValueError(f"g29::staircase_fp8_attn_bwd requires matching bf16/fp16/fp32 dout and out, got ({dout.dtype}, {out.dtype})")
    if q_fp8.dtype not in (torch.uint8, torch.float8_e4m3fn) or k_fp8.dtype != q_fp8.dtype or v_fp8.dtype != q_fp8.dtype:
        raise ValueError(f"g29::staircase_fp8_attn_bwd expects uint8 or float8_e4m3fn q/k/v, got ({q_fp8.dtype}, {k_fp8.dtype}, {v_fp8.dtype})")
    B, H, Lq, D = (int(x) for x in dout.shape)
    t, hw, khw_i, r = int(T), int(HW), int(khw), int(R)
    if t < 1 or hw < 1 or khw_i < 1 or r < 0:
        raise ValueError(f"g29::staircase_fp8_attn_bwd invalid geometry (T={T}, HW={HW}, khw={khw}, R={R})")
    if D <= 0 or D > 128 or D % 8 != 0:
        raise ValueError(f"g29::staircase_fp8_attn_bwd expects 0 < D <= 128 and D % 8 == 0, got D={D}")
    if B < 0 or H < 0 or (B * H) > 65535:
        raise ValueError(f"g29::staircase_fp8_attn_bwd requires 0 <= B*H <= 65535, got B={B}, H={H}")
    Lkv = _staircase_lkv(t, hw, khw_i, r)
    Lkv_p = ((Lkv + 127) // 128) * 128
    if Lq != r + t * hw:
        raise ValueError(f"g29::staircase_fp8_attn_bwd Lq={Lq} != {r + t * hw}")
    if tuple(out.shape) != tuple(dout.shape) or tuple(q_fp8.shape) != tuple(dout.shape):
        raise ValueError("g29::staircase_fp8_attn_bwd dout/out/q_fp8 shape mismatch")
    if tuple(k_fp8.shape) != (t, B, Lkv_p, H, D) or tuple(v_fp8.shape) != (t, B, Lkv_p, H, D):
        raise ValueError(f"g29::staircase_fp8_attn_bwd k_fp8/v_fp8 shape mismatch: got {tuple(k_fp8.shape)} vs {(t, B, Lkv_p, H, D)}")
    if tuple(lse.shape) != (B, H, Lq) or lse.dtype != torch.float32:
        raise ValueError("g29::staircase_fp8_attn_bwd lse shape/dtype mismatch")
    if tuple(qkv_scales.shape) != (t, 4) or qkv_scales.dtype != torch.float32:
        raise ValueError("g29::staircase_fp8_attn_bwd qkv_scales shape/dtype mismatch")
    if any(x.device != dout.device for x in (q_fp8, k_fp8, v_fp8, out, lse, qkv_scales)):
        raise ValueError("g29::staircase_fp8_attn_bwd device mismatch")
    for nm_t, ten in (("dout", dout), ("out", out), ("q_fp8", q_fp8), ("k_fp8", k_fp8), ("v_fp8", v_fp8), ("lse", lse), ("qkv_scales", qkv_scales)):
        _check_storage_extent(ten, nm_t)
    return B, H, Lq, Lkv, Lkv_p, D


def _quantize_qkv_causal_blhd_zero_atomic(
    q_bhld: torch.Tensor,
    k_bhld: torch.Tensor,
    v_bhld: torch.Tensor,
    *,
    T: int,
    HW: int,
    khw: int,
    R: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strictly causal (`0.0` future-frame leakage) per-frame `Q` + causal-prefix `% 128`-end-padded `(K, V)` FP8 quantizer."""
    qb = q_bhld.transpose(1, 2)
    kb = k_bhld.transpose(1, 2)
    vb = v_bhld.transpose(1, 2)
    assert qb.is_contiguous() and kb.is_contiguous() and vb.is_contiguous()
    dev = qb.device
    B, Lq, H, D = (int(x) for x in qb.shape)
    Lkv = int(kb.shape[1])
    Lkv_p = ((Lkv + 127) // 128) * 128
    hd = H * D
    t_i, hw_i, khw_i, r_i = int(T), int(HW), int(khw), int(R)
    first_q_end = r_i + hw_i
    first_kv_end = (r_i + khw_i) if t_i == 1 else (r_i + hw_i)

    blk = 1024
    max_parts = min(256, max(1, (2 * _num_sms(dev)) // max(t_i, 1)))
    q_chunk_max = B * max(first_q_end, hw_i) * hd
    kv_chunk_max = B * max(first_kv_end, khw_i) * hd
    cq = min(max_parts, max(1, _ceil_div(q_chunk_max, blk)))
    ck = min(max_parts, max(1, _ceil_div(kv_chunk_max, blk)))
    cv = ck

    pq = torch.empty((t_i, cq), device=dev, dtype=torch.float32)
    pk = torch.empty((t_i, ck), device=dev, dtype=torch.float32)
    pv = torch.empty((t_i, cv), device=dev, dtype=torch.float32)
    qkv_scales = torch.empty((t_i, 4), device=dev, dtype=torch.float32)
    inv_scales = torch.empty((t_i, 3), device=dev, dtype=torch.float32)

    q_fp8_b = torch.empty(qb.shape, device=dev, dtype=torch.float8_e4m3fn)
    k_fp8_5d = torch.empty((t_i, B, Lkv_p, H, D), device=dev, dtype=torch.float8_e4m3fn)
    v_fp8_5d = torch.empty((t_i, B, Lkv_p, H, D), device=dev, dtype=torch.float8_e4m3fn)

    with torch.cuda.device(dev):
        k1 = _g29_fp8_chunk_amax_part_kernel[(t_i, cq)](
            qb.reshape(-1), pq, B, Lq, hd, first_q_end, hw_i, BLOCK=blk, num_warps=4
        )
        _g29_fp8_chunk_amax_part_kernel[(t_i, ck)](
            kb.reshape(-1), pk, B, Lkv, hd, first_kv_end, khw_i, BLOCK=blk, num_warps=4
        )
        _g29_fp8_chunk_amax_part_kernel[(t_i, cv)](
            vb.reshape(-1), pv, B, Lkv, hd, first_kv_end, khw_i, BLOCK=blk, num_warps=4
        )
        _record_kernel("_g29_fp8_chunk_amax_part_kernel", f"dt{qb.dtype}_b{blk}", k1, dev)

        k2 = _g29_fp8_qkv_causal_scales_reduce_kernel[(1,)](
            pq, pk, pv, qkv_scales, inv_scales, t_i, cq, ck, cv, BLOCK_P=256, num_warps=1
        )
        _record_kernel("_g29_fp8_qkv_causal_scales_reduce_kernel", "bp256", k2, dev)

        q_ctas = min(256, max(1, _ceil_div(q_chunk_max, blk)))
        kv_ctas = min(256, max(1, _ceil_div(B * Lkv_p * hd, blk)))
        k3 = _g29_fp8_quant_per_frame_q_kernel[(t_i, q_ctas)](
            qb.reshape(-1), inv_scales, q_fp8_b.reshape(-1), B, Lq, hd, first_q_end, hw_i,
            Inv_stride=3, Inv_col=0, BLOCK=blk, num_warps=4,
        )
        _record_kernel("_g29_fp8_quant_per_frame_q_kernel", f"dt{qb.dtype}_is3_b{blk}", k3, dev)

        k4 = _g29_fp8_quant_kv_causal_pad128_kernel[(t_i, kv_ctas)](
            kb.reshape(-1), vb.reshape(-1), inv_scales, k_fp8_5d.reshape(-1), v_fp8_5d.reshape(-1),
            B, Lkv, Lkv_p, hd, first_kv_end, khw_i, BLOCK=blk, num_warps=4,
        )
        _record_kernel("_g29_fp8_quant_kv_causal_pad128_kernel", f"dt{kb.dtype}_b{blk}", k4, dev)

    return q_fp8_b.transpose(1, 2), k_fp8_5d, v_fp8_5d, qkv_scales


def _quantize_do_causal_blhd_zero_atomic(
    do_bhld: torch.Tensor,
    qkv_scales: torch.Tensor,
    sm_scale: float,
    *,
    T: int,
    HW: int,
    khw: int,
    R: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    dob = do_bhld.transpose(1, 2)
    assert dob.is_contiguous()
    dev = dob.device
    B, Lq, H, D = (int(x) for x in dob.shape)
    hd = H * D
    t_i, hw_i, khw_i, r_i = int(T), int(HW), int(khw), int(R)
    first_q_end = r_i + hw_i
    first_kv_end = (r_i + khw_i) if t_i == 1 else (r_i + hw_i)
    blk = 1024
    max_parts = min(256, max(1, (2 * _num_sms(dev)) // max(t_i, 1)))
    do_chunk_max = B * max(first_q_end, hw_i) * hd
    cdo = min(max_parts, max(1, _ceil_div(do_chunk_max, blk)))

    pdo = torch.empty((t_i, cdo), device=dev, dtype=torch.float32)
    bwd_scales = torch.empty((t_i, 3), device=dev, dtype=torch.float32)
    inv_do = torch.empty((t_i,), device=dev, dtype=torch.float32)
    do_fp8_b = torch.empty(dob.shape, device=dev, dtype=torch.float8_e4m3fn)

    with torch.cuda.device(dev):
        k1 = _g29_fp8_chunk_amax_part_kernel[(t_i, cdo)](
            dob.reshape(-1), pdo, B, Lq, hd, first_q_end, hw_i, BLOCK=blk, num_warps=4
        )
        _record_kernel("_g29_fp8_chunk_amax_part_kernel", f"dt{dob.dtype}_b{blk}", k1, dev)
        k2 = _g29_fp8_do_causal_scales_reduce_kernel[(1,)](
            pdo, qkv_scales, bwd_scales, inv_do, t_i, cdo, first_kv_end, khw_i, D, float(sm_scale), BLOCK_P=256, num_warps=1
        )
        _record_kernel("_g29_fp8_do_causal_scales_reduce_kernel", "bp256", k2, dev)
        q_ctas = min(256, max(1, _ceil_div(do_chunk_max, blk)))
        k3 = _g29_fp8_quant_per_frame_q_kernel[(t_i, q_ctas)](
            dob.reshape(-1), inv_do, do_fp8_b.reshape(-1), B, Lq, hd, first_q_end, hw_i,
            Inv_stride=1, Inv_col=0, BLOCK=blk, num_warps=4,
        )
        _record_kernel("_g29_fp8_quant_per_frame_q_kernel", f"dt{dob.dtype}_is1_b{blk}", k3, dev)

    return do_fp8_b.transpose(1, 2), bwd_scales


def _staircase_ref_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    T: int,
    HW: int,
    khw: int,
    R: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact strictly-causal CPU / non-sm_103 FP32 reference matching `g29::staircase_fp8_attn_fwd` output schema."""
    q_c = _clean_special_tensor(q)
    k_c = _clean_special_tensor(k)
    v_c = _clean_special_tensor(v)
    B, H, Lq, Lkv, D = _validate_staircase_fwd_meta(q_c, k_c, v_c, T, HW, khw, R)
    t_i = int(T)
    Lkv_p = ((Lkv + 127) // 128) * 128
    sm_scale = 1.0 / math.sqrt(float(max(D, 1)))
    if B == 0 or H == 0 or Lq == 0 or Lkv == 0:
        o_z = _blhd_empty(B, Lq, H, D, dtype=q_c.dtype, device=q_c.device)
        o_z.zero_()
        lse_z = torch.zeros((B, H, Lq), device=q_c.device, dtype=torch.float32)
        qf_z = _blhd_empty(B, Lq, H, D, dtype=torch.uint8, device=q_c.device)
        qf_z.zero_()
        kf_z = torch.zeros((t_i, B, Lkv_p, H, D), device=q_c.device, dtype=torch.uint8)
        vf_z = torch.zeros((t_i, B, Lkv_p, H, D), device=q_c.device, dtype=torch.uint8)
        sc_z = torch.full((t_i, 4), 1e-12, device=q_c.device, dtype=torch.float32)
        return o_z, lse_z, qf_z, kf_z, vf_z, sc_z

    ranges = staircase_frame_ranges(T, HW, khw, R)
    qf_b = torch.zeros((B, Lq, H, D), device=q_c.device, dtype=torch.float8_e4m3fn)
    kf_5d = torch.zeros((t_i, B, Lkv_p, H, D), device=q_c.device, dtype=torch.float8_e4m3fn)
    vf_5d = torch.zeros((t_i, B, Lkv_p, H, D), device=q_c.device, dtype=torch.float8_e4m3fn)
    qkv_sc = torch.empty((t_i, 4), device=q_c.device, dtype=torch.float32)
    out_b = torch.empty((B, Lq, H, D), device=q_c.device, dtype=q_c.dtype)
    lse = torch.empty((B, H, Lq), device=q_c.device, dtype=torch.float32)

    qf_f32 = q_c.float()
    kf_f32 = k_c.float()
    vf_f32 = v_c.float()

    def _finite_amax(x_s: torch.Tensor) -> torch.Tensor:
        ax = x_s.abs()
        return torch.where(torch.isfinite(ax), ax, torch.zeros_like(ax)).max().clamp_min(1e-12)

    def _quant_preserve_nonfinite(x_s: torch.Tensor, s_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sc = x_s / s_t
        q_f8 = torch.where(torch.isfinite(x_s), sc.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX), torch.full_like(sc, float("nan"))).to(
            torch.float8_e4m3fn
        )
        deq = q_f8.float() * s_t
        return q_f8, deq

    for idx_r, (q0_i, q1_i, kl) in enumerate(ranges):
        aq_t = _finite_amax(qf_f32[:, :, q0_i:q1_i])
        ak_t = _finite_amax(kf_f32[:, :, :kl])
        av_t = _finite_amax(vf_f32[:, :, :kl])
        sq_t = aq_t / FP8_E4M3_MAX
        sk_t = ak_t / FP8_E4M3_MAX
        sv_t = av_t / FP8_E4M3_MAX
        qkv_sc[idx_r, 0] = sq_t
        qkv_sc[idx_r, 1] = sk_t
        qkv_sc[idx_r, 2] = sv_t
        qkv_sc[idx_r, 3] = av_t

        qt_f8, qd_t = _quant_preserve_nonfinite(qf_f32[:, :, q0_i:q1_i], sq_t)
        kt_f8, kd_t = _quant_preserve_nonfinite(kf_f32[:, :, :kl], sk_t)
        vt_f8, vd_t = _quant_preserve_nonfinite(vf_f32[:, :, :kl], sv_t)
        qf_b[:, q0_i:q1_i].copy_(qt_f8.transpose(1, 2))
        kf_5d[idx_r, :, :kl].copy_(kt_f8.transpose(1, 2))
        vf_5d[idx_r, :, :kl].copy_(vt_f8.transpose(1, 2))

        scores = torch.matmul(qd_t, kd_t.transpose(-1, -2)) * sm_scale
        lse[:, :, q0_i:q1_i] = torch.logsumexp(scores, dim=-1)
        p = scores.softmax(dim=-1)
        o_slice = torch.matmul(p, vd_t).to(dtype=q_c.dtype)
        out_b[:, q0_i:q1_i].copy_(o_slice.transpose(1, 2))

    return out_b.transpose(1, 2), lse, qf_b.transpose(1, 2).view(torch.uint8), kf_5d.view(torch.uint8), vf_5d.view(torch.uint8), qkv_sc


def _staircase_ref_bwd(
    dout: torch.Tensor,
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    qkv_scales: torch.Tensor,
    T: int,
    HW: int,
    khw: int,
    R: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dout_c = _clean_special_tensor(dout)
    lse_c = _clean_special_tensor(lse)
    B, H, Lq, D = (int(x) for x in dout_c.shape)
    Lkv = _staircase_lkv(T, HW, khw, R)
    if B == 0 or H == 0 or Lq == 0 or Lkv == 0:
        dq_z = _blhd_empty(B, Lq, H, D, dtype=dout_c.dtype, device=dout_c.device)
        dk_z = _blhd_empty(B, Lkv, H, D, dtype=dout_c.dtype, device=dout_c.device)
        dv_z = _blhd_empty(B, Lkv, H, D, dtype=dout_c.dtype, device=dout_c.device)
        dq_z.zero_()
        dk_z.zero_()
        dv_z.zero_()
        return dq_z, dk_z, dv_z

    sm_scale = 1.0 / math.sqrt(float(D))
    dof = dout_c.float()

    dq_b = torch.zeros((B, Lq, H, D), device=dout_c.device, dtype=torch.float32)
    dk_b = torch.zeros((B, Lkv, H, D), device=dout_c.device, dtype=torch.float32)
    dv_b = torch.zeros((B, Lkv, H, D), device=dout_c.device, dtype=torch.float32)
    for idx_r, (q0_i, q1_i, kl) in enumerate(staircase_frame_ranges(T, HW, khw, R)):
        dof_t = dof[:, :, q0_i:q1_i]
        ado_t = torch.where(torch.isfinite(dof_t.abs()), dof_t.abs(), torch.zeros_like(dof_t)).max().clamp_min(1e-12)
        s_do_t = ado_t / FP8_E4M3_MAX
        dos = torch.where(
            torch.isfinite(dof_t),
            (dof_t / s_do_t).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).float() * s_do_t,
            dof_t,
        )

        sq_t, sk_t, sv_t = qkv_scales[idx_r, 0], qkv_scales[idx_r, 1], qkv_scales[idx_r, 2]
        qs = q_fp8[:, :, q0_i:q1_i].float() * sq_t
        ks = k_fp8[idx_r, :, :kl].transpose(1, 2).float() * sk_t
        vs = v_fp8[idx_r, :, :kl].transpose(1, 2).float() * sv_t
        lses = lse_c[:, :, q0_i:q1_i].unsqueeze(-1)
        scores = torch.matmul(qs, ks.transpose(-1, -2)) * sm_scale
        repair = ~torch.isfinite(lses) | (lses.abs() >= 75.0)
        p = torch.where(repair, scores.softmax(dim=-1), torch.exp((scores - lses).clamp(max=0.0)))
        dv_b[:, :kl] += torch.matmul(p.transpose(-1, -2), dos).transpose(1, 2)
        dp = torch.matmul(dos, vs.transpose(-1, -2))
        # Center before reducing so identical V rows give exactly zero dS.
        dp = dp - dp[..., :1]
        d_dot = (p * dp).sum(dim=-1, keepdim=True)
        ds = p * (dp - d_dot) * sm_scale
        dq_b[:, q0_i:q1_i] = torch.matmul(ds, ks).transpose(1, 2)
        dk_b[:, :kl] += torch.matmul(ds.transpose(-1, -2), qs).transpose(1, 2)
    return (
        dq_b.to(dtype=dout_c.dtype).transpose(1, 2),
        dk_b.to(dtype=dout_c.dtype).transpose(1, 2),
        dv_b.to(dtype=dout_c.dtype).transpose(1, 2),
    )


def _can_run_cudnn_fp8_staircase(dev: torch.device, dtype: torch.dtype, D: int, R: int, HW: int, khw: int = 2) -> bool:
    if (
        dev.type != "cuda"
        or (not _HAS_TRITON)
        or (not _HAS_CUDNN_GRAPH9)
        or (_CPROBE_PREBOUND is None)
        or dtype != torch.bfloat16
        or int(D) != 128
        or int(HW) < 2
        or (int(R) + int(HW) < 2)
        or (int(R) + int(khw) < 2)
    ):
        return False
    return _device_is_sm103(dev)


@torch.library.custom_op(f"{NS}::staircase_fp8_attn_fwd", mutates_args=())
def g29_staircase_fp8_attn_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    T: int,
    HW: int,
    khw: int,
    R: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, Lq, Lkv, D = _validate_staircase_fwd_meta(q, k, v, T, HW, khw, R)
    if B == 0 or H == 0 or Lq == 0 or Lkv == 0 or not _can_run_cudnn_fp8_staircase(q.device, q.dtype, D, R, HW, khw):
        return _staircase_ref_fwd(q, k, v, T, HW, khw, R)

    from gb300_speedup_lab.fp8_trunk import cudnn_fp8_sdpa_probe as cprobe
    from gb300_speedup_lab.fp8_trunk import fa3d_fused_fp8_sdpa as s15

    q_r = _as_blhd_ready(q)
    k_r = _as_blhd_ready(k)
    v_r = _as_blhd_ready(v)
    q_f8, k_f8_5d, v_f8_5d, qkv_sc = _quantize_qkv_causal_blhd_zero_atomic(q_r, k_r, v_r, T=T, HW=HW, khw=khw, R=R)

    sm_scale = 1.0 / math.sqrt(float(D))
    ranges = staircase_frame_ranges(T, HW, khw, R)
    o_full = _blhd_empty(B, Lq, H, D, dtype=torch.bfloat16, device=q.device)
    lse_full = torch.empty((B, H, Lq), device=q.device, dtype=torch.float32)

    with torch.cuda.device(q.device):
        c_vp = ctypes.c_void_p
        lib_g = cprobe._LIB_GRAPH
        dev_idx = _canonical_dev_key(q.device)[1]
        handle = cprobe._get_thread_handle(q.device)
        o_dt = cprobe._DT_BF16
        const_sc = s15._get_s15_const_scalars(q.device)
        amax_sink, dummy_ws = s15._get_s15_dev_scratch(q.device)

        q_s = tuple(int(s) for s in q_f8.stride())
        k_s = tuple(int(s) for s in k_f8_5d[0].transpose(1, 2).stride())
        acquired_fwd: list[Any] = []
        try:
            plans: list[tuple[int, int, int, int, Any]] = []
            max_ws = 0
            for idx_r, (q0_i, q1_i, kl) in enumerate(ranges):
                lq_i = q1_i - q0_i
                ent = cprobe._acquire_fwd_plan(handle, dev_idx, B, H, lq_i, kl, D, q_s, k_s, o_dt)
                acquired_fwd.append(ent)
                plans.append((idx_r, q0_i, q1_i, lq_i, ent.plan))
                if int(ent.ws_bytes) > max_ws:
                    max_ws = int(ent.ws_bytes)

            ws = dummy_ws if max_ws == 0 else torch.empty(max_ws, device=q.device, dtype=torch.uint8)
            ws_p = c_vp(ws.data_ptr())
            sm_c = ctypes.c_float(float(sm_scale))
            base_s = qkv_sc.data_ptr()
            base_c = const_sc.data_ptr()
            base_a = amax_sink.data_ptr()
            q_base = q_f8.data_ptr()
            o_base = o_full.data_ptr()
            hd_f8 = H * D
            hd_bf = H * D * 2

            for idx_r, q0_i, q1_i, lq_i, pl in plans:
                st_t = torch.empty((B, H, lq_i, 1), device=q.device, dtype=torch.float32)
                sc_t_base = base_s + idx_r * 16
                k_t_ptr = k_f8_5d[idx_r].data_ptr()
                v_t_ptr = v_f8_5d[idx_r].data_ptr()
                ptrs = (c_vp * 14)(
                    q_base + q0_i * hd_f8,
                    k_t_ptr,
                    v_t_ptr,
                    o_base + q0_i * hd_bf,
                    st_t.data_ptr(),
                    ctypes.addressof(sm_c),
                    sc_t_base + 0,
                    sc_t_base + 4,
                    sc_t_base + 8,
                    base_c + 0,
                    base_c + 4,
                    base_c + 8,
                    base_a + 0,
                    base_a + 4,
                )
                vp_i = c_vp()
                cprobe._chk(lib_g.cudnnBackendCreateDescriptor(cprobe._D_VP, ctypes.byref(vp_i)), "g29 fwd vp")
                try:
                    cprobe._chk(lib_g.cudnnBackendSetAttribute(vp_i, 1000, cprobe._T_INT64, 14, s15._S15_FWD_UIDS), "g29 fwd u")
                    cprobe._chk(lib_g.cudnnBackendSetAttribute(vp_i, 1001, cprobe._T_VOID_P, 14, ptrs), "g29 fwd p")
                    cprobe._chk(lib_g.cudnnBackendSetAttribute(vp_i, 1003, cprobe._T_VOID_P, 1, ctypes.byref(ws_p)), "g29 fwd ws")
                    cprobe._chk(lib_g.cudnnBackendFinalize(vp_i), "g29 fwd fin")
                    cprobe._chk(lib_g.cudnnBackendExecute(handle, pl, vp_i), "g29 fwd exec")
                finally:
                    lib_g.cudnnBackendDestroyDescriptor(vp_i)
                lse_full[:, :, q0_i:q1_i].copy_(st_t.squeeze(-1))
        finally:
            while acquired_fwd:
                cprobe._release_plan_entry(acquired_fwd.pop())

    _stat("stair_fp8_fwd")
    return o_full, lse_full, q_f8.view(torch.uint8), k_f8_5d.view(torch.uint8), v_f8_5d.view(torch.uint8), qkv_sc


@g29_staircase_fp8_attn_fwd_op.register_fake
def _g29_staircase_fp8_attn_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    T: int,
    HW: int,
    khw: int,
    R: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, Lq, Lkv, D = _validate_staircase_fwd_meta(q, k, v, T, HW, khw, R)
    Lkv_p = ((Lkv + 127) // 128) * 128
    t_i = int(T)
    return (
        _blhd_empty(B, Lq, H, D, dtype=q.dtype, device=q.device),
        torch.empty((B, H, Lq), device=q.device, dtype=torch.float32),
        _blhd_empty(B, Lq, H, D, dtype=torch.uint8, device=q.device),
        torch.empty((t_i, B, Lkv_p, H, D), device=q.device, dtype=torch.uint8),
        torch.empty((t_i, B, Lkv_p, H, D), device=q.device, dtype=torch.uint8),
        torch.empty((t_i, 4), device=q.device, dtype=torch.float32),
    )


@torch.library.custom_op(f"{NS}::staircase_fp8_attn_bwd", mutates_args=())
def g29_staircase_fp8_attn_bwd_op(
    dout: torch.Tensor,
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    qkv_scales: torch.Tensor,
    T: int,
    HW: int,
    khw: int,
    R: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, Lq, Lkv, Lkv_p, D = _validate_staircase_bwd_meta(
        dout, q_fp8, k_fp8, v_fp8, out, lse, qkv_scales, T, HW, khw, R
    )
    t, hw, khw_i, r = int(T), int(HW), int(khw), int(R)
    first_kv_end = (r + khw_i) if t == 1 else (r + hw)
    qf_v = q_fp8.view(torch.float8_e4m3fn) if q_fp8.dtype == torch.uint8 else q_fp8
    kf_v = k_fp8.view(torch.float8_e4m3fn) if k_fp8.dtype == torch.uint8 else k_fp8
    vf_v = v_fp8.view(torch.float8_e4m3fn) if v_fp8.dtype == torch.uint8 else v_fp8

    if B == 0 or H == 0 or Lq == 0 or Lkv == 0 or not _can_run_cudnn_fp8_staircase(dout.device, dout.dtype, D, R, HW, khw):
        return _staircase_ref_bwd(dout, qf_v, kf_v, vf_v, out, lse, qkv_scales, T, HW, khw, R)

    from gb300_speedup_lab.fp8_trunk import cudnn_fp8_sdpa_probe as cprobe
    from gb300_speedup_lab.fp8_trunk import fa3d_fused_fp8_sdpa as s15

    do_r = _as_blhd_ready(dout)
    o_r = _as_blhd_ready(out)
    qf_r = _as_blhd_ready(qf_v)
    kf_5d = _align16_contig(kf_v)
    vf_5d = _align16_contig(vf_v)
    lse_c = _align16_contig(lse)
    qkv_sc = _align16_contig(qkv_scales)

    sm_scale = 1.0 / math.sqrt(float(D))
    do_f8, bwd_sc = _quantize_do_causal_blhd_zero_atomic(do_r, qkv_sc, sm_scale, T=T, HW=HW, khw=khw, R=R)
    dev = dout.device
    ranges = staircase_frame_ranges(T, HW, khw, R)
    T_r = len(ranges)
    with torch.cuda.device(dev):
        # Each frame needs its own pre-quantization amax until the repair scan.
        amax_frames = torch.empty((T_r, 4), device=dev, dtype=torch.float32)
        dq_full = _blhd_empty(B, Lq, H, D, dtype=torch.bfloat16, device=dev)
        dk_all = torch.empty((T_r, B, Lkv_p, H, D), device=dev, dtype=torch.bfloat16)
        dv_all = torch.empty((T_r, B, Lkv_p, H, D), device=dev, dtype=torch.bfloat16)

        c_vp = ctypes.c_void_p
        lib_g = cprobe._LIB_GRAPH
        dev_idx = _canonical_dev_key(dev)[1]
        handle = cprobe._get_thread_handle(dev)
        o_dt = cprobe._DT_BF16
        const_sc = s15._get_s15_const_scalars(dev)
        _, dummy_ws = s15._get_s15_dev_scratch(dev)

        q_s = tuple(int(s) for s in qf_r.stride())
        k_s = tuple(int(s) for s in kf_5d[0].transpose(1, 2).stride())
        acquired_bwd: list[Any] = []
        try:
            plans_b: list[tuple[int, int, int, int, Any]] = []
            max_ws = 0
            for idx_r, (q0_i, q1_i, kl) in enumerate(ranges):
                lq_i = q1_i - q0_i
                kl_p = ((kl + 127) // 128) * 128
                ent_b = cprobe._acquire_bwd_plan(handle, dev_idx, B, H, lq_i, kl_p, D, q_s, k_s, o_dt)
                acquired_bwd.append(ent_b)
                plans_b.append((idx_r, q0_i, q1_i, lq_i, ent_b.plan))
                if int(ent_b.ws_bytes) > max_ws:
                    max_ws = int(ent_b.ws_bytes)

            ws = dummy_ws if max_ws == 0 else torch.empty(max_ws, device=dev, dtype=torch.uint8)
            ws_p = c_vp(ws.data_ptr())
            sm_c = ctypes.c_float(float(sm_scale))
            base_s = qkv_sc.data_ptr()
            base_b = bwd_sc.data_ptr()
            base_c = const_sc.data_ptr()
            q_base = qf_r.data_ptr()
            o_base = o_r.data_ptr()
            do_base = do_f8.data_ptr()
            dq_base = dq_full.data_ptr()
            hd_f8 = H * D
            hd_bf = H * D * 2

            for idx_r, q0_i, q1_i, lq_i, pl in plans_b:
                st_slice = _align16_contig(lse_c[:, :, q0_i:q1_i]).view(B, H, lq_i, 1)
                dk_t = dk_all[idx_r]
                dv_t = dv_all[idx_r]
                k_t_ptr = kf_5d[idx_r].data_ptr()
                v_t_ptr = vf_5d[idx_r].data_ptr()
                sc_t_base = base_s + idx_r * 16
                bwd_t_base = base_b + idx_r * 12
                base_a = amax_frames.data_ptr() + idx_r * 16
                ptrs = (c_vp * 27)(
                    q_base + q0_i * hd_f8,
                    k_t_ptr,
                    k_t_ptr,
                    v_t_ptr,
                    o_base + q0_i * hd_bf,
                    do_base + q0_i * hd_f8,
                    st_slice.data_ptr(),
                    dq_base + q0_i * hd_bf,
                    dk_t.data_ptr(),
                    dv_t.data_ptr(),
                    ctypes.addressof(sm_c),
                    sc_t_base + 0,
                    sc_t_base + 4,
                    sc_t_base + 8,
                    bwd_t_base + 0,
                    base_c + 0,
                    bwd_t_base + 8,
                    base_c + 4,
                    bwd_t_base + 4,
                    base_c + 8,
                    base_c + 8,
                    base_c + 8,
                    base_c + 8,
                    base_a + 0,
                    base_a + 4,
                    base_a + 8,
                    base_a + 12,
                )
                vp_i = c_vp()
                cprobe._chk(lib_g.cudnnBackendCreateDescriptor(cprobe._D_VP, ctypes.byref(vp_i)), "g29 bwd vp")
                try:
                    cprobe._chk(lib_g.cudnnBackendSetAttribute(vp_i, 1000, cprobe._T_INT64, 27, s15._S15_BWD_UIDS), "g29 bwd u")
                    cprobe._chk(lib_g.cudnnBackendSetAttribute(vp_i, 1001, cprobe._T_VOID_P, 27, ptrs), "g29 bwd p")
                    cprobe._chk(lib_g.cudnnBackendSetAttribute(vp_i, 1003, cprobe._T_VOID_P, 1, ctypes.byref(ws_p)), "g29 bwd ws")
                    cprobe._chk(lib_g.cudnnBackendFinalize(vp_i), "g29 bwd fin")
                    cprobe._chk(lib_g.cudnnBackendExecute(handle, pl, vp_i), "g29 bwd exec")
                finally:
                    lib_g.cudnnBackendDestroyDescriptor(vp_i)
        finally:
            while acquired_bwd:
                cprobe._release_plan_entry(acquired_bwd.pop())

        flags = torch.empty((B * H, T_r), device=dev, dtype=torch.int32)
        ck_flags = _g29_stair_repair_flags_kernel[(T_r, B * H)](
            lse_c, amax_frames, bwd_sc, flags, Lq, r, hw, BLOCK=256, num_warps=1,
        )
        _record_kernel("_g29_stair_repair_flags_kernel", "b256", ck_flags, dev)
        maxima = torch.empty_like(lse_c)
        inv_sums = torch.empty_like(lse_c)
        deltas = torch.empty_like(lse_c)
        for kv in (False, True):
            grid = (min(128, Lkv if kv else r + hw), B * H, T_r)
            ck_fix = _g29_stair_repair_kernel[grid](
                flags, qf_r, kf_5d, vf_5d, do_f8, deltas, qkv_sc, bwd_sc, maxima, inv_sums,
                dq_full, dk_all, dv_all, H, Lq, Lkv_p, r, hw, first_kv_end, khw_i, float(sm_scale),
                KV=kv, num_warps=1,
            )
            _record_kernel("_g29_stair_repair_kernel", f"kv{int(kv)}", ck_fix, dev)

        dk_out_b = torch.empty((B, Lkv, H, D), device=dev, dtype=torch.bfloat16)
        dv_out_b = torch.empty((B, Lkv, H, D), device=dev, dtype=torch.bfloat16)
        ck_sum = _g29_stair_dkv_fixed_stride_sum_kernel[(_ceil_div(Lkv, 16), B * H, 2)](
            dk_all,
            dv_all,
            dk_out_b,
            dv_out_b,
            B,
            Lkv,
            Lkv_p,
            T_r,
            H,
            first_kv_end,
            khw_i,
            D=D,
            BLOCK_L=16,
            num_warps=4,
        )
        _record_kernel("_g29_stair_dkv_fixed_stride_sum_kernel", f"d{D}", ck_sum, dev)

    _stat("stair_fp8_bwd")
    return dq_full, dk_out_b.transpose(1, 2), dv_out_b.transpose(1, 2)


@g29_staircase_fp8_attn_bwd_op.register_fake
def _g29_staircase_fp8_attn_bwd_fake(
    dout: torch.Tensor,
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    qkv_scales: torch.Tensor,
    T: int,
    HW: int,
    khw: int,
    R: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, Lq, Lkv, _Lkv_p, D = _validate_staircase_bwd_meta(
        dout, q_fp8, k_fp8, v_fp8, out, lse, qkv_scales, T, HW, khw, R
    )
    return (
        _blhd_empty(B, Lq, H, D, dtype=dout.dtype, device=dout.device),
        _blhd_empty(B, Lkv, H, D, dtype=dout.dtype, device=dout.device),
        _blhd_empty(B, Lkv, H, D, dtype=dout.dtype, device=dout.device),
    )


def _stair_fp8_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    q, k, v, T, HW, khw, R = inputs
    if q.dtype == torch.float16 and (q.requires_grad or k.requires_grad or v.requires_grad):
        raise ValueError("g29::staircase_fp8_attn_fwd rejects FP16 autograd (per-frame partials can overflow FP16)")
    out, lse, q_fp8, k_fp8, v_fp8, qkv_scales = output
    ctx.mark_non_differentiable(lse, q_fp8, k_fp8, v_fp8, qkv_scales)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(q_fp8, k_fp8, v_fp8, out, lse, qkv_scales)
    ctx.geom = (int(T), int(HW), int(khw), int(R))


def _stair_fp8_bwd_dispatch(
    ctx: Any,
    dout: torch.Tensor | None,
    _dlse: Any,
    _dqf: Any,
    _dkf: Any,
    _dvf: Any,
    _dsc: Any,
) -> tuple[Any, ...]:
    if dout is None or not any(ctx.needs_input_grad[:3]):
        return (None, None, None, None, None, None, None)
    q_fp8, k_fp8, v_fp8, out, lse, qkv_scales = ctx.saved_tensors
    T, HW, khw, R = ctx.geom
    dq, dk, dv = g29_staircase_fp8_attn_bwd_op(dout.to(dtype=out.dtype), q_fp8, k_fp8, v_fp8, out, lse, qkv_scales, T, HW, khw, R)
    return (
        dq if ctx.needs_input_grad[0] else None,
        dk if ctx.needs_input_grad[1] else None,
        dv if ctx.needs_input_grad[2] else None,
        None,
        None,
        None,
        None,
    )


g29_staircase_fp8_attn_fwd_op.register_autograd(_stair_fp8_bwd_dispatch, setup_context=_stair_fp8_setup_ctx)


def _stair_fp8_fwd_ac(q, k, v, T, HW, khw, R):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        qq = q.to(dt) if (q.is_cuda and q.dtype in (torch.float32, torch.float16, torch.bfloat16) and q.dtype != dt) else q
        kk = k.to(dt) if (k.is_cuda and k.dtype in (torch.float32, torch.float16, torch.bfloat16) and k.dtype != dt) else k
        vv = v.to(dt) if (v.is_cuda and v.dtype in (torch.float32, torch.float16, torch.bfloat16) and v.dtype != dt) else v
        return g29_staircase_fp8_attn_fwd_op(qq, kk, vv, T, HW, khw, R)


def _stair_fp8_bwd_ac(dout, q_fp8, k_fp8, v_fp8, out, lse, qkv_scales, T, HW, khw, R):
    with torch.amp.autocast("cuda", enabled=False):
        return g29_staircase_fp8_attn_bwd_op(dout, q_fp8, k_fp8, v_fp8, out, lse, qkv_scales, T, HW, khw, R)


_G29_AC_LIB.impl("staircase_fp8_attn_fwd", _stair_fp8_fwd_ac, "AutocastCUDA")
_G29_AC_LIB.impl("staircase_fp8_attn_bwd", _stair_fp8_bwd_ac, "AutocastCUDA")


def _cudnn_sdpa_allowed_eager() -> bool:
    if torch.compiler.is_compiling():
        return True
    if not (torch.backends.cuda.cudnn_sdp_enabled() and torch.backends.cudnn.enabled):
        return False
    if os.environ.get("TORCH_CUDNN_SDPA_ENABLED", "1") == "0":
        return False
    return True


def _autocast_sdpa_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not torch.is_autocast_enabled("cuda"):
        return q, k, v
    dt = torch.get_autocast_dtype("cuda")

    def _c(x: torch.Tensor) -> torch.Tensor:
        ok = isinstance(x, torch.Tensor) and x.is_cuda and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
        return x.to(dt) if (ok and x.dtype != dt) else x

    return _c(q), _c(k), _c(v)


def g29_staircase_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    desc: Any,
    *,
    use_fp8: bool = True,
) -> torch.Tensor:
    """Dynamo-traceable `% 128`-end-padded FP8 (or lossless BF16 `G28-A2`) block-causal staircase attention."""
    q2, k2, v2 = _autocast_sdpa_qkv(q, k, v)
    rec = reconcile_staircase_desc(desc, L_q=int(q2.shape[2]), L_kv=int(k2.shape[2])) if q2.ndim == 4 and k2.ndim == 4 else None
    if (
        rec is not None
        and q2.is_cuda
        and k2.is_cuda
        and v2.is_cuda
        and q2.device == k2.device == v2.device
        and q2.dtype == k2.dtype == v2.dtype
        and tuple(k2.shape) == tuple(v2.shape)
        and int(q2.shape[0]) == int(k2.shape[0]) > 0
        and int(q2.shape[1]) == int(k2.shape[1]) > 0
        and int(q2.shape[3]) == int(k2.shape[3]) == 128
        and q2.stride(-1) == 1
        and k2.stride(-1) == 1
        and v2.stride(-1) == 1
        and (rec.R + rec.HW >= 2)
        and (rec.R + rec.khw >= 2)
        and _cudnn_sdpa_allowed_eager()
    ):
        if use_fp8 and q2.dtype == torch.bfloat16 and _can_run_cudnn_fp8_staircase(q2.device, q2.dtype, 128, rec.R, rec.HW, rec.khw):
            return g29_staircase_fp8_attn_fwd_op(q2, k2, v2, rec.T, rec.HW, rec.khw, rec.R)[0]
        if (
            (not use_fp8)
            and q2.dtype == torch.bfloat16
            and _device_is_sm103(q2.device)
            and (_G28A2_PREBOUND is not None)
            and (rec.T > 1 or rec.khw == rec.HW)
        ):
            _stat("stair_bf16_fwd")
            if torch.is_grad_enabled() and (q2.requires_grad or k2.requires_grad or v2.requires_grad):
                _stat("stair_bf16_bwd")
            return torch.ops.g28a2.staircase_attn_fwd(q2, k2, v2, rec.T, rec.HW, rec.khw, rec.R)[0]

    _stat("stair_fallback")
    eff = rec if rec is not None else desc
    m_dense = dense_staircase_mask(int(eff.T), int(eff.HW), int(eff.khw), int(eff.R), q.device)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=m_dense)


def _mixer_has_observing_hooks(mx: Any) -> bool:
    return bool(
        (mx is not None and getattr(mx, "_forward_pre_hooks", None))
        or (mx is not None and getattr(mx, "_forward_hooks", None))
        or getattr(nn.modules.module, "_global_forward_pre_hooks", None)
        or getattr(nn.modules.module, "_global_forward_hooks", None)
    )


class _G29BlockMaskShim:
    """Copy/pickle-safe instance `_get_block_causal_mask` shim returning `G29StaircaseMask` while live."""

    def __init__(self, owner: Any = None, orig_fn: Any = None) -> None:
        self.live = False
        self.refs = 0
        self._owner = weakref.ref(owner) if owner is not None else None
        self._had_instance_attr = owner is not None and "_get_block_causal_mask" in owner.__dict__
        self._was_bound = getattr(orig_fn, "__self__", None) is owner and hasattr(orig_fn, "__func__")
        self._orig_unbound = orig_fn.__func__ if self._was_bound else orig_fn
        self._dense_cache: dict[tuple[Any, ...], torch.Tensor] = {}

    def owned_by(self, blk: Any) -> bool:
        return self._owner is not None and self._owner() is blk

    def __call__(
        self,
        T: int,
        HW: int,
        device: Any = None,
        *,
        n_prefix_tokens: int = 0,
        kv_hw: int | None = None,
    ) -> Any:
        desc = make_g29_staircase_mask(T, HW, kv_hw, n_prefix_tokens)
        blk = self._owner() if self._owner is not None else None
        mx = getattr(blk, "mixer", None) if blk is not None else None
        has_hooks = _mixer_has_observing_hooks(mx)
        if self.live and (not has_hooks):
            return desc
        if not self.live and callable(self._orig_unbound):
            # The scratch block only accepts the three positional arguments.
            owner_args = (blk,) if blk is not None and self._was_bound else ()
            extra = dict(n_prefix_tokens=n_prefix_tokens, kv_hw=kv_hw) if n_prefix_tokens or kv_hw is not None else {}
            mask = self._orig_unbound(*owner_args, T, HW, device, **extra)
            return mask.clone() if isinstance(mask, torch.Tensor) else mask
        if self.live and has_hooks:
            _stat("stair_fallback")
        dev = torch.device(device) if device is not None else torch.device("cpu")
        if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
            dev = torch.device("cuda", torch.cuda.current_device())
        key = (desc, dev.type, dev.index)
        from torch._guards import detect_fake_mode

        cacheable = (not torch.compiler.is_compiling()) and (detect_fake_mode() is None)
        m = self._dense_cache.get(key) if cacheable else None
        if m is None:
            m = dense_staircase_mask(desc.T, desc.HW, desc.khw, desc.R, dev)
            if cacheable and type(m) is torch.Tensor and (not m.is_meta) and (not m.is_inference()):
                self._dense_cache = {key: m}
        # A mixer pre-hook may edit this mask before the strict mask is fetched again.
        return m.clone()

    def _dead_copy(self, new_owner: Any = None) -> "_G29BlockMaskShim":
        shim = _G29BlockMaskShim(owner=new_owner, orig_fn=self._orig_unbound)
        shim._was_bound = self._was_bound
        shim._had_instance_attr = self._had_instance_attr
        return shim

    def __copy__(self) -> "_G29BlockMaskShim":
        return self._dead_copy()

    def __deepcopy__(self, memo: dict[int, Any]) -> "_G29BlockMaskShim":
        orig_owner = self._owner() if self._owner is not None else None
        new_owner = memo.get(id(orig_owner)) if orig_owner is not None else None
        return self._dead_copy(new_owner=new_owner)

    def __reduce__(self) -> Any:
        return (_G29BlockMaskShim, ())


# Token-keyed per-mixer FP8 vs BF16 staircase mode & owning causal-block table (`#3262 P1-9`, `#3264 P0-2, P1-14`):
# One installation can cover multiple causal blocks sharing the same mixer.
_INSTALLED_MIXER_FP8_PREF: dict[int, tuple[
    weakref.ReferenceType[Any], list[tuple[object, weakref.ReferenceType[Any]]], list[tuple[object, bool]],
]] = {}
_INSTALLED_CAUSAL_BLOCKS: dict[int, tuple[weakref.ReferenceType[Any], set[object]]] = {}
_MIXER_CLS_STATE: dict[str, Any] = {
    "cls_refs": {},
    "sdpa_shims": {},
    "sdpa_buried": {},
    "fwd_shims": {},
    "fwd_buried": {},
    "fqkv_shims": {},
    "fqkv_buried": {},
    "blk_cls_refs": {},
    "blk_shims": {},
    "blk_buried": {},
}


def _register_mixer_pref(mx: Any, blk: Any | None, tok: object, use_fp8: bool) -> int:
    mid = id(mx)
    owners = [(tok, weakref.ref(blk))] if blk is not None else []
    ent = _INSTALLED_MIXER_FP8_PREF.get(mid)
    if ent is not None and ent[0]() is mx:
        prefs = [pair for pair in ent[2] if pair[0] is not tok]
        prefs.append((tok, bool(use_fp8)))
        _INSTALLED_MIXER_FP8_PREF[mid] = (ent[0], ent[1] + owners, prefs)
        return mid

    def _evict(_r: Any, _mid: int = mid) -> None:
        cur = _INSTALLED_MIXER_FP8_PREF.get(_mid)
        if cur is not None and cur[0] is _r:
            _INSTALLED_MIXER_FP8_PREF.pop(_mid, None)

    _INSTALLED_MIXER_FP8_PREF[mid] = (weakref.ref(mx, _evict), owners, [(tok, bool(use_fp8))])
    return mid


def _unregister_mixer_pref_tok(mid: int, tok: object) -> None:
    ent = _INSTALLED_MIXER_FP8_PREF.get(mid)
    if ent is None:
        return
    prefs = [pair for pair in ent[2] if pair[0] is not tok]
    if not prefs:
        _INSTALLED_MIXER_FP8_PREF.pop(mid, None)
    else:
        owners = [pair for pair in ent[1] if pair[0] is not tok]
        _INSTALLED_MIXER_FP8_PREF[mid] = (ent[0], owners, prefs)


def _causal_mixer_owner(mx: Any) -> Any | None:
    ent = _INSTALLED_MIXER_FP8_PREF.get(id(mx))
    if ent is not None and ent[0]() is mx:
        for _, ref in reversed(ent[1]):
            blk = ref()
            if blk is not None and getattr(blk, "mixer", None) is mx and getattr(blk, "causal_temporal", False):
                return blk
    return None


def _register_causal_block_tok(blk: Any, tok: object) -> int:
    bid = id(blk)
    ent = _INSTALLED_CAUSAL_BLOCKS.get(bid)
    if ent is not None and ent[0]() is blk:
        ent[1].add(tok)
        return bid

    def _evict(_r: Any, _bid: int = bid) -> None:
        cur = _INSTALLED_CAUSAL_BLOCKS.get(_bid)
        if cur is not None and cur[0] is _r:
            _INSTALLED_CAUSAL_BLOCKS.pop(_bid, None)

    _INSTALLED_CAUSAL_BLOCKS[bid] = (weakref.ref(blk, _evict), {tok})
    return bid


def _unregister_causal_block_tok(bid: int, tok: object) -> None:
    ent = _INSTALLED_CAUSAL_BLOCKS.get(bid)
    if ent is None:
        return
    ent[1].discard(tok)
    if not ent[1]:
        _INSTALLED_CAUSAL_BLOCKS.pop(bid, None)


def _make_g29_blk_asym_topk_shim(orig: Any, refs_box: list[int]) -> Any:
    """Reject non-interleaved `asym_kv_topk_k > 0` at `VOSHybridBlock._forward_fa_asym_topk` (`#3262 P0-2`, `#3264 P0-1`)."""

    @functools.wraps(orig)
    def _g29_blk_forward_fa_asym_topk(self_blk: Any, *args: Any, **kwargs: Any) -> Any:
        if refs_box[0] > 0:
            ent_b = _INSTALLED_CAUSAL_BLOCKS.get(id(self_blk))
            if ent_b is not None and ent_b[0]() is self_blk and bool(getattr(self_blk, "causal_temporal", False)):
                thw = kwargs.get("thw")
                if thw is None and len(args) >= 5:
                    thw = args[4]
                t_frames = int(thw[0]) if (isinstance(thw, (tuple, list)) and len(thw) >= 1) else 2
                mx = getattr(self_blk, "mixer", None)
                if t_frames > 1 and int(getattr(mx, "asym_kv_topk_k", 0) or 0) > 0:
                    raise ValueError(
                        "Causal VOSHybridBlock with asym_kv_topk_k > 0 is non-interleaved and violates temporal causality"
                    )
        return orig(self_blk, *args, **kwargs)

    _g29_blk_forward_fa_asym_topk._g29_orig = orig  # type: ignore[attr-defined]
    return _g29_blk_forward_fa_asym_topk


def _make_g29_blk_qkv_shim(orig: Any, refs_box: list[int]) -> Any:
    """Recognize the block's fused dense/pooled projections, which bypass mixer.forward."""

    @functools.wraps(orig)
    def _g29_run_norm1_qkv_pending(self_blk: Any, *args: Any, **kwargs: Any) -> Any:
        result = orig(self_blk, *args, **kwargs)
        # The top-K branch defers projection and returns None for Q, K and V.
        if refs_box[0] > 0 and self_blk.kind == "A" and result[2] is not None:
            ent = _INSTALLED_CAUSAL_BLOCKS.get(id(self_blk))
            if ent is not None and ent[0]() is self_blk:
                _TLS.g29_fused_kv = (
                    weakref.ref(self_blk.mixer), weakref.ref(result[3]), weakref.ref(result[4]),
                    kwargs["thw"], kwargs["n_prefix_tokens"],
                )
        return result

    _g29_run_norm1_qkv_pending._g29_orig = orig  # type: ignore[attr-defined]
    return _g29_run_norm1_qkv_pending


_BLOCK_SHIM_FACTORIES = {
    "_forward_fa_asym_topk": _make_g29_blk_asym_topk_shim,
    "_run_norm1_qkv_pending": _make_g29_blk_qkv_shim,
}


def _make_g29_run_sdpa_shim(orig: Any, refs_box: list[int]) -> Any:
    @functools.wraps(orig)
    def _g29_run_sdpa(
        self_fa: Any,
        q_sdpa: torch.Tensor,
        k_sdpa: torch.Tensor,
        v_sdpa: torch.Tensor,
        *,
        attn_mask: Any = None,
        is_causal: bool = False,
        **extra: Any,
    ) -> torch.Tensor:
        if refs_box[0] > 0 and is_staircase_descriptor(attn_mask):
            ent = _INSTALLED_MIXER_FP8_PREF.get(id(self_fa))
            live_owner = ent is not None and ent[0]() is self_fa and bool(ent[2])
            is_ours = live_owner or isinstance(attn_mask, G29StaircaseMask)
            if is_ours:
                use_fp8 = bool(ent[2][-1][1]) if live_owner else True  # type: ignore[index]
                ok = (
                    (not is_causal)
                    and (not extra)
                    and (getattr(self_fa, "_sdpa_override", None) is None)
                    and (not bool(getattr(self_fa, "enable_gqa", False)))
                )
                if ok:
                    return g29_staircase_attention(q_sdpa, k_sdpa, v_sdpa, attn_mask, use_fp8=use_fp8)
                _stat("stair_fallback")
                rec = reconcile_staircase_desc(attn_mask, L_q=int(q_sdpa.shape[2]), L_kv=int(k_sdpa.shape[2]))
                eff = rec if rec is not None else attn_mask
                m_d = dense_staircase_mask(int(eff.T), int(eff.HW), int(eff.khw), int(eff.R), q_sdpa.device)
                return orig(self_fa, q_sdpa, k_sdpa, v_sdpa, attn_mask=m_d, is_causal=False, **extra)
        return orig(self_fa, q_sdpa, k_sdpa, v_sdpa, attn_mask=attn_mask, is_causal=is_causal, **extra)

    _g29_run_sdpa._g29_orig = orig  # type: ignore[attr-defined]
    return _g29_run_sdpa


def _synth_missing_causal_mask_for_mixer(
    self_fa: Any,
    thw: Any,
    n_prefix_tokens: int,
    dev: torch.device,
    *,
    actual_lq: int,
    actual_lkv: int | None = None,
    unverified_kv: bool = False,
) -> Any:
    """Build an explicit frame mask even when upstream pooled SDPA disables is_causal."""
    blk = _causal_mixer_owner(self_fa)
    if blk is None:
        return None
    if not (isinstance(thw, (tuple, list)) and len(thw) == 3):
        raise ValueError("Causal FlashAttention3D requires grid_thw=(T, H, W)")
    t_i, h_i, w_i = int(thw[0]), int(thw[1]), int(thw[2])
    r_i = int(n_prefix_tokens or 0)
    hw_i = h_i * w_i
    if min(t_i, h_i, w_i) < 1 or r_i < 0 or actual_lq != r_i + t_i * hw_i:
        raise ValueError("Causal FlashAttention3D grid_thw and prefix disagree with query length")
    kv_hw: int | None = None
    if t_i == 1:
        if actual_lkv is not None:
            kv_hw = int(actual_lkv) - r_i
    else:
        s_r = max(1, int(getattr(self_fa, "asym_kv_stride", 2)))
        pooled_hw = ((h_i + s_r - 1) // s_r) * ((w_i + s_r - 1) // s_r)
        min_hw = int(getattr(self_fa, "asym_kv_min_hw", 2))
        if actual_lkv is not None:
            rem = int(actual_lkv) - (r_i + hw_i)
            topk_enabled = int(getattr(self_fa, "asym_kv_topk_k", 0) or 0) > 0
            if rem == (t_i - 1) * pooled_hw:
                kv_hw = pooled_hw
            elif unverified_kv and topk_enabled:
                raise ValueError("Causal FlashAttention3D cannot verify frame order with asym_kv_topk_k > 0")
            elif rem == (t_i - 1) * hw_i:
                kv_hw = hw_i
            else:
                raise ValueError("Causal FlashAttention3D KV length is incompatible with grid_thw")
            if t_i > 2 and kv_hw > 1 and unverified_kv:
                # build_asym_kv_topk can override both stride and K. All
                # pooled frames precede the selected tokens. For query t,
                # only the first t slots after frame 0 are guaranteed safe
                # across all splits (at least one pooled token per frame).
                # The final frame can still attend to the entire sequence.
                frame = (torch.arange(actual_lq, device=dev) - r_i).clamp_min(0) // hw_i
                limit = torch.where(frame == t_i - 1, actual_lkv, r_i + hw_i + frame)
                return (torch.arange(actual_lkv, device=dev) < limit[:, None])[None, None]
        elif bool(getattr(self_fa, "asym_kv_pool", False)) and min(h_i, w_i) >= min_hw:
            kv_hw = pooled_hw
    return blk._get_block_causal_mask(t_i, hw_i, dev, n_prefix_tokens=r_i, kv_hw=kv_hw)


def _combine_staircase_mask(strict: Any, supplied: Any, dev: torch.device) -> Any:
    if supplied is None or is_staircase_descriptor(supplied):
        return strict.clone() if isinstance(strict, torch.Tensor) else strict
    if is_staircase_descriptor(strict):
        strict = dense_staircase_mask(strict.T, strict.HW, strict.khw, strict.R, dev)
    if supplied.dtype == torch.bool:
        return strict & supplied
    return torch.where(strict, supplied, float("-inf"))


def _make_g29_fa3d_fwd_shim(orig: Any, refs_box: list[int]) -> Any:
    sal_idx: int | None = None
    thw_idx: int | None = None
    r_idx: int | None = None
    with contextlib.suppress(Exception):
        params = list(inspect.signature(orig).parameters.keys())
        if "salience_map" in params and params.index("salience_map") >= 1:
            sal_idx = params.index("salience_map") - 1
        if "grid_thw" in params and params.index("grid_thw") >= 1:
            thw_idx = params.index("grid_thw") - 1
        if "n_prefix_tokens" in params and params.index("n_prefix_tokens") >= 1:
            r_idx = params.index("n_prefix_tokens") - 1

    @functools.wraps(orig)
    def _g29_fa3d_forward(self_fa: Any, *args: Any, **kwargs: Any) -> Any:
        projects_kv = False
        am = kwargs.get("attn_mask")
        sal_val = kwargs.get("salience_map", args[sal_idx] if (sal_idx is not None and len(args) > sal_idx) else None)
        thw_val = kwargs.get("grid_thw", args[thw_idx] if (thw_idx is not None and len(args) > thw_idx) else None)
        r_val = int(kwargs.get("n_prefix_tokens", args[r_idx] if (r_idx is not None and len(args) > r_idx) else 0) or 0)
        x_in = args[0] if args else kwargs.get("x")
        if thw_val is None and isinstance(x_in, torch.Tensor) and x_in.ndim == 5:
            thw_val = (int(x_in.shape[1]), int(x_in.shape[2]), int(x_in.shape[3]))

        if refs_box[0] > 0:
            is_causal_owned = _causal_mixer_owner(self_fa) is not None
            t_frames = int(thw_val[0]) if (isinstance(thw_val, (tuple, list)) and len(thw_val) >= 1) else (int(am.T) if isinstance(am, G29StaircaseMask) else 1)
            if (is_causal_owned or isinstance(am, G29StaircaseMask)) and t_frames > 1:
                if int(getattr(self_fa, "asym_kv_topk_k", 0) or 0) > 0 and sal_val is not None:
                    raise ValueError(
                        "Causal FlashAttention3D with asym_kv_topk_k > 0 is non-interleaved and violates temporal causality"
                    )
            if is_causal_owned and isinstance(x_in, torch.Tensor):
                # The underlying 5D path always uses the physical frame layout.
                if x_in.ndim == 5:
                    if tuple(thw_val) != tuple(x_in.shape[1:4]) or r_val:
                        raise ValueError("Causal FlashAttention3D grid_thw or prefix conflicts with 5D input")
                    actual_lq = int(x_in.shape[1] * x_in.shape[2] * x_in.shape[3])
                else:
                    actual_lq = int(x_in.shape[1])
                external = kwargs.get("external_kv")
                projects_kv = external is None
                actual_lkv = int(external[0].shape[1]) if external is not None else None
                if actual_lkv is None and isinstance(am, torch.Tensor) and am.shape[-1] > 1:
                    # A full-length mask disables pooling in FlashAttention3D.
                    actual_lkv = int(am.shape[-1])
                syn = _synth_missing_causal_mask_for_mixer(
                    self_fa, thw_val, r_val, x_in.device, actual_lq=actual_lq, actual_lkv=actual_lkv,
                    unverified_kv=external is not None,
                )
                if syn is not None:
                    am = _combine_staircase_mask(syn, am, x_in.device)
                    kwargs["attn_mask"] = am
            if am is not None and (is_causal_owned or is_staircase_descriptor(am)):
                kwargs["is_causal"] = False

        if isinstance(am, G29StaircaseMask):
            if refs_box[0] <= 0 or kwargs.get("external_kv") is not None or _mixer_has_observing_hooks(self_fa):
                x = args[0] if args else kwargs.get("x")
                kwargs = dict(kwargs)
                kwargs["attn_mask"] = dense_staircase_mask(am.T, am.HW, am.khw, am.R, x.device)
                _stat("stair_fallback")
        if projects_kv:
            # Only this forward constructs ordinary frame-ordered KV. Bind
            # that fact to its mixer and exact mask for the nested QKV call.
            previous = getattr(_TLS, "g29_projection", None)
            _TLS.g29_projection = (self_fa, kwargs["attn_mask"])
            try:
                return orig(self_fa, *args, **kwargs)
            finally:
                _TLS.g29_projection = previous
        return orig(self_fa, *args, **kwargs)

    _g29_fa3d_forward._g29_orig = orig  # type: ignore[attr-defined]
    return _g29_fa3d_forward


def _make_g29_fa3d_fqkv_shim(orig: Any, refs_box: list[int]) -> Any:
    """Synthesize dropped causal mask on `b300_400m_scratch` flat-register `FlashAttention3D._forward_from_qkv` (`#3264 P0-2`)."""

    @functools.wraps(orig)
    def _g29_fa3d_forward_from_qkv(self_fa: Any, *args: Any, **kwargs: Any) -> Any:
        if refs_box[0] > 0:
            thw_val = kwargs.get("thw")
            r_val = int(kwargs.get("n_prefix_tokens", 0) or 0)
            q_flat = args[0] if len(args) >= 1 else kwargs.get("q_flat")
            k_flat = args[1] if len(args) >= 2 else kwargs.get("k_flat")
            if isinstance(q_flat, torch.Tensor) and isinstance(k_flat, torch.Tensor):
                # Neither RoPE rank nor a dense length proves frame order.
                # A caller can squeeze batched RoPE or override both K and stride.
                projection = getattr(_TLS, "g29_projection", None)
                internal = (
                    projection is not None and projection[0] is self_fa
                    and projection[1] is kwargs.get("attn_mask")
                )
                fused = getattr(_TLS, "g29_fused_kv", None)
                if not internal and fused is not None and fused[0]() is self_fa:
                    v_flat = args[2] if len(args) >= 3 else kwargs.get("v_flat")
                    internal = (
                        fused[1]() is k_flat and fused[2]() is v_flat
                        and fused[3] == thw_val and fused[4] == r_val
                    )
                    _TLS.g29_fused_kv = None
                syn = _synth_missing_causal_mask_for_mixer(
                    self_fa, thw_val, r_val, q_flat.device, actual_lq=int(q_flat.shape[1]), actual_lkv=int(k_flat.shape[1]),
                    unverified_kv=not internal,
                )
                if syn is not None:
                    kwargs["attn_mask"] = _combine_staircase_mask(syn, kwargs.get("attn_mask"), q_flat.device)
        if refs_box[0] > 0 and kwargs.get("attn_mask") is not None:
            ent = _INSTALLED_MIXER_FP8_PREF.get(id(self_fa))
            if (ent is not None and ent[0]() is self_fa) or is_staircase_descriptor(kwargs["attn_mask"]):
                kwargs["is_causal"] = False
        return orig(self_fa, *args, **kwargs)

    _g29_fa3d_forward_from_qkv._g29_orig = orig  # type: ignore[attr-defined]
    return _g29_fa3d_forward_from_qkv


# =============================================================================
# Section 3 (`Opt B3` + Strict Causality Guard): Multi-GA QM-K2 CUDAGraph & `0.0` Future Leakage
# =============================================================================


class _G29MethodPreHookShim:
    """Zero-strong-owner-ref, `deepcopy`/pickle-safe instance method pre-hook shim (`#3262 P2-8/9`)."""

    def __init__(
        self,
        owner: Any = None,
        attr_nm: str = "zero_grad",
        had_in_dict: bool = False,
        prev_unbound: Any = None,
        prev_was_bound: bool = True,
    ) -> None:
        self._owner_ref = weakref.ref(owner) if owner is not None else None
        self._attr_nm = str(attr_nm)
        self._had_in_dict = bool(had_in_dict)
        self._prev_unbound = prev_unbound
        self._prev_was_bound = bool(prev_was_bound)
        self._cbs: dict[object, Callable[[], None]] = {}

    def owned_by(self, obj: Any) -> bool:
        return self._owner_ref is not None and self._owner_ref() is obj

    def __call__(self, *a: Any, **kw: Any) -> Any:
        owner = self._owner_ref() if self._owner_ref is not None else None
        for fn_cb in list(self._cbs.values()):
            fn_cb()
        if self._prev_unbound is not None:
            if self._prev_was_bound:
                if owner is not None:
                    return self._prev_unbound(owner, *a, **kw)
            else:
                return self._prev_unbound(*a, **kw)
        if owner is not None:
            cls_fn = getattr(type(owner), self._attr_nm, None)
            if callable(cls_fn):
                return cls_fn(owner, *a, **kw)
        return None

    def restore_on(self, obj: Any) -> None:
        if obj is None or getattr(obj, self._attr_nm, None) is not self:
            return
        if self._had_in_dict:
            restored = (
                types.MethodType(self._prev_unbound, obj)
                if (self._prev_was_bound and self._prev_unbound is not None)
                else self._prev_unbound
            )
            setattr(obj, self._attr_nm, restored)
        elif hasattr(obj, "__dict__") and self._attr_nm in obj.__dict__:
            obj.__dict__.pop(self._attr_nm, None)

    def _inert_copy_for(self, new_owner: Any) -> "_G29MethodPreHookShim":
        return _G29MethodPreHookShim(
            owner=new_owner,
            attr_nm=self._attr_nm,
            had_in_dict=self._had_in_dict,
            prev_unbound=self._prev_unbound,
            prev_was_bound=self._prev_was_bound,
        )

    def __copy__(self) -> "_G29MethodPreHookShim":
        return self._inert_copy_for(None)

    def __deepcopy__(self, memo: dict[int, Any]) -> "_G29MethodPreHookShim":
        orig_owner = self._owner_ref() if self._owner_ref is not None else None
        new_owner = memo.get(id(orig_owner)) if orig_owner is not None else None
        return self._inert_copy_for(new_owner)

    def __reduce__(self) -> Any:
        return (_G29MethodPreHookShim, (None, self._attr_nm, False, None, True))


# Refcounted method wrapper registry (`#3262 P2-9`: multiple controllers sharing one optimizer/module unwrap in any order!)
_WRAPPED_ZERO_GRAD_STATE: dict[tuple[int, str], tuple[weakref.ReferenceType[Any], _G29MethodPreHookShim]] = {}


def _register_method_pre_callback(obj: Any, attr_nm: str, tok: object, cb: Callable[[], None]) -> bool:
    orig_attr = getattr(obj, attr_nm, None)
    if not callable(orig_attr):
        return False
    key = (id(obj), attr_nm)
    with _LOCK:
        ent = _WRAPPED_ZERO_GRAD_STATE.get(key)
        if ent is not None and ent[0]() is obj and getattr(obj, attr_nm, None) is ent[1]:
            ent[1]._cbs[tok] = cb
            return True
        had_in_dict = hasattr(obj, "__dict__") and (attr_nm in obj.__dict__)
        raw_cur = obj.__dict__.get(attr_nm) if had_in_dict else orig_attr
        if isinstance(raw_cur, _G29MethodPreHookShim) and raw_cur.owned_by(obj):
            shim = raw_cur
        else:
            if getattr(orig_attr, "__self__", None) is obj and hasattr(orig_attr, "__func__"):
                prev_unbound: Any = orig_attr.__func__
                prev_was_bound = True
            else:
                prev_unbound = raw_cur
                prev_was_bound = False
            shim = _G29MethodPreHookShim(obj, attr_nm, had_in_dict, prev_unbound, prev_was_bound)
            try:
                setattr(obj, attr_nm, shim)
            except Exception:
                return False
        shim._cbs[tok] = cb

        def _evict(_r: Any, _k: tuple[int, str] = key) -> None:
            cur = _WRAPPED_ZERO_GRAD_STATE.get(_k)
            if cur is not None and cur[0] is _r:
                _WRAPPED_ZERO_GRAD_STATE.pop(_k, None)

        _WRAPPED_ZERO_GRAD_STATE[key] = (weakref.ref(obj, _evict), shim)
        return True


def _unregister_method_pre_callback(key: tuple[int, str], tok: object) -> None:
    with _LOCK:
        ent = _WRAPPED_ZERO_GRAD_STATE.get(key)
        if ent is None:
            return
        obj = ent[0]()
        shim = ent[1]
        if tok in shim._cbs and len(shim._cbs) == 1:
            # Keep both the callback and registry entry live until restoration
            # succeeds so the same uninstall handle can retry a failed setter.
            if obj is not None:
                shim.restore_on(obj)
            _WRAPPED_ZERO_GRAD_STATE.pop(key, None)
        shim._cbs.pop(tok, None)


class _QMGradReader:
    """Resolve a republished pool buffer on the first Python grad read.

    Replay can replace .grad without running AccumulateGrad. Both GradScaler
    and clipping read .grad directly, possibly without a bound optimizer.
    Delegate writes, deletion and unrelated reads to the original descriptor.
    """

    def __init__(self) -> None:
        self.original = inspect.getattr_static(nn.Parameter, "grad")
        self.inherited = "grad" not in vars(nn.Parameter)
        self.owners: dict[int, tuple[weakref.ReferenceType, tuple[weakref.ReferenceType, ...]]] = {}

    @classmethod
    def attach(cls, ctrl: _QMMultiGAGradController, params: list[nn.Parameter]) -> _QMGradReader:
        with _LOCK:
            reader = vars(nn.Parameter).get("grad")
            if not isinstance(reader, cls):
                reader = cls()
                nn.Parameter.grad = reader
            ctrl_ref = weakref.ref(ctrl)
            for p in params:
                entry = reader.owners.get(id(p))
                refs = entry[1] if entry is not None and entry[0]() is p else ()
                reader.owners[id(p)] = (weakref.ref(p), (*refs, ctrl_ref))
            return reader

    def __get__(self, param: nn.Parameter | None, cls: type) -> Any:
        grad = self.original.__get__(param, cls)
        if param is not None and grad is not None:
            entry = self.owners.get(id(param))
            if entry is not None and entry[0]() is param:
                for ref in entry[1]:
                    ctrl = ref()
                    if ctrl is not None:
                        grad = ctrl._merge_replay(param, grad)
        return grad

    def __set__(self, param: nn.Parameter, value: torch.Tensor | None) -> None:
        self.original.__set__(param, value)

    def __delete__(self, param: nn.Parameter) -> None:
        self.original.__delete__(param)

    def detach(self, ctrl: _QMMultiGAGradController) -> None:
        with _LOCK:
            for pid, (param_ref, refs) in list(self.owners.items()):
                remaining = tuple(ref for ref in refs if ref() is not ctrl and ref() is not None)
                if remaining and param_ref() is not None:
                    self.owners[pid] = (param_ref, remaining)
                else:
                    del self.owners[pid]
            if not self.owners and vars(nn.Parameter).get("grad") is self:
                if self.inherited:
                    del nn.Parameter.grad
                else:
                    nn.Parameter.grad = self.original


@dataclasses.dataclass(slots=True, eq=False)
class _QMReplayBuffer:
    storage: weakref.ReferenceType
    offset: int
    accumulator: torch.Tensor
    unread: bool = False


class _QMMultiGAGradController:
    """Hide graph-owned gradients only for the duration of the QM forward.

    Publish private copies before backward starts, including parameters skipped
    by this microbatch. Native AccumulateGrad, DDP, unscale and clipping then
    see the complete gradient. Native backward retires the forward stash,
    but a live replay buffer can still add to the published accumulator.
    """

    def __init__(self, refiners: list[nn.Module] | tuple[nn.Module, ...] | nn.Module) -> None:
        ref_list = [refiners] if isinstance(refiners, nn.Module) else list(refiners)
        self._refiner_refs: list[weakref.ReferenceType[nn.Module]] = [weakref.ref(r) for r in ref_list]
        self._stash: dict[int, torch.Tensor] = {}
        self._hidden: set[int] = set()
        self._replay_buffers: dict[int, _QMReplayBuffer] = {}
        self._grad_reader: _QMGradReader | None = None
        self._optimizer_hooks: dict[object, Any] = {}
        self._hooks: list[Any] = []
        self._cb_keys: list[tuple[tuple[int, str], object]] = []
        self._cb_tok = object()

    def _live_refiners(self) -> list[nn.Module]:
        out: list[nn.Module] = []
        seen: set[int] = set()
        for rr in self._refiner_refs:
            r = rr()
            if isinstance(r, nn.Module) and id(r) not in seen:
                seen.add(id(r))
                out.append(r)
        return out

    def _iter_unique_params(self) -> list[nn.Parameter]:
        out: list[nn.Parameter] = []
        seen: set[int] = set()
        for r in self._live_refiners():
            for p in r.parameters():
                pid = id(p)
                if pid not in seen:
                    seen.add(pid)
                    out.append(p)
        return out

    def _retire(self, pid: int) -> None:
        self._stash.pop(pid, None)
        self._replay_buffers.pop(pid, None)
        self._hidden.discard(pid)

    def _merge_replay(self, param: nn.Parameter, grad: torch.Tensor) -> torch.Tensor:
        pid = id(param)
        pool = self._replay_buffers.get(pid)
        if pool is None or pid in self._hidden or not param.requires_grad:
            return grad
        # A read of the published accumulator allows a manual replacement
        # (p.grad = p.grad + g) that already includes this contribution.
        unread, pool.unread = pool.unread, False
        if grad is pool.accumulator or grad.layout != torch.strided:
            return grad
        storage = grad.untyped_storage()
        if pool.storage() is storage:
            if pool.offset != grad.storage_offset():
                return grad  # Different slice of the same bucket.
        elif unread and storage is not pool.accumulator.untyped_storage():
            # A different graph (e.g. T=16 -> T=8) can publish a new pool
            # without ever reading the accumulator. Track its aliases too.
            pool.storage = weakref.ref(storage)
            pool.offset = grad.storage_offset()
        else:
            return grad
        acc = pool.accumulator
        with torch.inference_mode(False), torch.no_grad():
            acc.add_(grad.detach())
            param.grad = acc
        return acc

    def stash_alive_grads_pre_forward(self) -> None:
        if torch.compiler.is_compiling():
            return
        grad_enabled = torch.is_grad_enabled()
        ddp = nn.parallel.DistributedDataParallel._get_active_ddp_module()
        # The active DDP marker is process-wide. Another thread's reducer
        # must not disable replay for unrelated refiners.
        bucket_params = (
            {id(p) for p in ddp._module_parameters}
            if ddp is not None and ddp.gradient_as_bucket_view else set()
        )
        stashed_now = False
        with torch.inference_mode(False), torch.no_grad():
            for p in self._iter_unique_params():
                pid, g = id(p), p.grad
                if not p.requires_grad:
                    p.grad = None
                    self._retire(pid)
                    continue
                if not grad_enabled:
                    continue
                if g is None:
                    # Outside the hide/publish interval, None means an external
                    # zero_grad(set_to_none=True), even for an unbound optimizer.
                    if pid not in self._hidden:
                        self._retire(pid)
                    continue
                bucket_views = pid in bucket_params
                pool = self._replay_buffers.get(pid)
                if pool is not None and g is pool.accumulator and pool.storage() is not None:
                    # Native AccumulateGrad updated this accumulator in place.
                    self._stash[pid] = g
                elif g is not self._stash.get(pid):
                    acc = g.detach().clone()
                    # DDP can restore a reduced bucket view even for an unused
                    # leaf. Its contents already include the published grad.
                    if (bucket_views and g._base is not None) or g.layout != torch.strided:
                        self._replay_buffers.pop(pid, None)
                    else:
                        self._replay_buffers[pid] = _QMReplayBuffer(weakref.ref(g.untyped_storage()), g.storage_offset(), acc)
                    self._stash[pid] = acc
                pool = self._replay_buffers.get(pid)
                if pool is not None:
                    # DDP may replace a grad with an already reduced bucket view.
                    pool.unread = not bucket_views
                p.grad = None
                self._hidden.add(pid)
                stashed_now = True
        if stashed_now:
            _stat("qm_multiga_stashes")

    def _publish_grads(self, *, final: bool) -> None:
        if not self._stash and not (final and self._replay_buffers):
            return
        with torch.inference_mode(False), torch.no_grad():
            for p in self._iter_unique_params():
                pid, g = id(p), p.grad
                acc = self._stash.get(pid)
                if acc is None:
                    continue
                if pid in self._hidden:
                    if g is None:
                        p.grad = acc
                    elif p.requires_grad and g is not acc:
                        acc.add_(g.detach())
                        p.grad = acc
        self._hidden.clear()
        if final:
            self.clear_stash_on_zero_grad()
        _stat("qm_multiga_flushes")

    def flush_grads_pre_step(self) -> None:
        self._publish_grads(final=True)

    def reset(self) -> None:
        for p in self._iter_unique_params():
            if p.requires_grad and id(p) in self._stash and p.grad is self._stash[id(p)]:
                p.grad = None
        self.clear_stash_on_zero_grad()

    def clear_stash_on_zero_grad(self) -> None:
        self._stash.clear()
        self._hidden.clear()
        self._replay_buffers.clear()

    def _attach_param_hooks_locked(self, params: list[nn.Parameter]) -> None:
        ctrl_ref = weakref.ref(self)

        def _accumulated(param: nn.Parameter) -> None:
            ctrl = ctrl_ref()
            if ctrl is not None and param.requires_grad:
                # AccumulateGrad may have added directly into a replay buffer.
                # Read through the merger before retiring this leaf's stash.
                pid = id(param)
                if pid in ctrl._stash or pid in ctrl._replay_buffers:
                    grad = param.grad
                    pool = ctrl._replay_buffers.get(pid)
                    if pool is not None and pool.storage() is not None and grad is pool.accumulator:
                        ctrl._stash.pop(pid, None)
                        ctrl._hidden.discard(pid)
                    else:
                        ctrl._retire(pid)

        for p in params:
            if p.requires_grad:
                self._hooks.append(p.register_post_accumulate_grad_hook(_accumulated))
        if params:
            self._grad_reader = _QMGradReader.attach(self, params)

    def attach(
        self,
        refiners: list[nn.Module] | tuple[nn.Module, ...] | nn.Module,
        *,
        owner_mods: list[nn.Module] | tuple[nn.Module, ...] | nn.Module | None = None,
        root_mod: nn.Module | None = None,
        optimizer: Any = None,
    ) -> None:
        ref_list = [refiners] if isinstance(refiners, nn.Module) else list(refiners)
        owner_list = (
            []
            if owner_mods is None
            else ([owner_mods] if isinstance(owner_mods, nn.Module) else list(owner_mods))
        )
        ctrl_ref = weakref.ref(self)

        seen_ids: set[int] = set()
        hook_targets = ([root_mod] if root_mod is not None else []) + (owner_list or ref_list)
        for target_m in hook_targets:
            if isinstance(target_m, nn.Module) and id(target_m) not in seen_ids:
                seen_ids.add(id(target_m))
                tm_ref = weakref.ref(target_m)

                def _pre_fwd(mod: nn.Module, _inp: Any, _cr: Any = ctrl_ref, _tr: Any = tm_ref) -> None:
                    # `#3262 P2-8`: Verify `mod is orig_target` so `copy.deepcopy` never mutates original stash!
                    if mod is not _tr():
                        return
                    c = _cr()
                    if c is not None:
                        c.stash_alive_grads_pre_forward()

                def _post_fwd(mod: nn.Module, _inp: Any, _out: Any, _cr: Any = ctrl_ref, _tr: Any = tm_ref) -> None:
                    c = _cr()
                    if mod is _tr() and c is not None and not torch.compiler.is_compiling() and torch.is_grad_enabled():
                        c._publish_grads(final=False)

                self._hooks.append(target_m.register_forward_pre_hook(_pre_fwd))
                self._hooks.append(target_m.register_forward_hook(_post_fwd, always_call=True))

        # Wrap `zero_grad` on `(root_mod, *owner_list, *ref_list)` so `model.zero_grad()` clears pending stashes!
        zg_seen: set[int] = set()
        for zg_m in [root_mod, *owner_list, *ref_list]:
            if isinstance(zg_m, nn.Module) and id(zg_m) not in zg_seen:
                zg_seen.add(id(zg_m))
                zm_ref = weakref.ref(zg_m)

                def _on_mod_zg(_cr: Any = ctrl_ref, _zr: Any = zm_ref) -> None:
                    if _zr() is None:
                        return
                    c = _cr()
                    if c is not None:
                        c.clear_stash_on_zero_grad()

                if _register_method_pre_callback(zg_m, "zero_grad", self._cb_tok, _on_mod_zg):
                    self._cb_keys.append(((id(zg_m), "zero_grad"), self._cb_tok))

        self._attach_param_hooks_locked(self._iter_unique_params())
        if optimizer is not None:
            self.bind_optimizer(optimizer)

    def bind_optimizer(self, optimizer: Any, tok: object | None = None) -> None:
        tok = object() if tok is None else tok
        ctrl_ref = weakref.ref(self)
        if hasattr(optimizer, "register_step_pre_hook") and hasattr(optimizer, "register_state_dict_pre_hook"):
            def _pre_step(_opt: Any, _args: Any, _kwargs: Any) -> None:
                c = ctrl_ref()
                if c is not None:
                    if not c._live_refiners():
                        c.close()
                    else:
                        c.flush_grads_pre_step()

            self._optimizer_hooks[tok] = optimizer.register_step_pre_hook(_pre_step)
        elif callable(getattr(optimizer, "step", None)):
            def _on_opt_step() -> None:
                c = ctrl_ref()
                if c is not None:
                    if not c._live_refiners():
                        c.close()
                    else:
                        c.flush_grads_pre_step()

            if _register_method_pre_callback(optimizer, "step", tok, _on_opt_step):
                self._cb_keys.append(((id(optimizer), "step"), tok))

        if callable(getattr(optimizer, "zero_grad", None)):
            def _on_opt_zg() -> None:
                c = ctrl_ref()
                if c is not None:
                    if not c._live_refiners():
                        c.close()
                    else:
                        c.clear_stash_on_zero_grad()

            if _register_method_pre_callback(optimizer, "zero_grad", tok, _on_opt_zg):
                self._cb_keys.append(((id(optimizer), "zero_grad"), tok))

    def unbind_optimizer(self, tok: object) -> None:
        hook = self._optimizer_hooks.get(tok)
        if hook is not None:
            hook.remove()
            del self._optimizer_hooks[tok]
        for key, owner in list(self._cb_keys):
            if owner is tok:
                _unregister_method_pre_callback(key, owner)
                self._cb_keys.remove((key, owner))

    def close(self) -> None:
        for tok in list(self._optimizer_hooks):
            self.unbind_optimizer(tok)
        while self._hooks:
            self._hooks[-1].remove()
            self._hooks.pop()
        while self._cb_keys:
            key, tok = self._cb_keys[-1]
            _unregister_method_pre_callback(key, tok)
            self._cb_keys.pop()
        self.flush_grads_pre_step()
        if self._grad_reader is not None:
            self._grad_reader.detach(self)
            self._grad_reader = None


_QM_CONTROLLERS: dict[int, tuple[weakref.ReferenceType[nn.Module], _QMMultiGAGradController, set[object]]] = {}


def finalize_g29_qm_grads(model: nn.Module) -> bool:
    """Explicitly flush any pending `qm_refiner` multi-GA gradients (`#3264 P2-4`: finalizes all matching controllers)."""
    raw = _unwrap_model(model)
    found = False
    for cand in (raw, *_walk_unique_modules(raw)):
        ent = _QM_CONTROLLERS.get(id(cand))
        if ent is not None and ent[0]() is cand:
            ent[1].flush_grads_pre_step()
            found = True
    return found


def reset_g29_qm_grads(model: nn.Module) -> bool:
    """Explicitly discard any pending/aborted `qm_refiner` multi-GA stashed gradients."""
    raw = _unwrap_model(model)
    found = False
    for cand in (raw, *_walk_unique_modules(raw)):
        ent = _QM_CONTROLLERS.get(id(cand))
        if ent is not None and ent[0]() is cand:
            ent[1].reset()
            found = True
    return found


# =============================================================================
# Strict Causality Student Guard (`#3262 P0-1`, `#3267 P1-C2`: Dedicated `g29::causal_gdn2_core_{fwd,bwd}` Custom Ops!)
# =============================================================================

_CAUSAL_GDN2_MODS: dict[int, tuple[weakref.ReferenceType[nn.Module], set[object]]] = {}
_CAUSAL_IC2_MODS: dict[int, tuple[weakref.ReferenceType[nn.Module], set[object]]] = {}
_MFBANK_CAUSAL_OWNERS: dict[int, tuple[weakref.ReferenceType[nn.Module], bool, Any, set[object]]] = {}
_G1_VOS_ROOT_OWNERS: dict[int, tuple[weakref.ReferenceType[nn.Module], bool, set[object]]] = {}
_CAUSAL_SHIM_REFS: list[int] = [0]
_CAUSAL_SHIM_STATE: dict[str, Any] = {"shims": {}, "buried": {}, "targets": []}


def _causal_gdn2_cpu_differentiable_ref(
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    sqrt_pi: torch.Tensor,
    a_t: torch.Tensor,
    sb_t: torch.Tensor,
    w_t: torch.Tensor,
    o_norm_w: torch.Tensor,
    d_skip: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    init_state: torch.Tensor,
    has_init: bool,
    R: int,
    T: int,
    N: int,
    use_rope: bool,
    rms_norm_eps: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Exact differentiable causal GDN2 reference (`gdn2.py:84-91`, `S_all[:, 0]` prefix readout) for CPU/`opcheck`."""
    from second_opt.vos.gdn2 import apply_3d_rope_pytorch, gdn2_state_scan_pytorch

    B, _L, H, D = (int(x) for x in q_all.shape)
    r_i, t_i, n_i = int(R), int(T), int(N)
    dt = torch.get_autocast_dtype("cuda") if (q_all.is_cuda and torch.is_autocast_enabled("cuda")) else q_all.dtype

    q_sp_raw = q_all[:, r_i:]
    k_sp_raw = k_all[:, r_i:]
    v_sp = v_all[:, r_i:].to(dtype=dt)

    q_silu = F.silu(q_sp_raw.float())
    k_silu = F.silu(k_sp_raw.float())
    rstd_q = torch.rsqrt(q_silu.square().sum(dim=-1) + 1e-12).reshape(B * t_i * n_i, H)
    rstd_k = torch.rsqrt(k_silu.square().sum(dim=-1) + 1e-12).reshape(B * t_i * n_i, H)
    q_sp = F.normalize(q_silu, p=2.0, dim=-1, eps=1e-6).to(dtype=dt)
    k_sp = F.normalize(k_silu, p=2.0, dim=-1, eps=1e-6).to(dtype=dt)
    if use_rope:
        q_sp = apply_3d_rope_pytorch(q_sp, cos, sin)
        k_sp = apply_3d_rope_pytorch(k_sp, cos, sin)
    q_f = q_sp.view(B, t_i, n_i, H, D).permute(0, 1, 3, 2, 4).contiguous()
    k_f = k_sp.view(B, t_i, n_i, H, D).permute(0, 1, 3, 2, 4).contiguous()
    v_f = v_sp.view(B, t_i, n_i, H, D).permute(0, 1, 3, 2, 4).contiguous()
    spi_bth = sqrt_pi.float().permute(0, 1, 3, 2).unsqueeze(-1)
    k_w = (k_f.float() * spi_bth).to(dtype=dt)
    v_w = (v_f.float() * spi_bth).to(dtype=dt)

    G = torch.matmul(k_w.transpose(-1, -2), k_w)
    U = torch.matmul(k_w.transpose(-1, -2), v_w)

    eff_init_opt: torch.Tensor | None = init_state.float() if has_init else None
    if r_i > 0:
        kp_n = F.normalize(F.silu(k_all[:, :r_i].float()), p=2.0, dim=-1, eps=1e-6).to(dtype=dt).permute(0, 2, 1, 3).float()
        vp_in = v_all[:, :r_i].to(dtype=dt).permute(0, 2, 1, 3).float()
        s_pre = torch.matmul(kp_n.transpose(-1, -2), vp_in) / float(r_i)
        eff_init_opt = s_pre if eff_init_opt is None else (eff_init_opt + s_pre)

    S_all, S_final = gdn2_state_scan_pytorch(G, U, a_t, sb_t, w_t, init_state=eff_init_opt)

    o_mem = torch.matmul(q_f, S_all)
    z_sp = o_mem.float() + d_skip.float().view(1, 1, H, 1, 1) * v_f.float()
    rstd_o_5d = torch.rsqrt(z_sp.square().mean(dim=-1, keepdim=True) + float(rms_norm_eps))
    o_sp_4d = (z_sp * rstd_o_5d * o_norm_w.float().view(1, 1, 1, 1, D)).to(dtype=dt).permute(0, 1, 3, 2, 4).reshape(B, t_i * n_i, H, D)
    rstd_o = rstd_o_5d.squeeze(-1).permute(0, 1, 3, 2).reshape(B * t_i * n_i, H)

    if r_i > 0:
        s0 = S_all[:, 0]
        qp_n = F.normalize(F.silu(q_all[:, :r_i].float()), p=2.0, dim=-1, eps=1e-6).to(dtype=dt).permute(0, 2, 1, 3)
        vp_p = v_all[:, :r_i].to(dtype=dt).permute(0, 2, 1, 3).float()
        z_pre = torch.matmul(qp_n, s0).float() + d_skip.float().view(1, H, 1, 1) * vp_p
        rstd_pre = torch.rsqrt(z_pre.square().mean(dim=-1, keepdim=True) + float(rms_norm_eps))
        o_pre_4d = (z_pre * rstd_pre * o_norm_w.float().view(1, 1, 1, D)).to(dtype=dt).permute(0, 2, 1, 3)
        out_4d = torch.cat([o_pre_4d, o_sp_4d], dim=1)
    else:
        out_4d = o_sp_4d

    eff_init_t = eff_init_opt if eff_init_opt is not None else torch.empty((1,), device=q_all.device, dtype=torch.float32)
    if r_i == 0 and has_init:
        eff_init_t = eff_init_t.clone()
    return out_4d, S_final, rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init_t


def _validate_causal_gdn2_state(state: torch.Tensor, B: int, H: int, D: int) -> None:
    if state.shape != (B, H, D, D):
        raise ValueError(f"Causal GDN2 initial_state must have shape [B, H, D, D] = {(B, H, D, D)}, got {tuple(state.shape)}")


def _validate_causal_gdn2_operand(
    name: str, tensor: torch.Tensor, device: torch.device, shape: tuple[int, ...] | None,
    *, dense: bool = False,
) -> None:
    if tensor.device != device:
        raise ValueError(f"Causal GDN2 {name} device mismatch: expected {device}, got {tensor.device}")
    # Inactive placeholders still travel with the other operands on the same device.
    if shape is None:
        return
    if tensor.shape != shape:
        raise ValueError(f"Causal GDN2 {name} must have shape {shape}, got {tuple(tensor.shape)}")
    _check_storage_extent(tensor, name, dense=dense)


def _validate_causal_gdn2_core_inputs(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sqrt_pi: torch.Tensor,
    a: torch.Tensor, sb: torch.Tensor, w: torch.Tensor, o_norm_w: torch.Tensor, d_skip: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor, state: torch.Tensor, has_init: bool,
    R: int, T: int, N: int, n_fwd_heads: int, use_rope: bool, *, backward: bool = False,
) -> None:
    if R < 0 or T < 1 or N < 1:
        raise ValueError("Causal GDN2 requires R >= 0, T >= 1 and N >= 1")
    if q.ndim != 4:
        raise ValueError(f"Causal GDN2 q_all must have shape [B, L, H, D], got {tuple(q.shape)}")
    B, L, H, D = q.shape
    if L != R + T * N or n_fwd_heads != H:
        raise ValueError("Causal GDN2 requires L == R + T * N and n_fwd_heads == H")
    if use_rope and D % 2:
        raise ValueError("Causal GDN2 RoPE requires an even head dimension")
    rope_shape = (T * N, D // 2) if use_rope else None
    # Backward receives the effective initial state, which includes any prefix contribution.
    state_shape = (B, H, D, D) if has_init or (backward and R > 0) else None
    gate_shape = (B, T, H, D)
    for name, tensor, shape in (
        ("q_all", q, q.shape), ("k_all", k, q.shape), ("v_all", v, q.shape),
        ("sqrt_pi", sqrt_pi, (B, T, N, H)),
        ("a_t", a, gate_shape), ("sb_t", sb, gate_shape), ("w_t", w, gate_shape),
        ("o_norm_w", o_norm_w, (D,)), ("d_skip", d_skip, (H,)),
        ("cos", cos, rope_shape), ("sin", sin, rope_shape),
    ):
        _validate_causal_gdn2_operand(name, tensor, q.device, shape)
    _validate_causal_gdn2_operand(
        "eff_init (initial_state)" if backward else "initial_state", state, q.device, state_shape, dense=backward,
    )


def _validate_causal_gdn2_bwd_inputs(
    q: torch.Tensor, dy_4d: torch.Tensor, dS_fin_ext: torch.Tensor, has_dS_fin_ext: bool,
    rstd_q: torch.Tensor, rstd_k: torch.Tensor, G: torch.Tensor, U: torch.Tensor,
    S_all: torch.Tensor, S_final: torch.Tensor, rstd_o: torch.Tensor, T: int, N: int,
) -> None:
    B, _, H, D = q.shape
    state_shape = (B, H, D, D)
    scan_shape = (B, T, H, D, D)
    rstd_shape = (B * T * N, H)
    for name, tensor, shape in (
        ("dy_4d", dy_4d, q.shape),
        ("dS_fin_ext", dS_fin_ext, state_shape if has_dS_fin_ext else None),
        ("rstd_q", rstd_q, rstd_shape), ("rstd_k", rstd_k, rstd_shape), ("rstd_o", rstd_o, rstd_shape),
        ("G", G, scan_shape), ("U", U, scan_shape), ("S_all", S_all, scan_shape),
        ("S_final", S_final, state_shape),
    ):
        _validate_causal_gdn2_operand(name, tensor, q.device, shape, dense=True)


def _dense_gdn2_tensor(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    # contiguous() alone can preserve a singleton zero stride. Saved states
    # and reduction gradients both need positive strides for raw backward.
    needs_copy = not t.is_contiguous() or 0 in t.stride()
    return t.to(dtype=dtype, memory_format=torch.contiguous_format, copy=needs_copy)


@torch.library.custom_op(f"{NS}::causal_gdn2_core_fwd", mutates_args=())
def g29_causal_gdn2_core_fwd_op(
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    sqrt_pi: torch.Tensor,
    a_t: torch.Tensor,
    sb_t: torch.Tensor,
    w_t: torch.Tensor,
    o_norm_w: torch.Tensor,
    d_skip: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    init_state: torch.Tensor,
    has_init: bool,
    R: int,
    T: int,
    N: int,
    n_fwd_heads: int,
    use_rope: bool,
    rms_norm_eps: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    _validate_causal_gdn2_core_inputs(
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
        has_init, R, T, N, n_fwd_heads, use_rope,
    )
    q_c = _clean_special_tensor(q_all)
    k_c = _clean_special_tensor(k_all)
    v_c = _clean_special_tensor(v_all)
    spi_c = _clean_special_tensor(sqrt_pi)
    a_c = _clean_special_tensor(a_t)
    sb_c = _clean_special_tensor(sb_t)
    w_c = _clean_special_tensor(w_t)
    onw_c = _clean_special_tensor(o_norm_w)
    ds_c = _clean_special_tensor(d_skip)
    cos_c = _clean_special_tensor(cos)
    sin_c = _clean_special_tensor(sin)
    init_c = _dense_gdn2_tensor(_clean_special_tensor(init_state), init_state.dtype) if has_init else init_state

    D = int(q_c.shape[3])
    H = int(q_c.shape[2])
    r_i, t_i, n_i = int(R), int(T), int(N)

    if q_c.is_cuda and _HAS_TRITON and D in (16, 32, 64, 128) and int(q_c.shape[0]) > 0 and t_i > 0 and n_i > 0:
        from second_opt.vos import gdn2 as gdn2_mod

        if D == 128:
            res = gdn2_mod._gdn2_core_w6_fwd_impl(
                q_c, k_c, v_c, spi_c, a_c, sb_c, w_c, onw_c, ds_c, cos_c, sin_c, init_c,
                bool(has_init), r_i, t_i, n_i, int(n_fwd_heads), bool(use_rope), float(rms_norm_eps),
            )
        else:
            res = gdn2_mod._gdn2_core_fwd_impl(
                q_c, k_c, v_c, spi_c, a_c, sb_c, w_c, onw_c, ds_c, cos_c, sin_c, init_c,
                bool(has_init), r_i, t_i, n_i, int(n_fwd_heads), bool(use_rope), float(rms_norm_eps),
                return_cached=False,
            )
        out_4d, S_final, rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init = res
        if r_i == 0 and has_init:
            eff_init = eff_init.clone()
        if r_i > 0 and t_i > 1:
            s0 = S_all[:, 0]
            qp = F.normalize(F.silu(q_c[:, :r_i].float()), p=2.0, dim=-1, eps=1e-6).to(dtype=s0.dtype).permute(0, 2, 1, 3)
            vp = v_c[:, :r_i].to(dtype=s0.dtype).permute(0, 2, 1, 3).float()
            o_pre = torch.matmul(qp, s0).float() + ds_c.float().view(1, H, 1, 1) * vp
            rstd_p = torch.rsqrt(o_pre.square().mean(dim=-1, keepdim=True) + float(rms_norm_eps))
            o_pre_4d = (o_pre * rstd_p * onw_c.float().view(1, 1, 1, -1)).to(dtype=out_4d.dtype).permute(0, 2, 1, 3)
            out_fixed = out_4d.clone()
            out_fixed[:, :r_i].copy_(o_pre_4d)
            out_4d = out_fixed
        _stat("causal_gdn2_prefix_fixes")
        return out_4d, S_final, rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init

    with torch.no_grad():
        res_cpu = _causal_gdn2_cpu_differentiable_ref(
            q_c, k_c, v_c, spi_c, a_c, sb_c, w_c, onw_c, ds_c, cos_c, sin_c, init_c,
            bool(has_init), r_i, t_i, n_i, bool(use_rope), float(rms_norm_eps),
        )
    _stat("causal_gdn2_prefix_fixes")
    # The one-frame reference can leave the token and head axes transposed.
    return tuple(t.contiguous() for t in res_cpu)


@g29_causal_gdn2_core_fwd_op.register_fake
def _g29_causal_gdn2_core_fwd_fake(
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    sqrt_pi: torch.Tensor,
    a_t: torch.Tensor,
    sb_t: torch.Tensor,
    w_t: torch.Tensor,
    o_norm_w: torch.Tensor,
    d_skip: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    init_state: torch.Tensor,
    has_init: bool,
    R: int,
    T: int,
    N: int,
    n_fwd_heads: int,
    use_rope: bool,
    rms_norm_eps: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    _validate_causal_gdn2_core_inputs(
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
        has_init, R, T, N, n_fwd_heads, use_rope,
    )
    B, L, H, D = (int(x) for x in q_all.shape)
    dev = q_all.device
    dt = torch.get_autocast_dtype("cuda") if (q_all.is_cuda and torch.is_autocast_enabled("cuda")) else q_all.dtype
    eff_has_init = bool(has_init) or (int(R) > 0)
    return (
        torch.empty((B, L, H, D), device=dev, dtype=dt),
        torch.empty((B, H, D, D), device=dev, dtype=torch.float32),
        torch.empty((B * int(T) * int(N), H), device=dev, dtype=torch.float32),
        torch.empty((B * int(T) * int(N), H), device=dev, dtype=torch.float32),
        torch.empty((B, int(T), H, D, D), device=dev, dtype=dt),
        torch.empty((B, int(T), H, D, D), device=dev, dtype=dt),
        torch.empty((B, int(T), H, D, D), device=dev, dtype=dt),
        torch.empty((B * int(T) * int(N), H), device=dev, dtype=torch.float32),
        torch.empty((B, H, D, D), device=dev, dtype=torch.float32) if eff_has_init else torch.empty((1,), device=dev, dtype=torch.float32),
    )


def _bwd_silu_l2norm_f32(x_raw: torch.Tensor, dxn: torch.Tensor) -> torch.Tensor:
    """Closed-form FP32 adjoint of `F.normalize(F.silu(x_raw.float()), p=2.0, dim=-1, eps=1e-6)`."""
    xf = x_raw.float()
    df = dxn.float()
    sig = torch.sigmoid(xf)
    u = xf * sig
    norm_u = u.norm(p=2.0, dim=-1, keepdim=True)
    denom = torch.clamp(norm_u, min=1e-6)
    yn = u / denom
    active = (norm_u > 1e-6).float()
    du = (df - active * yn * (df * yn).sum(dim=-1, keepdim=True)) / denom
    dsilu = sig * (1.0 + xf * (1.0 - sig))
    return du * dsilu


def _bwd_3d_rope_f32(dy: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Closed-form FP32 adjoint of `apply_3d_rope_pytorch` (`[B, L, H, D]`, `cos/sin: [L, D//2]` or `[B, L, D//2]`)."""
    df = dy.float()
    c = cos.float()[:, :, None, :] if cos.ndim == 3 else cos.float()[None, :, None, :]
    s = sin.float()[:, :, None, :] if sin.ndim == 3 else sin.float()[None, :, None, :]
    dy1, dy2 = df.chunk(2, dim=-1)
    return torch.cat((dy1 * c + dy2 * s, -dy1 * s + dy2 * c), dim=-1)


def _bwd_rmsnorm_scale_f32(
    z: torch.Tensor,
    onw_1d: torch.Tensor,
    eps: float,
    do: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form FP32 adjoint of `o = z * rsqrt(mean(z^2, -1) + eps) * onw_1d` -> `(dz, donw_1d)`."""
    zf = z.float()
    dof = do.float()
    wf = onw_1d.float()
    w_b = wf.view(*([1] * (zf.ndim - 1)), -1)
    rstd = torch.rsqrt(zf.square().mean(dim=-1, keepdim=True) + float(eps))
    donw = (dof * zf * rstd).reshape(-1, int(wf.numel())).sum(dim=0)
    dz_s = dof * w_b
    dot_zw = (dz_s * zf).mean(dim=-1, keepdim=True)
    dz = rstd * (dz_s - zf * (rstd * rstd) * dot_zw)
    return dz, donw


def _bwd_gdn2_scan_step_f32(
    s_prev: torch.Tensor,
    g_t: torch.Tensor,
    u_t: torch.Tensor,
    a_t: torch.Tensor,
    sb_t: torch.Tensor,
    w_t: torch.Tensor,
    ds_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form FP32 adjoint of one `gdn2.py:84-90` recurrence step (`#3262 P0-1a`).

    Forward:
        s_dec = a_t[:, :, :, None] * s_prev
        x_t   = sb_t[:, :, :, None] * s_dec
        gx_t  = g_t @ x_t
        s_new = s_dec - sb_t[:, :, :, None] * gx_t + u_t * w_t[:, :, None, :]
    """
    sp = s_prev.float()
    gf = g_t.float()
    uf = u_t.float()
    af = a_t.float()
    sbf = sb_t.float()
    wf = w_t.float()
    ds = ds_out.float()

    a_col = af[:, :, :, None]
    sb_col = sbf[:, :, :, None]
    w_row = wf[:, :, None, :]

    s_dec = a_col * sp
    x_t = sb_col * s_dec
    gx_t = torch.matmul(gf, x_t)

    du = ds * w_row
    dw = (ds * uf).sum(dim=-2)
    dgx = -sb_col * ds
    dsb_out = -(ds * gx_t).sum(dim=-1)
    dg = torch.matmul(dgx, x_t.transpose(-1, -2))
    dx = torch.matmul(gf.transpose(-1, -2), dgx)
    dsb = dsb_out + (dx * s_dec).sum(dim=-1)
    ds_dec = ds + sb_col * dx
    da = (ds_dec * sp).sum(dim=-1)
    ds_prev = a_col * ds_dec
    return ds_prev, dg, du, da, dsb, dw


@torch.library.custom_op(f"{NS}::causal_gdn2_core_bwd", mutates_args=())
def g29_causal_gdn2_core_bwd_op(
    dy_4d: torch.Tensor,
    dS_fin_ext: torch.Tensor,
    has_dS_fin_ext: bool,
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    sqrt_pi: torch.Tensor,
    a_t: torch.Tensor,
    sb_t: torch.Tensor,
    w_t: torch.Tensor,
    o_norm_w: torch.Tensor,
    d_skip: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    G: torch.Tensor,
    U: torch.Tensor,
    S_all: torch.Tensor,
    S_final: torch.Tensor,
    rstd_o: torch.Tensor,
    eff_init: torch.Tensor,
    has_init: bool,
    R: int,
    T: int,
    N: int,
    n_fwd_heads: int,
    use_rope: bool,
    rms_norm_eps: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    _validate_causal_gdn2_core_inputs(
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, eff_init,
        has_init, R, T, N, n_fwd_heads, use_rope, backward=True,
    )
    _validate_causal_gdn2_bwd_inputs(
        q_all, dy_4d, dS_fin_ext, has_dS_fin_ext, rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, T, N,
    )
    dy_c = _clean_special_tensor(dy_4d)
    dsf_c = _clean_special_tensor(dS_fin_ext)
    q_c = _clean_special_tensor(q_all)
    k_c = _clean_special_tensor(k_all)
    v_c = _clean_special_tensor(v_all)
    spi_c = _clean_special_tensor(sqrt_pi)
    a_c = _clean_special_tensor(a_t)
    sb_c = _clean_special_tensor(sb_t)
    w_c = _clean_special_tensor(w_t)
    onw_c = _clean_special_tensor(o_norm_w)
    ds_c = _clean_special_tensor(d_skip)
    cos_c = _clean_special_tensor(cos)
    sin_c = _clean_special_tensor(sin)
    rstd_q = _clean_special_tensor(rstd_q)
    rstd_k = _clean_special_tensor(rstd_k)
    rstd_o = _clean_special_tensor(rstd_o)
    g_c = _clean_special_tensor(G)
    u_c = _clean_special_tensor(U)
    sall_c = _clean_special_tensor(S_all)
    sfin_c = _clean_special_tensor(S_final)
    ei_c = _clean_special_tensor(eff_init)

    B, _L, H, D = (int(x) for x in q_c.shape)
    r_i, t_i, n_i = int(R), int(T), int(N)
    dev = q_c.device
    eps_f = float(rms_norm_eps)

    if q_c.is_cuda and _HAS_TRITON and D in (16, 32, 64, 128) and B > 0 and t_i > 0 and n_i > 0:
        from second_opt.vos import gdn2 as gdn2_mod
        from second_opt.vos.gdn2 import apply_3d_rope_pytorch

        orig_bwd = gdn2_mod._gdn2_core_w6_bwd_impl if D == 128 else gdn2_mod._gdn2_core_bwd_impl
        if r_i <= 0 or t_i <= 1:
            return orig_bwd(
                dy_c, dsf_c, bool(has_dS_fin_ext),
                q_c, k_c, v_c, spi_c, a_c, sb_c, w_c, onw_c, ds_c, cos_c, sin_c,
                rstd_q, rstd_k, g_c, u_c, sall_c, sfin_c, rstd_o, ei_c,
                bool(has_init), r_i, t_i, n_i, int(n_fwd_heads), bool(use_rope), eps_f,
            )

        gemm_dt = sall_c.dtype
        qp_f = q_c[:, :r_i].float()
        qp_n = F.normalize(F.silu(qp_f), p=2.0, dim=-1, eps=1e-6).to(dtype=gemm_dt).permute(0, 2, 1, 3).float()
        vp_p = v_c[:, :r_i].to(dtype=gemm_dt).permute(0, 2, 1, 3).float()
        s0_f = sall_c[:, 0].float()
        ds_v = ds_c.float().view(1, H, 1, 1)
        z_p = torch.matmul(qp_n, s0_f) + ds_v * vp_p
        do_p = dy_c[:, :r_i].float().permute(0, 2, 1, 3)
        dz_p, donw_pre = _bwd_rmsnorm_scale_f32(z_p, onw_c, eps_f, do_p)
        dqp_n = torch.matmul(dz_p, s0_f.transpose(-1, -2))
        ds0_pre = torch.matmul(qp_n.transpose(-1, -2), dz_p)
        dds_pre = (dz_p * vp_p).sum(dim=(0, 2, 3))
        dv_pre_s = (dz_p * ds_v).permute(0, 2, 1, 3)
        dq_pre = _bwd_silu_l2norm_f32(qp_f, dqp_n.permute(0, 2, 1, 3))

        # Run upstream spatial + `dS_fin_ext` scan backward with `dy_zero_pre[:, :R] = 0` so upstream's non-causal
        # `S_final` prefix readout contributes `0` while preserving 100% of spatial + `dS_fin_ext` prefix `dK`/`dV`!
        dy_zero_pre = dy_c.clone()
        dy_zero_pre[:, :r_i].zero_()
        dq, dk, dv, dspi, da, dsb, dw, donw, dds, dinit = orig_bwd(
            dy_zero_pre, dsf_c, bool(has_dS_fin_ext),
            q_c, k_c, v_c, spi_c, a_c, sb_c, w_c, onw_c, ds_c, cos_c, sin_c,
            rstd_q, rstd_k, g_c, u_c, sall_c, sfin_c, rstd_o, ei_c,
            bool(has_init), r_i, t_i, n_i, int(n_fwd_heads), bool(use_rope), eps_f,
        )

        # Backpropagate `ds0_pre` through the EXACT upstream `gdn2.py:84-90` frame-0 transition (`#3262 P0-1a`)
        dei_0, dg_0, du_0, da_0, dsb_0, dw_0 = _bwd_gdn2_scan_step_f32(
            ei_c, g_c[:, 0], u_c[:, 0], a_c[:, 0], sb_c[:, 0], w_c[:, 0], ds0_pre
        )

        kp_f = k_c[:, :r_i].float()
        kp_n = F.normalize(F.silu(kp_f), p=2.0, dim=-1, eps=1e-6).to(dtype=gemm_dt).permute(0, 2, 1, 3).float()
        vp_in = v_c[:, :r_i].to(dtype=gemm_dt).permute(0, 2, 1, 3).float()
        dei_s = dei_0 / float(r_i)
        dkp_n = torch.matmul(vp_in, dei_s.transpose(-1, -2))
        dvp_in = torch.matmul(kp_n, dei_s)
        dk_pre_add = _bwd_silu_l2norm_f32(kp_f, dkp_n.permute(0, 2, 1, 3))
        dv_pre_i_add = dvp_in.permute(0, 2, 1, 3)

        ks0_f = k_c[:, r_i : r_i + n_i].float()
        ks0_n0 = F.normalize(F.silu(ks0_f), p=2.0, dim=-1, eps=1e-6).to(dtype=gemm_dt)
        ks0_nr = apply_3d_rope_pytorch(ks0_n0, cos_c[:n_i], sin_c[:n_i]) if use_rope else ks0_n0
        kf0 = ks0_nr.permute(0, 2, 1, 3).float()
        vf0 = v_c[:, r_i : r_i + n_i].to(dtype=gemm_dt).permute(0, 2, 1, 3).float()
        sp0 = spi_c[:, 0].float().permute(0, 2, 1).unsqueeze(-1)
        kw0 = (kf0 * sp0).to(dtype=gemm_dt).float()
        vw0 = (vf0 * sp0).to(dtype=gemm_dt).float()
        dkw0 = torch.matmul(kw0, dg_0 + dg_0.transpose(-1, -2)) + torch.matmul(vw0, du_0.transpose(-1, -2))
        dvw0 = torch.matmul(kw0, du_0)
        dkf0 = dkw0 * sp0
        dvf0 = dvw0 * sp0
        dspi0_add = (dkw0 * kf0 + dvw0 * vf0).sum(dim=-1).permute(0, 2, 1)
        dvs0_add = dvf0.permute(0, 2, 1, 3)
        dks0_nr = dkf0.permute(0, 2, 1, 3)
        dks0_n0 = _bwd_3d_rope_f32(dks0_nr, cos_c[:n_i], sin_c[:n_i]) if use_rope else dks0_nr
        dks0_add = _bwd_silu_l2norm_f32(ks0_f, dks0_n0)

        dq_o = dq.clone()
        dq_o[:, :r_i].copy_(dq_pre.to(dq_o.dtype))
        dk_o = dk.clone()
        dk_o[:, :r_i].copy_((dk[:, :r_i].float() + dk_pre_add).to(dk_o.dtype))
        dk_o[:, r_i : r_i + n_i].copy_((dk[:, r_i : r_i + n_i].float() + dks0_add).to(dk_o.dtype))
        # `#3262 P0-1b`: ADD into `dv[:, :r_i]` so spatial + `dS_fin_ext` `d_eff_init` contributions are preserved!
        dv_o = dv.clone()
        dv_o[:, :r_i].copy_((dv[:, :r_i].float() + dv_pre_s + dv_pre_i_add).to(dv_o.dtype))
        dv_o[:, r_i : r_i + n_i].copy_((dv[:, r_i : r_i + n_i].float() + dvs0_add).to(dv_o.dtype))
        dspi_o = dspi.clone()
        dspi_o[:, 0].add_(dspi0_add.to(dspi_o.dtype))
        da_o = da.clone()
        da_o[:, 0].add_(da_0.to(da_o.dtype))
        dsb_o = dsb.clone()
        dsb_o[:, 0].add_(dsb_0.to(dsb_o.dtype))
        dw_o = dw.clone()
        dw_o[:, 0].add_(dw_0.to(dw_o.dtype))
        donw_o = (donw.float() + donw_pre).to(donw.dtype)
        dds_o = (dds.float() + dds_pre).to(dds.dtype)
        dinit_o = (
            (dinit.float() + dei_0).to(dinit.dtype)
            if (has_init and isinstance(dinit, torch.Tensor) and dinit.numel() == dei_0.numel())
            else dinit
        )
        return dq_o, dk_o, dv_o, dspi_o, da_o, dsb_o, dw_o, donw_o, dds_o, dinit_o

    # Pure closed-form CPU / non-Triton backward (ZERO `torch.autograd.grad` — works inside `custom_op` & `opcheck`!)
    from second_opt.vos.gdn2 import apply_3d_rope_pytorch

    dt = sall_c.dtype
    if B == 0 or t_i == 0 or n_i == 0:
        d_init_e = torch.zeros((B, H, D, D), device=dev, dtype=torch.float32) if has_init else torch.empty((1,), device=dev, dtype=torch.float32)
        return (
            torch.zeros(q_c.shape, device=dev, dtype=q_c.dtype),
            torch.zeros(k_c.shape, device=dev, dtype=k_c.dtype),
            torch.zeros(v_c.shape, device=dev, dtype=v_c.dtype),
            torch.zeros(spi_c.shape, device=dev, dtype=torch.float32),
            torch.zeros(a_c.shape, device=dev, dtype=torch.float32),
            torch.zeros(sb_c.shape, device=dev, dtype=torch.float32),
            torch.zeros(w_c.shape, device=dev, dtype=torch.float32),
            torch.zeros(onw_c.shape, device=dev, dtype=onw_c.dtype),
            torch.zeros(ds_c.shape, device=dev, dtype=ds_c.dtype),
            d_init_e,
        )

    q_sp_raw = q_c[:, r_i:].float()
    k_sp_raw = k_c[:, r_i:].float()
    q_sp_n0 = F.normalize(F.silu(q_sp_raw), p=2.0, dim=-1, eps=1e-6).to(dtype=dt)
    k_sp_n0 = F.normalize(F.silu(k_sp_raw), p=2.0, dim=-1, eps=1e-6).to(dtype=dt)
    q_sp_nr = apply_3d_rope_pytorch(q_sp_n0, cos_c, sin_c) if use_rope else q_sp_n0
    k_sp_nr = apply_3d_rope_pytorch(k_sp_n0, cos_c, sin_c) if use_rope else k_sp_n0
    q_f = q_sp_nr.view(B, t_i, n_i, H, D).permute(0, 1, 3, 2, 4).float()
    k_f = k_sp_nr.view(B, t_i, n_i, H, D).permute(0, 1, 3, 2, 4).float()
    v_f = v_c[:, r_i:].to(dtype=dt).view(B, t_i, n_i, H, D).permute(0, 1, 3, 2, 4).float()
    spi_bth = spi_c.float().permute(0, 1, 3, 2).unsqueeze(-1)
    k_w = (k_f * spi_bth).to(dtype=dt).float()
    v_w = (v_f * spi_bth).to(dtype=dt).float()

    # Spatial readout backward (`o_mem = q_f @ S_all`, `z_sp = o_mem + d_skip * v_f`)
    sall_f = sall_c.float()
    o_mem = torch.matmul(q_f, sall_f)
    ds_sp_v = ds_c.float().view(1, 1, H, 1, 1)
    z_sp = o_mem + ds_sp_v * v_f
    do_sp = dy_c[:, r_i:].float().view(B, t_i, n_i, H, D).permute(0, 1, 3, 2, 4)
    dz_sp, donw_tot = _bwd_rmsnorm_scale_f32(z_sp, onw_c, eps_f, do_sp)
    dq_f = torch.matmul(dz_sp, sall_f.transpose(-1, -2))
    dS_all = torch.matmul(q_f.transpose(-1, -2), dz_sp)
    dds_tot = (dz_sp * v_f).sum(dim=(0, 1, 3, 4))
    dv_f_skip = dz_sp * ds_sp_v

    # Prefix readout backward (`S_all[:, 0]` when `r_i > 0`)
    if r_i > 0:
        qp_f2 = q_c[:, :r_i].float()
        qp_n2 = F.normalize(F.silu(qp_f2), p=2.0, dim=-1, eps=1e-6).to(dtype=dt).permute(0, 2, 1, 3).float()
        vp_p2 = v_c[:, :r_i].to(dtype=dt).permute(0, 2, 1, 3).float()
        s0_f2 = sall_f[:, 0]
        ds_pr_v = ds_c.float().view(1, H, 1, 1)
        z_pr = torch.matmul(qp_n2, s0_f2) + ds_pr_v * vp_p2
        do_pr = dy_c[:, :r_i].float().permute(0, 2, 1, 3)
        dz_pr, donw_pr = _bwd_rmsnorm_scale_f32(z_pr, onw_c, eps_f, do_pr)
        donw_tot = donw_tot + donw_pr
        dds_tot = dds_tot + (dz_pr * vp_p2).sum(dim=(0, 2, 3))
        dqp_n2 = torch.matmul(dz_pr, s0_f2.transpose(-1, -2))
        dS_all[:, 0] = dS_all[:, 0] + torch.matmul(qp_n2.transpose(-1, -2), dz_pr)
        dv_pre_s2 = (dz_pr * ds_pr_v).permute(0, 2, 1, 3)
        dq_pre2 = _bwd_silu_l2norm_f32(qp_f2, dqp_n2.permute(0, 2, 1, 3))
    else:
        dq_pre2 = torch.empty((B, 0, H, D), device=dev, dtype=torch.float32)
        dv_pre_s2 = torch.empty((B, 0, H, D), device=dev, dtype=torch.float32)

    # Recompute exact FP32 `S_prev[t]` trajectory (`gdn2.py:78-90`) & run reverse scan `t = T-1 .. 0`
    gf_all = g_c.float()
    uf_all = u_c.float()
    af_all = a_c.float()
    sbf_all = sb_c.float()
    wf_all = w_c.float()
    has_eff_init = bool(has_init) or (r_i > 0)
    s_cur = ei_c.float().clone() if has_eff_init else torch.zeros((B, H, D, D), device=dev, dtype=torch.float32)
    s_prev_list: list[torch.Tensor] = []
    for t_idx in range(t_i):
        s_prev_list.append(s_cur)
        s_dec_t = af_all[:, t_idx, :, :, None] * s_cur
        sb_col_t = sbf_all[:, t_idx, :, :, None]
        x_t_f = sb_col_t * s_dec_t
        gx_t_f = torch.matmul(gf_all[:, t_idx], x_t_f)
        s_cur = s_dec_t - sb_col_t * gx_t_f + uf_all[:, t_idx] * wf_all[:, t_idx, :, None, :]

    dG_all = torch.zeros_like(gf_all)
    dU_all = torch.zeros_like(uf_all)
    da_all = torch.zeros_like(af_all)
    dsb_all = torch.zeros_like(sbf_all)
    dw_all = torch.zeros_like(wf_all)
    dS_run = dsf_c.float().clone() if has_dS_fin_ext else torch.zeros((B, H, D, D), device=dev, dtype=torch.float32)
    for t_idx in range(t_i - 1, -1, -1):
        dS_tot_t = dS_run + dS_all[:, t_idx]
        dS_run, dg_t, du_t, da_t_o, dsb_t_o, dw_t_o = _bwd_gdn2_scan_step_f32(
            s_prev_list[t_idx], gf_all[:, t_idx], uf_all[:, t_idx],
            af_all[:, t_idx], sbf_all[:, t_idx], wf_all[:, t_idx], dS_tot_t,
        )
        dG_all[:, t_idx] = dg_t
        dU_all[:, t_idx] = du_t
        da_all[:, t_idx] = da_t_o
        dsb_all[:, t_idx] = dsb_t_o
        dw_all[:, t_idx] = dw_t_o

    # `dS_run` is now `d(eff_init)`!
    d_init_cpu = dS_run.contiguous() if has_init else torch.empty((1,), device=dev, dtype=torch.float32)
    if r_i > 0:
        kp_f2 = k_c[:, :r_i].float()
        kp_n2 = F.normalize(F.silu(kp_f2), p=2.0, dim=-1, eps=1e-6).to(dtype=dt).permute(0, 2, 1, 3).float()
        vp_in2 = v_c[:, :r_i].to(dtype=dt).permute(0, 2, 1, 3).float()
        dei_s2 = dS_run / float(r_i)
        dkp_n2 = torch.matmul(vp_in2, dei_s2.transpose(-1, -2))
        dvp_in2 = torch.matmul(kp_n2, dei_s2)
        dk_pre2 = _bwd_silu_l2norm_f32(kp_f2, dkp_n2.permute(0, 2, 1, 3))
        dv_pre2 = dv_pre_s2 + dvp_in2.permute(0, 2, 1, 3)
    else:
        dk_pre2 = torch.empty((B, 0, H, D), device=dev, dtype=torch.float32)
        dv_pre2 = torch.empty((B, 0, H, D), device=dev, dtype=torch.float32)

    # Spatial `G = k_w^T @ k_w`, `U = k_w^T @ v_w` backward
    dk_w = torch.matmul(k_w, dG_all + dG_all.transpose(-1, -2)) + torch.matmul(v_w, dU_all.transpose(-1, -2))
    dv_w = torch.matmul(k_w, dU_all)
    dk_f = dk_w * spi_bth
    dv_f_mem = dv_w * spi_bth
    dspi_cpu = (dk_w * k_f + dv_w * v_f).sum(dim=-1).permute(0, 1, 3, 2).contiguous()

    dv_sp = (dv_f_skip + dv_f_mem).permute(0, 1, 3, 2, 4).reshape(B, t_i * n_i, H, D)
    dq_sp_nr = dq_f.permute(0, 1, 3, 2, 4).reshape(B, t_i * n_i, H, D)
    dk_sp_nr = dk_f.permute(0, 1, 3, 2, 4).reshape(B, t_i * n_i, H, D)
    dq_sp_n0 = _bwd_3d_rope_f32(dq_sp_nr, cos_c, sin_c) if use_rope else dq_sp_nr
    dk_sp_n0 = _bwd_3d_rope_f32(dk_sp_nr, cos_c, sin_c) if use_rope else dk_sp_nr
    dq_sp = _bwd_silu_l2norm_f32(q_sp_raw, dq_sp_n0)
    dk_sp = _bwd_silu_l2norm_f32(k_sp_raw, dk_sp_n0)

    dq_cpu = (torch.cat([dq_pre2, dq_sp], dim=1) if r_i > 0 else dq_sp).to(dtype=q_c.dtype).contiguous()
    dk_cpu = (torch.cat([dk_pre2, dk_sp], dim=1) if r_i > 0 else dk_sp).to(dtype=k_c.dtype).contiguous()
    dv_cpu = (torch.cat([dv_pre2, dv_sp], dim=1) if r_i > 0 else dv_sp).to(dtype=v_c.dtype).contiguous()
    return (
        dq_cpu,
        dk_cpu,
        dv_cpu,
        dspi_cpu,
        da_all.contiguous(),
        dsb_all.contiguous(),
        dw_all.contiguous(),
        donw_tot.to(dtype=onw_c.dtype).contiguous(),
        dds_tot.to(dtype=ds_c.dtype).contiguous(),
        d_init_cpu,
    )


@g29_causal_gdn2_core_bwd_op.register_fake
def _g29_causal_gdn2_core_bwd_fake(
    dy_4d: torch.Tensor,
    dS_fin_ext: torch.Tensor,
    has_dS_fin_ext: bool,
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    sqrt_pi: torch.Tensor,
    a_t: torch.Tensor,
    sb_t: torch.Tensor,
    w_t: torch.Tensor,
    o_norm_w: torch.Tensor,
    d_skip: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    G: torch.Tensor,
    U: torch.Tensor,
    S_all: torch.Tensor,
    S_final: torch.Tensor,
    rstd_o: torch.Tensor,
    eff_init: torch.Tensor,
    has_init: bool,
    R: int,
    T: int,
    N: int,
    n_fwd_heads: int,
    use_rope: bool,
    rms_norm_eps: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    _validate_causal_gdn2_core_inputs(
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, eff_init,
        has_init, R, T, N, n_fwd_heads, use_rope, backward=True,
    )
    _validate_causal_gdn2_bwd_inputs(
        q_all, dy_4d, dS_fin_ext, has_dS_fin_ext, rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, T, N,
    )
    B, _L, H, D = (int(x) for x in q_all.shape)
    dev = q_all.device
    return (
        torch.empty(q_all.shape, device=dev, dtype=q_all.dtype),
        torch.empty(k_all.shape, device=dev, dtype=k_all.dtype),
        torch.empty(v_all.shape, device=dev, dtype=v_all.dtype),
        torch.empty((B, int(T), int(N), H), device=dev, dtype=torch.float32),
        torch.empty((B, int(T), H, D), device=dev, dtype=torch.float32),
        torch.empty((B, int(T), H, D), device=dev, dtype=torch.float32),
        torch.empty((B, int(T), H, D), device=dev, dtype=torch.float32),
        torch.empty(o_norm_w.shape, device=dev, dtype=o_norm_w.dtype),
        torch.empty(d_skip.shape, device=dev, dtype=d_skip.dtype),
        torch.empty((B, H, D, D), device=dev, dtype=torch.float32) if has_init else torch.empty((1,), device=dev, dtype=torch.float32),
    )


def _causal_gdn2_core_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, _init, has_init, R, T, N, nf, ur, eps = inputs
    _out, S_final, rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init = output
    ctx.mark_non_differentiable(rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
    )
    ctx.meta = (bool(has_init), int(R), int(T), int(N), int(nf), bool(ur), float(eps))


def _causal_gdn2_core_bwd_dispatch(
    ctx: Any,
    dy_4d: torch.Tensor | None,
    dS_fin: torch.Tensor | None,
    *_unused: Any,
) -> tuple[Any, ...]:
    if dy_4d is None and dS_fin is None:
        return (None,) * 19
    (
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
    ) = ctx.saved_tensors
    has_init, R, T, N, nf, ur, eps = ctx.meta
    dy_arg = (_dense_gdn2_tensor(dy_4d, G.dtype) if dy_4d is not None
              else torch.zeros(q_all.shape, device=q_all.device, dtype=G.dtype))
    has_dsf = dS_fin is not None
    dsf_arg = (_dense_gdn2_tensor(dS_fin, torch.float32) if dS_fin is not None
               else torch.empty((1,), device=q_all.device, dtype=torch.float32))
    dq, dk, dv, dspi, da, dsb, dw, donw, dds, d_init = g29_causal_gdn2_core_bwd_op(
        dy_arg, dsf_arg, has_dsf,
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
        has_init, R, T, N, nf, ur, eps,
    )
    return (
        dq if ctx.needs_input_grad[0] else None,
        dk if ctx.needs_input_grad[1] else None,
        dv if ctx.needs_input_grad[2] else None,
        dspi if ctx.needs_input_grad[3] else None,
        da if ctx.needs_input_grad[4] else None,
        dsb if ctx.needs_input_grad[5] else None,
        dw if ctx.needs_input_grad[6] else None,
        donw if ctx.needs_input_grad[7] else None,
        dds if ctx.needs_input_grad[8] else None,
        None,
        None,
        (d_init if (has_init and ctx.needs_input_grad[11]) else None),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


g29_causal_gdn2_core_fwd_op.register_autograd(_causal_gdn2_core_bwd_dispatch, setup_context=_causal_gdn2_core_setup_ctx)


def _causal_gdn2_fwd_ac(
    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
    has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        qq = q_all.to(dt) if (q_all.is_cuda and q_all.dtype != dt) else q_all
        kk = k_all.to(dt) if (k_all.is_cuda and k_all.dtype != dt) else k_all
        vv = v_all.to(dt) if (v_all.is_cuda and v_all.dtype != dt) else v_all
        return g29_causal_gdn2_core_fwd_op(
            qq, kk, vv, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
            has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
        )


def _causal_gdn2_bwd_ac(*args):
    with torch.amp.autocast("cuda", enabled=False):
        return g29_causal_gdn2_core_bwd_op(*args)


_G29_AC_LIB.impl("causal_gdn2_core_fwd", _causal_gdn2_fwd_ac, "AutocastCUDA")
_G29_AC_LIB.impl("causal_gdn2_core_bwd", _causal_gdn2_bwd_ac, "AutocastCUDA")


def _exec_causal_gdn2_from_qkv(
    self_g: Any,
    x_flat: torch.Tensor,
    q_flat: torch.Tensor,
    k_flat: torch.Tensor,
    v_flat: torch.Tensor,
    *,
    B: int,
    L: int,
    thw: tuple[int, int, int],
    is_5d: bool,
    n_prefix_tokens: int = 0,
    frame_vis: torch.Tensor | None = None,
    occ_logit: torch.Tensor | None = None,
    occ_logit_mid: torch.Tensor | None = None,
    init_state: torch.Tensor | None = None,
    return_state: bool = False,
    wo_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Dynamo-traceable (`fullgraph=True`), TLS-free causal `GDN2` (`R > 0, T > 1`, `bidirectional=False`) forward."""
    from second_opt.vos import gdn2 as gdn2_mod

    T, H_sp, W_sp = int(thw[0]), int(thw[1]), int(thw[2])
    N = H_sp * W_sp
    R = int(n_prefix_tokens)
    H = int(self_g.n_heads)
    D = int(self_g.head_dim)
    C_in = int(x_flat.shape[-1])
    eff_occ_logit = occ_logit if occ_logit is not None else occ_logit_mid

    can_triton_base = (
        (self_g.backend != "pytorch")
        and _HAS_TRITON
        and q_flat.is_cuda
        and q_flat.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and (D % 2 == 0)
    )
    can_s4_fast = can_triton_base and (D in (16, 32, 64, 128))
    compiling = torch.compiler.is_compiling()

    # 1. Non-M3 CUDA S4 Fast Path -> `g29::causal_gdn2_core_fwd` (exact in BOTH eager & `torch.compile(fullgraph=True)`!)
    if (not self_g.use_m3) and can_s4_fast:
        x_pool = (
            (gdn2_mod._gdn2_x_pool_fwd_op(x_flat, R, T, N) if compiling else gdn2_mod._GDN2XPoolFn.apply(x_flat, R, T, N))
            if R > 0
            else x_flat.view(B, T, N, C_in).mean(dim=2)
        )
        raw_g = self_g.gate_up(F.silu(self_g.gate_down(x_pool)))
        pin_t0 = bool(self_g.pin_t0_vis and T > 0)
        if frame_vis is not None:
            vis_in = frame_vis.reshape(B, T)
            vis_is_logit = False
        else:
            vis_in = self_g.vis_proj(x_pool).reshape(B, T)
            vis_is_logit = True
        if compiling:
            a_t, sb_t, w_t = gdn2_mod._gdn2_gate_vis_fwd_op(raw_g, vis_in, H, D, pin_t0, vis_is_logit)
        else:
            a_t, sb_t, w_t = gdn2_mod._GDN2GateVisFn.apply(raw_g, vis_in, H, D, pin_t0, vis_is_logit)
        a_t, sb_t, w_t, _ = self_g._apply_occ_freeze(a_t, sb_t, w_t, eff_occ_logit, B, T)
        sal_all = self_g.salience_proj(x_flat)
        sqrt_pi = (
            gdn2_mod._gdn2_sal_sqrt_pi_fwd_op(sal_all, R, T, N)
            if compiling
            else gdn2_mod._GDN2SalSqrtPiFn.apply(sal_all, R, T, N)
        )
        q_all = q_flat.view(B, L, H, D)
        k_all = k_flat.view(B, L, H, D)
        v_all = v_flat.view(B, L, H, D)
        if self_g.use_2d_rope:
            cos, sin = self_g._get_rope(thw, x_flat.device, t_offset=0)
        else:
            cos = sin = torch.empty((1,), device=x_flat.device, dtype=torch.float32)
        has_init = init_state is not None
        init_arg = init_state.float() if has_init else torch.empty((1,), device=x_flat.device, dtype=torch.float32)

        out_4d, S_final = g29_causal_gdn2_core_fwd_op(
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, self_g.o_norm_w, self_g.d_skip,
            cos, sin, init_arg, has_init, R, T, N, H, bool(self_g.use_2d_rope), float(self_g.rms_norm_eps),
        )[:2]
        o_flat = out_4d.reshape(B, L, self_g.d_attn)
        out = (wo_fn(o_flat) if wo_fn is not None else self_g.wo(o_flat)) if self_g.wo is not None else o_flat
        if is_5d:
            out_dim = self_g.d_model if self_g.wo is not None else self_g.d_attn
            out = out.view(B, T, H_sp, W_sp, out_dim)
        return (out, S_final) if return_state else out

    # 2. M3 CUDA S4 Fast Path -> pass `S_read[:, 0].contiguous()` directly to readout while returning full `S_final`!
    if self_g.use_m3 and can_s4_fast:
        use_mimo2 = (
            (self_g.m3_mimo_rank >= 2)
            and (self_g.mimo_proj is not None)
            and (self_g.mimo_mix_proj is not None)
            and (self_g.mimo_v_scale is not None)
        )
        x_pool = (
            (gdn2_mod._gdn2_x_pool_fwd_op(x_flat, R, T, N) if compiling else gdn2_mod._GDN2XPoolFn.apply(x_flat, R, T, N))
            if R > 0
            else x_flat.view(B, T, N, C_in).mean(dim=2)
        )
        raw_g = self_g.gate_up(F.silu(self_g.gate_down(x_pool)))
        pin_t0 = bool(self_g.pin_t0_vis and T > 0)
        if frame_vis is not None:
            vis_raw = frame_vis.float().reshape(B, T).clamp(0.0, 1.0)
            vis_in = frame_vis.reshape(B, T)
            vis_is_logit = False
        else:
            vis_logit = self_g.vis_proj(x_pool).reshape(B, T)
            vis_raw = torch.sigmoid(vis_logit.float())
            vis_in = vis_logit
            vis_is_logit = True
        vis_f = (
            torch.cat([torch.ones((B, 1), device=vis_raw.device, dtype=torch.float32), vis_raw[:, 1:]], dim=1)
            if (pin_t0 and T > 1)
            else vis_raw
        )
        if compiling:
            a_t, sb_t, w_t = gdn2_mod._gdn2_gate_vis_fwd_op(raw_g, vis_in, H, D, pin_t0, vis_is_logit)
        else:
            a_t, sb_t, w_t = gdn2_mod._GDN2GateVisFn.apply(raw_g, vis_in, H, D, pin_t0, vis_is_logit)
        a_t, sb_t, w_t, g_occ = self_g._apply_occ_freeze(a_t, sb_t, w_t, eff_occ_logit, B, T)
        if g_occ is not None:
            vis_f = vis_f * g_occ
        sal_all = self_g.salience_proj(x_flat)
        sqrt_pi = (
            gdn2_mod._gdn2_sal_sqrt_pi_fwd_op(sal_all, R, T, N)
            if compiling
            else gdn2_mod._GDN2SalSqrtPiFn.apply(sal_all, R, T, N)
        )
        if use_mimo2:
            sal2_all = self_g.mimo_proj(x_flat)
            sqrt_pi2 = (
                gdn2_mod._gdn2_sal_sqrt_pi_fwd_op(sal2_all, R, T, N)
                if compiling
                else gdn2_mod._GDN2SalSqrtPiFn.apply(sal2_all, R, T, N)
            )
        else:
            sqrt_pi2 = torch.empty((1,), device=x_flat.device, dtype=torch.float32)
        q_all = q_flat.view(B, L, H, D)
        k_all = k_flat.view(B, L, H, D)
        v_all = v_flat.view(B, L, H, D)
        if self_g.use_2d_rope:
            cos, sin = self_g._get_rope(thw, x_flat.device, t_offset=0)
        else:
            cos = sin = torch.empty((1,), device=x_flat.device, dtype=torch.float32)
        if compiling:
            G1, U1, G2, U2, s_pre_m3, _ = gdn2_mod._gdn2_m3_summary_fwd_op(
                k_all, v_all, sqrt_pi, sqrt_pi2, cos, sin, use_mimo2, R, T, N, bool(self_g.use_2d_rope)
            )
        else:
            G1, U1, G2, U2, s_pre_m3 = gdn2_mod._GDN2M3SummaryFn.apply(
                k_all, v_all, sqrt_pi, sqrt_pi2, cos, sin, use_mimo2, R, T, N, bool(self_g.use_2d_rope)
            )
        eff_init_m3 = init_state.float() if init_state is not None else None
        if R > 0:
            eff_init_m3 = s_pre_m3 if eff_init_m3 is None else (eff_init_m3 + s_pre_m3)
        S_read, S_final = self_g._run_m3_temporal_scan(
            G1, U1, G2 if use_mimo2 else None, U2 if use_mimo2 else None,
            x_pool, vis_f, a_t, sb_t, w_t, eff_init=eff_init_m3, use_triton=True,
        )
        s0_read = S_read[:, 0].contiguous()
        _stat("causal_gdn2_prefix_fixes")
        if compiling:
            out_4d = gdn2_mod._gdn2_m3_readout_fwd_op(
                q_all, v_all, S_read, s0_read, self_g.o_norm_w, self_g.d_skip, cos, sin,
                R, T, N, bool(self_g.use_2d_rope), float(self_g.rms_norm_eps),
            )[0]
        else:
            out_4d = gdn2_mod._GDN2M3ReadoutFn.apply(
                q_all, v_all, S_read, s0_read, self_g.o_norm_w, self_g.d_skip, cos, sin,
                R, T, N, bool(self_g.use_2d_rope), float(self_g.rms_norm_eps),
            )
        o_flat = out_4d.reshape(B, L, self_g.d_attn)
        out = (wo_fn(o_flat) if wo_fn is not None else self_g.wo(o_flat)) if self_g.wo is not None else o_flat
        if is_5d:
            out_dim = self_g.d_model if self_g.wo is not None else self_g.d_attn
            out = out.view(B, T, H_sp, W_sp, out_dim)
        return (out, S_final) if return_state else out

    # 3. Pure-PyTorch CPU / Reference Fallback (works identically across `walnut_fv3_src` & `b300_400m_scratch`!)
    q_all = q_flat.view(B, L, H, D)
    k_all = k_flat.view(B, L, H, D)
    v_all = v_flat.view(B, L, H, D)
    q_pre_raw, k_pre_raw, v_pre = q_all[:, :R], k_all[:, :R], v_all[:, :R]
    q_sp_raw, k_sp_raw, v_sp = q_all[:, R:], k_all[:, R:], v_all[:, R:]
    x_pool = x_flat[:, R:].view(B, T, N, C_in).mean(dim=2)
    raw_g = self_g.gate_up(F.silu(self_g.gate_down(x_pool)))
    pin_t0 = bool(self_g.pin_t0_vis and T > 0)
    if frame_vis is not None:
        vis_raw = frame_vis.float().reshape(B, T).clamp(0.0, 1.0)
    else:
        vis_raw = torch.sigmoid(self_g.vis_proj(x_pool).reshape(B, T).float())
    vis_f = (
        torch.cat([torch.ones((B, 1), device=vis_raw.device, dtype=torch.float32), vis_raw[:, 1:]], dim=1)
        if (pin_t0 and T > 1)
        else vis_raw
    )
    rg_f = raw_g.view(B, T, H, 3, D).float()
    a_t = torch.sigmoid(rg_f[:, :, :, 0, :])
    sb_t = vis_f.view(B, T, 1, 1) * torch.sqrt(2.0 * torch.sigmoid(rg_f[:, :, :, 1, :]))
    w_t = vis_f.view(B, T, 1, 1) * torch.sigmoid(rg_f[:, :, :, 2, :])
    a_t, sb_t, w_t, g_occ = self_g._apply_occ_freeze(a_t, sb_t, w_t, eff_occ_logit, B, T)
    if g_occ is not None:
        vis_f = vis_f * g_occ
    sal_logits = self_g.salience_proj(x_flat)[:, R:].view(B, T, N, H).float()
    sqrt_pi = torch.sqrt(torch.softmax(sal_logits, dim=2).clamp_min(1e-12))
    if self_g.use_2d_rope:
        cos, sin = self_g._get_rope(thw, x_flat.device, t_offset=0)
    else:
        cos = sin = torch.empty((1,), device=x_flat.device, dtype=torch.float32)

    q_sp = F.normalize(F.silu(q_sp_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_sp.dtype)
    k_sp = F.normalize(F.silu(k_sp_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_sp.dtype)
    if self_g.use_2d_rope:
        q_sp = gdn2_mod.apply_3d_rope_pytorch(q_sp, cos, sin)
        k_sp = gdn2_mod.apply_3d_rope_pytorch(k_sp, cos, sin)
    q_f = q_sp.view(B, T, N, H, D).permute(0, 1, 3, 2, 4).contiguous()
    k_f = k_sp.view(B, T, N, H, D).permute(0, 1, 3, 2, 4).contiguous()
    v_f = v_sp.view(B, T, N, H, D).permute(0, 1, 3, 2, 4).contiguous()

    if self_g.use_m3:
        dtheta = math.pi * torch.tanh(self_g.theta_proj(x_pool).float().view(B, T, H, D // 2)) * vis_f.view(B, T, 1, 1)
        theta = torch.cat(
            [torch.zeros((B, 1, H, D // 2), device=x_flat.device, dtype=torch.float32), dtheta[:, 1:].cumsum(dim=1)],
            dim=1,
        )
        q_f = gdn2_mod._apply_temp_rope_pytorch(q_f, theta)
        k_f = gdn2_mod._apply_temp_rope_pytorch(k_f, theta)
        spi1_bth = sqrt_pi.permute(0, 1, 3, 2).unsqueeze(-1).to(dtype=k_f.dtype)
        k_w1 = k_f * spi1_bth
        v_w1 = v_f * spi1_bth
        G1 = torch.matmul(k_w1.transpose(-1, -2), k_w1)
        U1 = torch.matmul(k_w1.transpose(-1, -2), v_w1)
        use_mimo2 = (
            (self_g.m3_mimo_rank >= 2)
            and (self_g.mimo_proj is not None)
            and (self_g.mimo_mix_proj is not None)
            and (self_g.mimo_v_scale is not None)
        )
        if use_mimo2:
            sal2_logits = self_g.mimo_proj(x_flat)[:, R:].view(B, T, N, H).float()
            sqrt_pi2 = torch.sqrt(torch.softmax(sal2_logits, dim=2).clamp_min(1e-12))
            spi2_bth = sqrt_pi2.permute(0, 1, 3, 2).unsqueeze(-1).to(dtype=k_f.dtype)
            k_w2 = k_f * spi2_bth
            v_w2 = (v_f * (1.0 + self_g.mimo_v_scale.view(1, 1, H, 1, D).to(dtype=v_f.dtype))) * spi2_bth
            G2 = torch.matmul(k_w2.transpose(-1, -2), k_w2)
            U2 = torch.matmul(k_w2.transpose(-1, -2), v_w2)
            mix = (0.5 * torch.sigmoid(self_g.mimo_mix_proj(x_pool).float())).view(B, T, H, 1, 1).to(dtype=G1.dtype)
            G = (1.0 - mix) * G1 + mix * G2
            U = (1.0 - mix) * U1 + mix * U2
        else:
            G, U = G1, U1
        lam = (0.1 + 0.8 * torch.sigmoid(self_g.tau_proj(x_pool).float())).view(B, T, H, 1, 1)
        WU = U.float() * w_t.unsqueeze(-2)
        vis_5d = vis_f.view(B, T, 1, 1, 1)
        u_fwd_rest = lam[:, 1:] * WU[:, 1:] + (1.0 - lam[:, 1:]) * vis_5d[:, 1:] * a_t[:, 1:, :, :, None] * WU[:, :-1]
        U_scan = torch.cat((WU[:, :1], u_fwd_rest), dim=1).to(dtype=U.dtype)
        w_scan = torch.ones_like(w_t)
    else:
        spi_bth = sqrt_pi.permute(0, 1, 3, 2).unsqueeze(-1).to(dtype=k_f.dtype)
        k_w = k_f * spi_bth
        v_w = v_f * spi_bth
        G = torch.matmul(k_w.transpose(-1, -2), k_w)
        U_scan = torch.matmul(k_w.transpose(-1, -2), v_w)
        w_scan = w_t

    q_pre = F.normalize(F.silu(q_pre_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_pre.dtype)
    k_pre = F.normalize(F.silu(k_pre_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_pre.dtype)
    kp = k_pre.permute(0, 2, 1, 3)
    vp = v_pre.permute(0, 2, 1, 3)
    s_pre = torch.matmul(kp.float().transpose(-1, -2), vp.float()) / float(R)
    eff_init_ref = s_pre if init_state is None else (init_state.float() + s_pre)
    S_all, S_final = gdn2_mod.gdn2_state_scan_pytorch(G, U_scan, a_t, sb_t, w_scan, init_state=eff_init_ref)

    o_mem = torch.matmul(q_f, S_all)
    qp = q_pre.permute(0, 2, 1, 3)
    o_pre_mem = torch.matmul(qp, S_all[:, 0].to(dtype=qp.dtype))
    o_pre_4d = self_g._head_rms_norm(
        o_pre_mem.float() + self_g.d_skip.float().view(1, H, 1, 1) * vp.float()
    ).to(dtype=qp.dtype).permute(0, 2, 1, 3).contiguous()
    _stat("causal_gdn2_prefix_fixes")

    v_f_sp = v_sp.view(B, T, N, H, D).permute(0, 1, 3, 2, 4)
    o_sp = self_g._head_rms_norm(o_mem.float() + self_g.d_skip.float().view(1, 1, H, 1, 1) * v_f_sp.float()).to(dtype=o_mem.dtype)
    o_sp = o_sp.permute(0, 1, 3, 2, 4).reshape(B, T * N, self_g.d_attn)
    o_flat = torch.cat([o_pre_4d.reshape(B, R, self_g.d_attn), o_sp], dim=1)
    out = (wo_fn(o_flat) if wo_fn is not None else self_g.wo(o_flat)) if self_g.wo is not None else o_flat
    if is_5d:
        out_dim = self_g.d_model if self_g.wo is not None else self_g.d_attn
        out = out.view(B, T, H_sp, W_sp, out_dim)
    return (out, S_final) if return_state else out


def _causal_ic2_proto_aff6_fp32(
    phi_bhwc_f: torch.Tensor,      # [B, T, H8, W8, c_corr] float32
    m_fg0: torch.Tensor,           # [B, 1, H8, W8] float32
    m_bg0: torch.Tensor,           # [B, 1, H8, W8] float32
    has_fg0: torch.Tensor,         # [B, 1, 1, 1] bool
    has_bg0: torch.Tensor,         # [B, 1, 1, 1] bool
    p1_s8: torch.Tensor,           # [B, T, 1, H8, W8] float32
    u1_s8: torch.Tensor,           # [B, T, 1, H8, W8] float32
    occ_1: torch.Tensor,           # [B, T, 1, 1, 1] float32
    comp_dtype: torch.dtype,
) -> torch.Tensor:
    """Inclusive-prefix `1..t` causal dynamic prototypes matching `g28_400m_stream_tta_sm103.py:4167-4209` bit-for-bit."""
    B, T, H8, W8, c_corr = phi_bhwc_f.shape
    N_hw = H8 * W8
    m0_2 = torch.cat([m_fg0, m_bg0], dim=1).reshape(B, 2, N_hw)
    proto0_sum = torch.bmm(m0_2, phi_bhwc_f[:, 0].reshape(B, N_hw, c_corr))
    e_fg0 = F.normalize(proto0_sum[:, 0] / m_fg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
    e_bg0 = F.normalize(proto0_sum[:, 1] / m_bg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
    z_aff = phi_bhwc_f.new_zeros((B, T, 1, H8, W8))

    proto_mat2 = torch.stack([e_fg0, e_bg0], dim=2)  # [B, c_corr, 2]
    sims0 = torch.bmm(phi_bhwc_f.reshape(B, T * N_hw, c_corr), proto_mat2).view(B, T, H8, W8, 2)
    sim_fg0 = torch.where(has_fg0.unsqueeze(1), sims0[..., 0].unsqueeze(2), z_aff)
    sim_bg0 = torch.where(has_bg0.unsqueeze(1), sims0[..., 1].unsqueeze(2), z_aff)
    sim_diff0 = torch.where((has_fg0 & has_bg0).unsqueeze(1), sim_fg0 - sim_bg0, z_aff)

    if T <= 1:
        sim_fg_dyn, sim_bg_dyn, sim_diff_dyn = sim_fg0, sim_bg0, sim_diff0
    else:
        p1_rest = p1_s8[:, 1:]
        cert_rest = 1.0 - u1_s8[:, 1:]
        w_fg = p1_rest * cert_rest * occ_1[:, 1:]                                    # [B, T-1, 1, H8, W8]
        p1_dil = F.max_pool2d(
            p1_rest.reshape(B * (T - 1), 1, H8, W8), kernel_size=9, stride=1, padding=4
        ).view(B, T - 1, 1, H8, W8)
        w_bg = (p1_dil - p1_rest).clamp(0.0, 1.0) * cert_rest                        # [B, T-1, 1, H8, W8]

        phi_rest = phi_bhwc_f[:, 1:].reshape(B * (T - 1), N_hw, c_corr)
        w2_rest = torch.cat([w_fg, w_bg], dim=2).reshape(B * (T - 1), 2, N_hw)
        per_frame_num = torch.bmm(w2_rest, phi_rest).view(B, T - 1, 2, c_corr)       # [B, T-1, 2, c_corr]
        cum_num = per_frame_num.cumsum(dim=1)
        fg_den = w_fg.sum(dim=(3, 4)).cumsum(dim=1)                                  # [B, T-1, 1]
        bg_den = w_bg.sum(dim=(3, 4)).cumsum(dim=1)                                  # [B, T-1, 1]

        has_fg_dyn = fg_den > 1e-3
        has_bg_dyn = bg_den > 1e-3
        e_fg_raw = F.normalize(cum_num[:, :, 0, :] / fg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
        e_bg_raw = F.normalize(cum_num[:, :, 1, :] / bg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
        e_fg_t = torch.where(has_fg_dyn, e_fg_raw, e_fg0.unsqueeze(1))               # [B, T-1, c_corr]
        e_bg_t = torch.where(has_bg_dyn, e_bg_raw, e_bg0.unsqueeze(1))               # [B, T-1, c_corr]

        proto_dyn_bt = torch.stack([e_fg_t, e_bg_t], dim=-1).reshape(B * (T - 1), c_corr, 2)
        sims_dyn_rest = torch.bmm(phi_rest, proto_dyn_bt).view(B, T - 1, H8, W8, 2)

        valid_fg_rest = has_fg_dyn.unsqueeze(-1).unsqueeze(-1) | has_fg0.unsqueeze(1)
        valid_bg_rest = has_bg_dyn.unsqueeze(-1).unsqueeze(-1) | has_bg0.unsqueeze(1)
        z_rest = z_aff[:, 1:]
        s_fg_rest = torch.where(valid_fg_rest, sims_dyn_rest[..., 0].unsqueeze(2), z_rest)
        s_bg_rest = torch.where(valid_bg_rest, sims_dyn_rest[..., 1].unsqueeze(2), z_rest)
        s_df_rest = torch.where(valid_fg_rest & valid_bg_rest, s_fg_rest - s_bg_rest, z_rest)

        sim_fg_dyn = torch.cat([sim_fg0[:, :1], s_fg_rest], dim=1)
        sim_bg_dyn = torch.cat([sim_bg0[:, :1], s_bg_rest], dim=1)
        sim_diff_dyn = torch.cat([sim_diff0[:, :1], s_df_rest], dim=1)

    _stat("causal_ic2_prefix_fixes")
    return torch.cat([sim_fg0, sim_bg0, sim_diff0, sim_fg_dyn, sim_bg_dyn, sim_diff_dyn], dim=2).reshape(B * T, 6, H8, W8).to(dtype=comp_dtype)


def _acquire_causal_global_shims_locked() -> None:
    if _CAUSAL_SHIM_REFS[0] > 0:
        _CAUSAL_SHIM_REFS[0] += 1
        return

    from second_opt.vos import gdn2 as gdn2_mod
    from second_opt.vos import models as models_mod

    targets_spec: list[tuple[Any, str, str, Callable[..., Any]]] = []

    # 1. `FrameChunkGatedDeltaNet2._forward_from_qkv`: TLS-free, Dynamo-traceable causal `R > 0, T > 1` execution!
    gdn_cls = getattr(gdn2_mod, "FrameChunkGatedDeltaNet2", None)
    if isinstance(gdn_cls, type) and hasattr(gdn_cls, "_forward_from_qkv"):
        def _shim_gdn_fwd_qkv(
            orig: Any,
            self_g: Any,
            x_flat: torch.Tensor,
            q_flat: torch.Tensor,
            k_flat: torch.Tensor,
            v_flat: torch.Tensor,
            *,
            B: int,
            L: int,
            thw: tuple[int, int, int],
            is_5d: bool,
            n_prefix_tokens: int = 0,
            frame_vis: torch.Tensor | None = None,
            occ_logit: torch.Tensor | None = None,
            occ_logit_mid: torch.Tensor | None = None,
            init_state: torch.Tensor | None = None,
            return_state: bool = False,
            wo_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        ) -> Any:
            is_inst = getattr(self_g, "_g29_causal_gdn2_owner_id", None) == id(self_g)
            if (not is_inst) and (not torch.compiler.is_compiling()):
                ent = _CAUSAL_GDN2_MODS.get(id(self_g))
                is_inst = ent is not None and ent[0]() is self_g and bool(ent[1])
            if is_inst and init_state is not None:
                _validate_causal_gdn2_state(init_state, B, self_g.n_heads, self_g.head_dim)
            if (
                is_inst
                and (not bool(getattr(self_g, "bidirectional", True)))
                and int(n_prefix_tokens or 0) > 0
                and int(thw[0]) > 1
            ):
                return _exec_causal_gdn2_from_qkv(
                    self_g,
                    x_flat,
                    q_flat,
                    k_flat,
                    v_flat,
                    B=B,
                    L=L,
                    thw=thw,
                    is_5d=is_5d,
                    n_prefix_tokens=n_prefix_tokens,
                    frame_vis=frame_vis,
                    occ_logit=occ_logit,
                    occ_logit_mid=occ_logit_mid,
                    init_state=init_state,
                    return_state=return_state,
                    wo_fn=wo_fn,
                )
            return orig(
                self_g,
                x_flat,
                q_flat,
                k_flat,
                v_flat,
                B=B,
                L=L,
                thw=thw,
                is_5d=is_5d,
                n_prefix_tokens=n_prefix_tokens,
                frame_vis=frame_vis,
                occ_logit=occ_logit,
                occ_logit_mid=occ_logit_mid,
                init_state=init_state,
                return_state=return_state,
                wo_fn=wo_fn,
            )

        targets_spec.append((gdn_cls, "_forward_from_qkv", "GDN2._forward_from_qkv", _shim_gdn_fwd_qkv))

    # 2. `DecoderIterCorr2Pass.forward` (and instance `G25-B1` `sub.__dict__['forward']`!): causal dynamic prototypes on installed causal IC2!
    ic2_cls = getattr(models_mod, "DecoderIterCorr2Pass", None)

    def _exec_causal_ic2_body(
        orig: Any,
        self_ic: Any,
        f4_1: torch.Tensor,
        prompt_mask: torch.Tensor | None,
        occ_logits: torch.Tensor,
        *,
        B: int,
        T: int,
        ring_proto_fn: Any | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        is_ic_inst = getattr(self_ic, "_g29_causal_ic2_owner_id", None) == id(self_ic)
        if (not is_ic_inst) and (not torch.compiler.is_compiling()):
            ent = _CAUSAL_IC2_MODS.get(id(self_ic))
            is_ic_inst = ent is not None and ent[0]() is self_ic and bool(ent[1])
        Bi, Ti = int(B), int(T)
        if (not is_ic_inst) or Ti <= 1:
            kw_f: dict[str, Any] = {"B": Bi, "T": Ti}
            if ring_proto_fn is not None:
                kw_f["ring_proto_fn"] = ring_proto_fn
            return orig(self_ic, f4_1, prompt_mask, occ_logits, **kw_f)

        N, _, H4, W4 = (int(s) for s in f4_1.shape)
        comp_dtype = models_mod._autocast_compute_dtype(f4_1)
        f4_1_t = f4_1 if f4_1.dtype == comp_dtype else f4_1.to(dtype=comp_dtype)
        fast_v2 = bool(getattr(self_ic, "fast_v2", False))

        logits_s4_1 = self_ic.pass1_mask_head(f4_1_t)
        p1_raw = torch.sigmoid(logits_s4_1.detach().float())
        p1_ent = p1_raw * (1.0 - p1_raw)
        p1_grad = models_mod._spatial_grad_mag(p1_raw)
        if fast_v2:
            p_cues_8 = f4_1_t.new_zeros((N, 8, H4, W4))
            p_cues_8[:, 0:1] = p1_raw.to(dtype=comp_dtype)
            p_cues_8[:, 1:2] = p1_ent.to(dtype=comp_dtype)
            p_cues_8[:, 2:3] = p1_grad.to(dtype=comp_dtype)
            unc_logits_flat = models_mod._seq_forward_zero_cat(self_ic.unc_head, f4_1_t, p_cues_8)
        else:
            p_cues_3 = torch.cat([p1_raw, p1_ent, p1_grad], dim=1).to(dtype=comp_dtype)
            unc_logits_flat = models_mod._seq_forward_zero_cat(self_ic.unc_head, f4_1_t, p_cues_3)
        u1_raw = torch.sigmoid(unc_logits_flat.detach().float())

        occ_p = torch.sigmoid(occ_logits.detach().float()).view(Bi, Ti, 1, 1, 1)
        occ_1 = torch.cat([torch.ones_like(occ_p[:, :1]), occ_p[:, 1:]], dim=1)

        if prompt_mask is not None:
            m0_s4 = models_mod._dual_area_max_prompt(prompt_mask, H4, W4).float()[:, 0:1]
        else:
            m0_s4 = p1_raw.view(Bi, Ti, 1, H4, W4)[:, 0]

        p1_bt = p1_raw.view(Bi, Ti, 1, H4, W4)
        u1_bt = u1_raw.view(Bi, Ti, 1, H4, W4)
        if bool(self_ic.training) and bool(getattr(self_ic, "_mem_corrupt_enabled", False)) and getattr(self_ic, "_mem_corrupt_prob_buf", None) is not None:
            p1_bt = models_mod._corrupt_ic2_pass1_probs(
                p1_bt,
                self_ic._mem_corrupt_prob_buf,
                noise_std=self_ic._mem_corrupt_noise_std,
            )
        p1_eff = torch.cat([m0_s4.unsqueeze(1), p1_bt[:, 1:]], dim=1)
        u1_eff = torch.cat([torch.zeros_like(u1_bt[:, :1]), u1_bt[:, 1:]], dim=1)

        sem_s8 = self_ic.s8_sem_proj(f4_1_t)
        H8, W8 = int(sem_s8.shape[-2]), int(sem_s8.shape[-1])
        c_corr = int(self_ic.c_corr)
        if prompt_mask is not None:
            m_fg0, m_bg0 = models_mod._extract_s4_fg_bg_masks(prompt_mask, H8, W8)
        else:
            m_fg0 = sem_s8.new_zeros((Bi, 1, H8, W8), dtype=torch.float32)
            m_bg0 = sem_s8.new_ones((Bi, 1, H8, W8), dtype=torch.float32)
        has_fg0 = m_fg0.sum(dim=(-2, -1), keepdim=True) > 0.5
        has_bg0 = m_bg0.sum(dim=(-2, -1), keepdim=True) > 0.5

        p1_s8 = F.interpolate(p1_eff.reshape(N, 1, H4, W4), size=(H8, W8), mode="area").view(Bi, Ti, 1, H8, W8)
        u1_s8 = F.interpolate(u1_eff.reshape(N, 1, H4, W4), size=(H8, W8), mode="area").view(Bi, Ti, 1, H8, W8)

        use_bf16_rms_proto = bool(sem_s8.is_cuda and comp_dtype in (torch.bfloat16, torch.float16))
        if use_bf16_rms_proto:
            sem_nhwc = sem_s8.permute(0, 2, 3, 1)
            if sem_nhwc.dtype != comp_dtype:
                sem_nhwc = sem_nhwc.to(dtype=comp_dtype)
            sem_nhwc = sem_nhwc.contiguous()
            with torch.amp.autocast(device_type=sem_nhwc.device.type, enabled=False):
                phi_bhwc = (
                    F.rms_norm(sem_nhwc, (c_corr,), eps=1e-12 / float(c_corr)) * (float(c_corr) ** -0.5)
                ).view(Bi, Ti, H8, W8, c_corr)
                phi_bhwc_f = phi_bhwc.float()
                proto_aff_6 = _causal_ic2_proto_aff6_fp32(
                    phi_bhwc_f, m_fg0, m_bg0, has_fg0, has_bg0, p1_s8, u1_s8, occ_1, comp_dtype
                )
        else:
            with torch.amp.autocast(device_type=sem_s8.device.type, enabled=False):
                phi_s8_f = F.normalize(sem_s8.float(), p=2.0, dim=1, eps=1e-6).view(Bi, Ti, c_corr, H8, W8)
                phi_bhwc_f = phi_s8_f.permute(0, 1, 3, 4, 2).contiguous()
                proto_aff_6 = _causal_ic2_proto_aff6_fp32(
                    phi_bhwc_f, m_fg0, m_bg0, has_fg0, has_bg0, p1_s8, u1_s8, occ_1, comp_dtype
                )
                phi_bhwc = phi_bhwc_f.to(dtype=comp_dtype)

        phi_prev = torch.cat([phi_bhwc[:, :1], phi_bhwc[:, :-1]], dim=1).contiguous()
        ck = models_mod._get_corr_kernels()
        fgn = models_mod._get_fused_gn()
        radius = int(self_ic.radius)
        k2 = (2 * radius + 1) ** 2
        if fast_v2:
            if fgn is not None and hasattr(fgn, "triton_local_2d_corr_only") and phi_bhwc.is_cuda:
                c2d = fgn.triton_local_2d_corr_only(phi_bhwc, phi_prev, radius=radius)
            elif ck is not None and hasattr(ck, "triton_local_4d_corr") and phi_bhwc.is_cuda:
                _, c2d = ck.triton_local_4d_corr(phi_bhwc, phi_prev, radius=radius, return_c2d=True)
            else:
                with torch.amp.autocast(device_type=phi_bhwc.device.type, enabled=False):
                    pa_n = phi_bhwc.reshape(N, H8, W8, c_corr).permute(0, 3, 1, 2).float()
                    pb_n = phi_prev.reshape(N, H8, W8, c_corr).permute(0, 3, 1, 2).float()
                    pb_u = F.pad(pb_n, (radius, radius, radius, radius)).unfold(2, H8, 1).unfold(3, W8, 1)
                    c2d_n = torch.einsum("nchw,ncuvhw->nuvhw", pa_n, pb_u).reshape(N, k2, H8, W8).to(dtype=comp_dtype)
                c2d = c2d_n.permute(0, 2, 3, 1).contiguous().reshape(Bi, Ti, H8, W8, k2)
            c2d_nchw = c2d.reshape(N, H8, W8, k2).permute(0, 3, 1, 2)
            e_adj = self_ic.adj_s8_conv(c2d_nchw).to(dtype=comp_dtype)
        else:
            if ck is not None and hasattr(ck, "triton_local_4d_corr") and phi_bhwc.is_cuda:
                c4d, c2d = ck.triton_local_4d_corr(phi_bhwc, phi_prev, radius=radius, return_c2d=True)
            else:
                with torch.amp.autocast(device_type=phi_bhwc.device.type, enabled=False):
                    pa_n = phi_bhwc.reshape(N, H8, W8, c_corr).permute(0, 3, 1, 2).float()
                    pb_n = phi_prev.reshape(N, H8, W8, c_corr).permute(0, 3, 1, 2).float()
                    pb_u = F.pad(pb_n, (radius, radius, radius, radius)).unfold(2, H8, 1).unfold(3, W8, 1)
                    c2d_n = torch.einsum("nchw,ncuvhw->nuvhw", pa_n, pb_u).reshape(N, k2, H8, W8).to(dtype=comp_dtype)
                c4d = F.unfold(c2d_n, kernel_size=3, padding=1).transpose(1, 2).reshape(Bi, Ti, H8, W8, 9 * k2)
                c2d = c2d_n.permute(0, 2, 3, 1).contiguous().reshape(Bi, Ti, H8, W8, k2)
            e_adj = self_ic.adj_s8_mlp(c4d).permute(0, 1, 4, 2, 3).reshape(N, 32, H8, W8).to(dtype=comp_dtype)

        if ck is not None and hasattr(ck, "triton_ic2_c2d_stats_warp") and c2d.is_cuda:
            stats_3 = ck.triton_ic2_c2d_stats_warp(c2d, p1_s8, radius=radius, temp=10.0)
        else:
            c2d_f = c2d.reshape(N, H8, W8, k2).permute(0, 3, 1, 2).float()
            top2 = torch.topk(c2d_f, k=2, dim=1).values
            c2d_max = top2[:, 0:1]
            c2d_margin = top2[:, 0:1] - top2[:, 1:2]
            p1_prev_s8 = torch.cat([p1_s8[:, :1], p1_s8[:, :-1]], dim=1).reshape(N, 1, H8, W8)
            p1_prev_u = F.pad(p1_prev_s8, (radius, radius, radius, radius)).unfold(2, H8, 1).unfold(3, W8, 1).reshape(N, k2, H8, W8)
            w_adj = torch.softmax(10.0 * c2d_f, dim=1)
            p1_warp_adj = (w_adj * p1_prev_u).sum(dim=1, keepdim=True)
            stats_3 = torch.cat([p1_warp_adj, c2d_max, c2d_margin], dim=1).to(dtype=comp_dtype)

        if fast_v2:
            cat_s8_41 = torch.cat([e_adj, proto_aff_6.to(dtype=comp_dtype), stats_3.to(dtype=comp_dtype)], dim=1)
            if H4 == H8 * 2 and W4 == W8 * 2 and fgn is not None and hasattr(fgn, "triton_bilinear_2x") and cat_s8_41.is_cuda:
                up_41 = fgn.triton_bilinear_2x(cat_s8_41)
            else:
                up_41 = models_mod._bilinear_keep_dtype(cat_s8_41, size=(H4, W4))
            e_adj_s4 = up_41[:, :32]
            aux_s4_9 = up_41[:, 32:]
        else:
            e_adj_s4 = models_mod._bilinear_keep_dtype(e_adj, size=(H4, W4))
            aux_s8_9 = torch.cat([proto_aff_6.to(dtype=comp_dtype), stats_3.to(dtype=comp_dtype)], dim=1)
            aux_s4_9 = models_mod._bilinear_keep_dtype(aux_s8_9, size=(H4, W4))

        p1_eff_flat = p1_eff.reshape(N, 1, H4, W4)
        u1_eff_flat = u1_eff.reshape(N, 1, H4, W4)
        occ_map = occ_1.reshape(N, 1, 1, 1).expand(N, 1, H4, W4)
        s4_cues_5 = torch.cat(
            [p1_eff_flat, p1_eff_flat * (1.0 - p1_eff_flat), u1_eff_flat, models_mod._spatial_grad_mag(p1_eff_flat), occ_map],
            dim=1,
        ).to(dtype=comp_dtype)

        delta_ring: torch.Tensor | None = None
        if fast_v2:
            if ring_proto_fn is not None:
                ring_2, delta_ring = ring_proto_fn(f4_1_t, p1_eff_flat)
                ring_2 = ring_2.to(dtype=comp_dtype)
            else:
                ring_2 = f4_1_t.new_zeros((N, 2, H4, W4))
            tail_16 = torch.cat([aux_s4_9, s4_cues_5, ring_2], dim=1)
            delta_f4 = models_mod._seq_forward_zero_cat(self_ic.iter_fb_s4, e_adj_s4, tail_16)
        else:
            tail_14 = torch.cat([aux_s4_9, s4_cues_5], dim=1)
            delta_f4 = models_mod._seq_forward_zero_cat(self_ic.iter_fb_s4, e_adj_s4, tail_14)
            if ring_proto_fn is not None:
                _, delta_ring = ring_proto_fn(f4_1_t, p1_eff_flat)

        gate_map = (0.25 + 0.75 * u1_eff_flat) * self_ic._pass2_gate
        f4_2 = f4_1 + (gate_map.to(dtype=delta_f4.dtype) * delta_f4).to(dtype=f4_1.dtype)
        if delta_ring is not None:
            f4_2 = f4_2 + delta_ring.to(dtype=f4_1.dtype)
        return f4_2, logits_s4_1.view(Bi, Ti, 1, H4, W4), unc_logits_flat.view(Bi, Ti, 1, H4, W4)

    _CAUSAL_SHIM_STATE["exec_causal_ic2"] = _exec_causal_ic2_body

    if isinstance(ic2_cls, type) and hasattr(ic2_cls, "forward"):
        def _shim_ic2_cls_fwd(orig: Any, self_ic: Any, f4_1: torch.Tensor, prompt_mask: torch.Tensor | None, occ_logits: torch.Tensor, *, B: int, T: int, ring_proto_fn: Any | None = None) -> Any:
            return _exec_causal_ic2_body(orig, self_ic, f4_1, prompt_mask, occ_logits, B=B, T=T, ring_proto_fn=ring_proto_fn)

        targets_spec.append((ic2_cls, "forward", "IC2.forward", _shim_ic2_cls_fwd))

    undo: list[tuple[Any, str, str, Any, Any, bool, Any]] = []
    try:
        for obj, attr_nm, key, impl_fn in targets_spec:
            cur = getattr(obj, attr_nm)
            old_shim = _CAUSAL_SHIM_STATE["shims"].get(key)
            old_buried = _CAUSAL_SHIM_STATE["buried"].get(key)
            was_act = _is_shim_active(old_shim) if old_shim is not None else False
            undo.append((obj, attr_nm, key, cur, old_shim, was_act, old_buried))
            if old_shim is not None and (cur is old_shim or cur is old_buried):
                shim = old_shim
            elif old_shim is not None and cur is old_shim.orig:
                shim = old_shim
                setattr(obj, attr_nm, shim)
            elif _is_g29_fn_shim(cur):
                shim = cur
            else:
                shim = _make_g29_fn_shim(key, cur, impl_fn, _CAUSAL_SHIM_REFS)
                setattr(obj, attr_nm, shim)
            _set_shim_active(shim, True)
            _CAUSAL_SHIM_STATE["shims"][key] = shim
            _CAUSAL_SHIM_STATE["buried"].pop(key, None)
    except BaseException:
        for obj, attr_nm, key, prev_v, old_s, was_a, old_b in reversed(undo):
            live = _CAUSAL_SHIM_STATE["shims"].get(key)
            if live is not None and live is not old_s:
                _set_shim_active(live, False)
            setattr(obj, attr_nm, prev_v)
            if old_s is not None:
                _set_shim_active(old_s, was_a)
                _CAUSAL_SHIM_STATE["shims"][key] = old_s
            else:
                _CAUSAL_SHIM_STATE["shims"].pop(key, None)
            if old_b is not None:
                _CAUSAL_SHIM_STATE["buried"][key] = old_b
        raise

    _CAUSAL_SHIM_STATE["targets"] = [(o, a, k) for o, a, k, _ in targets_spec]
    _CAUSAL_SHIM_REFS[0] = 1


def _release_causal_global_shims_locked() -> None:
    if _CAUSAL_SHIM_REFS[0] <= 0:
        return
    if _CAUSAL_SHIM_REFS[0] > 1:
        _CAUSAL_SHIM_REFS[0] -= 1
        return
    targets = list(_CAUSAL_SHIM_STATE["targets"])
    for _, _, key in targets:
        sh = _CAUSAL_SHIM_STATE["shims"].get(key)
        if sh is not None:
            _set_shim_active(sh, False)
    _CAUSAL_SHIM_REFS[0] = 0
    for obj, attr_nm, key in reversed(targets):
        sh = _CAUSAL_SHIM_STATE["shims"].get(key)
        if sh is None:
            continue
        cur = getattr(obj, attr_nm, None)
        if cur is sh:
            setattr(obj, attr_nm, sh.orig)
            _CAUSAL_SHIM_STATE["buried"].pop(key, None)
        else:
            _CAUSAL_SHIM_STATE["buried"][key] = cur


def _reg_weak_tok(
    tbl: dict[int, tuple[weakref.ReferenceType[nn.Module], set[object]]],
    mod: nn.Module,
    tok: object,
    owner_attr: str,
) -> int:
    mid = id(mod)
    setattr(mod, owner_attr, mid)
    ent = tbl.get(mid)
    if ent is not None and ent[0]() is mod:
        ent[1].add(tok)
        return mid

    def _evict(_r: Any, _mid: int = mid) -> None:
        cur = tbl.get(_mid)
        if cur is not None and cur[0] is _r:
            tbl.pop(_mid, None)

    tbl[mid] = (weakref.ref(mod, _evict), {tok})
    return mid


def _unreg_weak_tok(
    tbl: dict[int, tuple[weakref.ReferenceType[nn.Module], set[object]]],
    mid: int,
    tok: object,
    owner_attr: str,
) -> None:
    ent = tbl.get(mid)
    if ent is None:
        return
    ent[1].discard(tok)
    if not ent[1]:
        tbl.pop(mid, None)
        mod = ent[0]()
        if mod is not None and owner_attr in mod.__dict__:
            mod.__dict__.pop(owner_attr, None)


def _reg_mfbank_causal_tok(mfb: nn.Module, tok: object) -> int:
    mid = id(mfb)
    ent = _MFBANK_CAUSAL_OWNERS.get(mid)
    if ent is not None and ent[0]() is mfb:
        ent[3].add(tok)
        mfb.causal_best = True  # type: ignore[attr-defined]
        return mid
    had_d = "causal_best" in mfb.__dict__
    prev_v = mfb.__dict__.get("causal_best")

    def _evict(_r: Any, _mid: int = mid) -> None:
        cur = _MFBANK_CAUSAL_OWNERS.get(_mid)
        if cur is not None and cur[0] is _r:
            _MFBANK_CAUSAL_OWNERS.pop(_mid, None)

    _MFBANK_CAUSAL_OWNERS[mid] = (weakref.ref(mfb, _evict), had_d, prev_v, {tok})
    mfb.causal_best = True  # type: ignore[attr-defined]
    return mid


def _unreg_mfbank_causal_tok(mid: int, tok: object) -> None:
    ent = _MFBANK_CAUSAL_OWNERS.get(mid)
    if ent is None:
        return
    mfb = ent[0]()
    ent[3].discard(tok)
    if not ent[3]:
        _MFBANK_CAUSAL_OWNERS.pop(mid, None)
        if mfb is not None:
            if ent[1]:
                mfb.__dict__["causal_best"] = ent[2]
            else:
                mfb.__dict__.pop("causal_best", None)
    elif mfb is not None:
        mfb.causal_best = True  # type: ignore[attr-defined]


def _reg_g1_vos_root_tok(vos_root: nn.Module, tok: object, already_g1: bool) -> tuple[int, bool]:
    vid = id(vos_root)
    ent = _G1_VOS_ROOT_OWNERS.get(vid)
    if ent is not None and ent[0]() is vos_root:
        ent[2].add(tok)
        return vid, (not ent[1])
    if already_g1:
        def _ev_ext(_r: Any, _vid: int = vid) -> None:
            cur = _G1_VOS_ROOT_OWNERS.get(_vid)
            if cur is not None and cur[0] is _r:
                _G1_VOS_ROOT_OWNERS.pop(_vid, None)

        _G1_VOS_ROOT_OWNERS[vid] = (weakref.ref(vos_root, _ev_ext), True, {tok})
        return vid, False

    from gb300_speedup_lab.walnut_h4k4_lab import alf_and_query_mask_dropin as g3_mod

    g3_mod.apply_g1_fusions_preserving_g3_order(vos_root)

    def _ev_own(_r: Any, _vid: int = vid) -> None:
        cur = _G1_VOS_ROOT_OWNERS.get(_vid)
        if cur is not None and cur[0] is _r:
            _G1_VOS_ROOT_OWNERS.pop(_vid, None)

    _G1_VOS_ROOT_OWNERS[vid] = (weakref.ref(vos_root, _ev_own), False, {tok})
    return vid, True


def _unreg_g1_vos_root_tok(vid: int, tok: object) -> None:
    ent = _G1_VOS_ROOT_OWNERS.get(vid)
    if ent is None or tok not in ent[2]:
        return
    vos_root = ent[0]()
    pre_existing = ent[1]
    if len(ent[2]) == 1 and not pre_existing and vos_root is not None:
        from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as g1_mod

        g1_mod.unpatch_walnut_h4k4_g1_fusions(vos_root)
    ent[2].discard(tok)
    if not ent[2]:
        _G1_VOS_ROOT_OWNERS.pop(vid, None)


class _G29CausalIC2InstShim:
    """Zero-strong-owner-ref, `memo`-deepcopy-safe instance `sub.__dict__['forward']` wrapper (`#3262 P2-8`, `#3264 P2-3`)."""

    def __init__(self, owner: Any = None, prev_callable: Any = None) -> None:
        self.live = False
        self.refs = 0
        self._owner = weakref.ref(owner) if owner is not None else None
        if prev_callable is not None and getattr(prev_callable, "__self__", None) is owner and hasattr(prev_callable, "__func__"):
            self._prev_unbound: Any = prev_callable.__func__
            self._prev_was_bound = True
        else:
            self._prev_unbound = prev_callable
            self._prev_was_bound = False

    def owned_by(self, sub: Any) -> bool:
        return self._owner is not None and self._owner() is sub

    def restore_callable_for(self, sub: Any) -> Any:
        if self._prev_unbound is None:
            return None
        if self._prev_was_bound and sub is not None:
            return types.MethodType(self._prev_unbound, sub)
        return self._prev_unbound

    def _invoke_prev(self, sub: Any, *a: Any, **kw: Any) -> Any:
        if self._prev_unbound is not None:
            if self._prev_was_bound:
                if sub is not None:
                    return self._prev_unbound(sub, *a, **kw)
            else:
                return self._prev_unbound(*a, **kw)
        if sub is not None:
            return type(sub).forward(sub, *a, **kw)
        from second_opt.vos.models import DecoderIterCorr2Pass

        return DecoderIterCorr2Pass.forward(sub, *a, **kw)

    def __call__(
        self,
        f4_1: torch.Tensor,
        prompt_mask: torch.Tensor | None,
        occ_logits: torch.Tensor,
        *,
        B: int,
        T: int,
        ring_proto_fn: Any | None = None,
    ) -> Any:
        sub = self._owner() if self._owner is not None else None
        exec_fn = _CAUSAL_SHIM_STATE.get("exec_causal_ic2")
        if self.live and sub is not None and exec_fn is not None:
            def _orig_unbound(_s: Any, *a: Any, **kw: Any) -> Any:
                return self._invoke_prev(_s, *a, **kw)

            return exec_fn(_orig_unbound, sub, f4_1, prompt_mask, occ_logits, B=B, T=T, ring_proto_fn=ring_proto_fn)
        kw_f: dict[str, Any] = {"B": int(B), "T": int(T)}
        if ring_proto_fn is not None:
            kw_f["ring_proto_fn"] = ring_proto_fn
        return self._invoke_prev(sub, f4_1, prompt_mask, occ_logits, **kw_f)

    def _copy_for_owner(self, new_owner: Any) -> "_G29CausalIC2InstShim":
        sh = _G29CausalIC2InstShim(owner=new_owner, prev_callable=None)
        sh._prev_unbound = self._prev_unbound
        sh._prev_was_bound = self._prev_was_bound
        return sh

    def __copy__(self) -> "_G29CausalIC2InstShim":
        return self._copy_for_owner(None)

    def __deepcopy__(self, memo: dict[int, Any]) -> "_G29CausalIC2InstShim":
        orig_owner = self._owner() if self._owner is not None else None
        new_owner = memo.get(id(orig_owner)) if orig_owner is not None else None
        return self._copy_for_owner(new_owner)

    def __reduce__(self) -> Any:
        return (_G29CausalIC2InstShim, ())


# Copy/Pickle-Safe Reversible Student Installation Handle (`#3262 P2-9`, `#3264 P2-3`: retryable + detached finalizers!)
_LIVE_STUDENT_HANDLES: dict[object, tuple[Callable[[], None], weakref.finalize]] = {}


def _enqueue_dead_student_tok(tok: object, raw_id: int) -> None:
    """Lock-free `weakref.finalize` callback (NEVER acquires `_LOCK` inside cyclic GC)."""
    _DEAD_STUDENT_TOKS.append((tok, raw_id))


def drain_g29_gc() -> int:
    """Try each queued cleanup once. Retain failures for retry and surface the first error."""
    if not _DEAD_STUDENT_TOKS:
        return 0
    drained = 0
    first_err: Exception | None = None
    with _LOCK:
        for _ in range(len(_DEAD_STUDENT_TOKS)):
            tok, raw_id = _DEAD_STUDENT_TOKS.popleft()
            ent = _LIVE_STUDENT_HANDLES.get(tok)
            if ent is None:
                continue
            try:
                ent[0]()
            except BaseException as exc:
                _DEAD_STUDENT_TOKS.append((tok, raw_id))
                if not isinstance(exc, Exception):
                    raise
                if first_err is None:
                    first_err = exc
                continue
            _LIVE_STUDENT_HANDLES.pop(tok, None)
            ent[1].detach()
            drained += 1
    if first_err is not None:
        raise first_err
    return drained


class G29InstallHandle:
    """Copy-safe, pickle-safe, retryable context-manager handle for `install_g29_student`."""

    __slots__ = ("_token", "report")

    def __init__(self, token: object | None = None, report: dict[str, Any] | None = None) -> None:
        self._token = token
        self.report: dict[str, Any] = dict(report or {})

    @property
    def active(self) -> bool:
        drain_g29_gc()
        with _LOCK:
            return self._token is not None and (self._token in _LIVE_STUDENT_HANDLES)

    def uninstall(self) -> None:
        drain_g29_gc()
        with _LOCK:
            tok = self._token
            if tok is None:
                return
            ent = _LIVE_STUDENT_HANDLES.get(tok)
            if ent is None:
                self._token = None
                return
            fn, fin = ent
        # Execute cleanup BEFORE detaching token so any injected/transient failure leaves `uninstall()` retryable!
        fn()
        with _LOCK:
            _LIVE_STUDENT_HANDLES.pop(tok, None)
            fin.detach()
            if self._token is tok:
                self._token = None

    def close(self) -> None:
        self.uninstall()

    def __enter__(self) -> "G29InstallHandle":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        _ = (exc_type, exc, tb)
        self.uninstall()

    def __copy__(self) -> "G29InstallHandle":
        return G29InstallHandle(token=None, report=self.report)

    def __deepcopy__(self, memo: dict[int, Any]) -> "G29InstallHandle":
        return G29InstallHandle(token=None, report=copy.deepcopy(self.report, memo))

    def __reduce__(self) -> Any:
        return (G29InstallHandle, (None, self.report))


_STUDENT_INSTALL_STACK: dict[int, list[object]] = {}


def _make_student_cleanup_fn(
    raw_ref: weakref.ReferenceType[nn.Module],
    raw_id: int,
    tok: object,
    state: dict[str, Any],
) -> Callable[[], None]:
    """Build individually idempotent, retryable teardown closure holding ZERO strong references to `model`."""

    def _cleanup() -> None:
        first_err: BaseException | None = None
        with _LOCK:
            raw_now = raw_ref()
            if state["qm_ctrl_attached"]:
                try:
                    ent_qm = _QM_CONTROLLERS.get(raw_id)
                    if ent_qm is not None and (raw_now is None or ent_qm[0]() is raw_now):
                        ent_qm[1].unbind_optimizer(tok)
                        ent_qm[2].discard(tok)
                        if (not ent_qm[2]) or raw_now is None:
                            ent_qm[1].close()
                            _QM_CONTROLLERS.pop(raw_id, None)
                    state["qm_ctrl_attached"] = False
                except BaseException as exc:
                    ent_qm2 = _QM_CONTROLLERS.get(raw_id)
                    if ent_qm2 is not None:
                        ent_qm2[2].add(tok)
                    if first_err is None:
                        first_err = exc

            saved_ic2_inst: list[tuple[weakref.ReferenceType[nn.Module], _G29CausalIC2InstShim]] = state["saved_ic2_inst"]
            while saved_ic2_inst:
                ic_ref, ic_shim = saved_ic2_inst.pop()
                ic_obj = ic_ref()
                ic_shim.refs = max(0, ic_shim.refs - 1)
                if ic_shim.refs == 0:
                    ic_shim.live = False
                    if ic_obj is not None and ic_obj.__dict__.get("forward") is ic_shim:
                        ic_obj.__dict__["forward"] = ic_shim.restore_callable_for(ic_obj)

            mfbank_ids: list[int] = state["mfbank_ids"]
            while mfbank_ids:
                _unreg_mfbank_causal_tok(mfbank_ids.pop(), tok)

            causal_ic2_ids: list[int] = state["causal_ic2_ids"]
            while causal_ic2_ids:
                _unreg_weak_tok(_CAUSAL_IC2_MODS, causal_ic2_ids.pop(), tok, "_g29_causal_ic2_owner_id")

            causal_gdn2_ids: list[int] = state["causal_gdn2_ids"]
            while causal_gdn2_ids:
                _unreg_weak_tok(_CAUSAL_GDN2_MODS, causal_gdn2_ids.pop(), tok, "_g29_causal_gdn2_owner_id")

            if state["causal_global_acquired"]:
                _release_causal_global_shims_locked()
                state["causal_global_acquired"] = False

            patched_blocks: list[tuple[weakref.ReferenceType[nn.Module], _G29BlockMaskShim]] = state["patched_blocks"]
            while patched_blocks:
                b_ref, shim_b = patched_blocks.pop()
                blk = b_ref()
                shim_b.refs = max(0, shim_b.refs - 1)
                if shim_b.refs == 0:
                    shim_b.live = False
                    if blk is not None and blk.__dict__.get("_get_block_causal_mask") is shim_b:
                        if shim_b._had_instance_attr:
                            blk.__dict__["_get_block_causal_mask"] = (
                                types.MethodType(shim_b._orig_unbound, blk) if shim_b._was_bound else shim_b._orig_unbound
                            )
                        else:
                            blk.__dict__.pop("_get_block_causal_mask", None)

            causal_blk_ids: list[int] = state["causal_blk_ids"]
            while causal_blk_ids:
                _unregister_causal_block_tok(causal_blk_ids.pop(), tok)

            blk_classes_touched: list[type] = state["blk_classes_touched"]
            while blk_classes_touched:
                b_cls = blk_classes_touched.pop()
                brb = _MIXER_CLS_STATE["blk_cls_refs"].get(b_cls)
                if brb is not None:
                    brb[0] = max(0, brb[0] - 1)
                    if brb[0] == 0:
                        for name in _BLOCK_SHIM_FACTORIES:
                            key = (b_cls, name)
                            shim = _MIXER_CLS_STATE["blk_shims"].get(key)
                            if shim is not None and b_cls.__dict__.get(name) is shim:
                                setattr(b_cls, name, shim._g29_orig)
                                _MIXER_CLS_STATE["blk_buried"].pop(key, None)
                            elif shim is not None:
                                _MIXER_CLS_STATE["blk_buried"][key] = b_cls.__dict__.get(name)

            mixer_ids: list[int] = state["mixer_ids"]
            while mixer_ids:
                _unregister_mixer_pref_tok(mixer_ids.pop(), tok)

            mixer_classes_touched: list[type] = state["mixer_classes_touched"]
            while mixer_classes_touched:
                m_cls = mixer_classes_touched.pop()
                rb = _MIXER_CLS_STATE["cls_refs"].get(m_cls)
                if rb is not None:
                    rb[0] = max(0, rb[0] - 1)
                    if rb[0] == 0:
                        sd_w = _MIXER_CLS_STATE["sdpa_shims"].get(m_cls)
                        if sd_w is not None and m_cls.__dict__.get("_run_sdpa") is sd_w:
                            setattr(m_cls, "_run_sdpa", sd_w._g29_orig)
                            _MIXER_CLS_STATE["sdpa_buried"].pop(m_cls, None)
                        elif sd_w is not None:
                            _MIXER_CLS_STATE["sdpa_buried"][m_cls] = m_cls.__dict__.get("_run_sdpa")
                        fw_w = _MIXER_CLS_STATE["fwd_shims"].get(m_cls)
                        if fw_w is not None and m_cls.__dict__.get("forward") is fw_w:
                            setattr(m_cls, "forward", fw_w._g29_orig)
                            _MIXER_CLS_STATE["fwd_buried"].pop(m_cls, None)
                        elif fw_w is not None:
                            _MIXER_CLS_STATE["fwd_buried"][m_cls] = m_cls.__dict__.get("forward")
                        fq_w = _MIXER_CLS_STATE["fqkv_shims"].get(m_cls)
                        if fq_w is not None and m_cls.__dict__.get("_forward_from_qkv") is fq_w:
                            setattr(m_cls, "_forward_from_qkv", fq_w._g29_orig)
                            _MIXER_CLS_STATE["fqkv_buried"].pop(m_cls, None)
                        elif fq_w is not None:
                            _MIXER_CLS_STATE["fqkv_buried"][m_cls] = m_cls.__dict__.get("_forward_from_qkv")

            if state["g28a2_kd_handle"] is not None:
                try:
                    state["g28a2_kd_handle"].uninstall()
                    state["g28a2_kd_handle"] = None
                except BaseException as exc:
                    if first_err is None:
                        first_err = exc

            g1_vos_ids: list[int] = state["g1_vos_ids"]
            while g1_vos_ids:
                _unreg_g1_vos_root_tok(g1_vos_ids[-1], tok)
                g1_vos_ids.pop()

            if state["g26b_handle"] is not None:
                try:
                    state["g26b_handle"].uninstall()
                    state["g26b_handle"] = None
                except BaseException as exc:
                    if first_err is None:
                        first_err = exc

            if state["hyena_patched"]:
                unpatch_g29_hyena_tc_fft_btchw()
                state["hyena_patched"] = False

            if first_err is None:
                stk = _STUDENT_INSTALL_STACK.get(raw_id)
                if stk:
                    with contextlib.suppress(ValueError):
                        stk.remove(tok)
                    if not stk:
                        _STUDENT_INSTALL_STACK.pop(raw_id, None)

        if first_err is not None:
            raise first_err

    return _cleanup


def install_g29_student(
    model: nn.Module,
    *,
    optimizer: Any = None,
    use_fp8_staircase: bool = True,
    enable_hyena_tc_fft_btchw: bool = True,
    enable_g1_seam_fusions: bool = True,
    enable_qm_multiga_cudagraph: bool = True,
    compile_qm_if_needed: bool = False,
    enable_strict_causal_guard: bool = True,
    enable_self_kd_fast_loss: bool = False,
) -> G29InstallHandle:
    """Install Wave G29 student accelerations & strict-causality guards reversibly onto `model`.

    - `Opt B1`: Generalized `N=64/128`, `G=8/16` `TC-FFT` + `hyena_nd` `BTCHW` unlock + `G1` Seam-1/Seam-2 + `G26-B` `ts2`.
    - `Opt B2`: Dynamo-traceable `% 128`-end-padded `sm100_flash_{fprop,bprop}_f8` staircase attention on causal `'A'` blocks.
    - `Opt B3`: `QM-K2` `cudagraphs=True` + transparent `ga >= 1` autograd-hook `.grad` side-accumulator.
    - `Strict Causality Guard`: `mfbank_causal_best=True`, `g29::causal_gdn2_core_{fwd,bwd}` `S_all[:, 0]` prefix readout,
      causal `FastIC2` `1..t` dynamic prototypes, causal TopK rejection, and `b300_400m_scratch` flat-register mask fix.
    """
    from second_opt.vos.attention_3d import FlashAttention3D
    from second_opt.vos.models import VOSHybridBlock

    drain_g29_gc()
    raw = _unwrap_model(model)
    raw_id = id(raw)
    raw_ref = weakref.ref(raw)
    all_mods = _walk_unique_modules(raw)
    tok = object()

    state: dict[str, Any] = {
        "hyena_patched": False,
        "g1_applied": False,
        "g1_vos_ids": [],
        "g26b_handle": None,
        "g28a2_kd_handle": None,
        "qm_ctrl_attached": False,
        "causal_global_acquired": False,
        "patched_blocks": [],
        "causal_blk_ids": [],
        "blk_classes_touched": [],
        "mixer_ids": [],
        "mixer_classes_touched": [],
        "causal_gdn2_ids": [],
        "causal_ic2_ids": [],
        "mfbank_ids": [],
        "saved_ic2_inst": [],
    }
    _cleanup = _make_student_cleanup_fn(raw_ref, raw_id, tok, state)

    with _LOCK:
        try:
            # 1. Opt B1: Generalized N=64/128 TC-FFT + BTCHW + refcounted G1 Seam-1/Seam-2 + G26-B
            if enable_hyena_tc_fft_btchw:
                patch_g29_hyena_tc_fft_btchw()
                state["hyena_patched"] = True
                from gb300_speedup_lab.walnut_h4k4_lab import g26_1024_hyena_prefft_bwd_sm103 as g26b_mod

                state["g26b_handle"] = g26b_mod.install_g26b(None)
                if enable_g1_seam_fusions and any(type(m).__name__ == "HyenaND3D" for m in all_mods):
                    already_g1 = any(bool(getattr(m, "_g1_save_qkv_spatial_installed", False)) for m in all_mods)
                    vos_root = next(
                        (m for m in all_mods if isinstance(getattr(m, "blocks", None), nn.ModuleList)),
                        raw,
                    )
                    vid, g29_owned_g1 = _reg_g1_vos_root_tok(vos_root, tok, already_g1)
                    state["g1_vos_ids"].append(vid)
                    state["g1_applied"] = bool(g29_owned_g1)

            # 2. Optional G28-A2 Self-KD fast fused Triton loss
            if enable_self_kd_fast_loss:
                from gb300_speedup_lab.walnut_h4k4_lab import g28_live_kd_loss_and_128m_causal_sm103 as g28a2_mod

                state["g28a2_kd_handle"] = g28a2_mod.install_g28a2(None, causal=False, self_kd=True)

            # 3. Opt B2: Causal `'A'`-block `% 128`-End-Padded FP8 Staircase + Block/Flat-Reg Causal Guards
            has_any_hybrid_block = False
            has_any_causal_block = False
            for sub in all_mods:
                if isinstance(sub, VOSHybridBlock):
                    has_any_hybrid_block = True
                if isinstance(sub, VOSHybridBlock) and bool(getattr(sub, "causal_temporal", False)):
                    has_any_causal_block = True
                    b_cls = VOSHybridBlock
                    brb = _MIXER_CLS_STATE["blk_cls_refs"].setdefault(b_cls, [0])
                    if brb[0] == 0:
                        for name, factory in _BLOCK_SHIM_FACTORIES.items():
                            key = (b_cls, name)
                            cur = b_cls.__dict__.get(name)
                            old = _MIXER_CLS_STATE["blk_shims"].get(key)
                            if old is not None and (cur is old or cur is _MIXER_CLS_STATE["blk_buried"].get(key)):
                                pass
                            elif old is not None and cur is old._g29_orig:
                                setattr(b_cls, name, old)
                            elif cur is not None:
                                shim = factory(cur, brb)
                                setattr(b_cls, name, shim)
                                _MIXER_CLS_STATE["blk_shims"][key] = shim
                            _MIXER_CLS_STATE["blk_buried"].pop(key, None)
                    brb[0] += 1
                    state["blk_classes_touched"].append(b_cls)
                    state["causal_blk_ids"].append(_register_causal_block_tok(sub, tok))

                    mx = getattr(sub, "mixer", None)
                    if isinstance(mx, FlashAttention3D) and hasattr(type(mx), "_run_sdpa"):
                        m_cls = FlashAttention3D
                        rb = _MIXER_CLS_STATE["cls_refs"].setdefault(m_cls, [0])
                        if rb[0] == 0:
                            cur_sd = m_cls.__dict__.get("_run_sdpa")
                            old_sd = _MIXER_CLS_STATE["sdpa_shims"].get(m_cls)
                            if old_sd is not None and (cur_sd is old_sd or cur_sd is _MIXER_CLS_STATE["sdpa_buried"].get(m_cls)):
                                pass
                            elif old_sd is not None and cur_sd is old_sd._g29_orig:
                                setattr(m_cls, "_run_sdpa", old_sd)
                            else:
                                new_sd = _make_g29_run_sdpa_shim(cur_sd, rb)
                                setattr(m_cls, "_run_sdpa", new_sd)
                                _MIXER_CLS_STATE["sdpa_shims"][m_cls] = new_sd
                            _MIXER_CLS_STATE["sdpa_buried"].pop(m_cls, None)

                            cur_fw = m_cls.__dict__.get("forward")
                            old_fw = _MIXER_CLS_STATE["fwd_shims"].get(m_cls)
                            if old_fw is not None and (cur_fw is old_fw or cur_fw is _MIXER_CLS_STATE["fwd_buried"].get(m_cls)):
                                pass
                            elif old_fw is not None and cur_fw is old_fw._g29_orig:
                                setattr(m_cls, "forward", old_fw)
                            else:
                                new_fw = _make_g29_fa3d_fwd_shim(cur_fw, rb)
                                setattr(m_cls, "forward", new_fw)
                                _MIXER_CLS_STATE["fwd_shims"][m_cls] = new_fw
                            _MIXER_CLS_STATE["fwd_buried"].pop(m_cls, None)

                            if hasattr(m_cls, "_forward_from_qkv"):
                                cur_fq = m_cls.__dict__.get("_forward_from_qkv")
                                old_fq = _MIXER_CLS_STATE["fqkv_shims"].get(m_cls)
                                if old_fq is not None and (cur_fq is old_fq or cur_fq is _MIXER_CLS_STATE["fqkv_buried"].get(m_cls)):
                                    pass
                                elif old_fq is not None and cur_fq is old_fq._g29_orig:
                                    setattr(m_cls, "_forward_from_qkv", old_fq)
                                elif cur_fq is not None:
                                    new_fq = _make_g29_fa3d_fqkv_shim(cur_fq, rb)
                                    setattr(m_cls, "_forward_from_qkv", new_fq)
                                    _MIXER_CLS_STATE["fqkv_shims"][m_cls] = new_fq
                                _MIXER_CLS_STATE["fqkv_buried"].pop(m_cls, None)
                        rb[0] += 1
                        state["mixer_classes_touched"].append(m_cls)
                        state["mixer_ids"].append(_register_mixer_pref(mx, sub, tok, bool(use_fp8_staircase)))

                        prev_b = sub.__dict__.get("_get_block_causal_mask")
                        if isinstance(prev_b, _G29BlockMaskShim) and prev_b.owned_by(sub):
                            shim_b = prev_b
                        else:
                            shim_b = _G29BlockMaskShim(sub, orig_fn=prev_b)
                            sub.__dict__["_get_block_causal_mask"] = shim_b
                        shim_b.refs += 1
                        shim_b.live = True
                        state["patched_blocks"].append((weakref.ref(sub), shim_b))

            # 4. Strict Causality Guard (`mfbank_causal_best`, `GDN2` `S_all[:, 0]`, `FastIC2` `1..t`)
            has_standalone_causal_target = (not has_any_hybrid_block) and any(
                (type(s).__name__ == "FrameChunkGatedDeltaNet2" and (not bool(getattr(s, "bidirectional", True))))
                or type(s).__name__ in ("DecoderIterCorr2Pass", "SelfBootstrappedMultiFrameBank")
                for s in all_mods
            )
            if enable_strict_causal_guard and (has_any_causal_block or has_standalone_causal_target):
                _acquire_causal_global_shims_locked()
                state["causal_global_acquired"] = True
                for sub in all_mods:
                    cls_nm = type(sub).__name__
                    if cls_nm == "SelfBootstrappedMultiFrameBank":
                        state["mfbank_ids"].append(_reg_mfbank_causal_tok(sub, tok))
                    elif cls_nm == "FrameChunkGatedDeltaNet2" and (not bool(getattr(sub, "bidirectional", True))):
                        state["causal_gdn2_ids"].append(_reg_weak_tok(_CAUSAL_GDN2_MODS, sub, tok, "_g29_causal_gdn2_owner_id"))
                    elif cls_nm == "DecoderIterCorr2Pass":
                        state["causal_ic2_ids"].append(_reg_weak_tok(_CAUSAL_IC2_MODS, sub, tok, "_g29_causal_ic2_owner_id"))
                        if "forward" in sub.__dict__:
                            cur_ic_f = sub.__dict__["forward"]
                            if isinstance(cur_ic_f, _G29CausalIC2InstShim) and cur_ic_f.owned_by(sub):
                                ic_sh = cur_ic_f
                            else:
                                ic_sh = _G29CausalIC2InstShim(sub, cur_ic_f)
                                sub.__dict__["forward"] = ic_sh
                            ic_sh.refs += 1
                            ic_sh.live = True
                            state["saved_ic2_inst"].append((weakref.ref(sub), ic_sh))

            # 5. Opt B3: `QM-K2` `cudagraphs=True` + Multi-GA `.grad` side-accumulator (supports ALL distinct `qm_refiner`s!)
            qm_owners: list[nn.Module] = []
            qm_refs: list[nn.Module] = []
            seen_qm_ids: set[int] = set()
            for m_cand in all_mods:
                qr = getattr(m_cand, "qm_refiner", None)
                if isinstance(qr, nn.Module):
                    qm_owners.append(m_cand)
                    if id(qr) not in seen_qm_ids:
                        seen_qm_ids.add(id(qr))
                        qm_refs.append(qr)

            if enable_qm_multiga_cudagraph and qm_refs:
                if compile_qm_if_needed:
                    from gb300_speedup_lab.walnut_h4k4_lab import alf_and_query_mask_dropin as g3_mod

                    for qo in qm_owners:
                        qr = getattr(qo, "qm_refiner", None)
                        if isinstance(qr, nn.Module) and getattr(qr, "_compiled_call_impl", None) is None and any(p.is_cuda for p in qr.parameters()):
                            g3_mod.compile_walnut_h4k4_g3_regions(qo, cudagraphs=True, fullgraph=True)
                ent_qm = _QM_CONTROLLERS.get(raw_id)
                if ent_qm is not None and ent_qm[0]() is raw:
                    ent_qm[2].add(tok)
                    state["qm_ctrl_attached"] = True
                else:
                    ctrl = _QMMultiGAGradController(qm_refs)
                    # Rollback must own the controller before the first hook
                    # registration, including a partially completed attach.
                    _QM_CONTROLLERS[raw_id] = (raw_ref, ctrl, {tok})
                    state["qm_ctrl_attached"] = True
                    ctrl.attach(
                        qm_refs,
                        owner_mods=qm_owners,
                        root_mod=(raw if all(raw is not qo for qo in qm_owners) else None),
                    )
                if optimizer is not None:
                    _QM_CONTROLLERS[raw_id][1].bind_optimizer(optimizer, tok)

            rep = {
                "hyena_tc_fft_btchw": state["hyena_patched"],
                "g1_seam_fusions": state["g1_applied"],
                "staircase_blocks": len(state["patched_blocks"]),
                "use_fp8_staircase": bool(use_fp8_staircase),
                "qm_multiga_cudagraph": state["qm_ctrl_attached"],
                "causal_mfbank_patched": len(state["mfbank_ids"]),
                "causal_gdn2_patched": len(state["causal_gdn2_ids"]),
                "causal_ic2_patched": len(state["causal_ic2_ids"]),
            }
            fin = weakref.finalize(raw, _enqueue_dead_student_tok, tok, raw_id)
            _LIVE_STUDENT_HANDLES[tok] = (_cleanup, fin)
            _STUDENT_INSTALL_STACK.setdefault(raw_id, []).append(tok)
            return G29InstallHandle(token=tok, report=rep)
        except BaseException:
            try:
                _cleanup()
            except BaseException:
                # Surface rollback failures and allow uninstall_g29_student
                # (or GC) to retry even though install returned no handle.
                fin = weakref.finalize(raw, _enqueue_dead_student_tok, tok, raw_id)
                _LIVE_STUDENT_HANDLES[tok] = (_cleanup, fin)
                _STUDENT_INSTALL_STACK.setdefault(raw_id, []).append(tok)
                raise
            raise


def uninstall_g29_student(model: nn.Module) -> bool:
    """Uninstall the most recent live `install_g29_student(model)` handle on `model`."""
    drain_g29_gc()
    raw = _unwrap_model(model)
    with _LOCK:
        stk = _STUDENT_INSTALL_STACK.get(id(raw))
        if not stk:
            return False
        tok = stk[-1]
        ent = _LIVE_STUDENT_HANDLES.get(tok)
        if ent is None:
            stk.pop()
            return False
        fn, fin = ent
    fn()
    with _LOCK:
        _LIVE_STUDENT_HANDLES.pop(tok, None)
        fin.detach()
    return True


# =============================================================================
# Section 4 (`Opt D`): `G29FastFlagshipV3TeacherV2` + `G29AsyncTeacherPrefetcher`
# =============================================================================

from gb300_speedup_lab.walnut_h4k4_lab import g28_flagship_v3_compat_fast_teacher_sm103 as _g28a1

_TEACHER_GMOE_SHIM_REFS: list[int] = [0]
_TEACHER_GMOE_SHIM_STATE: dict[str, Any] = {"shim": None, "buried": None}
_G29_TEACHER_GMOE_OWNERS: dict[int, weakref.ReferenceType[Any]] = {}


def _build_padded_route_meta_from_presorted(
    flat_idx: torch.Tensor,
    route: dict[str, torch.Tensor] | None,
    E: int,
    *,
    align: int = 128,
) -> Any:
    """Build `_PaddedRouteMeta` directly from `VideoGroupedMoE`'s pre-sorted `route_meta` (`0` `torch.argsort`, `0` host sync!)."""
    from gb300_speedup_lab.walnut_h4k4_lab import fp8_nvfp4_grouped_mm_sm103 as gmm

    if (
        route is None
        or (not flat_idx.is_cuda)
        or (not _HAS_TRITON)
        or ("sorted_tok" not in route)
        or ("sorted_slot" not in route)
        or ("inv" not in route)
        or ("offs" not in route)
    ):
        return gmm.build_padded_route_meta(flat_idx, E, align=align)

    S, K = flat_idx.shape
    R = S * K
    dev = flat_idx.device
    offs_in = route["offs"]
    if int(offs_in.numel()) < E:
        return gmm.build_padded_route_meta(flat_idx, E, align=align)

    src = route["sorted_tok"].to(torch.int32).contiguous()
    slot = route["sorted_slot"].to(torch.int32).contiguous()
    inv = route["inv"].to(torch.int32).contiguous()
    offs_raw = offs_in[:E].to(torch.int32).contiguous()
    if E > 1:
        prev_offs = torch.cat([torch.zeros((1,), device=dev, dtype=torch.int32), offs_raw[:-1]], dim=0)
        counts = (offs_raw - prev_offs).contiguous()
    elif E == 1:
        counts = offs_raw.clone()
    else:
        counts = torch.zeros((0,), device=dev, dtype=torch.int32)
    starts_raw = (offs_raw - counts).contiguous()

    if align > 1:
        counts_pad = (((counts + (align - 1)) // align) * align).to(torch.int32).contiguous()
        offs_pad = torch.cumsum(counts_pad, dim=0, dtype=torch.int32)
        starts_pad = (offs_pad - counts_pad).contiguous()
        R_pad_alloc = ((R + align * max(E, 1) + align - 1) // align) * align if R > 0 else 0
    else:
        counts_pad = counts
        offs_pad = offs_raw
        starts_pad = starts_raw
        R_pad_alloc = R

    shift_e1 = torch.zeros((E + 1,), device=dev, dtype=torch.int32)
    if E > 0:
        shift_e1[:E] = starts_pad - starts_raw

    tile_e = tile_r_raw = tile_valid = tile_local_t = None
    if align == 128 and R_pad_alloc > 0 and E > 0:
        P_max = R_pad_alloc // 128
        tile_e = torch.full((P_max,), -1, device=dev, dtype=torch.int32)
        tile_r_raw = torch.zeros((P_max,), device=dev, dtype=torch.int32)
        tile_valid = torch.zeros((P_max,), device=dev, dtype=torch.int32)
        tile_local_t = torch.zeros((P_max,), device=dev, dtype=torch.int32)
        with torch.cuda.device(dev):
            gmm._build_padded_tile_map_kernel[(E,)](
                starts_raw,
                counts,
                starts_pad,
                counts_pad,
                tile_e,
                tile_r_raw,
                tile_valid,
                tile_local_t,
                E,
                P_max,
                TILE_M=128,
                BLOCK_J=64,
                num_warps=2,
            )

    return gmm._PaddedRouteMeta(
        perm=src,
        src=src,
        slot=slot,
        inv=inv,
        counts=counts,
        offs_raw=offs_raw,
        starts_raw=starts_raw,
        counts_pad=counts_pad,
        offs_pad=offs_pad,
        starts_pad=starts_pad,
        shift_e1=shift_e1,
        tile_e=tile_e,
        tile_r_raw=tile_r_raw,
        tile_valid=tile_valid,
        tile_local_t=tile_local_t,
        R_raw=R,
        R_pad_alloc=R_pad_alloc,
        align=align,
    )


def _cache_producer(dev: torch.device) -> tuple[int, Any]:
    if dev.type != "cuda":
        return 0, None
    stream = torch.cuda.current_stream(dev)
    return int(stream.cuda_stream), stream.record_event()


def _wait_for_cache(tensors: tuple[torch.Tensor, ...], dev: torch.device, producer: tuple[int, Any]) -> bool:
    """Return False when capture requires fresh quantization on this stream."""
    if dev.type != "cuda":
        return True
    sid, ready = producer
    stream = torch.cuda.current_stream(dev)
    if int(stream.cuda_stream) == sid:
        return True
    if ready is None or _is_capturing(dev):
        return False
    stream.wait_event(ready)
    _maybe_record_stream(tensors, dev, sid)
    return True


class _G29TeacherMoECache:
    """Private per-teacher static MXFP8 cache for `RoutedExperts` (`w1, w2`) and `VideoGroupedMoE` (`proj, shared, merge`).

    Lives strictly on `G29FastFlagshipV3TeacherV2` (`0` tensor attributes on `nn.Module` children -> `100%` compatible
    with `G28FastFlagshipV3Teacher` transactional CUDAGraph snapshots!).
    """

    def __init__(self) -> None:
        # key -> (weight signature, tensors, (producer stream ID, readiness event))
        self._linear_2d: dict[int, tuple[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor], tuple[int, Any]]] = {}
        self._experts_3d: dict[int, tuple[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], tuple[int, Any]]] = {}

    @staticmethod
    def _weight_sig(w: torch.Tensor) -> tuple[Any, ...]:
        w_c = _clean_special_tensor(w)
        ptr = 0 if _is_fake_or_meta(w_c) else int(w_c.data_ptr())
        return (ptr, _safe_version(w), tuple(w.shape), tuple(w.stride()) if not _is_fake_or_meta(w) else (), w.dtype, _canonical_dev_key(w.device))

    def get_or_quant_linear_2d(self, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(w_q_t [K, pad32(N)], sw [pad128(N), pad4(K//32)])` for `2D [N, K]` weight."""
        from second_opt.vos.fp8_linear import _exec_mxfp8_quant_swizzled

        wid = id(w)
        sig = self._weight_sig(w)
        ent = self._linear_2d.get(wid)
        if ent is not None and ent[0] == sig and _wait_for_cache(ent[1], w.device, ent[2]):
            return ent[1]
        dev_ctx = torch.cuda.device(w.device) if w.is_cuda else contextlib.nullcontext()
        with dev_ctx, torch.inference_mode(False), torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
            w_mat = _clean_special_tensor(w.detach()).contiguous()
            q_row, s_row, _, _ = _exec_mxfp8_quant_swizzled(w_mat, False, True, False, round_fp32=True)
            wq_t = q_row.t()
            pair = (wq_t.clone() if wq_t.is_inference() else wq_t, s_row.clone() if s_row.is_inference() else s_row)
        if not _is_capturing(w.device) and sig[1] >= 0:
            self._linear_2d[wid] = (sig, pair, _cache_producer(w.device))
        return pair

    def get_or_quant_experts_3d(self, w1: torch.Tensor, w2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(w1_q_t [E, d_g, 2F], sw1, w2_q_t [E, F, d_g], sw2)` for `RoutedExperts`."""
        from gb300_speedup_lab.walnut_h4k4_lab import fp8_nvfp4_grouped_mm_sm103 as gmm

        key = id(w1) ^ (id(w2) << 1)
        sig = (self._weight_sig(w1), self._weight_sig(w2))
        ent = self._experts_3d.get(key)
        if ent is not None and ent[0] == sig and _wait_for_cache(ent[1], w1.device, ent[2]):
            return ent[1]
        dev_ctx = torch.cuda.device(w1.device) if w1.is_cuda else contextlib.nullcontext()
        with dev_ctx, torch.inference_mode(False), torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
            w1_c = _clean_special_tensor(w1.detach()).contiguous()
            w2_c = _clean_special_tensor(w2.detach()).contiguous()
            w1_row, sw1, _, _ = gmm._quantize_weights_mxfp8_3d(w1_c, need_row=True, need_col=False, round_fp32=True)
            w2_row, sw2, _, _ = gmm._quantize_weights_mxfp8_3d(w2_c, need_row=True, need_col=False, round_fp32=True)
            assert w1_row is not None and sw1 is not None and w2_row is not None and sw2 is not None
            quad = (w1_row.transpose(1, 2), sw1, w2_row.transpose(1, 2), sw2)
        if not _is_capturing(w1.device) and sig[0][1] >= 0 and sig[1][1] >= 0:
            self._experts_3d[key] = (sig, quad, _cache_producer(w1.device))
        return quad

    @property
    def num_entries(self) -> int:
        return len(self._linear_2d) + len(self._experts_3d)

    @property
    def nbytes(self) -> int:
        tot = 0
        seen: set[int] = set()
        for _, pair, _ in self._linear_2d.values():
            for t in pair:
                if id(t) not in seen and not _is_fake_or_meta(t):
                    seen.add(id(t))
                    tot += int(t.numel() * t.element_size())
        for _, quad, _ in self._experts_3d.values():
            for t in quad:
                if id(t) not in seen and not _is_fake_or_meta(t):
                    seen.add(id(t))
                    tot += int(t.numel() * t.element_size())
        return tot

    def collect_tensors(self) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for _, pair, _ in self._linear_2d.values():
            out.extend(pair)
        for _, quad, _ in self._experts_3d.values():
            out.extend(quad)
        return out

    def clear(self) -> None:
        self._linear_2d.clear()
        self._experts_3d.clear()


def _teacher_mxfp8_enabled(owner: Any) -> bool:
    return bool(owner.use_static_mxfp8) and not _g28a1._has_any_unversioned_dep(owner.model)


def _can_mxfp8_linear(mod: nn.Module, M: int) -> bool:
    if not bool(getattr(mod, "fp8_enabled", True)):
        return False
    cfg = getattr(mod, "fp8_cfg", None)
    min_dim = getattr(cfg, "effective_min_dim", getattr(cfg, "min_dim", 1))
    return (
        bool(getattr(cfg, "fp8_eval", True))
        and getattr(cfg, "recipe", getattr(cfg, "mode", "mxfp8")) == "mxfp8"
        and M >= int(getattr(cfg, "min_m", 1))
        and min(mod.weight.shape) >= int(getattr(mod, "effective_min_dim", min_dim))
    )


def _can_share_gmoe_x_quant(gm: nn.Module, M: int) -> bool:
    return all(_can_mxfp8_linear(mod, M) for mod in (gm.proj, gm.shared.fc1, gm.shared.fc2, gm.merge))


def _gmoe_has_observing_hooks(gm: Any) -> bool:
    return any(_mixer_has_observing_hooks(m) for m in (
        gm.proj, gm.shared, gm.shared.fc1, gm.shared.fc2, gm.experts, gm.merge,
    ))


def _exec_teacher_v2_gmoe_forward(
    orig: Any,
    self_gm: Any,
    x: torch.Tensor,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Eval-only static MXFP8 `RoutedExperts` + shared `1x` `x -> MXFP8` `proj + shared.fc1` fastpath for `G29FastFlagshipV3TeacherV2`."""
    owner_ref = _G29_TEACHER_GMOE_OWNERS.get(id(self_gm))
    active_owner = getattr(_TLS, "active_g29_teacher_v2", None)
    eff_dtype = (
        torch.get_autocast_dtype("cuda")
        if (x.is_cuda and torch.is_autocast_enabled("cuda") and x.dtype in (torch.float32, torch.float16, torch.bfloat16))
        else x.dtype
    )
    if (
        owner_ref is None
        or active_owner is None
        or owner_ref() is not active_owner
        or bool(self_gm.training)
        or torch.is_grad_enabled()
        or bool(kwargs.get("return_aux", False))
        or kwargs.get("aux_z_loss") is not None
        or args
        or (not x.is_cuda)
        or eff_dtype != torch.bfloat16
        or (not _device_is_sm103(x.device))
        or int(getattr(self_gm, "act", -1)) != 0
        or _gmoe_has_observing_hooks(self_gm)
        or not _teacher_mxfp8_enabled(active_owner)
    ):
        return orig(self_gm, x, *args, **kwargs)

    d_model = int(self_gm.d_model)
    d_g = int(self_gm.d_g)
    d_ff_exp = int(self_gm.expert_ffn)
    d_ff_sh = int(self_gm.shared_ffn)
    if (d_model % 128 != 0) or (d_g % 32 != 0) or (d_ff_exp % 32 != 0) or (d_ff_sh % 32 != 0):
        return orig(self_gm, x, *args, **kwargs)
    if getattr(self_gm.proj, "bias", None) is not None or getattr(self_gm.merge, "bias", None) is not None:
        return orig(self_gm, x, *args, **kwargs)
    if getattr(self_gm.shared.fc1, "bias", None) is not None or getattr(self_gm.shared.fc2, "bias", None) is not None:
        return orig(self_gm, x, *args, **kwargs)

    from second_opt.vos.fp8_linear import _exec_mxfp8_quant_swizzled, _mxfp8_scaled_mm_fast
    from second_opt.vos.gmoe import expert_ops as _gmoe_eo
    from second_opt.vos.gmoe.fused_router_sort import fused_grouped_topk_route
    from second_opt.vos.gmoe.routing import grouped_topk_route
    from gb300_speedup_lab.walnut_h4k4_lab import fp8_nvfp4_grouped_mm_sm103 as gmm

    _fused_swiglu_fn = getattr(_gmoe_eo, "fused_swiglu", None)

    moe_cache: _G29TeacherMoECache = active_owner._g29_moe_cache
    use_mxfp8_exp = bool(active_owner.use_static_mxfp8_experts) and gmm._has_scaled_grouped_mm_v2()

    orig_shape = x.shape
    if int(orig_shape[-1]) != d_model:
        return orig(self_gm, x, *args, **kwargs)
    x2 = _clean_special_tensor(x).reshape(-1, d_model).contiguous()
    M = int(x2.shape[0])
    if M == 0:
        return orig(self_gm, x, *args, **kwargs)
    use_shared_xq = bool(active_owner.use_shared_gmoe_x_quant) and _can_share_gmoe_x_quant(self_gm, M)

    if not use_shared_xq:
        # Below min_m the linears can fall back to F.linear with FP32 master
        # weights. Keep the original input and the teacher's BF16 compute dtype.
        with torch.amp.autocast(x.device.type, dtype=eff_dtype):
            if not use_mxfp8_exp:
                return orig(self_gm, x, *args, **kwargs)
            z_pre = self_gm.proj(x2)
            y_shared = self_gm.shared(x2)

    with torch.amp.autocast("cuda", enabled=False):
        if use_shared_xq:
            # 1x `x2 -> row-only MXFP8` shared across BOTH `self_gm.proj` AND `self_gm.shared.fc1`!
            x2 = x2.to(dtype=torch.bfloat16)
            x_q, sx, _, _ = _exec_mxfp8_quant_swizzled(x2, False, True, False)
            wp_qt, sw_p = moe_cache.get_or_quant_linear_2d(self_gm.proj.weight)
            wf1_qt, sw_f1 = moe_cache.get_or_quant_linear_2d(self_gm.shared.fc1.weight)
            wf2_qt, sw_f2 = moe_cache.get_or_quant_linear_2d(self_gm.shared.fc2.weight)
            n_proj = int(self_gm.proj.weight.shape[0])
            n_f1 = int(self_gm.shared.fc1.weight.shape[0])
            n_f2 = int(self_gm.shared.fc2.weight.shape[0])
            z_pre = _mxfp8_scaled_mm_fast(x_q, wp_qt, sx, sw_p, output_dtype=torch.bfloat16)[:M, :n_proj]
            h_sh = _mxfp8_scaled_mm_fast(x_q, wf1_qt, sx, sw_f1, output_dtype=torch.bfloat16)[:M, :n_f1]
            if _fused_swiglu_fn is not None:
                a_sh = _fused_swiglu_fn(h_sh)
            else:
                g_sh, u_sh = h_sh.chunk(2, dim=-1)
                a_sh = F.silu(g_sh) * u_sh
            a_sh_q, sa_sh, _, _ = _exec_mxfp8_quant_swizzled(a_sh, False, True, False)
            y_shared = _mxfp8_scaled_mm_fast(a_sh_q, wf2_qt, sa_sh, sw_f2, output_dtype=torch.bfloat16)[:M, :n_f2]
            _stat("teacher_v2_shared_x_quant_hits")

        from gb300_speedup_lab.walnut_h4k4_lab import g26_1024_gmoe_dau_swiglu_router_sm103 as _g26c

        route_meta: dict[str, torch.Tensor] | None = None
        rtr_kind = _g28a1._g28a_classify_router_logits(self_gm)
        can_use_g26c_rtr = (
            rtr_kind != "foreign"
            and bool(getattr(self_gm, "use_fused_router", True))
            and getattr(self_gm, "score", "") == "sigmoid"
            and float(getattr(self_gm, "aux_coef", 0.0)) == 0.0
            and (not bool(getattr(self_gm, "capture_router_telemetry", False)))
            and _g26c.router_shape_supported(int(getattr(self_gm, "experts_per_group", 0)), int(getattr(self_gm, "top_k", 0)))
        )
        if can_use_g26c_rtr:
            is_stabv1 = rtr_kind == "walnut_stabv1"
            use_pg_norm = bool(getattr(self_gm, "per_group_norm", False)) if is_stabv1 else False
            l_scale = float(getattr(self_gm, "router_logit_scale", 1.0)) if is_stabv1 else 1.0
            l_cap = float(getattr(self_gm, "router_logit_softcap", 0.0)) if is_stabv1 else 0.0
            z = _g26c._compute_inner_norm(self_gm, z_pre, use_per_group_norm=use_pg_norm)
            strict_fp32_rtr = bool(getattr(self_gm, "strict_fp32_router", False))
            if (not strict_fp32_rtr) and _g26c.router_gemm_supported(z, self_gm.router_w):
                rw_f32 = self_gm.router_w if self_gm.router_w.dtype == torch.float32 else self_gm.router_w.float()
                raw_logits = _g26c.g26_router_gemm_fwd_op(z, rw_f32)
            else:
                rin = z.float().view(M, int(self_gm.groups), d_g)
                raw_logits = torch.einsum("tgd,gnd->tgn", rin, self_gm.router_w.to(rin.dtype))
            r_out = _g26c.g26_fused_sigmoid_route(
                raw_logits,
                self_gm.top_k,
                bias=self_gm.route_bias,
                norm_topk=self_gm.norm_topk,
                logit_scale=l_scale,
                softcap=l_cap,
                routed_scale=float(self_gm.routed_scale),
                z_coef=0.0,
                z_center=0.0,
                with_stats=False,
                compute_sort=True,
            )
            flat_idx = r_out["flat_idx"]
            gate_eff = r_out["gate_eff"]
            route_meta = r_out
        else:
            z, logits = self_gm._router_logits(z_pre)
            _rtr_kwdefs = getattr(fused_grouped_topk_route, "__kwdefaults__", None) or {}
            _rtr_has_score = "score" in _rtr_kwdefs
            if self_gm._can_use_fused_router(logits) and (
                _rtr_has_score or getattr(self_gm, "score", "softmax") == "softmax"
            ):
                if _rtr_has_score and "compute_lse" in _rtr_kwdefs:
                    r_out = fused_grouped_topk_route(
                        logits,
                        self_gm.top_k,
                        bias=self_gm.route_bias,
                        norm_topk=self_gm.norm_topk,
                        aux_coef_base=0.0,
                        recalibrate_aux=self_gm.recalibrate_aux,
                        with_stats=False,
                        compute_sort=True,
                        score=self_gm.score,
                        compute_lse=False,
                    )
                elif _rtr_has_score:
                    r_out = fused_grouped_topk_route(
                        logits,
                        self_gm.top_k,
                        bias=self_gm.route_bias,
                        norm_topk=self_gm.norm_topk,
                        aux_coef_base=0.0,
                        recalibrate_aux=self_gm.recalibrate_aux,
                        with_stats=False,
                        compute_sort=True,
                        score=self_gm.score,
                    )
                else:
                    r_out = fused_grouped_topk_route(
                        logits,
                        self_gm.top_k,
                        bias=self_gm.route_bias,
                        norm_topk=self_gm.norm_topk,
                        aux_coef_base=0.0,
                        recalibrate_aux=self_gm.recalibrate_aux,
                        with_stats=False,
                        compute_sort=True,
                    )
                flat_idx = r_out["flat_idx"]
                gate = r_out["gate"]
                route_meta = r_out
            else:
                flat_idx, gate, _ = grouped_topk_route(
                    logits,
                    self_gm.top_k,
                    bias=self_gm.route_bias,
                    score=self_gm.score,
                    norm_topk=self_gm.norm_topk,
                )
            gate_eff = gate * self_gm.routed_scale if self_gm.routed_scale != 1.0 else gate
        stab_v2 = bool(getattr(self_gm, "stabilize_v2", False))
        scale_g = float(getattr(self_gm, "scale_g", 1.0))
        z_exp = z * (1.0 / scale_g) if (stab_v2 and scale_g != 1.0) else z
        x_exp = z_exp.view(M * int(self_gm.groups), d_g)

        if use_mxfp8_exp:
            E = int(self_gm.experts.num_experts)
            p_meta = _build_padded_route_meta_from_presorted(flat_idx, route_meta, E, align=128)
            w1_qt, sw1, w2_qt, sw2 = moe_cache.get_or_quant_experts_3d(self_gm.experts.w1, self_gm.experts.w2)
            xg_q, sxg, _, _ = gmm._gather_mxfp8_padded(x_exp, p_meta, need_row=True, need_col=False)
            assert xg_q is not None and sxg is not None
            h_pad = gmm._mxfp8_gmm_2d3d(xg_q, sxg, w1_qt, sw1, p_meta.offs_pad)
            a_q, sa = gmm._swiglu_mxfp8_padded(h_pad, p_meta)
            o_pad = gmm._mxfp8_gmm_2d3d(a_q, sa, w2_qt, sw2, p_meta.offs_pad)
            yg = gmm._combine_out(o_pad, p_meta, flat_idx, gate_eff, torch.bfloat16)
            _stat("teacher_v2_mxfp8_experts_hits")
        else:
            yg = self_gm.experts(x_exp, flat_idx, gate_eff, route=route_meta)

        yg_cap = float(getattr(self_gm, "yg_softcap_c", 0.0))
        if stab_v2 and yg_cap > 0.0:
            yg = _g28a1.g28a_yg_softcap(yg.view(M, int(self_gm.groups), d_g), yg_cap).view(M, d_model)
        else:
            yg = yg.view(M, d_model)

        if use_shared_xq:
            yg_q, syg, _, _ = _exec_mxfp8_quant_swizzled(yg, False, True, False)
            wm_qt, sw_m = moe_cache.get_or_quant_linear_2d(self_gm.merge.weight)
            n_merge = int(self_gm.merge.weight.shape[0])
            y_merged = _mxfp8_scaled_mm_fast(yg_q, wm_qt, syg, sw_m, output_dtype=torch.bfloat16)[:M, :n_merge]
        else:
            with torch.amp.autocast(x.device.type, dtype=eff_dtype):
                y_merged = self_gm.merge(yg)

        self_gm.last_aux_loss = None
        self_gm.last_z_loss = None
        return (y_merged + y_shared).view(orig_shape)


def _acquire_teacher_gmoe_shim_locked() -> None:
    if _TEACHER_GMOE_SHIM_REFS[0] > 0:
        _TEACHER_GMOE_SHIM_REFS[0] += 1
        return
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    cur = VideoGroupedMoE.forward
    old_shim = _TEACHER_GMOE_SHIM_STATE["shim"]
    old_buried = _TEACHER_GMOE_SHIM_STATE["buried"]
    if old_shim is not None and (cur is old_shim or cur is old_buried):
        shim = old_shim
    elif old_shim is not None and cur is old_shim.orig:
        shim = old_shim
        VideoGroupedMoE.forward = shim  # type: ignore[method-assign]
    elif _is_g29_fn_shim(cur):
        shim = cur
    else:
        shim = _make_g29_fn_shim("VideoGroupedMoE.forward", cur, _exec_teacher_v2_gmoe_forward, _TEACHER_GMOE_SHIM_REFS)
        VideoGroupedMoE.forward = shim  # type: ignore[method-assign]
    _set_shim_active(shim, True)
    _TEACHER_GMOE_SHIM_STATE["shim"] = shim
    _TEACHER_GMOE_SHIM_STATE["buried"] = None
    _TEACHER_GMOE_SHIM_REFS[0] = 1


def _release_teacher_gmoe_shim_locked() -> None:
    if _TEACHER_GMOE_SHIM_REFS[0] <= 0:
        return
    if _TEACHER_GMOE_SHIM_REFS[0] > 1:
        _TEACHER_GMOE_SHIM_REFS[0] -= 1
        return
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    shim = _TEACHER_GMOE_SHIM_STATE["shim"]
    if shim is not None:
        _set_shim_active(shim, False)
    _TEACHER_GMOE_SHIM_REFS[0] = 0
    if shim is not None:
        cur = VideoGroupedMoE.__dict__.get("forward")
        if cur is shim:
            VideoGroupedMoE.forward = shim.orig  # type: ignore[method-assign]
            _TEACHER_GMOE_SHIM_STATE["buried"] = None
        else:
            _TEACHER_GMOE_SHIM_STATE["buried"] = cur


_DEAD_TEACHER_GMOE_REFS: collections.deque[tuple[Any, list[int]]] = collections.deque()


def _drain_dead_teacher_gmoe_owners_locked() -> None:
    while _DEAD_TEACHER_GMOE_REFS:
        try:
            dead_ref, gids = _DEAD_TEACHER_GMOE_REFS.popleft()
        except IndexError:
            break
        for gid in gids:
            cur = _G29_TEACHER_GMOE_OWNERS.get(gid)
            if cur is dead_ref or (cur is not None and cur() is None):
                _G29_TEACHER_GMOE_OWNERS.pop(gid, None)


_INTERNAL_STASH_PREFIXES = _g28a1._INTERNAL_STASH_PREFIXES + ("_gluon_", "_orig_w13_")
_PRIM_ATOM_TYPES = (bool, int, float, str, bytes, type(None), torch.dtype, torch.device)


def _encode_fast_immutable_val(v: Any, _depth: int = 0) -> tuple[bool, Any]:
    if _depth > 3:
        return False, None
    if isinstance(v, _PRIM_ATOM_TYPES):
        if type(v) is float and math.isnan(v):
            return True, (float, "NaN")
        return True, (type(v), v)
    if type(v) in (tuple, torch.Size):
        enc_items: list[Any] = []
        for elem in v:
            ok_e, ev = _encode_fast_immutable_val(elem, _depth + 1)
            if not ok_e:
                return False, None
            enc_items.append(ev)
        return True, (type(v), tuple(enc_items))
    if dataclasses.is_dataclass(v) and (not isinstance(v, type)):
        dc_items: list[tuple[str, Any]] = []
        for f in dataclasses.fields(v):
            ok_f, fv = _encode_fast_immutable_val(getattr(v, f.name), _depth + 1)
            if not ok_f:
                return False, None
            dc_items.append((f.name, fv))
        return True, (type(v), tuple(dc_items))
    return False, None


def _hook_signature(obj: Any, prefix: str = "_") -> tuple[Any, ...]:
    # A callback can be replaced without changing its registration key.
    return tuple(
        tuple((key, id(fn)) for key, fn in getattr(obj, prefix + suffix, {}).items())
        for suffix in ("forward_pre_hooks", "forward_hooks", "forward_pre_hooks_with_kwargs",
                       "forward_hooks_with_kwargs", "forward_hooks_always_called")
    )


def _fast_primitive_dict_digest(raw_model: nn.Module) -> tuple[bool, tuple[Any, ...]]:
    """Return `(True, flat_sig)` iff every module `__dict__` value + hook/training state is fast-encodable (`#3267 P1-C5`).

    Never skips primitive config flags in `_INTERNAL_STASH_PREFIXES` (such as `_s15_fp8_sdpa_enabled`), and includes
    every submodule's `.training` bool, local hook key tuples, and global `nn.Module` hook key tuples!
    """
    glob_hooks = _hook_signature(nn.modules.module, "_global_")
    mod_sigs: list[tuple[Any, ...]] = []
    for sub in _walk_unique_modules(raw_model):
        items: list[tuple[str, Any]] = []
        for k, v in sub.__dict__.items():
            if k in _g28a1._MODULE_INTERNAL_DICT_KEYS or k in _g28a1._LAZY_DERIVED_CACHE_ATTRS:
                continue
            # Wave-13 and Gluon store dispatch flags beside patch metadata.
            # Encode flags such as _w13_mxfp8_enabled before handling stashes.
            ok_v, enc_v = _encode_fast_immutable_val(v)
            if ok_v:
                items.append((k, enc_v))
            elif k.startswith(_INTERNAL_STASH_PREFIXES):
                # Non-primitive internal G25/G26/G27/G28/Dynamo hook/cache stashes: track container/object identity
                # while rejecting untracked raw Tensor stashes outside `_LAZY_DERIVED_CACHE_ATTRS`.
                if not isinstance(v, torch.Tensor):
                    items.append((k, ("internal_ref", type(v), id(v))))
                else:
                    return False, ()
            elif isinstance(v, nn.Module) or callable(v) or isinstance(v, weakref.ReferenceType):
                items.append((k, ("ref", id(v))))
            else:
                return False, ()
        items.sort(key=lambda kv: kv[0])
        hook_meta = (bool(sub.training), _hook_signature(sub))
        mod_sigs.append((id(sub), hook_meta, tuple(items)))
    return True, (glob_hooks, tuple(mod_sigs))


class G29FastFlagshipV3TeacherV2(_g28a1.G28FastFlagshipV3Teacher):
    """Wave G29 Frozen `400M Flagship v3` Teacher v2 (`Opt D`)."""

    def __init__(
        self,
        model: nn.Module,
        *,
        use_static_mxfp8: bool = True,
        use_static_mxfp8_experts: bool = True,
        use_shared_gmoe_x_quant: bool = True,
        enable_hyena_tc_fft_eval: bool = True,
        fp8_sdpa_eval: bool = False,
        use_compile: bool = True,
        use_cudagraph: bool = False,
        capture_feat_tap: bool = False,
        use_inference_mode: bool = True,
        max_cudagraph_shapes: int = 4,
        cfg: Any = None,
        meta: dict[str, Any] | None = None,
        _owned_compat_handle: Any = None,
    ) -> None:
        self.use_static_mxfp8_experts = bool(use_static_mxfp8 and use_static_mxfp8_experts)
        self.use_shared_gmoe_x_quant = bool(use_static_mxfp8 and use_shared_gmoe_x_quant)
        self.enable_hyena_tc_fft_eval = bool(enable_hyena_tc_fft_eval)
        self._g29_moe_cache = _G29TeacherMoECache()
        self._g29_owned_gmoe_ids: list[int] = []
        self._g29_fast_sig_pair: tuple[tuple[Any, ...], tuple[Any, ...]] | None = None
        self._g29_owned_compat_handle: Any = _owned_compat_handle

        try:
            super().__init__(
                model,
                use_static_mxfp8=use_static_mxfp8,
                fp8_sdpa_eval=fp8_sdpa_eval,
                use_compile=use_compile,
                use_cudagraph=use_cudagraph,
                capture_feat_tap=capture_feat_tap,
                use_inference_mode=use_inference_mode,
                max_cudagraph_shapes=max_cudagraph_shapes,
                cfg=cfg,
                meta=meta,
            )
            if (self.use_static_mxfp8_experts or self.use_shared_gmoe_x_quant) and self.model is not None:
                from second_opt.vos.gmoe.layers import VideoGroupedMoE

                gmoes = [sub for sub in _walk_unique_modules(self.model) if isinstance(sub, VideoGroupedMoE)]
                if gmoes:
                    gids_copy = [id(gm) for gm in gmoes]

                    def _on_teacher_gc(dead_r: Any, _gids: list[int] = gids_copy) -> None:
                        _DEAD_TEACHER_GMOE_REFS.append((dead_r, _gids))

                    with _LOCK:
                        _drain_dead_teacher_gmoe_owners_locked()
                        self_ref = weakref.ref(self, _on_teacher_gc)
                        for gm in gmoes:
                            gid = id(gm)
                            _G29_TEACHER_GMOE_OWNERS[gid] = self_ref
                            self._g29_owned_gmoe_ids.append(gid)
                    if _teacher_mxfp8_enabled(self) and any(p.is_cuda for p in self.model.parameters()):
                        self._prepopulate_g29_moe_cache(gmoes)
            self._last_dep_sig = self._dependency_signature()
        except BaseException:
            self._teardown_g29_extras()
            raise

    def _prepopulate_g29_moe_cache(self, gmoes: list[Any]) -> None:
        valid_dts = (torch.bfloat16, torch.float16, torch.float32)
        for gm in gmoes:
            w_p = getattr(getattr(gm, "proj", None), "weight", None)
            if not (isinstance(w_p, torch.Tensor) and w_p.is_cuda and w_p.dtype in valid_dts):
                continue
            dev = w_p.device
            if not _device_is_sm103(dev):
                continue
            d_model = int(getattr(gm, "d_model", 0))
            d_g = int(getattr(gm, "d_g", 0))
            d_ff_exp = int(getattr(gm, "expert_ffn", 0))
            d_ff_sh = int(getattr(gm, "shared_ffn", 0))
            if (d_model % 128 != 0) or (d_g % 32 != 0) or (d_ff_exp % 32 != 0) or (d_ff_sh % 32 != 0):
                continue
            with torch.cuda.device(dev):
                if self.use_shared_gmoe_x_quant:
                    self._g29_moe_cache.get_or_quant_linear_2d(gm.proj.weight)
                    self._g29_moe_cache.get_or_quant_linear_2d(gm.shared.fc1.weight)
                    self._g29_moe_cache.get_or_quant_linear_2d(gm.shared.fc2.weight)
                    self._g29_moe_cache.get_or_quant_linear_2d(gm.merge.weight)
                if self.use_static_mxfp8_experts and gm.experts.w1.dtype in valid_dts and gm.experts.w2.dtype in valid_dts:
                    self._g29_moe_cache.get_or_quant_experts_3d(gm.experts.w1, gm.experts.w2)

    @property
    def static_mxfp8_cache_bytes(self) -> int:
        return int(super().static_mxfp8_cache_bytes) + int(self._g29_moe_cache.nbytes)

    @property
    def static_mxfp8_experts_cache_bytes(self) -> int:
        return int(self._g29_moe_cache.nbytes)

    def _collect_pinned_graph_deps(self) -> tuple[Any, ...]:
        base = super()._collect_pinned_graph_deps()
        eval_side_t: list[torch.Tensor] = []
        if self.model is not None:
            owned_kf_ids: set[int] = set()
            for sub in _walk_unique_modules(self.model):
                efc = getattr(sub, "_eval_filter_cache", None)
                if isinstance(efc, dict):
                    for val in efc.values():
                        if isinstance(val, tuple) and len(val) >= 1 and isinstance(val[0], torch.Tensor):
                            owned_kf_ids.add(id(val[0]))
            if owned_kf_ids:
                with _LOCK:
                    _drain_dead_eval_kf_locked()
                    for kid in owned_kf_ids:
                        ent = _EVAL_KF_TC_SIDE.get(kid)
                        if ent is not None and ent[0]() is not None:
                            eval_side_t.append(ent[4])
                            eval_side_t.append(ent[5])
        return (*base, *self._g29_moe_cache.collect_tensors(), *eval_side_t)

    def _g29_self_flags_tuple(self) -> tuple[bool, bool, bool]:
        return (
            bool(getattr(self, "use_static_mxfp8_experts", False)),
            bool(getattr(self, "use_shared_gmoe_x_quant", False)),
            bool(getattr(self, "enable_hyena_tc_fft_eval", False)),
        )

    def _quick_param_buf_prim_sig(self) -> tuple[bool, tuple[Any, ...]]:
        if self.model is None:
            return False, ()
        ok_cfg, cfg_enc = _encode_fast_immutable_val(self.cfg)
        if not ok_cfg:
            return False, ()
        ok_prim, prim_sig = _fast_primitive_dict_digest(self.model)
        if not ok_prim:
            return False, ()
        self_flags = (
            bool(self.use_static_mxfp8),
            *self._g29_self_flags_tuple(),
            bool(self.fp8_sdpa_eval),
            bool(self.capture_feat_tap),
            bool(self.use_inference_mode),
            cfg_enc,
        )
        p_sig = tuple(
            (
                id(p),
                0 if _is_fake_or_meta(p) else int(p.data_ptr()),
                _safe_version(p),
                tuple(p.shape),
                tuple(p.stride()) if not _is_fake_or_meta(p) else (),
                p.dtype,
                _canonical_dev_key(p.device),
                bool(p.is_neg()),
                bool(p.is_conj()),
            )
            for p in self.model.parameters()
        )
        if any(ent[2] < 0 for ent in p_sig):
            return False, ()
        b_sig = tuple(
            (
                nm,
                id(b),
                0 if _is_fake_or_meta(b) else int(b.data_ptr()),
                _safe_version(b),
                tuple(b.shape),
                tuple(b.stride()) if not _is_fake_or_meta(b) else (),
                b.dtype,
                _canonical_dev_key(b.device),
            )
            for nm, b in self.model.named_buffers()
            if isinstance(b, torch.Tensor)
        )
        if any(ent[3] < 0 for ent in b_sig):
            return False, ()
        return True, (p_sig, b_sig, prim_sig, self_flags)

    def _ensure_all_submodules_eval(self) -> None:
        """Enforce recursive `.eval()` if any nested child submodule was flipped to `.train()` (`#3264 P2-7`)."""
        if self.model is not None and any(bool(sub.training) for sub in _walk_unique_modules(self.model)):
            self.model.eval()
            self._g29_fast_sig_pair = None

    def _dependency_signature(self) -> tuple[Any, ...]:
        pair = getattr(self, "_g29_fast_sig_pair", None)
        if pair is not None and getattr(self, "_cudagraphs", None):
            ok_q, q_sig = self._quick_param_buf_prim_sig()
            if ok_q and q_sig == pair[0]:
                _stat("teacher_v2_fast_depsig_hits")
                return pair[1]
        # `#3267 P1-C5`: Always include G29 execution flags & nested `.training` states in authoritative `full_sig`
        # while preserving `G28`'s 3-tuple `(p_sig, b_sig, cfg_sig)` contract for `_dep_sig_preserves_graph_addresses`!
        hook_meta = tuple(
            (id(sub), bool(sub.training), _hook_signature(sub))
            for sub in _walk_unique_modules(self.model)
        ) if self.model is not None else ()
        glob_hooks = _hook_signature(nn.modules.module, "_global_")
        sup_sig = super()._dependency_signature()
        if isinstance(sup_sig, tuple) and len(sup_sig) == 3:
            full_sig: tuple[Any, ...] = (sup_sig[0], sup_sig[1], (sup_sig[2], self._g29_self_flags_tuple(), hook_meta, glob_hooks))
        else:
            full_sig = (sup_sig, self._g29_self_flags_tuple(), hook_meta, glob_hooks)
        ok_q, q_sig = self._quick_param_buf_prim_sig()
        self._g29_fast_sig_pair = (q_sig, full_sig) if ok_q else None
        return full_sig

    def _run_core(self, *args: Any, **kwargs: Any) -> Any:
        # Hook identity cannot describe mutable closures, callable objects or
        # side effects. Keep these calls out of both capture and replay.
        with self._exec_lock:
            has_ext_hooks = False
            if self.use_cudagraph and self.model is not None:
                if getattr(nn.modules.module, "_global_forward_pre_hooks", None) or getattr(
                    nn.modules.module, "_global_forward_hooks", None
                ):
                    has_ext_hooks = True
                else:
                    with self._without_teacher_owned_hooks():
                        for sub in _walk_unique_modules(self.model):
                            for h_dict in (getattr(sub, "_forward_pre_hooks", None), getattr(sub, "_forward_hooks", None)):
                                if h_dict:
                                    for h_fn in h_dict.values():
                                        if not (
                                            hasattr(h_fn, "_g28a_observer")
                                            or (getattr(h_fn, "__module__", "") or "").startswith("torch._dynamo")
                                            or (
                                                getattr(h_fn, "__module__", "") == "second_opt.vos.pre_mem_vis"
                                                and getattr(h_fn, "__name__", "") == "vis_pre_model_output_hook"
                                            )
                                        ):
                                            has_ext_hooks = True
                                            break
                            if has_ext_hooks:
                                break
            if has_ext_hooks:
                self.use_cudagraph = False
                try:
                    return super()._run_core(*args, **kwargs)
                finally:
                    self.use_cudagraph = True
            return super()._run_core(*args, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        self._ensure_all_submodules_eval()
        return super().forward(*args, **kwargs)

    def forward_teacher(
        self,
        frames: torch.Tensor,
        prompt_in: torch.Tensor | None = None,
        *,
        prompt_mask: torch.Tensor | None = None,
        valid_objects: torch.Tensor | None = None,
        amp_ctx_factory: Any = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
        if (prompt_in is None) == (prompt_mask is None):
            raise TypeError("forward_teacher requires exactly one of prompt_in or prompt_mask")
        self._ensure_all_submodules_eval()
        return super().forward_teacher(
            frames,
            prompt_in if prompt_in is not None else prompt_mask,
            valid_objects=valid_objects,
            amp_ctx_factory=amp_ctx_factory,
        )

    def invalidate_caches(
        self,
        *,
        refresh_shadows: bool = True,
        clear_cudagraphs: bool = True,
        force_rope: bool = False,
        _check_owner: bool = True,
    ) -> dict[str, int]:
        """Preserve full `G28FastFlagshipV3Teacher.invalidate_caches` signature & return contract (`#3262 P1-5`)."""
        with self._exec_lock:
            if _check_owner:
                self._require_active_owner("invalidate_caches on")
            n_g29_moe = 0
            if hasattr(self, "_g29_moe_cache"):
                n_g29_moe = self._g29_moe_cache.num_entries
                self._g29_moe_cache.clear()
            self._g29_fast_sig_pair = None
            rep = super().invalidate_caches(
                refresh_shadows=refresh_shadows,
                clear_cudagraphs=clear_cudagraphs,
                force_rope=force_rope,
                _check_owner=False,
            )
            if (
                refresh_shadows
                and _teacher_mxfp8_enabled(self)
                and hasattr(self, "_g29_moe_cache")
                and self.model is not None
                and (self.use_static_mxfp8_experts or self.use_shared_gmoe_x_quant)
            ):
                from second_opt.vos.gmoe.layers import VideoGroupedMoE

                gmoes = [sub for sub in _walk_unique_modules(self.model) if isinstance(sub, VideoGroupedMoE)]
                if gmoes and any(p.is_cuda for p in self.model.parameters()):
                    self._prepopulate_g29_moe_cache(gmoes)
            out_rep = dict(rep) if isinstance(rep, dict) else {}
            out_rep["cleared_mxfp8"] = int(out_rep.get("cleared_mxfp8", 0)) + int(n_g29_moe)
            out_rep["cleared_g29_moe"] = int(n_g29_moe)
            self._last_dep_sig = self._dependency_signature()
            return out_rep

    def _exec_eager_or_compiled(
        self,
        t_frames: torch.Tensor,
        t_prompt: torch.Tensor,
        valid_objects: torch.Tensor | None,
        want_tap: bool,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
        """Exception-safe transactional acquisition of scoped teacher shims (`#3262 P2-10`, `#3264 P1-12`)."""
        self._ensure_all_submodules_eval()
        with contextlib.ExitStack() as stack:
            prev_t = getattr(_TLS, "active_g29_teacher_v2", None)
            _TLS.active_g29_teacher_v2 = self
            stack.callback(setattr, _TLS, "active_g29_teacher_v2", prev_t)

            if self.enable_hyena_tc_fft_eval and t_frames.is_cuda:
                patch_g29_hyena_tc_fft_btchw(_teacher_scoped=True)
                stack.callback(lambda: unpatch_g29_hyena_tc_fft_btchw(_teacher_scoped=True))

            if self._g29_owned_gmoe_ids and t_frames.is_cuda:
                with _LOCK:
                    _drain_dead_teacher_gmoe_owners_locked()
                    _acquire_teacher_gmoe_shim_locked()

                def _rel_gmoe() -> None:
                    with _LOCK:
                        _release_teacher_gmoe_shim_locked()

                stack.callback(_rel_gmoe)

            return super()._exec_eager_or_compiled(t_frames, t_prompt, valid_objects, want_tap)

    def forward_teacher_batched(
        self,
        frames_seq: list[torch.Tensor] | tuple[torch.Tensor, ...],
        prompts_seq: list[torch.Tensor] | tuple[torch.Tensor, ...],
        *,
        valid_objects_seq: list[torch.Tensor | None] | tuple[torch.Tensor | None, ...] | None = None,
    ) -> list[tuple[dict[str, torch.Tensor], torch.Tensor | None]]:
        """Execute `ga` microbatches in ONE single `B = sum(mbs_i)` teacher CUDAGraph replay (`#3264 P2-5` validated)."""
        if len(frames_seq) != len(prompts_seq):
            raise ValueError(f"frames_seq ({len(frames_seq)}) and prompts_seq ({len(prompts_seq)}) lengths differ")
        if valid_objects_seq is not None and len(valid_objects_seq) != len(frames_seq):
            raise ValueError(
                f"valid_objects_seq ({len(valid_objects_seq)}) and frames_seq ({len(frames_seq)}) lengths differ"
            )
        if not frames_seq:
            return []
        temporal_length = None
        for idx_mb, (fr_i, pr_i) in enumerate(zip(frames_seq, prompts_seq)):
            if fr_i.ndim < 1 or pr_i.ndim < 1 or int(fr_i.shape[0]) != int(pr_i.shape[0]):
                raise ValueError(
                    f"Microbatch {idx_mb} batch-size mismatch: frames {tuple(fr_i.shape)} vs prompt {tuple(pr_i.shape)}"
                )
            if fr_i.ndim < 2:
                raise ValueError(f"Microbatch {idx_mb} frames must have batch and temporal dimensions")
            if temporal_length is None:
                temporal_length = int(fr_i.shape[1])
            elif int(fr_i.shape[1]) != temporal_length:
                raise ValueError(f"Microbatch {idx_mb} temporal length mismatch: expected T={temporal_length}, got {fr_i.shape[1]}")
            if valid_objects_seq is not None and valid_objects_seq[idx_mb] is not None:
                vo_t = valid_objects_seq[idx_mb]
                assert vo_t is not None
                if vo_t.ndim < 1 or int(vo_t.shape[0]) != int(fr_i.shape[0]):
                    raise ValueError(
                        f"Microbatch {idx_mb} valid_objects batch-size mismatch: {tuple(vo_t.shape)} vs {int(fr_i.shape[0])}"
                    )
        if len(frames_seq) == 1:
            vo0 = valid_objects_seq[0] if valid_objects_seq is not None else None
            return [self.forward_teacher(frames_seq[0], prompts_seq[0], valid_objects=vo0)]

        splits = [int(f.shape[0]) for f in frames_seq]
        fr_cat = torch.cat(list(frames_seq), dim=0)
        pr_cat = torch.cat(list(prompts_seq), dim=0)
        vo_cat = None
        if valid_objects_seq is not None and all(v is not None for v in valid_objects_seq):
            vo_cat = torch.cat([v for v in valid_objects_seq if v is not None], dim=0)
        elif valid_objects_seq is not None and any(v is not None for v in valid_objects_seq):
            return [
                self.forward_teacher(frames_seq[i], prompts_seq[i], valid_objects=valid_objects_seq[i])
                for i in range(len(frames_seq))
            ]

        out_cat, feat_cat = self.forward_teacher(fr_cat, pr_cat, valid_objects=vo_cat)

        def _split(value: Any) -> Any:
            if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == fr_cat.shape[0]:
                return torch.split(value, splits, dim=0)
            if (
                fr_cat.ndim >= 2 and int(fr_cat.shape[1]) > 1
                and isinstance(value, torch.Tensor) and value.ndim >= 2
                and int(value.shape[0]) == int(fr_cat.shape[0]) * int(fr_cat.shape[1])
            ):
                return torch.split(value, [s * int(fr_cat.shape[1]) for s in splits], dim=0)
            return [value] * len(splits)

        outputs = {key: _split(value) for key, value in out_cat.items()}
        feats = _split(feat_cat)
        return [({key: parts[i] for key, parts in outputs.items()}, feats[i]) for i in range(len(splits))]

    def _teardown_g29_extras(self) -> None:
        if hasattr(self, "_g29_moe_cache"):
            self._g29_moe_cache.clear()
        self._g29_fast_sig_pair = None
        with _LOCK:
            _drain_dead_teacher_gmoe_owners_locked()
            while getattr(self, "_g29_owned_gmoe_ids", None):
                gid = self._g29_owned_gmoe_ids.pop()
                cur = _G29_TEACHER_GMOE_OWNERS.get(gid)
                if cur is not None and (cur() is None or cur() is self):
                    _G29_TEACHER_GMOE_OWNERS.pop(gid, None)
        ch = getattr(self, "_g29_owned_compat_handle", None)
        self._g29_owned_compat_handle = None
        if ch is not None and callable(getattr(ch, "uninstall", None)):
            with contextlib.suppress(Exception):
                ch.uninstall()

    def close(self) -> None:
        with self._exec_lock:
            self._teardown_g29_extras()
            super().close()

    def __deepcopy__(self, memo: dict[int, Any]) -> "G29FastFlagshipV3TeacherV2":
        with self._exec_lock:
            raw_src = self._require_active_owner("deepcopy")
            with self._without_teacher_owned_hooks(), torch.inference_mode(False):
                raw_clone = copy.deepcopy(raw_src)
            with torch.inference_mode(False), torch.no_grad():
                _g28a1._promote_inference_params_and_buffers_inplace(raw_clone)
            new_t = G29FastFlagshipV3TeacherV2(
                raw_clone,
                use_static_mxfp8=self.use_static_mxfp8,
                use_static_mxfp8_experts=self.use_static_mxfp8_experts,
                use_shared_gmoe_x_quant=self.use_shared_gmoe_x_quant,
                enable_hyena_tc_fft_eval=self.enable_hyena_tc_fft_eval,
                fp8_sdpa_eval=self.fp8_sdpa_eval,
                use_compile=self.use_compile,
                use_cudagraph=self.use_cudagraph,
                capture_feat_tap=self.capture_feat_tap,
                use_inference_mode=self.use_inference_mode,
                max_cudagraph_shapes=self.max_cudagraph_shapes,
                cfg=copy.deepcopy(self.cfg, memo),
                meta=copy.deepcopy(self.meta, memo),
            )
            memo[id(self)] = new_t
            return new_t

    def __reduce_ex__(self, protocol: int) -> Any:
        _ = protocol
        with self._exec_lock:
            raw_src = self._require_active_owner("pickle")
            with self._without_teacher_owned_hooks(), torch.inference_mode(False):
                raw_clean = copy.deepcopy(raw_src)
        kw = {
            "use_static_mxfp8": self.use_static_mxfp8,
            "use_static_mxfp8_experts": self.use_static_mxfp8_experts,
            "use_shared_gmoe_x_quant": self.use_shared_gmoe_x_quant,
            "enable_hyena_tc_fft_eval": self.enable_hyena_tc_fft_eval,
            "fp8_sdpa_eval": self.fp8_sdpa_eval,
            "use_compile": self.use_compile,
            "use_cudagraph": self.use_cudagraph,
            "capture_feat_tap": self.capture_feat_tap,
            "use_inference_mode": self.use_inference_mode,
            "max_cudagraph_shapes": self.max_cudagraph_shapes,
            "cfg": self.cfg,
            "meta": self.meta,
        }
        return (_unpickle_g29_fast_teacher_v2, (raw_clean, kw))

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        *,
        device: torch.device | str = "cuda",
        teacher_which: str = "ema",
        use_static_mxfp8: bool = True,
        use_static_mxfp8_experts: bool = True,
        use_shared_gmoe_x_quant: bool = True,
        enable_hyena_tc_fft_eval: bool = True,
        fp8_sdpa_eval: bool = False,
        use_compile: bool = True,
        use_cudagraph: bool = False,
        capture_feat_tap: bool = False,
        use_inference_mode: bool = True,
        max_cudagraph_shapes: int = 4,
        cfg: Any = None,
    ) -> "G29FastFlagshipV3TeacherV2":
        return build_g29_fast_fv3_teacher_v2(
            ckpt_path,
            device=device,
            teacher_which=teacher_which,
            use_static_mxfp8=use_static_mxfp8,
            use_static_mxfp8_experts=use_static_mxfp8_experts,
            use_shared_gmoe_x_quant=use_shared_gmoe_x_quant,
            enable_hyena_tc_fft_eval=enable_hyena_tc_fft_eval,
            fp8_sdpa_eval=fp8_sdpa_eval,
            use_compile=use_compile,
            use_cudagraph=use_cudagraph,
            capture_feat_tap=capture_feat_tap,
            use_inference_mode=use_inference_mode,
            max_cudagraph_shapes=max_cudagraph_shapes,
            cfg=cfg,
        )


def _unpickle_g29_fast_teacher_v2(raw_model: nn.Module, kw: dict[str, Any]) -> G29FastFlagshipV3TeacherV2:
    return G29FastFlagshipV3TeacherV2(raw_model, **kw)


def build_g29_fast_fv3_teacher_v2(
    model_or_ckpt: nn.Module | str | Path,
    *,
    device: torch.device | str | None = None,
    teacher_which: str = "ema",
    use_static_mxfp8: bool = True,
    use_static_mxfp8_experts: bool = True,
    use_shared_gmoe_x_quant: bool = True,
    enable_hyena_tc_fft_eval: bool = True,
    fp8_sdpa_eval: bool = False,
    use_compile: bool = True,
    use_cudagraph: bool = False,
    capture_feat_tap: bool = False,
    use_inference_mode: bool = True,
    max_cudagraph_shapes: int = 4,
    cfg: Any = None,
) -> G29FastFlagshipV3TeacherV2:
    if isinstance(model_or_ckpt, nn.Module):
        m = model_or_ckpt.to(torch.device(device)) if device is not None else model_or_ckpt
        return G29FastFlagshipV3TeacherV2(
            m,
            use_static_mxfp8=use_static_mxfp8,
            use_static_mxfp8_experts=use_static_mxfp8_experts,
            use_shared_gmoe_x_quant=use_shared_gmoe_x_quant,
            enable_hyena_tc_fft_eval=enable_hyena_tc_fft_eval,
            fp8_sdpa_eval=fp8_sdpa_eval,
            use_compile=use_compile,
            use_cudagraph=use_cudagraph,
            capture_feat_tap=capture_feat_tap,
            use_inference_mode=use_inference_mode,
            max_cudagraph_shapes=max_cudagraph_shapes,
            cfg=cfg,
        )

    compat_h = _g28a1.install_g28a_flagship_v3_compat()
    try:
        from second_opt.vos.self_kd import SelfKDConfig, load_self_kd_teacher

        eff_cfg = cfg if cfg is not None else SelfKDConfig(
            weight=1.0,
            teacher_ckpt=str(model_or_ckpt),
            teacher_which=teacher_which,
            teacher_dtype="bf16",
            feat_weight=(1.0 if capture_feat_tap else 0.0),
        )
        eff_dev = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        th = load_self_kd_teacher(eff_cfg, device=eff_dev)
        assert th.model is not None
        t_mod = th.model
        t_meta = dict(th.meta)
        th.close()
        return G29FastFlagshipV3TeacherV2(
            t_mod,
            use_static_mxfp8=use_static_mxfp8,
            use_static_mxfp8_experts=use_static_mxfp8_experts,
            use_shared_gmoe_x_quant=use_shared_gmoe_x_quant,
            enable_hyena_tc_fft_eval=enable_hyena_tc_fft_eval,
            fp8_sdpa_eval=fp8_sdpa_eval,
            use_compile=use_compile,
            use_cudagraph=use_cudagraph,
            capture_feat_tap=bool(capture_feat_tap or float(getattr(eff_cfg, "feat_weight", 0.0) or 0.0) > 0.0),
            use_inference_mode=use_inference_mode,
            max_cudagraph_shapes=max_cudagraph_shapes,
            cfg=eff_cfg,
            meta=t_meta,
            _owned_compat_handle=compat_h,
        )
    except BaseException:
        if callable(getattr(compat_h, "uninstall", None)):
            with contextlib.suppress(Exception):
                compat_h.uninstall()
        raise


class G29PrefetchedTeacherFuture:
    """Event-fenced double-buffered async teacher output token (`#3262 P1-6/7`, `#3264 P1-13` lease & stream guarded)."""

    __slots__ = ("_pref_ref", "_slot", "_gen", "_out_d", "_feat", "_ready_ev", "_consumed_ev", "_dev", "_waited")

    def __init__(
        self,
        pref_ref: weakref.ReferenceType["G29AsyncTeacherPrefetcher"] | None,
        slot: int,
        gen: int,
        out_d: dict[str, torch.Tensor],
        feat: torch.Tensor | None,
        ready_ev: Any,
        consumed_ev: Any,
        dev: torch.device,
    ) -> None:
        self._pref_ref = pref_ref
        self._slot = slot
        self._gen = gen
        self._out_d = out_d
        self._feat = feat
        self._ready_ev = ready_ev
        self._consumed_ev = consumed_ev
        self._dev = dev
        self._waited = False

    def wait(self) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
        """Wait for readiness. The returned buffers stay leased until mark_consumed()."""
        pref = self._pref_ref() if self._pref_ref is not None else None
        if pref is None:
            raise RuntimeError("G29AsyncTeacherPrefetcher is closed or no longer alive")
        with pref._lock:
            if pref._closed:
                raise RuntimeError("G29AsyncTeacherPrefetcher is closed")
            if pref._slot_gen[self._slot] != self._gen or not pref._slot_pending_consume[self._slot]:
                raise RuntimeError(
                    "G29PrefetchedTeacherFuture slot was consumed, overwritten or reset before wait(); increase num_slots or consume FIFO"
                )
            if self._dev.type == "cuda" and self._ready_ev is not None:
                with torch.cuda.device(self._dev):
                    cur_s = torch.cuda.current_stream(self._dev)
                    cur_s.wait_event(self._ready_ev)
                    if not _is_capturing(self._dev):
                        for t in self._out_d.values():
                            if isinstance(t, torch.Tensor) and t.is_cuda:
                                t.record_stream(cur_s)
                        if isinstance(self._feat, torch.Tensor) and self._feat.is_cuda:
                            self._feat.record_stream(cur_s)
                    previous = pref._slot_consumer_streams[self._slot]
                    if previous is not None and previous != cur_s:
                        cur_s.wait_stream(previous)
                    pref._slot_consumer_streams[self._slot] = cur_s
            if not self._waited:
                self._waited = True
                _stat("teacher_v2_async_prefetch_waits")
            return self._out_d, self._feat

    def mark_consumed(self) -> None:
        """Fence the consumer selected by wait(), even when released from another stream."""
        pref = self._pref_ref() if self._pref_ref is not None else None
        if pref is None:
            return
        with pref._lock:
            slot = self._slot
            if pref._closed or pref._slot_gen[slot] != self._gen or not pref._slot_pending_consume[slot]:
                return
            if self._dev.type == "cuda" and self._consumed_ev is not None:
                with torch.cuda.device(self._dev):
                    consumer = pref._slot_consumer_streams[slot]
                    self._consumed_ev.record(consumer if consumer is not None else torch.cuda.current_stream(self._dev))
            pref._slot_pending_consume[slot] = False
            pref._slot_consumer_streams[slot] = None


class G29AsyncTeacherPrefetcher:
    """Double-buffered `teacher_stream` async teacher launcher overlapping microbatch `i+1` teacher with microbatch `i` student BWD.

    Maintains dedicated per-slot output buffers on `teacher_stream` so multiple in-flight futures (`num_slots >= 2`)
    NEVER alias `G29FastFlagshipV3TeacherV2`'s static CUDAGraph output pool!
    Call `future.mark_consumed()` after enqueueing the final reads on the stream
    that called `wait()`. Submitting into a leased slot raises a ring overrun.
    """

    def __init__(self, teacher: Any, *, num_slots: int = 2) -> None:
        self._lock = threading.RLock()
        self.teacher = teacher
        raw_m = getattr(teacher, "model", None)
        dev = torch.device("cpu")
        if isinstance(raw_m, nn.Module):
            for p in raw_m.parameters():
                dev = p.device
                break
            else:
                for b in raw_m.buffers():
                    dev = b.device
                    break
        self.device = dev
        self.num_slots = max(2, int(num_slots))
        if dev.type == "cuda":
            with torch.cuda.device(dev):
                self.teacher_stream: torch.cuda.Stream | None = torch.cuda.Stream(device=dev)
                self._input_events: list[Any] = [torch.cuda.Event() for _ in range(self.num_slots)]
                self._ready_events: list[Any] = [torch.cuda.Event() for _ in range(self.num_slots)]
                self._consumed_events: list[Any] = [torch.cuda.Event() for _ in range(self.num_slots)]
        else:
            self.teacher_stream = None
            self._input_events = [None for _ in range(self.num_slots)]
            self._ready_events = [None for _ in range(self.num_slots)]
            self._consumed_events = [None for _ in range(self.num_slots)]
        self._slot_in_use = [False] * self.num_slots
        self._slot_pending_consume = [False] * self.num_slots
        self._slot_consumer_streams: list[Any] = [None] * self.num_slots
        self._slot_gen = [0] * self.num_slots
        self._slot_out_bufs: list[dict[str, torch.Tensor]] = [{} for _ in range(self.num_slots)]
        self._slot_feat_bufs: list[torch.Tensor | None] = [None for _ in range(self.num_slots)]
        self._cursor = 0
        self._closed = False

    @staticmethod
    def _has_writable_non_overlapping_strides(v: torch.Tensor) -> bool:
        if any(int(s) <= 0 for d, s in zip(v.shape, v.stride()) if int(d) > 1):
            return False
        if v.is_contiguous():
            return True
        if v.ndim == 4 and v.is_contiguous(memory_format=torch.channels_last):
            return True
        return False

    def _stage_into_slot_buffers(
        self,
        slot: int,
        raw_out_d: dict[str, torch.Tensor],
        raw_feat: torch.Tensor | None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
        """Copy CUDAGraph/static teacher outputs into `slot`'s private non-inference buffers (`#3262 P1-6` zero-stride safe)."""
        slot_map = self._slot_out_bufs[slot]
        staged_out: dict[str, torch.Tensor] = {}
        with torch.inference_mode(False):
            for k in list(slot_map.keys()):
                if k not in raw_out_d:
                    slot_map.pop(k, None)
            for k, v in raw_out_d.items():
                if not isinstance(v, torch.Tensor):
                    continue
                use_strided = self._has_writable_non_overlapping_strides(v)
                exp_stride = v.stride() if use_strided else None
                buf = slot_map.get(k)
                if (
                    buf is None
                    or buf.shape != v.shape
                    or buf.dtype != v.dtype
                    or buf.device != v.device
                    or (exp_stride is not None and buf.stride() != exp_stride)
                    or (exp_stride is None and not buf.is_contiguous())
                ):
                    buf = (
                        torch.empty_strided(v.shape, exp_stride, dtype=v.dtype, device=v.device)
                        if exp_stride is not None
                        else torch.empty(v.shape, dtype=v.dtype, device=v.device)
                    )
                    slot_map[k] = buf
                buf.copy_(v)
                staged_out[k] = buf

            staged_feat: torch.Tensor | None = None
            if isinstance(raw_feat, torch.Tensor):
                use_f_strided = self._has_writable_non_overlapping_strides(raw_feat)
                exp_f_stride = raw_feat.stride() if use_f_strided else None
                fbuf = self._slot_feat_bufs[slot]
                if (
                    fbuf is None
                    or fbuf.shape != raw_feat.shape
                    or fbuf.dtype != raw_feat.dtype
                    or fbuf.device != raw_feat.device
                    or (exp_f_stride is not None and fbuf.stride() != exp_f_stride)
                    or (exp_f_stride is None and not fbuf.is_contiguous())
                ):
                    fbuf = (
                        torch.empty_strided(raw_feat.shape, exp_f_stride, dtype=raw_feat.dtype, device=raw_feat.device)
                        if exp_f_stride is not None
                        else torch.empty(raw_feat.shape, dtype=raw_feat.dtype, device=raw_feat.device)
                    )
                    self._slot_feat_bufs[slot] = fbuf
                fbuf.copy_(raw_feat)
                staged_feat = fbuf
            else:
                self._slot_feat_bufs[slot] = None
        return staged_out, staged_feat

    def submit(
        self,
        frames: torch.Tensor,
        prompt_in: torch.Tensor,
        *,
        valid_objects: torch.Tensor | None = None,
    ) -> G29PrefetchedTeacherFuture:
        with self._lock:
            if self._closed:
                raise RuntimeError("G29AsyncTeacherPrefetcher is closed")
            slot = self._cursor
            if self._slot_pending_consume[slot]:
                raise RuntimeError(
                    f"G29AsyncTeacherPrefetcher ring overrun (num_slots={self.num_slots}): "
                    f"call mark_consumed() on the future in slot {slot} before reuse"
                )

            if self.device.type != "cuda" or self.teacher_stream is None or _is_capturing(self.device):
                raw_out_d, raw_feat = self.teacher.forward_teacher(frames, prompt_in, valid_objects=valid_objects)
                with torch.inference_mode(False):
                    indep_out = {
                        k: v.detach().clone(memory_format=torch.contiguous_format)
                        for k, v in raw_out_d.items()
                        if isinstance(v, torch.Tensor)
                    }
                    indep_feat = (
                        raw_feat.detach().clone(memory_format=torch.contiguous_format)
                        if isinstance(raw_feat, torch.Tensor)
                        else None
                    )
                self._cursor = (slot + 1) % self.num_slots
                self._slot_gen[slot] += 1
                gen = self._slot_gen[slot]
                self._slot_in_use[slot] = True
                self._slot_pending_consume[slot] = True
                _stat("teacher_v2_async_prefetch_launches")
                return G29PrefetchedTeacherFuture(
                    weakref.ref(self), slot, gen, indep_out, indep_feat, None, None, self.device
                )

            with torch.cuda.device(self.device):
                caller_s = torch.cuda.current_stream(self.device)
                in_ev = self._input_events[slot]
                ready_ev = self._ready_events[slot]
                consumed_ev = self._consumed_events[slot]
                assert in_ev is not None and ready_ev is not None and consumed_ev is not None
                in_ev.record(caller_s)

                if frames.is_cuda and not _is_fake_or_meta(frames):
                    frames.record_stream(self.teacher_stream)
                if prompt_in.is_cuda and not _is_fake_or_meta(prompt_in):
                    prompt_in.record_stream(self.teacher_stream)
                if isinstance(valid_objects, torch.Tensor) and valid_objects.is_cuda and not _is_fake_or_meta(valid_objects):
                    valid_objects.record_stream(self.teacher_stream)

                with torch.cuda.stream(self.teacher_stream):
                    self.teacher_stream.wait_event(in_ev)
                    if self._slot_in_use[slot]:
                        self.teacher_stream.wait_event(consumed_ev)
                    raw_out_d, raw_feat = self.teacher.forward_teacher(frames, prompt_in, valid_objects=valid_objects)
                    staged_out, staged_feat = self._stage_into_slot_buffers(slot, raw_out_d, raw_feat)
                    ready_ev.record(self.teacher_stream)

                self._cursor = (slot + 1) % self.num_slots
                self._slot_gen[slot] += 1
                gen = self._slot_gen[slot]
                self._slot_in_use[slot] = True
                self._slot_pending_consume[slot] = True
                _stat("teacher_v2_async_prefetch_launches")
                return G29PrefetchedTeacherFuture(
                    weakref.ref(self), slot, gen, staged_out, staged_feat, ready_ev, consumed_ev, self.device
                )

    def reset(self) -> None:
        """Recover cleanly from an aborted training step without destroying `teacher_stream` (`#3267 P2-C6`)."""
        with self._lock:
            if self._closed:
                raise RuntimeError("G29AsyncTeacherPrefetcher is closed")
            if self.device.type == "cuda" and self.teacher_stream is not None:
                with torch.cuda.device(self.device):
                    cur_s = torch.cuda.current_stream(self.device)
                    for slot in range(self.num_slots):
                        if self._slot_in_use[slot] and self._consumed_events[slot] is not None:
                            if self._slot_pending_consume[slot]:
                                cons_s = self._slot_consumer_streams[slot] or cur_s
                                self._consumed_events[slot].record(cons_s)
                            self.teacher_stream.wait_event(self._consumed_events[slot])
                    cur_s.wait_stream(self.teacher_stream)
            for slot in range(self.num_slots):
                self._slot_in_use[slot] = False
                self._slot_pending_consume[slot] = False
                self._slot_consumer_streams[slot] = None
                self._slot_gen[slot] += 1
            self._cursor = 0

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            ts = self.teacher_stream
            try:
                if self.device.type == "cuda" and ts is not None:
                    with torch.cuda.device(self.device):
                        cur_s = torch.cuda.current_stream(self.device)
                        for slot, (used, pend, cev) in enumerate(
                            zip(self._slot_in_use, self._slot_pending_consume, self._consumed_events)
                        ):
                            if used and cev is not None:
                                if pend:
                                    cons_s = self._slot_consumer_streams[slot] or cur_s
                                    cev.record(cons_s)
                                ts.wait_event(cev)
                            self._slot_pending_consume[slot] = False
                            self._slot_consumer_streams[slot] = None
                        cur_s.wait_stream(ts)
                        ts.synchronize()
            finally:
                self.teacher_stream = None
                self._input_events.clear()
                self._ready_events.clear()
                self._consumed_events.clear()
                self._slot_out_bufs.clear()
                self._slot_feat_bufs.clear()
                self.teacher = None
                self._closed = True

    def __copy__(self) -> "G29AsyncTeacherPrefetcher":
        raise TypeError("G29AsyncTeacherPrefetcher cannot be shallow-copied")

    def __deepcopy__(self, memo: dict[int, Any]) -> "G29AsyncTeacherPrefetcher":
        _ = memo
        raise TypeError("G29AsyncTeacherPrefetcher cannot be deep-copied")

    def __enter__(self) -> "G29AsyncTeacherPrefetcher":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        _ = (exc_type, exc, tb)
        self.close()


# =============================================================================
# Section 5: Closed-Set `sm_103a` Specialization Compiler & Atomic `renameat2` PTX Gate
# =============================================================================

_ATOMIC_RE = re.compile(r"^\s*(?:@!?[%$a-zA-Z_][%$a-zA-Z0-9_]*\s+)?(?:atom|red)\.", re.MULTILINE)
_DIV64_RE = re.compile(r"^\s*(?:@!?[%$a-zA-Z_][%$a-zA-Z0-9_]*\s+)?(?:div|rem)\.(?:s64|u64)\b", re.MULTILINE)
_BARRIER_RE = re.compile(r"^\s*(?:@!?[%$a-zA-Z_][%$a-zA-Z0-9_]*\s+)?bar(?:rier)?\.", re.MULTILINE)
_PRED_BARRIER_RE = re.compile(r"^\s*@!?[%$a-zA-Z_][%$a-zA-Z0-9_]*\s+bar(?:rier)?\.", re.MULTILINE)
_SMEM_DECL_RE = re.compile(r"\.shared\s+\.align\s+\d+\s+\.(?:b8|u8)\s+\w+\[(\d+)\]")
_SPILL_RE = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads"
)
_REG_RE = re.compile(r"Used\s+(\d+)\s+registers")
_PTX_MANIFEST_NAME = "g29_ptx_manifest.json"
_PTX_PUBLISH_LOCK = threading.Lock()


def _find_ptxas_binary() -> str:
    for cand in (
        "/home/catid/exp4k_stage/venv/lib/python3.13/site-packages/triton/backends/nvidia/bin/ptxas-blackwell",
        "/home/catid/video_data/env/lib/python3.13/site-packages/triton/backends/nvidia/bin/ptxas-blackwell",
        shutil.which("ptxas-blackwell"),
        shutil.which("ptxas"),
        "/usr/local/cuda/bin/ptxas",
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError("Could not locate `ptxas-blackwell` or `ptxas` for sm_103a verification")


def _audit_ptx_with_ptxas(ptx_text: str, ptxas_bin: str) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as tf:
        tf.write(ptx_text)
        ptx_path = tf.name
    try:
        res_o3 = subprocess.run(
            [ptxas_bin, "-arch=sm_103a", "-O3", "-v", ptx_path, "-o", os.devnull],
            capture_output=True,
            text=True,
            check=True,
        )
        res_ra2 = subprocess.run(
            [ptxas_bin, "-arch=sm_103a", "-O3", "-lineinfo", "--regAllocOptLevel=2", "-v", ptx_path, "-o", os.devnull],
            capture_output=True,
            text=True,
            check=True,
        )
        res_rul2 = subprocess.run(
            [ptxas_bin, "-arch=sm_103a", "-O3", "--register-usage-level=2", "-v", ptx_path, "-o", os.devnull],
            capture_output=True,
            text=True,
            check=True,
        )
    finally:
        with contextlib.suppress(OSError):
            os.unlink(ptx_path)

    def _parse(out: str, mode: str) -> tuple[int, int, int, int]:
        sp = _SPILL_RE.findall(out)
        if not sp:
            raise RuntimeError(f"Missing ptxas spill diagnostics for {mode}")
        rg = _REG_RE.findall(out)
        stk = max(int(a) for a, _, _ in sp)
        sst = max(int(b) for _, b, _ in sp)
        sld = max(int(c) for _, _, c in sp)
        regs = max((int(r) for r in rg), default=0)
        return regs, stk, sst, sld

    r_o3, stk_o3, sst_o3, sld_o3 = _parse(res_o3.stderr + "\n" + res_o3.stdout, "O3")
    r_ra2, stk_ra2, sst_ra2, sld_ra2 = _parse(res_ra2.stderr + "\n" + res_ra2.stdout, "RA2")
    r_rul2, stk_rul2, sst_rul2, sld_rul2 = _parse(res_rul2.stderr + "\n" + res_rul2.stdout, "RUL2")
    atomics = len(_ATOMIC_RE.findall(ptx_text))
    div64 = len(_DIV64_RE.findall(ptx_text))
    pred_bar = len(_PRED_BARRIER_RE.findall(ptx_text))
    tot_bar = len(_BARRIER_RE.findall(ptx_text))
    return {
        "regs_O3": r_o3,
        "spills_O3": (stk_o3, sst_o3, sld_o3),
        "regs_RA2": r_ra2,
        "spills_RA2": (stk_ra2, sst_ra2, sld_ra2),
        "regs_RUL2": r_rul2,
        "spills_RUL2": (stk_rul2, sst_rul2, sld_rul2),
        "atomics": atomics,
        "div64": div64,
        "predicated_barriers": pred_bar,
        "barriers_total": tot_bar,
    }


def _validate_ptx_entry_filename(fn: Any) -> str:
    """Reject path traversal, subdirectories, non-`.ptx` suffixes, and manifest collisions (`#3262 P1-11`)."""
    if not isinstance(fn, str) or not fn:
        raise ValueError(f"Invalid PTX filename: {fn!r}")
    if "/" in fn or "\\" in fn or "\x00" in fn or fn in (".", "..") or ".." in Path(fn).parts:
        raise ValueError(f"Path traversal or separator forbidden in PTX filename: {fn!r}")
    if Path(fn).name != fn or fn == _PTX_MANIFEST_NAME or (not fn.endswith(".ptx")):
        raise ValueError(f"PTX filename must be a plain `.ptx` basename != {_PTX_MANIFEST_NAME!r}: {fn!r}")
    return fn


def _resolve_linux_renameat2_nr() -> int:
    arch = platform.machine().lower()
    nr = {"aarch64": 276, "arm64": 276, "x86_64": 316, "amd64": 316}.get(arch)
    if sys.platform != "linux" or nr is None:
        raise OSError(errno.ENOSYS, f"renameat2 syscall number unsupported on platform={sys.platform}/{arch}")
    return nr


def _atomic_publish_g29_ptx_directory(save_dir: Path, ptx_texts: list[tuple[str, str]]) -> dict[str, str]:
    """Publish `(filename, ptx_text)` + `g29_ptx_manifest.json` atomically (`#3262 P1-11`, `#3267 P2-C7` `0o755`/`0o644`)."""
    import stat

    seen_fns: set[str] = set()
    clean_entries: list[tuple[str, str]] = []
    for fn_raw, ptx_txt in ptx_texts:
        fn_ok = _validate_ptx_entry_filename(fn_raw)
        if fn_ok in seen_fns:
            raise ValueError(f"Duplicate PTX filename in publish batch: {fn_ok!r}")
        seen_fns.add(fn_ok)
        clean_entries.append((fn_ok, ptx_txt))

    with _PTX_PUBLISH_LOCK:
        if save_dir.is_symlink():
            raise ValueError(f"Refusing symlink save_ptx_dir: {save_dir}")
        if save_dir.exists() and not save_dir.is_dir():
            raise NotADirectoryError(f"save_ptx_dir exists and is not a directory: {save_dir}")

        parent_dir = save_dir.resolve().parent if save_dir.exists() else save_dir.expanduser().absolute().parent
        parent_dir.mkdir(parents=True, exist_ok=True)

        old_ptx_map: dict[str, str] = {}
        enumerated_snapshot: dict[str, tuple[Any, ...]] = {}
        dir_existed = save_dir.exists()
        target_dir_mode = 0o755
        if dir_existed:
            enumerated_snapshot = _g28a1._snapshot_dir_tree_recursive(save_dir)
            manifest_path = save_dir / _PTX_MANIFEST_NAME
            if manifest_path.is_symlink():
                raise ValueError(f"Refusing symlink PTX manifest: {manifest_path}")
            if manifest_path.exists():
                if not manifest_path.is_file():
                    raise ValueError(f"Invalid non-file PTX manifest: {manifest_path}")
                raw_m = json.loads(manifest_path.read_text())
                if not isinstance(raw_m, dict) or not isinstance(raw_m.get("ptx_files"), dict):
                    raise ValueError(f"Malformed PTX manifest: {manifest_path}")
                if raw_m.get("arch") != "sm_103a" or raw_m.get("module") != Path(__file__).stem:
                    raise ValueError(f"Foreign PTX manifest: {manifest_path}")
                for k_raw, v_raw in raw_m["ptx_files"].items():
                    k_ok = _validate_ptx_entry_filename(k_raw)
                    old_ptx_map[k_ok] = str(v_raw)
                for old_nm, old_sha in old_ptx_map.items():
                    old_p = save_dir / old_nm
                    if old_p.is_symlink():
                        raise FileExistsError(f"Refusing symlink at manifest-listed PTX path: {old_p}")
                    if old_p.exists():
                        if not old_p.is_file():
                            raise FileExistsError(f"Refusing non-file at manifest-listed PTX path: {old_p}")
                        cur_sha = hashlib.sha256(old_p.read_bytes()).hexdigest()
                        if cur_sha != old_sha:
                            raise FileExistsError(
                                f"Refusing to replace modified file {old_p} (digest {cur_sha} != manifest {old_sha})"
                            )
            for fn_ptx, _ in clean_entries:
                cand = save_dir / fn_ptx
                if cand.is_symlink() or cand.exists():
                    if cand.is_symlink() or (fn_ptx not in old_ptx_map):
                        raise FileExistsError(f"Refusing to overwrite non-manifest or symlink file: {cand}")

        stage_prefix = f".{save_dir.name}_g29_ptx_stage_"
        ptx_sha_map: dict[str, str] = {}
        stage_dir: Path | None = Path(tempfile.mkdtemp(prefix=stage_prefix, dir=str(parent_dir)))
        try:
            assert stage_dir is not None
            os.chmod(stage_dir, target_dir_mode)
            if dir_existed:
                owned_old = set(old_ptx_map.keys()) | {_PTX_MANIFEST_NAME}
                for item in save_dir.iterdir():
                    if item.name in owned_old:
                        continue
                    st_it = item.lstat()
                    dst_item = stage_dir / item.name
                    if stat.S_ISLNK(st_it.st_mode):
                        os.symlink(os.readlink(item), dst_item)
                    elif stat.S_ISREG(st_it.st_mode):
                        try:
                            os.link(item, dst_item)
                        except OSError:
                            shutil.copy2(item, dst_item)
                    elif stat.S_ISDIR(st_it.st_mode):
                        _g28a1._hardlink_or_copy_dir_tree(item, dst_item)
                    else:
                        raise ValueError(f"Refusing non-regular entry in {save_dir}: {item}")

            for fn_ptx, ptx_txt in clean_entries:
                p_out = stage_dir / fn_ptx
                p_out.write_text(ptx_txt)
                os.chmod(p_out, 0o644)
                ptx_sha_map[fn_ptx] = hashlib.sha256(p_out.read_bytes()).hexdigest()

            manifest_payload = {
                "module": Path(__file__).stem,
                "arch": "sm_103a",
                "num_ptx_files": len(ptx_sha_map),
                "ptx_files": ptx_sha_map,
            }
            man_out = stage_dir / _PTX_MANIFEST_NAME
            man_out.write_text(json.dumps(manifest_payload, indent=2) + "\n")
            os.chmod(man_out, 0o644)

            if not dir_existed:
                os.replace(stage_dir, save_dir)
                os.chmod(save_dir, target_dir_mode)
                stage_dir = None
            else:
                nr_renameat2 = _resolve_linux_renameat2_nr()
                libc = ctypes.CDLL("libc.so.6", use_errno=True)
                rc = libc.syscall(
                    nr_renameat2,
                    -100,
                    os.fsencode(str(stage_dir)),
                    -100,
                    os.fsencode(str(save_dir)),
                    2,    # RENAME_EXCHANGE
                )
                if rc != 0:
                    err = ctypes.get_errno()
                    raise OSError(err, os.strerror(err), str(stage_dir), None, str(save_dir))
                retired_dir = stage_dir
                stage_dir = None
                retired_snap = _g28a1._snapshot_dir_tree_recursive(retired_dir)
                if retired_snap != enumerated_snapshot:
                    rc_rb = libc.syscall(
                        nr_renameat2,
                        -100,
                        os.fsencode(str(retired_dir)),
                        -100,
                        os.fsencode(str(save_dir)),
                        2,
                    )
                    if rc_rb == 0:
                        shutil.rmtree(retired_dir, ignore_errors=True)
                    raise FileExistsError(f"Concurrent modification detected in {save_dir} during atomic PTX publish; rolled back")
                shutil.rmtree(retired_dir)
        finally:
            if stage_dir is not None and stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)
        return ptx_sha_map


def _exercise_tc_dk_training_shapes(dev: torch.device) -> None:
    # Triton specializes BT and BTS independently for alignment. The training
    # shapes hit (BT, BTS) = (32, 8) and (64, 16), unlike the short conv probes.
    for n_fft in (64, 128):
        hw = n_fft // 2
        for dt in (torch.bfloat16, torch.float16):
            for b_sz in (2, 4):
                for gs in (8, 16):
                    x = torch.randn((b_sz, 16, 2 * gs, hw, hw), device=dev, dtype=dt)
                    _tc_dk_launch(x, torch.randn_like(x), 2, n_fft)


def compile_all_specializations(
    device: torch.device | str = "cuda",
    *,
    save_ptx_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compile & audit 100% of closed-set G29 `@triton.jit` specializations (`-O3`, `RA2`, & `--register-usage-level=2`)."""
    if not _HAS_TRITON:
        raise RuntimeError("Triton is unavailable")
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("compile_all_specializations requires a CUDA GB300 device")
    ptxas_bin = _find_ptxas_binary()
    _COMPILED_KERNELS.clear()

    with torch.cuda.device(dev), torch.inference_mode(False):
        # 1. Exercise `N=64` (`H=W=32`) & `N=128` (`H=W=64`) TC-FFT conv (fwd, conj/dsc, with/without shortcut) & dK
        #    across both `B=1` and `B=2` (`GS=8` & `GS=16`) so `eq1` scalar specializations are audited too!
        for n_fft, hw in ((64, 32), (128, 64)):
            for dt in (torch.bfloat16, torch.float16):
                for b_sz in (1, 2):
                    for gs in (8, 16):
                        x = torch.randn((b_sz, 2, 2 * gs, hw, hw), device=dev, dtype=dt)
                        dy = torch.randn((b_sz, 2, 2 * gs, hw, hw), device=dev, dtype=dt)
                        kern = torch.randn((1, 2, 2 * hw - 1, 2 * hw - 1), device=dev, dtype=torch.float32)
                        sc_full = torch.randn((2 * gs,), device=dev, dtype=torch.float32)
                        sc_emp = torch.empty((0,), device=dev, dtype=torch.float32)
                        for sc in (sc_full, sc_emp):
                            y, kfh, sg = g29_hyena_tc_fft_fwd_op(x, kern, sc, hw - 1, hw - 1, n_fft)
                            _ = g29_hyena_tc_fft_bwd_op(
                                x, dy, kfh, sg, sc, 2 * hw - 1, 2 * hw - 1, hw - 1, hw - 1, n_fft, _DT_CODE[torch.float32]
                            )
                            _ = g29_hyena_tc_fft_eval_fwd_op(x, kfh, sg, sc, n_fft)

        _exercise_tc_dk_training_shapes(dev)

        # 2. Exercise FP8 staircase forward + `% 128`-end-padded backward across `B=1`, `B=2`, `B=4` and `T=2`, `T=16`,
        #    covering both padded (`R=8, HW=256, khw=64`) and exact `% 128 == 0` unpadded (`R=0, HW=256, khw=128`) prefixes!
        for b_sz, t_f, r_tok, hw, khw in (
            (1, 2, 8, 256, 64),
            (1, 2, 0, 256, 128),
            (2, 16, 8, 256, 64),
            (4, 16, 0, 256, 128),
        ):
            lq = r_tok + t_f * hw
            lkv = _staircase_lkv(t_f, hw, khw, r_tok)
            q_s = torch.randn((b_sz, lq, 2, 128), device=dev, dtype=torch.bfloat16).transpose(1, 2)
            k_s = torch.randn((b_sz, lkv, 2, 128), device=dev, dtype=torch.bfloat16).transpose(1, 2)
            v_s = torch.randn((b_sz, lkv, 2, 128), device=dev, dtype=torch.bfloat16).transpose(1, 2)
            do_s = torch.randn((b_sz, lq, 2, 128), device=dev, dtype=torch.bfloat16).transpose(1, 2)
            o_s, lse_s, qf_s, kf_s, vf_s, sc_s = g29_staircase_fp8_attn_fwd_op(q_s, k_s, v_s, t_f, hw, khw, r_tok)
            _ = g29_staircase_fp8_attn_bwd_op(do_s, qf_s, kf_s, vf_s, o_s, lse_s, sc_s, t_f, hw, khw, r_tok)
        torch.cuda.synchronize(dev)

    specs_report: list[dict[str, Any]] = []
    ptx_texts: list[tuple[str, str]] = []
    max_spill_o3 = 0
    max_spill_ra2 = 0
    max_spill_rul2 = 0
    total_atomics = 0
    total_div64 = 0
    total_pred_bar = 0

    for idx, ((kname, stag), ck) in enumerate(sorted(_COMPILED_KERNELS.items())):
        asm = getattr(ck, "asm", {}) or {}
        ptx = asm.get("ptx", "")
        if not ptx:
            raise RuntimeError(f"Missing PTX for {(kname, stag)}")
        md = getattr(ck, "metadata", None)
        smem = int(getattr(md, "shared", 0) or 0)
        if smem == 0:
            smem = sum(int(m.group(1)) for m in _SMEM_DECL_RE.finditer(ptx))
        aud = _audit_ptx_with_ptxas(ptx, ptxas_bin)
        sp_o3 = max(aud["spills_O3"])
        sp_ra2 = max(aud["spills_RA2"])
        sp_rul2 = max(aud["spills_RUL2"])
        max_spill_o3 = max(max_spill_o3, sp_o3)
        max_spill_ra2 = max(max_spill_ra2, sp_ra2)
        max_spill_rul2 = max(max_spill_rul2, sp_rul2)
        total_atomics += int(aud["atomics"])
        total_div64 += int(aud["div64"])
        total_pred_bar += int(aud["predicated_barriers"])

        safe_tag = re.sub(r"[^a-zA-Z0-9_.-]+", "_", f"{idx:02d}_{kname}_{stag}")
        fn_ptx = f"{safe_tag}.ptx"
        ptx_texts.append((fn_ptx, ptx))
        specs_report.append(
            {
                "kernel": kname,
                "spec": stag,
                "ptx_file": fn_ptx,
                "smem_bytes": smem,
                **aud,
            }
        )

    if max_spill_o3 != 0 or max_spill_ra2 != 0 or max_spill_rul2 != 0:
        raise AssertionError(
            f"G29 PTX spill gate failed: max_spill_O3={max_spill_o3}, max_spill_RA2={max_spill_ra2}, max_spill_RUL2={max_spill_rul2}"
        )
    if total_atomics != 0 or total_div64 != 0 or total_pred_bar != 0:
        raise AssertionError(
            f"G29 PTX hygiene gate failed: atomics={total_atomics}, div64={total_div64}, pred_barriers={total_pred_bar}"
        )

    published_shas: dict[str, str] = {}
    if save_ptx_dir is not None:
        published_shas = _atomic_publish_g29_ptx_directory(Path(save_ptx_dir), ptx_texts)

    return {
        "ptxas_binary": ptxas_bin,
        "num_specializations": len(specs_report),
        "max_spill_O3_bytes": max_spill_o3,
        "max_spill_RA2_bytes": max_spill_ra2,
        "max_spill_RUL2_bytes": max_spill_rul2,
        "total_atomics": total_atomics,
        "total_div64": total_div64,
        "total_predicated_barriers": total_pred_bar,
        "specializations": specs_report,
        "published_ptx_sha256": published_shas,
    }


__all__ = [
    "AUDITED_CC",
    "G29AsyncTeacherPrefetcher",
    "G29FastFlagshipV3TeacherV2",
    "G29InstallHandle",
    "G29PrefetchedTeacherFuture",
    "G29StaircaseMask",
    "G29_STATS",
    "OWN_FILES",
    "build_g29_fast_fv3_teacher_v2",
    "build_kf_hat_general",
    "compile_all_specializations",
    "dense_staircase_mask",
    "dft_mats_f64",
    "drain_g29_gc",
    "files_sha256",
    "finalize_g29_qm_grads",
    "g29_causal_gdn2_core_bwd_op",
    "g29_causal_gdn2_core_fwd_op",
    "g29_hyena_tc_conv",
    "g29_hyena_tc_fft_bwd_op",
    "g29_hyena_tc_fft_eval_fwd_op",
    "g29_hyena_tc_fft_fwd_op",
    "g29_staircase_attention",
    "g29_staircase_fp8_attn_bwd_op",
    "g29_staircase_fp8_attn_fwd_op",
    "get_dft_mats",
    "get_g29_stats",
    "g29_kd_benchmark_targets",
    "validate_g29_parity_inputs",
    "install_g29_student",
    "is_staircase_descriptor",
    "make_g29_staircase_mask",
    "patch_g29_hyena_tc_fft_btchw",
    "reconcile_staircase_desc",
    "reset_g29_qm_grads",
    "reset_g29_stats",
    "staircase_frame_ranges",
    "tc_fft_eligible_shape_meta",
    "tc_fft_tensor_eligible",
    "uninstall_g29_student",
    "unpatch_g29_hyena_tc_fft_btchw",
]
