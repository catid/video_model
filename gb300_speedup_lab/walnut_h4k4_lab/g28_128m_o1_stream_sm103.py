#!/usr/bin/env python3
"""Wave G28-B2: `128M O(1)` Pure-BF16 `250+ FPS @ 512^2` / `100+ FPS @ 1024^2` Streaming
+ Full Static CUDA-Graph Contract (`from_walnut:seq=36` + `carbon_sweep_cd_stream_teacher.md` §2).

Delivers TWO zero-mutation, cleanroom `sm_103a` engines in one self-contained module:

1. `G28B2SlimB128MStreamEngine` (and drop-in `G28B2FastPhase7Streamer` for `SlimB+IC2-128M + QM-K2`, `129.0M` params):
   - Replaces `G17` / `Phase7OnlineStreamer`'s `1,708-1,821` eager ATen kernels/frame (`sm103_stack="none"`,
     `compile_qm=False`) with an FP32-accumulated Pure-BF16 `sm_103a` SRAM kernel stack (`0.0` CG-vs-eager diff;
     `cos >= 0.99992`, `max |diff| ~ 0.031` vs eager intermediate-BF16-rounded `Phase7`/`G17`, `~1e-6` in FP32):
       * Circular `C=768/1024/2048` `T=1` Hyena Pre/Post-FFT (`0` 15-frame `64/256 MiB` physical HBM ring shifts,
         `0` temporary ATen `%` kernels via power-of-2 bitmasking on device `int64` `step_t`, packed `w_qkv_cat`).
       * Fused `T=1` `GDN2` (`_GDN2GateVisFn` + `_GDN2SalSqrtPiFn` + `gdn2_gluon_core`, packed `w_qkv_cat`,
         in-place `[B, H, 128, 128]` FP32 recurrent state).
       * Direct `BHLD` KV-bank staging (`_g28b2_fa3d_q_prep_bhld_kernel` + strided `_g28b2_fa3d_kv_prep_stage_bhld_kernel`
         consuming packed `kv_cat` with `0` `.contiguous()` split copies!), cached `AsymKV` & full-res 2D/3D-RoPE
         (`0` per-tick `build_3d_rope_cos_sin`), and coalesced `_g28b2_kv_bank_commit_slot_kernel` (`0` `scatter_`).
       * Fused SRAM `AnchorCV` (`triton_anchor_cv_q2`, Split-C `128+64` for `C=192`, `0 B` `N x N` HBM traffic),
         `AdjCorr` (`triton_local_4d_corr` + `triton_adj_c2d_stats_flow`), and `FastIC2`
         (`triton_local_2d_corr_only` + `triton_ic2_c2d_stats_warp` + `triton_bilinear_2x`).
       * Low-register `<= 128`-reg Flash `MFBank` (`_g28b2_mf_bank_stream_t1_fwd_kernel`, fixing `G28-B1`'s `254`-reg
         `12.5%` occupancy cliff via `BLOCK_Q=64, BLOCK_K=32, num_warps=8, num_stages=1` -> `64-110` regs across
         `C in {32, 64, 128}`, runtime `range(0, 2)` with hoisted OOB slot masking, in-place MMA `tl.dot(..., acc=...)`,
         and checked 32-bit intra-slot offsets) + circular slot indirection + configurable mature-champion retention
         (`mf_num_mature=4` for long occlusions, `0` for strict Phase-7 ring).
       * Fused 1-pass `RMSNorm` (`_g28b2_rmsnorm_fwd_kernel`) + 1-pass `ReLU^2` (`_g28b2_relu2_fwd_kernel`, eliminating
         `503 MB/frame @ 1024^2` of intermediate `F.relu(x)` HBM round-trips with `0.0`-ULP BF16 parity).
       * Spill-free regional `torch.compile(fullgraph=True, options=QM_INDUCTOR_OPTIONS_SPILL_FREE)` on `QM-K2`
         (`G3QueryMaskRefinerLoop`) and stateless `T=1` `Stem` & `Decoder` sub-blocks, captured inside ONE persistent
         steady-state `CUDAGraph` with `0` in-graph `sbuf.copy_(nv)` state copy-backs and **persistent `reset()`**
         (zeroing/re-seeding static buffers in-place without destroying captured CUDA graphs!).

2. `G28B2StaticPropagatorGraphEngine` (+ `compute_eval_mem_evict_idx_static` & `apply_eval_mem_policy_inplace`):
   - Cleanroom zero-mutation static CUDA-Graph wrapper for `hyena_attn_128m/src/models/{temporal_mem_attn.py,mem_policy.py}`
     closing ALL 10 Walnut `seq=36` Astra-6.3 T3 CUDA-Graph audit catches:
       (1) Eliminates `_compute_clip_hints` `.cpu().tolist()` & dynamic `max_active_fifo_hint` slicing (`TMA:340,389,421`).
       (2) Eliminates Python `int(step_idx)` frozen in `compute_eval_mem_evict_idx` (`MP:110,125,164,221`) via device `step_t`.
       (3) Enforces dummy valid sink (`ensure_dummy_valid_sink`) for empty/unseen `K`-object attention rows (`0` SDPA NaNs).
       (4) Locks `st_dtype` without per-tick host autocast dispatch (`TMA:475,6761`).
       (5) Precomputes static `pos2d` buffer instead of per-tick `build_2d_sincos_pos_emb` (`TMA:481,6805`).
       (6) Eliminates `hp_mask.any().item()` & `non_prompt_seen.any().item()` host syncs (`TMA:518,572,575,6846,7071`).
       (7) Replaces Python `step_idx % mem_update_stride == 0` & `step_idx + 1` (`TMA:568,622,624,7064,7192`) with device `step_t`.
       (8) Eliminates dynamic `_wrote = ... else None` & `dataclasses.replace` allocations (`TMA:629,7215`, `MP:195,252,298`)
           via static buffer-swap / in-place commit contract.
       (9) Replaces `MemV2` Python `write_tick % long_term_stride == 1` & `ptr_stride` branches (`TMA:1195,1239,1242,1266`)
           with branchless device-tensor cadence masks.
      (10) Wraps `S8Corr`/`MS8Corr` (`TMA:6934,7084,7161,7175,7296`) with static device-masked updates + persistent `reset()`.
"""

from __future__ import annotations

from collections.abc import Sequence
import contextlib
import copy
import dataclasses
from dataclasses import dataclass, field
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import types
from typing import Any, Literal
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
if importlib.util.find_spec("gb300_speedup_lab") is None and str(_REPO) not in sys.path:
    sys.path.append(str(_REPO))
if importlib.util.find_spec("second_opt") is None:
    sys.path.append(str(_REPO.parent / "cache/walnut_pr2k_src/src"))

import second_opt.vos.corr_kernels as _ck_mod
from second_opt.vos.attention_3d import (
    _apply_norm_and_3d_rope,
    apply_3d_rope_pytorch,
    build_3d_rope_cos_sin,
    resolve_3d_rope_dims,
)
from second_opt.vos.gdn2 import (
    _GDN2CoreWave6Fn,
    _GDN2GateVisFn,
    _GDN2SalSqrtPiFn,
    _get_gdn2_gluon_sm103,
    gdn2_state_scan_pytorch,
)
from second_opt.vos.hyena_nd import (
    _hyena640_crop_cast_add_shortcut_safe_op,
    _hyena640_fftconv2d_fwd_op,
    _w10_cufft_cmul_2d_fwd_safe_kernel,
    _w10_dtype_to_code,
    _w10_fast_triton_launch,
    _w10_min_alias_free_fft_len,
    nvsubq_build_eval_kf,
    nvsubq_eval_fftconv2d_btchw,
    nvsubq_fft2d_eligible,
)
import second_opt.vos.models as _vos_models
from second_opt.vos.models import (
    SobelBoundaryConvexUpsample2x,
    _autocast_compute_dtype,
    _bilinear_keep_dtype,
    _dual_area_max_prompt,
    _extract_s4_fg_bg_masks,
    _get_fused_gn,
    _seq_forward_zero_cat,
    _spatial_grad_mag,
)

from gb300_speedup_lab.walnut_h4k4_lab.alf_and_query_mask_dropin import QM_INDUCTOR_OPTIONS_SPILL_FREE
from gb300_speedup_lab.walnut_h4k4_lab.phase7_128m_online_distill import KV_POLICIES as _BASE_POLICIES, compute_kv_evict_idx

from gb300_speedup_lab.walnut_h4k4_lab.stateful_streaming_128m import (
    _DecoderState,
    _dual_path_s4_step,
)

KV_POLICIES = (*_BASE_POLICIES, "transformed_age_qual")

_clamp_with_inward_grad = getattr(
    _vos_models,
    "_clamp_with_inward_grad",
    lambda x, lo, hi: x.clamp(min=float(lo), max=float(hi)),
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_GDN2_GLUON_MOD: Any = False


def _get_gdn2_gluon_sm103() -> Any:
    global _GDN2_GLUON_MOD
    if _GDN2_GLUON_MOD is False:
        try:
            from second_opt.vos import gdn2_gluon_sm103 as _gm

            _GDN2_GLUON_MOD = _gm
        except Exception:
            _GDN2_GLUON_MOD = None
    return _GDN2_GLUON_MOD


TOUCHED: tuple[str, ...] = (
    "g28_128m_o1_stream_sm103.py",
    "tests/test_g28_128m_o1_stream_sm103.py",
)
SMEM_CAP_BYTES: int = 99 * 1024  # 101,376 B strict cap
MF_BANK_REG_CAP: int = 128       # strict <= 128-register gate on _g28b2_mf_bank_stream_t1_fwd_kernel
_REAL_FLOAT_DTYPES: tuple[torch.dtype, ...] = (torch.float16, torch.bfloat16, torch.float32, torch.float64)

_LOCK = threading.RLock()
G28B2_STATS: dict[str, int] = {
    "hyena_pre_fft_triton": 0,
    "hyena_post_fft_triton": 0,
    "fa3d_q_prep_bhld": 0,
    "fa3d_kv_prep_stage_bhld": 0,
    "bank_slot_copy": 0,
    "mf_bank_stream_t1": 0,
    "rmsnorm_triton": 0,
    "relu2_triton": 0,
    "cudagraph_captures": 0,
    "cudagraph_replays": 0,
    "persistent_graph_resets": 0,
    "propagator_cg_captures": 0,
    "propagator_cg_replays": 0,
    "propagator_persistent_resets": 0,
}

_RUNTIME_COMPILED_KERNELS: dict[int, tuple[str, Any]] = {}


def files_sha256() -> dict[str, str]:
    return {f: hashlib.sha256((_HERE / f).read_bytes()).hexdigest() for f in TOUCHED if (_HERE / f).exists()}


def reset_g28b2_stats() -> None:
    with _LOCK:
        for k in list(G28B2_STATS):
            G28B2_STATS[k] = 0


def get_g28b2_stats() -> dict[str, int]:
    with _LOCK:
        return dict(G28B2_STATS)


def reset_runtime_compiled_manifest() -> None:
    with _LOCK:
        _RUNTIME_COMPILED_KERNELS.clear()


def get_runtime_compiled_manifest() -> dict[int, tuple[str, Any]]:
    with _LOCK:
        return dict(_RUNTIME_COMPILED_KERNELS)


def _bump_stat(key: str, delta: int = 1) -> None:
    try:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return
    except Exception:
        pass
    G28B2_STATS[key] = G28B2_STATS.get(key, 0) + delta


def _record_runtime_kernel(kname: str, ck: Any) -> None:
    if ck is not None and not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
        _RUNTIME_COMPILED_KERNELS[id(ck)] = (kname, ck)


def _launch_g28b2(kernel_fn: Any, kname: str, grid: tuple[int, ...], *args: Any, **kwargs: Any) -> Any:
    gx = int(grid[0])
    gy = int(grid[1]) if len(grid) > 1 else 1
    gz = int(grid[2]) if len(grid) > 2 else 1
    if gx <= 0 or gy <= 0 or gz <= 0:
        return None
    if gx > ((1 << 31) - 1) or gy > 65535 or gz > 65535:
        raise ValueError(f"{kname}: invalid CUDA grid {grid}")
    ck = kernel_fn[grid](*args, **kwargs)
    _record_runtime_kernel(kname, ck)
    return ck


# =============================================================================
# 1. Clean Tensor Materialization & Safety Helpers (`ZeroTensor`, `_neg_view`, `is_inference`)
# =============================================================================


def _normalize_device(dev: torch.device | str) -> torch.device:
    d = torch.device(dev)
    if d.type == "cuda" and d.index is None:
        return torch.device("cuda", torch.cuda.current_device() if torch.cuda.is_available() else 0)
    return d


@contextlib.contextmanager
def _maybe_cuda_device(dev: torch.device | None):
    if dev is not None and dev.type == "cuda" and torch.cuda.is_available():
        norm_dev = _normalize_device(dev)
        if norm_dev.index is not None and 0 <= int(norm_dev.index) < int(torch.cuda.device_count()):
            with torch.cuda.device(norm_dev):
                yield norm_dev
            return
    yield dev


def _is_zero_tensor(t: torch.Tensor) -> bool:
    return bool(getattr(t, "_is_zerotensor", lambda: False)())


def _safe_version(t: torch.Tensor) -> int:
    if t.is_inference():
        return -1
    try:
        return int(t._version)
    except RuntimeError:
        return -1


def _materialize_clean(x: torch.Tensor) -> torch.Tensor:
    """Materialize `ZeroTensor` (`data_ptr()==0`), `_neg_view` (`is_neg`), `is_conj`, or negative-stride views."""
    if (
        _is_zero_tensor(x)
        or x.is_neg()
        or x.is_conj()
        or any(int(s) < 0 for s in x.stride())
        or (x.numel() > 0 and int(x.data_ptr()) == 0)
    ):
        return x.clone()
    return x


def _materialize_clean_contig(x: torch.Tensor) -> torch.Tensor:
    """Return a clean, contiguous, 16B-aligned tensor safe for raw Triton pointers."""
    xm = _materialize_clean(x)
    if (not xm.is_contiguous()) or (xm.numel() > 0 and (int(xm.data_ptr()) % 16 != 0)):
        xm = xm.contiguous().clone() if xm.is_contiguous() else xm.contiguous()
    if xm.numel() > 0 and (int(xm.data_ptr()) % 16 != 0):
        esize = max(1, int(xm.element_size()))
        pad_elems = (16 + esize - 1) // esize + 16
        raw = torch.empty(int(xm.numel()) + pad_elems, device=xm.device, dtype=xm.dtype)
        rem_b = (-int(raw.data_ptr())) % 16
        off_e = rem_b // esize
        aligned = raw[off_e : off_e + int(xm.numel())].view(xm.shape)
        aligned.copy_(xm)
        xm = aligned
    return xm


def _materialize_clean_contig_aligned16(x: torch.Tensor) -> torch.Tensor:
    """Explicit 16-byte pointer-alignment materializer (`tt.divisibility=16` guarantee for `sm_103a` MMA loads)."""
    out = _materialize_clean_contig(x)
    if out.numel() > 0 and (int(out.data_ptr()) % 16 != 0):
        raise RuntimeError(f"Failed to materialize 16-byte-aligned buffer (ptr={int(out.data_ptr()):#x})")
    return out


class UnsupportedStreamingConfigError(NotImplementedError, ValueError):
    """Raised upfront when an unsupported optional model/propagator feature is active (`isinstance` matches both `NotImplementedError` and `ValueError`)."""


def _tensor_elem_offset_bounds(t: torch.Tensor) -> tuple[int, int]:
    """Return `(min_elem_offset, max_elem_offset)` in storage elements for non-empty tensor view `t`."""
    min_off = int(t.storage_offset())
    max_off = min_off
    for sz, st_i in zip(t.shape, t.stride()):
        sz_i = int(sz)
        s_i = int(st_i)
        if sz_i > 1:
            delta = (sz_i - 1) * s_i
            if delta < 0:
                min_off += delta
            else:
                max_off += delta
    return min_off, max_off


def _check_tensor_storage_bounds(t: torch.Tensor, name: str) -> None:
    """Verify physical `untyped_storage().nbytes()` covers every element reachable by `(storage_offset, shape, stride)`."""
    if t.numel() == 0 or _is_zero_tensor(t):
        return
    min_off, max_off = _tensor_elem_offset_bounds(t)
    if min_off < 0:
        raise ValueError(f"{name} has negative minimum storage offset {min_off}")
    esize = int(t.element_size())
    need_bytes = (max_off + 1) * esize
    st = t.untyped_storage()
    avail_bytes = int(st.nbytes())
    if avail_bytes < need_bytes or int(st.data_ptr()) == 0:
        raise ValueError(f"{name} backing storage ({avail_bytes} B) < required {need_bytes} B")


def _storage_byte_span(t: torch.Tensor) -> tuple[str, int, int, int] | None:
    """Return `(device_type, device_idx, abs_lo_byte, abs_hi_byte)` virtual address span covered by view `t`."""
    if t.numel() == 0 or _is_zero_tensor(t):
        return None
    st = t.untyped_storage()
    sptr = int(st.data_ptr())
    if sptr == 0:
        return None
    esize = int(t.element_size())
    min_off, max_off = _tensor_elem_offset_bounds(t)
    dev_idx = int(t.device.index or 0)
    return (t.device.type, dev_idx, sptr + min_off * esize, sptr + (max_off + 1) * esize)


def _spans_overlap(a: tuple[str, int, int, int] | None, b: tuple[str, int, int, int] | None) -> bool:
    if a is None or b is None or a[0] != b[0] or a[1] != b[1]:
        return False
    return a[2] < b[3] and b[2] < a[3]


def _cpu_vma_is_writable(abs_lo: int, abs_hi: int) -> bool:
    """Check `/proc/self/maps` on Linux to reject read-only `mmap` (`r--s` / `r--p`) CPU output buffers before write."""
    if abs_lo >= abs_hi or not Path("/proc/self/maps").exists():
        return True
    intervals: list[tuple[int, int]] = []
    try:
        with open("/proc/self/maps", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split(None, 2)
                if len(parts) < 2:
                    continue
                rng, perms = parts[0], parts[1]
                lo_s, hi_s = rng.split("-", 1)
                v_lo, v_hi = int(lo_s, 16), int(hi_s, 16)
                if v_hi <= abs_lo or v_lo >= abs_hi:
                    continue
                if "w" not in perms:
                    return False
                intervals.append((v_lo, v_hi))
    except OSError:
        return True
    if not intervals:
        return True
    intervals.sort()
    cur = abs_lo
    for v_lo, v_hi in intervals:
        if v_lo > cur:
            return False
        if v_hi > cur:
            cur = v_hi
        if cur >= abs_hi:
            return True
    return cur >= abs_hi


def _validate_dense_tensor(
    t: Any,
    name: str,
    shape: tuple[int, ...] | None,
    dev: torch.device,
    allowed_dtypes: tuple[torch.dtype, ...],
    *,
    writable: bool = False,
) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t)!r}")
    if t.is_complex():
        raise TypeError(f"{name} must be real-valued, got complex dtype {t.dtype}")
    if t.dtype not in allowed_dtypes:
        raise TypeError(f"{name} expected dtype in {allowed_dtypes}, got {t.dtype}")
    if t.device != dev:
        raise ValueError(f"{name} expected device {dev}, got {t.device}")
    if shape is not None and tuple(int(d) for d in t.shape) != tuple(int(d) for d in shape):
        raise ValueError(f"{name} expected shape {shape}, got {tuple(t.shape)}")
    _check_tensor_storage_bounds(t, name)
    if writable:
        if _is_zero_tensor(t) or t.is_neg() or t.is_conj():
            raise ValueError(f"{name} must be a writable materialized tensor (not ZeroTensor/neg/conj view)")
        if t.requires_grad:
            raise ValueError(f"{name} writable buffer must not have requires_grad=True")
        if t.is_inference() and (not torch.is_inference_mode_enabled()):
            raise ValueError(f"{name} is an inference tensor and cannot be mutated outside InferenceMode")
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous, got strides {t.stride()}")
        if t.numel() > 0:
            if int(torch._debug_has_internal_overlap(t)) != 0:
                raise ValueError(f"{name} must not have internal broadcast/overlap strides {t.stride()}")
            if t.device.type == "cpu":
                sp = _storage_byte_span(t)
                if sp is not None and not _cpu_vma_is_writable(sp[2], sp[3]):
                    raise ValueError(f"{name} resides in a read-only CPU memory mapping")


def _check_writable_disjoint(
    writables: Sequence[tuple[str, torch.Tensor]],
    readonlies: Sequence[tuple[str, torch.Tensor]],
) -> None:
    w_spans = [(n, _storage_byte_span(t)) for n, t in writables]
    for i in range(len(w_spans)):
        na, sa = w_spans[i]
        for j in range(i + 1, len(w_spans)):
            nb, sb = w_spans[j]
            if _spans_overlap(sa, sb):
                raise ValueError(f"Writable buffers {na!r} and {nb!r} overlap in memory")
    for nr, rt in readonlies:
        sr = _storage_byte_span(rt)
        for nw, sw in w_spans:
            if _spans_overlap(sw, sr):
                raise ValueError(f"Writable buffer {nw!r} overlaps read-only input {nr!r}")


_BUILTIN_ROOT_HOOK_NAMES = frozenset({"vis_pre_model_output_hook"})


def _has_module_hooks(mod: nn.Module | None) -> bool:
    if mod is None:
        return False
    return bool(
        mod._forward_pre_hooks
        or mod._forward_hooks
        or getattr(nn.modules.module, "_global_forward_hooks", None)
        or getattr(nn.modules.module, "_global_forward_pre_hooks", None)
    )


def _model_has_any_hooks(model: nn.Module | None) -> bool:
    if model is None:
        return False
    if bool(
        getattr(nn.modules.module, "_global_forward_hooks", None)
        or getattr(nn.modules.module, "_global_forward_pre_hooks", None)
    ):
        return True
    for m in model.modules():
        if m._forward_pre_hooks:
            return True
        if m._forward_hooks:
            if m is model and all(
                getattr(fn, "__name__", "") in _BUILTIN_ROOT_HOOK_NAMES for fn in m._forward_hooks.values()
            ):
                continue
            return True
    return False


def _tensor_meta_sig(t: torch.Tensor) -> tuple[Any, ...]:
    return (
        int(t.data_ptr()) if not _is_zero_tensor(t) else 0,
        _safe_version(t),
        tuple(int(s) for s in t.shape),
        tuple(int(s) for s in t.stride()),
        t.dtype,
        t.device,
        bool(t.is_neg()),
        bool(t.is_conj()),
        _is_zero_tensor(t),
    )


def _normalize_scalar_for_sig(v: Any, _depth: int = 0, *, allow_list: bool = False) -> tuple[bool, Any]:
    """Recursively normalize immutable primitive scalar/tuple policy values without invoking `bool(Tensor)` or arbitrary `__eq__`."""
    if v is None:
        return True, ("none",)
    if isinstance(v, bool):
        return True, ("bool", bool(v))
    if isinstance(v, int):
        return True, ("int", int(v))
    if isinstance(v, float):
        return True, ("float_nan",) if math.isnan(v) else ("float", float(v))
    if isinstance(v, str):
        return True, ("str", str(v))
    if (type(v) is tuple or (allow_list and type(v) is list)) and _depth < 4:
        items: list[Any] = []
        for x in v:
            ok, nx = _normalize_scalar_for_sig(x, _depth + 1, allow_list=allow_list)
            if not ok:
                return False, None
            items.append(nx)
        return True, ("tuple", tuple(items))
    return False, None


# Explicit execution-relevant policy attributes across Part 1 (`CorrHyena4DV3` + `QM-K2`) & Part 2 (`hyena_attn_128m`),
# including underscore-prefixed RoPE/layout execution flags (`_fov_norm_rope`, `_rope_ref_hw`, etc.) while excluding
# user diagnostic/instrumentation attributes (such as forward-hook `mod.calls += 1` or `mod.metrics`).
_TRACKED_POLICY_ATTRS: frozenset[str] = frozenset({
    "accepts_competition_masks", "accepts_flow_prior", "active_loop_k", "adaptive", "affine",
    "allow_reduced_precision", "apply_lr_scale", "approximate", "asym_kv_min_hw", "asym_kv_pool",
    "asym_kv_stride", "asym_kv_topk_k", "asym_kv_v0_resid_mode", "attn_res", "backend", "bidir",
    "bidirectional", "c4", "c_corr", "c_mf", "c_mid", "c_s8", "cache_fwd_intermediates", "carry_mode",
    "causal_best", "causal_temporal", "coarse_loss_weight", "comp_f16_dim", "comp_hidden", "coord_step",
    "coord_step_h", "coord_step_t", "coord_step_w", "corr_dim", "corr_mid_requery", "corr_s8_dim",
    "d4", "d_attn", "d_in", "d_model", "d_q", "dec_dim", "delta_num_anchors", "dilation", "dilation2",
    "dim", "disc_dim", "drop_path", "dual_max", "elementwise_affine", "enable_gqa", "eps",
    "eval_mem_min_gap", "eval_mem_policy", "fast_2tap_slim_s2", "fast_v2", "feat_dim", "ffn_hidden",
    "fft_chunk_size", "film_after_pos_embed", "film_hidden", "film_mode", "film_weight_decay",
    "first_a_idx", "gate_rank", "groups", "has_kv_proj", "has_skip", "head_dim", "hidden_dim",
    "hr64_ridgelda", "hyena_registers_in_mlp", "in_a", "in_b", "in_channels", "in_dim", "in_features",
    "in_skip", "in_up", "inst_sim_dim", "inward_logit_scale", "is_causal", "k_loc", "k_sz",
    "kernel_channels", "kernel_group_size", "kernel_size", "kind", "kv_dim", "l_cache", "l_cache_t",
    "long_ptr_stride", "long_term_stride", "m3_mimo_rank", "m3_theta_rank", "max_full_tokens",
    "max_long_frames", "max_ptr_history", "max_recent_frames", "max_spatial_slots", "max_std",
    "max_total_ptrs", "max_total_slots", "mem_dim", "mems8_hidden", "mid_requery_idx", "min_std",
    "mlp_type", "n_bg", "n_bwd_heads", "n_fg", "n_fwd_heads", "n_heads", "n_kv_heads",
    "normalized_shape", "num_anchors", "num_bg", "num_blocks", "num_channels", "num_fg",
    "num_film_layers", "num_groups", "num_heads", "num_layers", "num_long_ptrs", "num_mem_frames",
    "num_object_slots", "num_ptr_slots", "num_queries", "num_recent_ptrs", "num_registers",
    "num_reid_neg", "num_reid_pos", "num_slots", "num_step_slots", "occ_detach_trunk",
    "occ_stats_dim", "occ_stats_in_dim", "occ_write_thresh", "omega_0_max", "omega_0_min",
    "omega_const_val", "omega_scale_max", "omega_scale_min", "out_c", "out_channels", "out_dim",
    "out_features", "out_linear_lr_scale", "output_padding", "p8_dim", "padding", "padding_mode",
    "patch_size", "pin_t0_vis", "prev_vis_conf_thresh", "prev_vis_min_area", "proto4_dim",
    "proto8_dim", "ps4_dim", "ptr_attn_dim", "ptr_attn_heads", "ptr_feat_dim", "ptr_k_fg",
    "ptr_k_neg", "ptr_stride", "qual_write_thresh", "r_loc", "radius", "reid_dim", "reid_div_thresh",
    "rms_norm_eps", "rope_dims", "rope_mode", "rope_theta", "s15_fp8_sdpa_active",
    "s4_occ_scale_norm", "s8_corr_hidden", "save_fft_cache", "scale", "scale_norm_dustbin", "dustbin_ref_tokens",
    "short_conv_mode", "skip_aux0", "spatial_temporal_mode", "stride", "supports_comp_ic2",
    "supports_comp_mem", "supports_kshared_f16", "supports_mems8", "supports_ms8_corr",
    "supports_multimask", "supports_ps4x", "supports_quality_aux", "supports_reid_slots",
    "supports_s8_corr", "supports_td_film", "tap_indices", "temporal_rope", "temporal_theta",
    "train_fifo_size", "train_mem_stride", "transposed", "unc_dim", "use_2d_rope", "use_3d_rope",
    "use_adj", "use_convex_upsample", "use_cutie_drm", "use_dual_path_s4", "use_dual_softmax_cycle",
    "use_dustbin", "use_fast_2tap_v2", "use_fast_ic2", "use_fp8_sdpa", "use_gluon_gdn2", "use_m3",
    "use_mf_bank", "use_motion_gate", "use_multi_obj_idbank", "use_occ_freeze", "use_occ_head_v2",
    "use_out_proj", "use_pixelshuffle_4x", "use_pointrend", "use_ptr_dist_bank", "use_qk_norm",
    "use_roi_refiner", "use_s2_convex_up", "use_s4_occ_iou_head", "use_s8_anchor_corr", "use_s8_aux",
    "use_s8_recmem", "use_sobel_boundary", "use_v_rmsnorm", "use_value_resid", "vis_pre_head",
    "vis_pre_into_mfbank", "win_size",
    # Underscore-prefixed execution flags directly consumed by streaming engine paths (`[P1-A1]`):
    "_channels_last_input", "_default_grid_thw", "_default_rope_ref_hw", "_enable_crossblock_l2",
    "_eval_filter_cache_enabled", "_fa_accepts_salience", "_fov_norm_rope", "_g3_qm_installed",
    "_g3_qm_return_iter1", "_gdn2_accepts_occ_freeze", "_gdn2_qkv_accepts_occ_freeze",
    "_gdn2_accepts_vis", "_mem_corrupt_enabled",
    "_mem_corrupt_fp_blob_prob", "_mem_corrupt_noise_std", "_pass2_gate", "_pure_bf16_interp",
    "_rope_ref_hw", "_use_flat_reg_concat",
})

_TRACKED_CLASS_POLICY_ATTRS: tuple[str, ...] = (
    "accepts_competition_masks", "accepts_flow_prior", "supports_comp_ic2", "supports_comp_mem",
    "supports_kshared_f16", "supports_mems8", "supports_ms8_corr", "supports_multimask",
    "supports_ps4x", "supports_quality_aux", "supports_reid_slots", "supports_s8_corr",
    "supports_td_film",
)


def _first_floating_param_dtype(mods: Sequence[nn.Module | None], default: torch.dtype = torch.float32) -> torch.dtype:
    for root in mods:
        if root is None:
            continue
        for p in root.parameters():
            if p is not None and p.is_floating_point():
                return p.dtype
        for b in root.buffers():
            if b is not None and b.is_floating_point():
                return b.dtype
    return default


def _tensors_bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Compare raw tensor storage bytes so IEEE-754 `NaN` bit patterns compare deterministically without `NaN != NaN`."""
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    if a.numel() == 0:
        return True
    def byte_view(t):
        dense = t.detach().resolve_conj().resolve_neg().clone(memory_format=torch.contiguous_format)
        return dense.reshape(-1).view(torch.uint8)

    return torch.equal(byte_view(a), byte_view(b))


def _inf_tensors_changed_and_refresh(
    mods: Sequence[nn.Module | None],
    snap_store: dict[tuple[int, str, str], tuple[tuple[Any, ...], torch.Tensor]],
    *,
    commit: bool = True,
) -> tuple[bool, dict[tuple[int, str, str], tuple[tuple[Any, ...], torch.Tensor]] | None]:
    """Bitwise `reset()` value check for `is_inference()` weights/buffers (`0` per-tick cost, preserves CUDAGraph across clips!)."""
    cur_inf: list[tuple[tuple[int, str, str], tuple[Any, ...], torch.Tensor]] = []
    seen_mods: set[int] = set()
    for root in mods:
        if root is None:
            continue
        for sub in root.modules():
            sid = id(sub)
            if sid in seen_mods:
                continue
            seen_mods.add(sid)
            for k, p in sub._parameters.items():
                if p is not None and p.is_inference():
                    cur_inf.append(((sid, "p", k), _tensor_meta_sig(p), p))
            for k, b in sub._buffers.items():
                if b is not None and b.is_inference():
                    cur_inf.append(((sid, "b", k), _tensor_meta_sig(b), b))
    if not cur_inf:
        if snap_store:
            if commit:
                snap_store.clear()
            return True, {}
        return False, None

    cur_keys = {item[0] for item in cur_inf}
    changed = (not snap_store) or (set(snap_store.keys()) != cur_keys)
    if not changed:
        for key, meta, t in cur_inf:
            old_meta, old_snap = snap_store[key]
            if old_meta != meta or (not _tensors_bitwise_equal(t, old_snap)):
                changed = True
                break
    if not changed:
        return False, None
    new_snaps: dict[tuple[int, str, str], tuple[tuple[Any, ...], torch.Tensor]] = {}
    with torch.inference_mode(False), torch.no_grad():
        for key, meta, t in cur_inf:
            new_snaps[key] = (meta, _materialize_clean_contig(t.detach()).clone())
    if commit:
        snap_store.clear()
        snap_store.update(new_snaps)
    return True, new_snaps


def _modules_have_inference_tensors(mods: Sequence[nn.Module | None]) -> bool:
    """Return True if any parameter or buffer in `mods` was created under `torch.inference_mode()` (`_version == -1`)."""
    seen_mods: set[int] = set()
    for root in mods:
        if root is None:
            continue
        for sub in root.modules():
            sid = id(sub)
            if sid in seen_mods:
                continue
            seen_mods.add(sid)
            for p in sub._parameters.values():
                if p is not None and p.is_inference():
                    return True
            for b in sub._buffers.values():
                if b is not None and b.is_inference():
                    return True
    return False


_SIMPLE_POLICY_TYPES = frozenset({bool, int, str, type(None)})


def _attention_key(qm):
    attention = vars(qm).get("_cross_attn") if qm is not None else None
    return None if attention is None else (
        id(attention), getattr(attention, "__func__", None), id(getattr(attention, "__self__", None))
    )


_APPROVED_QM_SINK_FNS: set[Any] = set()


def register_approved_qm_sink_attn(fn):
    _APPROVED_QM_SINK_FNS.add(fn)


def _is_approved_qm_sink_fn(fn):
    if not isinstance(fn, types.FunctionType):
        return False
    if fn in _APPROVED_QM_SINK_FNS:
        return True
    # G65 imports G63B. Resolve the canonical training function only on demand.
    module = "gb300_speedup_lab.walnut_h4k4_lab.g65_pr2i_g62_stage3_train_accel_sm103"
    g65 = sys.modules.get(module)
    if g65 is None and fn.__name__ == "_sink_attention" and fn.__module__ == module:
        g65 = importlib.import_module(module)
    return fn is getattr(g65, "_sink_attention", None)


def _valid_sink_attention(qm):
    attn = vars(qm).get("_cross_attn")
    return (isinstance(attn, types.MethodType) and attn.__self__ is qm
            and attn.__func__ is not getattr(type(qm), "_cross_attn", None)
            and _is_approved_qm_sink_fn(attn.__func__))


def _g28b2_qm_sink_cross_attn(qm, queries, keys, values, coarse):
    """Build the SDPA mask and reduce the sink deficit together on CUDA."""
    B, Q, C = queries.shape
    N, H, Dh = keys.shape[1], qm.num_heads, qm.head_dim
    q_proj = qm.ca_q(queries)
    q_h = q_proj.view(B, Q, H, Dh).transpose(1, 2)
    k_h = keys.view(B, N, H, Dh).transpose(1, 2)
    v_h = values.view(B, N, H, Dh).transpose(1, 2)
    scale = qm.mask_attn_bias_scale
    p_fg = absent = None
    if (_HAS_TRITON and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and coarse.is_cuda and coarse.device == scale.device == q_h.device
            and 0 < B < 2**31 and 0 < N < 2**31 and 0 < C <= 1024
            and 0 < qm.n_fg < Q <= 32 and Q == qm.n_fg + qm.n_bg
            and coarse.shape == (B, 1, N) and scale.shape == (2,)
            and all(t.layout == torch.strided and t.dtype in (torch.bfloat16, torch.float16, torch.float32)
                    for t in (coarse, scale, q_h, k_h, v_h, qm.absent_null_sink))):
        with torch.cuda.device(coarse.device):
            bias = q_h.new_empty((B, 1, Q, N))
            absent = coarse.new_empty((B,), dtype=torch.float32)
            _launch_g28b2(
                _g28b2_qm_bias_and_absent_kernel, "_g28b2_qm_bias_and_absent_kernel", (B,),
                _materialize_clean(coarse).contiguous(), _materialize_clean(scale).contiguous(), bias, absent, N,
                Q=Q, N_FG=qm.n_fg, BLOCK_N=256, num_warps=4, enable_fp_fusion=False,
            )
    else:
        with torch.autocast(queries.device.type, enabled=False):
            p_fg = torch.sigmoid(coarse.float())
            bias_fg = torch.log(p_fg.clamp_min(1e-3)).expand(B, qm.n_fg, N)
            bias_bg = torch.log((1. - p_fg).clamp_min(1e-3)).expand(B, qm.n_bg, N)
            bias = torch.cat([scale[0].float() * bias_fg, scale[1].float() * bias_bg], dim=1).unsqueeze(1)
    y = torch.nn.functional.scaled_dot_product_attention(q_h, k_h, v_h, attn_mask=bias.to(q_h.dtype))
    spatial = qm.ca_o(y.transpose(1, 2).reshape(B, Q, C))
    if absent is not None:
        return g28b2_qm_absent_sink_blend(q_proj, qm.absent_null_sink, None, spatial, absent=absent)
    return g28b2_qm_absent_sink_blend(q_proj, qm.absent_null_sink, p_fg, spatial)


def _inference_qm(qm):
    if not _valid_sink_attention(qm):
        return qm
    # Share parameters, children and hooks, but keep the training binding intact.
    # Bind to the original refiner so this temporary view has no reference cycle.
    view = copy.copy(qm)
    view._cross_attn = types.MethodType(_g28b2_qm_sink_cross_attn, qm)
    return view


def _validate_ablation_tensor(t, name):
    if t.is_inference():
        raise ValueError("ablation tensor created under torch.inference_mode() cannot be version-tracked safely; "
                         "load weights outside inference_mode")
    if (t._is_zerotensor() or t.is_neg() or t.is_conj()
            or not t.isfinite().all() or not t.float().isfinite().all()):
        raise ValueError(f"{name} must be materialized and finite in both source dtype and FP32")


def _compute_modules_signature(mods: Sequence[nn.Module | None]) -> tuple[Any, ...]:
    """Fast (`~1.3 ms` on 331-module 129M model) full `(data_ptr, _version, dtype, shape, stride, device, views, is_inference, allowlisted_policies)` signature."""
    out: list[Any] = []
    append = out.append
    seen_mods: set[int] = set()
    seen_add = seen_mods.add
    for root in mods:
        if root is None:
            continue
        for sub in root.modules():
            sid = id(sub)
            if sid in seen_mods:
                continue
            seen_add(sid)
            sub_vars = sub.__dict__
            append(bool(sub.training))
            pol_items: list[tuple[str, Any, ...]] = []
            pol_add = pol_items.append
            for k, v in sub_vars.items():
                if k in _TRACKED_POLICY_ATTRS:
                    tv = type(v)
                    if tv in _SIMPLE_POLICY_TYPES:
                        pol_add((k, tv, v))
                    elif tv is float:
                        pol_add((k, float, ("nan",) if v != v else v))
                    elif tv is tuple or (k == "tap_indices" and tv is list):
                        ok, nv = _normalize_scalar_for_sig(v, allow_list=(k == "tap_indices"))
                        if ok:
                            pol_add((k, nv))
            if "_cross_attn" in sub_vars:
                pol_add(("_cross_attn", _attention_key(sub)))
            if len(pol_items) > 1:
                pol_items.sort(key=lambda item: item[0])
            cls = type(sub)
            if cls.__module__.startswith("_g28b2_hy128"):
                for ck in _TRACKED_CLASS_POLICY_ATTRS:
                    if ck not in sub_vars and hasattr(cls, ck):
                        ok, nv = _normalize_scalar_for_sig(getattr(cls, ck))
                        if ok:
                            pol_add((f"cls:{ck}", nv))
            if "_fov_norm_rope" not in sub_vars and hasattr(cls, "_fov_norm_rope"):
                ok_r, nv_r = _normalize_scalar_for_sig(getattr(sub, "_rope_ref_hw", None))
                pol_add(("eff_fov_rope", (bool(getattr(sub, "_fov_norm_rope", False)), nv_r if ok_r else None)))
            if "_default_rope_cos" in sub_vars:
                rt = sub_vars["_default_rope_cos"]
                if isinstance(rt, torch.Tensor):
                    pol_add(("_default_rope_cos", _tensor_meta_sig(rt)))
            if "_default_rope_sin" in sub_vars:
                rt2 = sub_vars["_default_rope_sin"]
                if isinstance(rt2, torch.Tensor):
                    pol_add(("_default_rope_sin", _tensor_meta_sig(rt2)))
            append(tuple(pol_items))
            for name, p in sub._parameters.items():
                if p is None:
                    append(("p", name, None))
                else:
                    is_z = p._is_zerotensor()
                    is_inf = p.is_inference()
                    version = -1 if is_inf else int(p._version)
                    if name in ("occ_freeze_scale", "occ_freeze_bias", "absent_null_sink"):
                        version = (id(p), version)
                    append((
                        "p", name, 0 if is_z else int(p.data_ptr()),
                        version,
                        p.dtype,
                        p.shape,
                        p.stride(),
                        p.device,
                        p.is_neg(),
                        p.is_conj(),
                        is_z,
                        is_inf,
                    ))
            for name, b in sub._buffers.items():
                if b is None:
                    append(("b", name, None))
                else:
                    is_z = b._is_zerotensor()
                    is_inf = b.is_inference()
                    version = -1 if is_inf else int(b._version)
                    if name in ("occ_freeze_scale", "occ_freeze_bias", "absent_null_sink"):
                        version = (id(b), version)
                    append((
                        "b", name, 0 if is_z else int(b.data_ptr()),
                        version,
                        b.dtype,
                        b.shape,
                        b.stride(),
                        b.device,
                        b.is_neg(),
                        b.is_conj(),
                        is_z,
                        is_inf,
                    ))
    return tuple(out)


def _clean_contig_param(
    t: Any,
    name: str,
    expected_shape: tuple[int, ...] | None,
    device: torch.device,
    allowed_dtypes: tuple[torch.dtype, ...] = _REAL_FLOAT_DTYPES,
) -> torch.Tensor:
    _validate_dense_tensor(t, name, expected_shape, device, allowed_dtypes, writable=False)
    return _materialize_clean_contig(t)


def _cleanup_hook_handles(handles: list[Any]) -> None:
    for h in handles:
        try:
            h.remove()
        except Exception:
            pass
    handles.clear()


def compute_fg_conf_quality_g28b2(probs: torch.Tensor) -> torch.Tensor:
    """NaN-safe zero-sync FP32 causal foreground confidence `mean(p | p >= 0.5)` (`0.0` if area `< 4 px`).

    Fixes `sweep3_stream_tta_400m_128m.md` §3 (`P7:74`): `torch.where(fg, p_f, 0.0)` isolates any NaN outside
    foreground (`p_f >= 0.5` is `False` on `NaN`, whereas `NaN * 0.0 == NaN` contaminated `fg_sum`), while
    remaining bit-for-bit `0.0`-ULP identical whenever `probs` is finite.
    """
    if not isinstance(probs, torch.Tensor):
        raise TypeError(f"probs must be a torch.Tensor, got {type(probs)!r}")
    if probs.is_complex() or not probs.is_floating_point():
        raise TypeError(f"probs must be a real floating-point tensor, got {probs.dtype}")
    if probs.ndim < 2:
        raise ValueError(f"probs must have >= 2 spatial dims, got shape {tuple(probs.shape)}")
    _check_tensor_storage_bounds(probs, "probs")
    p_f = _materialize_clean(probs).detach().float()
    return _fg_conf_and_area(p_f)[0]


def _fg_conf_and_area(p_f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    fg = p_f >= 0.5
    area = fg.float().sum(dim=(-2, -1))
    total = torch.where(fg, p_f, 0.).sum(dim=(-2, -1))
    q = torch.where(area >= 4., total / area.clamp_min(1.), 0.)
    return q.clamp_(0., 1.), area


def _require_finite_prompt(name: str, *values: torch.Tensor) -> None:
    """Fail before publishing a projected anchor. Only called on the eager prompt tick."""
    if not torch.stack([_finite_rows(t).all() for t in values]).all():
        raise ValueError(f"nonfinite prompt {name}, reset with a clean prompt")



def _finite_rows(x: torch.Tensor) -> torch.Tensor:
    # amax propagates NaNs. Check before sigmoid or clipping can hide infinities.
    # Reduce in the native layout (including channels-last). The ordered
    # comparison rejects both infinities and NaNs in one device operation.
    if x.numel() == x.shape[0]:
        return x.detach().reshape(-1).abs() < float("inf")
    return x.detach().abs().amax(tuple(range(1, x.ndim))) < float("inf")


def g28b2_qm_absent_sink_blend(q_proj, token, p_fg, spatial, *, absent: torch.Tensor | None = None):
    """Blend into a fresh spatial projection. FP32 absent [B] replaces p_fg when supplied."""
    if q_proj.ndim != 3 or spatial.shape != q_proj.shape:
        raise ValueError("q_proj and spatial must have matching [B, Q, D] shapes")
    B, Q, D = q_proj.shape
    if token.shape != (D,):
        raise ValueError("expected token [D]")
    if absent is None:
        if p_fg is None or p_fg.ndim != 3 or p_fg.shape[:2] != (B, 1):
            raise ValueError("expected p_fg [B, 1, N]")
        probs, N = p_fg, p_fg.shape[-1]
    else:
        if absent.shape != (B,) or absent.dtype != torch.float32:
            raise ValueError("expected FP32 absent [B]")
        # Reuse the probability pointer slot. N is dead in this specialization.
        probs, N = absent, 1
    if min(B, Q, D, N) <= 0:
        raise ValueError("sink blend dimensions must be positive")
    if not (q_proj.device == token.device == probs.device == spatial.device):
        raise ValueError("sink blend inputs must share a device")
    inputs = (q_proj, token, probs, spatial)
    if not all(t.is_floating_point() for t in inputs):
        raise ValueError("sink blend inputs must be floating tensors")
    if (_HAS_TRITON and spatial.is_cuda and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling() and D <= 1024 and B < 2**31 and Q <= 65535
            and all(t.dtype in (torch.bfloat16, torch.float16, torch.float32) for t in inputs)):
        with torch.cuda.device(spatial.device):
            q, tok, fg, sp_out = (_materialize_clean(t).contiguous() for t in inputs)
            # A fresh projection can be consumed directly. Protect shared inputs
            # even if a read operand was separately materialized above.
            if sp_out is spatial and (spatial.requires_grad or spatial.is_inference() or spatial._is_view()
                                      or 0 in spatial.stride()
                                      or any(torch._C._is_alias_of(spatial, t) for t in inputs[:3])):
                sp_out = spatial.clone(memory_format=torch.contiguous_format)
            _launch_g28b2(
                _g28b2_qm_absent_sink_blend_kernel, "_g28b2_qm_absent_sink_blend_kernel", (B, Q),
                q, tok, fg, sp_out, N, Q=Q, D=D, BLOCK_D=triton.next_power_of_2(D), BLOCK_N=256,
                SQRT_D=math.sqrt(D), HAS_ABSENT=absent is not None, num_warps=4, enable_fp_fusion=False,
            )
            # A non-gradient tensor can still be saved for another input's backward.
            if sp_out is spatial:
                torch.autograd.graph.increment_version(sp_out)
        return sp_out
    if absent is not None:
        return _qm_sink_blend_from_absence(q_proj, token, absent[:, None, None], spatial)
    return _qm_absent_sink_blend_torch(q_proj, token, p_fg, spatial)


def _qm_absent_sink_blend_torch(q_proj, token, p_fg, spatial):
    # Average per-token deficits before near-one rounding can erase them.
    absent = (1.0 - p_fg.float()).mean(-1, keepdim=True)
    return _qm_sink_blend_from_absence(q_proj, token, absent, spatial)


class _KeepValueAddGrad(torch.autograd.Function):
    """Return `val` bitwise (preserving -0.0) while routing upstream gradients to both `val` and `bridge`."""

    @staticmethod
    def forward(ctx, val, bridge):
        return val.clone()

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out, grad_out


def _qm_sink_blend_from_absence(q_proj, token, absent, spatial):
    score = (q_proj.float() * token.float()).sum(-1, keepdim=True) / math.sqrt(q_proj.shape[-1])
    has_abs = absent > 0
    pos_inf = torch.isposinf(score)
    finite_pos = (absent >= 0) & (score >= 0) & (~pos_inf)
    # Mask +inf / inactive scores before multiplying so backward never evaluates 0 * inf.
    safe_pos = torch.where(finite_pos, score, 0.)
    safe_abs = torch.where(finite_pos, absent, 0.)
    odds = safe_pos * safe_abs
    sat = (has_abs & pos_inf) | torch.isposinf(odds)
    safe_odds = torch.where(sat, 0., odds)
    mass_f32 = torch.where(sat, 1., safe_odds / (1. + safe_odds))
    mass = mass_f32.to(spatial.dtype)
    tok_cast = token.to(spatial.dtype)
    active = has_abs & (mass > 0)
    safe_tok = torch.where(active, tok_cast, spatial)
    safe_mass = torch.where(active, mass, 0.)
    # Preserve the ordinary rounding order. Mask overflow before multiplying
    # so the inactive derivative cannot introduce 0 * inf in backward.
    delta = safe_tok - spatial
    finite = delta.isfinite()
    ordinary = spatial + safe_mass * torch.where(finite, delta, 0.)
    weight = safe_mass.float()
    stable = spatial.float() * (1. - weight) + safe_tok.float() * weight
    blended = torch.where(finite, ordinary, stable.to(spatial.dtype))
    out = torch.where(active, blended, spatial)
    if torch.is_grad_enabled():
        # Preserve zero-score right derivative and FP16/BF16 mass-underflow gradients via
        # overflow-safe FP32 intermediates without altering `out` (including -0.0).
        grad_only = finite_pos & (~active)
        diff_f32 = (tok_cast.float() - spatial.float()).detach()
        diff_ok = grad_only & diff_f32.isfinite()
        bridge = (torch.where(diff_ok, mass_f32, 0.) * torch.where(diff_ok, diff_f32, 0.)).to(spatial.dtype)
        out = _KeepValueAddGrad.apply(out, bridge)
    return out


def _gdn2_occ_freeze_(a, sb, w, occ, scale, bias):
    """Consume the freshly produced FP32 gates in place, returning row validity."""
    gates = (a, sb, w)
    inputs = (*gates, occ, scale, bias)
    if not all(torch.is_tensor(t) and t.is_floating_point() and t.device == a.device for t in inputs):
        raise ValueError("occupancy gates and coefficients must be floating tensors on one device")
    if a.ndim != 4 or a.shape[1] != 1 or a.shape != sb.shape or a.shape != w.shape:
        raise ValueError("occupancy gates must have matching [B, 1, H, D] shapes")
    B, _, H, D = a.shape
    if min(B, H, D) <= 0 or occ.numel() != B or any(t.shape not in ((), (1,)) for t in (scale, bias)):
        raise ValueError("expected positive gate dimensions, one logit per row and scalar scale/bias")
    if torch.is_grad_enabled() and any(t.requires_grad for t in inputs):
        raise RuntimeError("in-place _gdn2_occ_freeze_ requires torch.no_grad()")
    ol = occ.reshape(B, 1)
    if (a.is_cuda and _HAS_TRITON and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and B < 2**31 and H <= 65535 and D <= 1024
            and all(t.dtype == torch.float32 and t.is_contiguous()
                    and not (t._is_zerotensor() or t.is_neg() or t.is_conj() or t.is_inference())
                    for t in gates)):
        ol = _materialize_clean(ol)
        ok = torch.empty(B, dtype=torch.bool, device=a.device)
        with torch.cuda.device(a.device):
            _launch_g28b2(
                _g28b2_gdn2_occ_freeze_kernel, "_g28b2_gdn2_occ_freeze_kernel", (B, H),
                ol, _materialize_clean(scale), _materialize_clean(bias),
                a, sb, w, ok, OCC_STRIDE=ol.stride(0), H=H, D=D,
                BLOCK_D=triton.next_power_of_2(D), num_warps=4, enable_fp_fusion=False,
            )
        torch.autograd.graph.increment_version(gates)
        return ok
    ol, sc, bi = ol.float(), scale.float().reshape(1), bias.float().reshape(1)
    ok = _finite_rows(ol) & _finite_rows(sc) & _finite_rows(bi)
    g = torch.where(ok[:, None], torch.sigmoid(sc * ol + bi), 0.).view(B, 1, 1, 1)
    a.copy_(1. - g * (1. - a))
    sb.mul_(torch.sqrt(g.clamp_min(1e-12)))
    w.mul_(g)
    return ok


def _commit_gdn2_state(S_buf, S_next, occ_ok):
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (S_buf, S_next, occ_ok)):
        raise RuntimeError("in-place _commit_gdn2_state requires torch.no_grad()")
    B = S_buf.shape[0]
    if S_next.shape != S_buf.shape or S_next.device != S_buf.device:
        raise ValueError("GDN2 states must have matching shapes and devices")
    if occ_ok is not None and (occ_ok.ndim != 1 or occ_ok.shape != (B,)
                               or occ_ok.dtype != torch.bool or occ_ok.device != S_buf.device):
        raise ValueError("expected one device-local occupancy validity flag per row")
    # Separate storage wrappers (including DLPack) may cover the same bytes.
    # Only identical element mappings are safe for the tile-local read/write.
    if torch.compiler.is_compiling():
        # Symbolic storage addresses are unavailable while tracing the fallback.
        S_next = S_next.clone()
    else:
        dst = _storage_byte_span(S_buf)
        if (_spans_overlap(dst, _storage_byte_span(S_next))
                and (S_next.data_ptr() != S_buf.data_ptr() or S_next.stride() != S_buf.stride()
                     or S_next.element_size() != S_buf.element_size())):
            S_next = S_next.clone()
        if occ_ok is not None and _spans_overlap(dst, _storage_byte_span(occ_ok)):
            occ_ok = occ_ok.clone()
    row = S_buf.numel() // B if B else 0
    if (S_next.is_cuda and _HAS_TRITON
            and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and 0 < B < 2**31 and 0 < row <= 65535 * 256
            and all(t.is_contiguous() and not (t._is_zerotensor() or t.is_neg() or t.is_conj())
                    for t in (S_next, S_buf, occ_ok) if t is not None)):
        with torch.cuda.device(S_buf.device):
            _launch_g28b2(
                _g28b2_gdn2_occ_commit_kernel, "_g28b2_gdn2_occ_commit_kernel", (B, triton.cdiv(row, 256)),
                S_next, S_buf, occ_ok if occ_ok is not None else S_buf,
                ROW=row, BLOCK=256, HAS_OK=occ_ok is not None, num_warps=4,
            )
        torch.autograd.graph.increment_version(S_buf)
        return
    valid = S_next.abs() < float("inf")
    if occ_ok is not None:
        valid = occ_ok.reshape(B, 1, 1, 1) & valid
    torch.where(valid, S_next, S_buf, out=S_buf)


def g28b2_frame_quality(
    mask_logits: torch.Tensor,           # [B, 1, 1, H, W]
    occ_logits: torch.Tensor | None,     # [B, 1, 1]
    *,
    mode: str = "fg_conf",
    prompt_area: torch.Tensor | None = None,
    _rescue: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """NaN-safe [B] quality. Optional query-only (streak, previous area, admissible) state."""
    if not isinstance(mask_logits, torch.Tensor):
        raise TypeError(f"mask_logits must be a torch.Tensor, got {type(mask_logits)!r}")
    if mask_logits.is_complex() or not mask_logits.is_floating_point():
        raise TypeError(f"mask_logits must be a real floating-point tensor, got {mask_logits.dtype}")
    if mask_logits.ndim < 3:
        raise ValueError(f"mask_logits must have >= 3 dims [B, ..., H, W], got {tuple(mask_logits.shape)}")
    _check_tensor_storage_bounds(mask_logits, "mask_logits")
    ml_c = _materialize_clean(mask_logits)
    dev = ml_c.device
    B = int(ml_c.shape[0])
    if mode not in ("fg_conf", "occ_fg_conf"):
        raise ValueError(f"Unsupported quality_mode {mode!r}")
    logits = ml_c.detach().float().reshape(B, int(ml_c.shape[-2]), int(ml_c.shape[-1]))
    finite = _finite_rows(logits)
    probs = torch.sigmoid(logits)
    q, area = _fg_conf_and_area(probs)
    if occ_logits is not None:
        if not isinstance(occ_logits, torch.Tensor) or occ_logits.is_complex() or not occ_logits.is_floating_point():
            raise TypeError(f"occ_logits must be a real floating-point tensor, got {type(occ_logits)!r}")
        if occ_logits.device != dev:
            raise ValueError(f"occ_logits expected device {dev}, got {occ_logits.device}")
        _check_tensor_storage_bounds(occ_logits, "occ_logits")
        occ_c = _materialize_clean(occ_logits)
        if int(occ_c.shape[0]) != B or int(occ_c.numel()) < B:
            raise ValueError(f"occ_logits shape {tuple(occ_c.shape)} incompatible with batch B={B}")
        occ = occ_c.detach().float().reshape(B, -1)
        finite = finite & _finite_rows(occ)
        if mode == "occ_fg_conf":
            fg_conf = q
            occ_prob = occ[:, 0].clamp(-40., 40.).sigmoid()
            q = fg_conf * occ_prob
    if prompt_area is not None:
        if not isinstance(prompt_area, torch.Tensor) or prompt_area.is_complex():
            raise TypeError(f"prompt_area must be a real tensor, got {type(prompt_area)!r}")
        if prompt_area.device != dev:
            raise ValueError(f"prompt_area expected device {dev}, got {prompt_area.device}")
        _check_tensor_storage_bounds(prompt_area, "prompt_area")
        pa_c = _materialize_clean(prompt_area).detach().float()
        if tuple(int(s) for s in pa_c.shape) != (B,):
            raise ValueError(f"prompt_area expected shape {(B,)}, got {tuple(pa_c.shape)}")
        finite = finite & (pa_c.abs() < float("inf"))
        if mode == "occ_fg_conf":
            bad = (pa_c > 0) & ((area < 0.25 * pa_c) | (area > 4.0 * pa_c))
            if _rescue is not None and occ_logits is not None:
                streak, prev, admissible = _rescue
                candidate = (bad & finite & admissible & (area >= 0.0625 * pa_c) & (area <= 16. * pa_c)
                             & (occ_prob >= 0.90) & (fg_conf >= 0.85))
                stable = (prev > 0) & (area >= 0.5 * prev) & (area <= 2. * prev)
                # A jump starts a new run at one. All non-candidates break the run.
                streak.copy_(torch.where(candidate, torch.where(stable, streak + 1, 1), 0))
                prev.copy_(torch.where(candidate, area, 0.))
                return torch.where(streak >= 2, q.clamp(max=0.16), torch.where(finite & ~bad, q, 0.))
            finite = finite & ~bad
    return torch.where(finite, q, 0.)


# =============================================================================
# 2. Pure-Triton 3.9 `sm_103a` SRAM Kernels (0/0/0 B Spills, <=99 KiB SMEM, 0 Atomics/div64/PredBar)
# =============================================================================

if _HAS_TRITON:
    from triton.language.extra.cuda import libdevice

    _TRITON_INTERPRET = tl.constexpr(triton.knobs.runtime.interpret)

    @triton.jit
    def _cast_rn(value, dtype: tl.constexpr):
        if _TRITON_INTERPRET and dtype == tl.bfloat16:
            # The interpreter truncates FP32 -> BF16. Match CUDA round-to-nearest-even.
            bits = value.to(tl.uint32, bitcast=True)
            rounded = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
            return rounded.to(tl.uint16).to(tl.bfloat16, bitcast=True)
        else:
            return value.to(dtype)

    @triton.jit
    def _g28b2_qm_bias_and_absent_kernel(
        coarse_ptr, scale_ptr, bias_out, absent_out, N,
        Q: tl.constexpr, N_FG: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        s_fg = tl.load(scale_ptr).to(tl.float32)
        s_bg = tl.load(scale_ptr + 1).to(tl.float32)
        absent_sum = tl.zeros((), dtype=tl.float32)
        for n0 in range(0, tl.cast(N, tl.int64), BLOCK_N):
            offs = tl.cast(n0, tl.int64) + tl.arange(0, BLOCK_N).to(tl.int64)
            n_mask = offs < N
            z = tl.load(coarse_ptr + b * N + offs, mask=n_mask, other=0.0).to(tl.float32)
            # Clamp before evaluating exp(-z), even on lanes that saturate to zero.
            safe_z = tl.maximum(z, -88.72283, propagate_nan=tl.PropagateNan.ALL)
            # Match eager CUDA sigmoid's expf and division. tl.sigmoid lowers
            # to ex2.approx and div.full, which can change the FP32 reduction.
            if _TRITON_INTERPRET:
                exp_neg = tl.exp(-safe_z)
            else:
                exp_neg = libdevice.exp(-safe_z)
            p = tl.where(z < -88.72283, 0.0, tl.div_rn(1.0, 1.0 + exp_neg))
            absent_sum += tl.sum(tl.where(n_mask, 1.0 - p, 0.0), axis=0)
            fg = tl.log(tl.maximum(p, 1e-3, propagate_nan=tl.PropagateNan.ALL))
            bg = tl.log(tl.maximum(1.0 - p, 1e-3, propagate_nan=tl.PropagateNan.ALL))
            b_fg = _cast_rn(s_fg * fg, bias_out.dtype.element_ty)
            b_bg = _cast_rn(s_bg * bg, bias_out.dtype.element_ty)
            for q in tl.static_range(Q):
                tl.store(bias_out + (b * Q + q) * N + offs, b_fg if q < N_FG else b_bg, mask=n_mask)
        # Match the standalone blend without rounding the mean back through 1.0.
        deficit = tl.div_rn(absent_sum, tl.cast(N, tl.float32))
        tl.store(absent_out + b, deficit)

    @triton.jit
    def _g28b2_qm_absent_sink_blend_kernel(
        q_ptr, tok_ptr, pfg_ptr, sp_ptr, N,
        Q: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr,
        SQRT_D: tl.constexpr, HAS_ABSENT: tl.constexpr = False,
    ):
        b = tl.program_id(0).to(tl.int64)
        q = tl.program_id(1).to(tl.int64)
        if HAS_ABSENT:
            absent = tl.load(pfg_ptr + b)
        else:
            # Sum deficits directly so small late deficits survive near saturation.
            absent_sum = tl.zeros((), dtype=tl.float32)
            for n0 in range(0, tl.cast(N, tl.int64), BLOCK_N):
                offs = tl.cast(n0, tl.int64) + tl.arange(0, BLOCK_N).to(tl.int64)
                n_mask = offs < N
                p = tl.load(pfg_ptr + b * N + offs, mask=n_mask, other=1.0).to(tl.float32)
                absent_sum += tl.sum(tl.where(n_mask, 1.0 - p, 0.0), axis=0)
            absent = tl.div_rn(absent_sum, tl.cast(N, tl.float32))
        d = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = d < D
        tok_f = tl.load(tok_ptr + d, mask=mask, other=0.0).to(tl.float32)
        has_abs = absent > 0.0
        row_off = (b * Q + q) * D + d
        qp_f = tl.load(q_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
        dot = tl.sum(qp_f * tok_f, axis=0)
        if D == 256 and not HAS_ABSENT and sp_ptr.dtype.element_ty == tl.float32:
            # Exact power-of-two reciprocal for the 128M refiner.
            score = dot * 0.0625
        else:
            score = tl.div_rn(dot, tl.full((), SQRT_D, tl.float32))
        pos = tl.where(score >= 0.0, score, 0.0)
        safe_pos = tl.where(has_abs, pos, 0.0)
        odds = safe_pos * absent
        is_inf = odds == float("inf")
        safe_odds = tl.where(is_inf, 0.0, odds)
        mass_f = tl.where(is_inf, 1.0, tl.div_rn(safe_odds, 1.0 + safe_odds))
        sp = tl.load(sp_ptr + row_off, mask=mask, other=0.0)
        mass = _cast_rn(mass_f, sp.dtype)
        use_sink = has_abs & (mass > 0)
        tok_cast = _cast_rn(tok_f, sp.dtype)
        safe_tok = tl.where(use_sink, tok_cast, sp)
        safe_mass = tl.where(use_sink, mass, tl.zeros_like(mass))
        if _TRITON_INTERPRET and sp.dtype == tl.bfloat16:
            # Interpreter BF16 binary operations act on uint16 storage.
            # Round each operation separately as in the non-fused CUDA arithmetic.
            delta = _cast_rn(safe_tok.to(tl.float32) - sp.to(tl.float32), sp.dtype)
            update = _cast_rn(safe_mass.to(tl.float32) * delta.to(tl.float32), sp.dtype)
            blended = _cast_rn(sp.to(tl.float32) + update.to(tl.float32), sp.dtype)
        else:
            delta = safe_tok - sp
            blended = sp + safe_mass * delta
        weight = safe_mass.to(tl.float32)
        stable = sp.to(tl.float32) * (1.0 - weight) + safe_tok.to(tl.float32) * weight
        blended = tl.where(tl.abs(delta.to(tl.float32)) < float("inf"), blended, _cast_rn(stable, sp.dtype))
        out = tl.where(use_sink, blended, sp)
        tl.store(sp_ptr + row_off, out, mask=mask)

    @triton.jit
    def _g28b2_gdn2_occ_freeze_kernel(
        occ_ptr, scale_ptr, bias_ptr, a_ptr, sb_ptr, w_ptr, ok_ptr,
        OCC_STRIDE: tl.constexpr, H: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        ol = tl.load(occ_ptr + b * OCC_STRIDE).to(tl.float32)
        sc = tl.load(scale_ptr).to(tl.float32)
        bi = tl.load(bias_ptr).to(tl.float32)
        ol_ok = (ol == ol) & (tl.abs(ol) < float("inf"))
        sc_ok = (sc == sc) & (tl.abs(sc) < float("inf"))
        bi_ok = (bi == bi) & (tl.abs(bi) < float("inf"))
        ok = ol_ok & sc_ok & bi_ok
        tl.store(ok_ptr + b, ok, mask=h == 0)
        # Triton 3.9 sigmoid evaluates exp(-z). Match FP32 saturation
        # beyond log(FLT_MAX) without overflowing the exponential.
        z = sc * ol + bi
        g_vis = tl.where(ok & (z >= -88.72283), tl.sigmoid(tl.maximum(z, -88.72283)), 0.0)
        d = tl.arange(0, BLOCK_D).to(tl.int64)
        offset = (b * H + h) * D + d
        a = tl.load(a_ptr + offset, d < D, 0.)
        sb = tl.load(sb_ptr + offset, d < D, 0.)
        w = tl.load(w_ptr + offset, d < D, 0.)
        tl.store(a_ptr + offset, 1.0 - g_vis * (1.0 - a), d < D)
        tl.store(sb_ptr + offset, tl.sqrt(tl.maximum(g_vis, 1e-12)) * sb, d < D)
        tl.store(w_ptr + offset, g_vis * w, d < D)

    @triton.jit
    def _g28b2_gdn2_occ_commit_kernel(
        next_ptr, state_ptr, ok_ptr, ROW: tl.constexpr, BLOCK: tl.constexpr, HAS_OK: tl.constexpr = True,
    ):
        # Fuse both predicates into the existing post-scan commit. Invalid rows
        # issue no writes, even for the small update from the PR-2K sqrt floor.
        b = tl.program_id(0).to(tl.int64)
        if HAS_OK:
            if not tl.load(ok_ptr + b):
                return
        pid = tl.program_id(1).to(tl.int64)
        i = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        offset = b * ROW + i
        value = tl.load(next_ptr + offset, i < ROW, 0.)
        tl.store(state_ptr + offset, value, (i < ROW) & (tl.abs(value) < float("inf")))

    @triton.jit(do_not_specialize=["M", "C"])
    def _g28b2_rmsnorm_fwd_kernel(
        x_ptr,          # [M, C] bf16/fp32
        w_ptr,          # [C] bf16/fp32
        y_ptr,          # [M, C] bf16
        M,
        C,
        eps,
        BLOCK_C: tl.constexpr,
    ):
        """1-pass zero-spill `RMSNorm` (`[M, C] -> [M, C]`, `0` intermediate FP32 HBM tensor)."""
        row = tl.program_id(0).to(tl.int64)
        C64 = tl.full((), C, tl.int64)
        offs_c = tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        offs_c64 = offs_c.to(tl.int64)

        x = tl.load(x_ptr + row * C64 + offs_c64, mask=mask_c, other=0.0).to(tl.float32)
        c_f = tl.full((), C, tl.float32)
        msq = tl.sum(tl.where(mask_c, x * x, 0.0), axis=0) / c_f
        rstd = tl.rsqrt(msq + eps)
        w = tl.load(w_ptr + offs_c64, mask=mask_c, other=0.0).to(tl.float32)
        y = (x * rstd * w).to(y_ptr.dtype.element_ty)
        tl.store(y_ptr + row * C64 + offs_c64, y, mask=mask_c)

    @triton.jit(do_not_specialize=["N_EL"])
    def _g28b2_relu2_fwd_kernel(
        x_ptr,          # [N_EL] bf16/fp32
        y_ptr,          # [N_EL] bf16/fp32
        N_EL,
        BLOCK_E: tl.constexpr,
    ):
        """1-pass `y = max(x, 0)^2` (`0.0`-ULP BF16 parity vs `F.relu(x).square()`, `-503 MB/frame @ 1024^2`)."""
        pid = tl.program_id(0).to(tl.int64)
        N64 = tl.full((), N_EL, tl.int64)
        offs = pid * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)
        mask = offs < N64
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        # Preserve exact BF16 intermediate rounding of `r = F.relu(x); r * r`:
        zero_x = tl.zeros((BLOCK_E,), dtype=tl.float32).to(x.dtype)
        r = tl.where(x > zero_x, x, zero_x)
        # Note: on NaN, `F.relu(nan)` propagates `nan`; `x != x` preserves IEEE NaN propagation identically!
        is_nan = x != x
        r = tl.where(is_nan, x, r)
        y = r * r
        tl.store(y_ptr + offs, y, mask=mask)

    @triton.jit(do_not_specialize=["H", "W", "C", "C3", "C2", "HW", "BHW"])
    def _g28b2_hyena_dw3x3_kt3_ring_kernel(
        qkv_blc_ptr,    # [B, H, W, 3*C] bf16
        hist_ring_ptr,  # [2, B, H, W, 3*C] bf16 circular 2-slot history
        w2d_ptr,        # [9, 3*C] fp32
        b2d_ptr,        # [3*C] fp32
        wt_ptr,         # [3, 3*C] fp32
        bt_ptr,         # [3*C] fp32
        step_ptr,       # [1] int64 or int32 device step counter (low bit `step & 1` read directly!)
        qk_out_ptr,     # [B*H*W, 2*C] bf16
        v_out_ptr,      # [B*H*W, C] bf16
        H,
        W,
        C,
        C3,
        C2,
        HW,
        BHW,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-shift circular `dw3x3 + kt=3` reading `BLC` QKV directly (`0` permute, `0` div64, `0` ATen `%`)."""
        pid_hw = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_b = tl.program_id(2)

        y = pid_hw // W
        x = pid_hw - y * W

        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C3
        offs_c64 = offs_c.to(tl.int64)
        C3_64 = tl.full((), C3, tl.int64)
        HW_64 = tl.full((), HW, tl.int64)
        BHW_64 = tl.full((), BHW, tl.int64)
        b64 = pid_b.to(tl.int64)
        pix64 = b64 * HW_64 + pid_hw.to(tl.int64)

        acc2d = tl.load(b2d_ptr + offs_c64, mask=mask_c, other=0.0).to(tl.float32)

        W64 = tl.full((), W, tl.int64)
        for dy in tl.static_range(-1, 2):
            yy = y + dy
            vy = (yy >= 0) & (yy < H)
            yy_cl = tl.maximum(tl.minimum(yy, H - 1), 0).to(tl.int64)
            for dx in tl.static_range(-1, 2):
                xx = x + dx
                vxy = vy & (xx >= 0) & (xx < W)
                k_idx = (dy + 1) * 3 + (dx + 1)
                w_k = tl.load(w2d_ptr + k_idx * C3_64 + offs_c64, mask=mask_c, other=0.0).to(tl.float32)
                n_hw = yy_cl * W64 + tl.maximum(tl.minimum(xx, W - 1), 0).to(tl.int64)
                in_ptr = qkv_blc_ptr + (b64 * HW_64 + n_hw) * C3_64 + offs_c64
                val = tl.load(in_ptr, mask=mask_c & vxy, other=0.0).to(tl.float32)
                acc2d = acc2d + val * w_k

        cur_bf = acc2d.to(tl.bfloat16)
        cur_f = cur_bf.to(tl.float32)

        # Two's-complement invariant: `(step_i64 & 1) == (int32(step_i64) & 1)` for ALL 64-bit integers (`0` div64!)
        step_lo = tl.load(step_ptr).to(tl.int32) & 1
        slot_cur = step_lo.to(tl.int64)
        slot_prev = (1 - step_lo).to(tl.int64)

        p_cur = hist_ring_ptr + (slot_cur * BHW_64 + pix64) * C3_64 + offs_c64
        p_prv = hist_ring_ptr + (slot_prev * BHW_64 + pix64) * C3_64 + offs_c64
        lag2 = tl.load(p_cur, mask=mask_c, other=0.0).to(tl.float32)
        lag1 = tl.load(p_prv, mask=mask_c, other=0.0).to(tl.float32)
        tl.store(p_cur, cur_bf, mask=mask_c & (tl.abs(cur_f) < float("inf")))

        wt0 = tl.load(wt_ptr + 0 * C3_64 + offs_c64, mask=mask_c, other=0.0).to(tl.float32)
        wt1 = tl.load(wt_ptr + 1 * C3_64 + offs_c64, mask=mask_c, other=0.0).to(tl.float32)
        wt2 = tl.load(wt_ptr + 2 * C3_64 + offs_c64, mask=mask_c, other=0.0).to(tl.float32)
        bt_v = tl.load(bt_ptr + offs_c64, mask=mask_c, other=0.0).to(tl.float32)
        st_f = (lag2 * wt0 + lag1 * wt1 + cur_f * wt2 + bt_v).to(tl.bfloat16)

        is_qk = offs_c < C2
        is_v = (offs_c >= C2) & mask_c
        C2_64 = tl.full((), C2, tl.int64)
        C_64 = tl.full((), C, tl.int64)
        tl.store(qk_out_ptr + pix64 * C2_64 + offs_c64, st_f, mask=is_qk)
        v_c64 = (offs_c - C2).to(tl.int64)
        tl.store(v_out_ptr + pix64 * C_64 + v_c64, st_f, mask=is_v)

    @triton.jit(do_not_specialize=["C", "HW"])
    def _g28b2_hyena_qknorm_gate_nchw_kernel(
        qk_blc_ptr,     # [B*H*W, 2*C] bf16
        in_norm_w_ptr,  # [C] fp32/bf16
        z_nchw_ptr,     # [B, C, 1, H, W] bf16
        C,
        HW,
        eps,
        BLOCK_C: tl.constexpr,
    ):
        """Per-pixel channel-wise `L2_norm(q) * silu(k) + RMSNorm(in_norm_w) -> NCHW [B, C, 1, H, W]` (`0` div64)."""
        pid_hw = tl.program_id(0)
        pid_b = tl.program_id(1)
        C_64 = tl.full((), C, tl.int64)
        HW_64 = tl.full((), HW, tl.int64)
        b64 = pid_b.to(tl.int64)
        hw64 = pid_hw.to(tl.int64)
        pix64 = b64 * HW_64 + hw64

        offs_c = tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        offs_c64 = offs_c.to(tl.int64)

        base_qk = qk_blc_ptr + pix64 * (2 * C_64)
        q = tl.load(base_qk + offs_c64, mask=mask_c, other=0.0).to(tl.float32)
        k = tl.load(base_qk + C_64 + offs_c64, mask=mask_c, other=0.0).to(tl.float32)

        q_sq = tl.sum(tl.where(mask_c, q * q, 0.0), axis=0)
        q_rstd = tl.rsqrt(tl.maximum(q_sq, 1.0e-24))
        g = (q * q_rstd) * (k * tl.sigmoid(k))

        c_f = tl.full((), C, tl.float32)
        g_msq = tl.sum(tl.where(mask_c, g * g, 0.0), axis=0) / c_f
        z_rstd = tl.rsqrt(g_msq + eps)
        nw = tl.load(in_norm_w_ptr + offs_c64, mask=mask_c, other=0.0).to(tl.float32)
        z = (g * z_rstd * nw).to(tl.bfloat16)

        out_ptrs = z_nchw_ptr + (b64 * C_64 + offs_c64) * HW_64 + hw64
        tl.store(out_ptrs, z, mask=mask_c)

    @triton.jit(do_not_specialize=["C", "HW", "BHW"])
    def _g28b2_nchw_to_blc_ring_write_kernel(
        h_nchw_ptr,     # [B, C, 1, H, W] bf16
        h_ring_ptr,     # [W_T, B*H*W, C] bf16
        step_ptr,       # [1] int64 or int32 (W_T is power-of-2 -> `step_lo & (W_T - 1)`, `0` div64!)
        C,
        HW,
        BHW,
        W_T: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Coalesced 2D-tiled `NCHW -> BLC` ring slot write (`h_ring[step & (W_T - 1)]`, `0` scatter_, `0` div64)."""
        pid_hw = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_b = tl.program_id(2)

        head_slot = (tl.load(step_ptr).to(tl.int32) & (W_T - 1)).to(tl.int64)

        offs_hw = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_hw = offs_hw < HW
        mask_c = offs_c < C
        mask = mask_c[:, None] & mask_hw[None, :]

        b64 = pid_b.to(tl.int64)
        C64 = tl.full((), C, tl.int64)
        HW64 = tl.full((), HW, tl.int64)
        BHW64 = tl.full((), BHW, tl.int64)

        in_ptrs = h_nchw_ptr + (b64 * C64 + offs_c[:, None].to(tl.int64)) * HW64 + offs_hw[None, :].to(tl.int64)
        tile = tl.load(in_ptrs, mask=mask, other=0.0)
        tile_t = tl.trans(tile).to(h_ring_ptr.dtype.element_ty)

        pix64 = b64 * HW64 + offs_hw[:, None].to(tl.int64)
        out_ptrs = h_ring_ptr + (head_slot * BHW64 + pix64) * C64 + offs_c[None, :].to(tl.int64)
        valid = tl.abs(tile_t.to(tl.float32)) < float("inf")
        tl.store(out_ptrs, tile_t, mask=mask_hw[:, None] & mask_c[None, :] & valid)

    @triton.jit(do_not_specialize=["C", "BHW"])
    def _g28b2_hyena_t1_post_fft_kernel(
        h_ring_ptr,     # [W_T, B*H*W, C] bf16
        kt_table_ptr,   # [W_T, W_T, C] fp32
        sc_t_ptr,       # [C] fp32
        v_blc_ptr,      # [B*H*W, C] bf16
        out_norm_w_ptr, # [C] fp32/bf16
        step_ptr,       # [1] int64 or int32 (`step_lo & (W_T - 1)`)
        y_blc_ptr,      # [B*H*W, C] bf16
        C,
        BHW,
        eps,
        W_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused 16-tap BF16 `h_ring` causal dot + `shortcut_t` + `sigmoid(v)` + `out_norm -> BLC` (`0` ring shifts!)."""
        pix = tl.program_id(0)
        pix64 = pix.to(tl.int64)
        C64 = tl.full((), C, tl.int64)
        BHW64 = tl.full((), BHW, tl.int64)

        head_slot = (tl.load(step_ptr).to(tl.int32) & (W_T - 1)).to(tl.int64)

        offs_c = tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        offs_c64 = offs_c.to(tl.int64)

        kt_base = kt_table_ptr + head_slot * (W_T * C64)
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for s in range(0, W_T):
            s64 = s.to(tl.int64)
            h_s = tl.load(h_ring_ptr + (s64 * BHW64 + pix64) * C64 + offs_c64, mask=mask_c, other=0.0).to(tl.float32)
            k_s = tl.load(kt_base + s64 * C64 + offs_c64, mask=mask_c, other=0.0).to(tl.float32)
            acc = acc + h_s * k_s

        h_cur = tl.load(h_ring_ptr + (head_slot * BHW64 + pix64) * C64 + offs_c64, mask=mask_c, other=0.0).to(tl.float32)
        sc_t = tl.load(sc_t_ptr + offs_c64, mask=mask_c, other=0.0).to(tl.float32)
        v_val = tl.load(v_blc_ptr + pix64 * C64 + offs_c64, mask=mask_c, other=0.0).to(tl.float32)
        gated = tl.sigmoid(v_val) * (acc + sc_t * h_cur)

        c_f = tl.full((), C, tl.float32)
        msq = tl.sum(tl.where(mask_c, gated * gated, 0.0), axis=0) / c_f
        rstd = tl.rsqrt(msq + eps)
        nw = tl.load(out_norm_w_ptr + offs_c64, mask=mask_c, other=0.0).to(tl.float32)
        y = (gated * rstd * nw).to(tl.bfloat16)
        tl.store(y_blc_ptr + pix64 * C64 + offs_c64, y, mask=mask_c)

    @triton.jit(do_not_specialize=["L", "H", "R_PRE"])
    def _g28b2_fa3d_q_prep_bhld_kernel(
        q_blhd_ptr,     # [B, L, H, D] bf16
        q_norm_w_ptr,   # [D] fp32/bf16
        cos_ptr,        # [L - R_PRE, D//2] fp32
        sin_ptr,        # [L - R_PRE, D//2] fp32
        q_bhld_ptr,     # [B, H, L, D] bf16 contiguous!
        L,
        H,
        R_PRE,
        eps,
        USE_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        HALF_D: tl.constexpr,
    ):
        """Fused `Q-RMSNorm + 3D-RoPE + BLHD -> Contiguous BHLD` (`0` transpose_copy!)."""
        pid_l = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_b = tl.program_id(2)

        l64 = pid_l.to(tl.int64)
        h64 = pid_h.to(tl.int64)
        b64 = pid_b.to(tl.int64)
        L64 = tl.full((), L, tl.int64)
        H64 = tl.full((), H, tl.int64)
        D64 = tl.full((), 2 * HALF_D, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)

        offs_h = tl.arange(0, HALF_D).to(tl.int64)
        in_base = q_blhd_ptr + ((b64 * L64 + l64) * H64 + h64) * D64
        x0 = tl.load(in_base + offs_h).to(tl.float32)
        x1 = tl.load(in_base + HD64 + offs_h).to(tl.float32)

        if USE_NORM:
            d_f = tl.full((), 2 * HALF_D, tl.float32)
            msq = tl.sum(x0 * x0 + x1 * x1, axis=0) / d_f
            rstd = tl.rsqrt(msq + eps)
            w0 = tl.load(q_norm_w_ptr + offs_h).to(tl.float32)
            w1 = tl.load(q_norm_w_ptr + HD64 + offs_h).to(tl.float32)
            x0 = x0 * rstd * w0
            x1 = x1 * rstd * w1

        if USE_ROPE:
            is_pat = pid_l >= R_PRE
            pat_idx = tl.maximum(pid_l - R_PRE, 0).to(tl.int64)
            c_v = tl.load(cos_ptr + pat_idx * HD64 + offs_h, mask=is_pat, other=1.0).to(tl.float32)
            s_v = tl.load(sin_ptr + pat_idx * HD64 + offs_h, mask=is_pat, other=0.0).to(tl.float32)
            r0 = x0 * c_v - x1 * s_v
            r1 = x1 * c_v + x0 * s_v
            x0 = tl.where(is_pat, r0, x0)
            x1 = tl.where(is_pat, r1, x1)

        out_base = q_bhld_ptr + ((b64 * H64 + h64) * L64 + l64) * D64
        tl.store(out_base + offs_h, x0.to(tl.bfloat16))
        tl.store(out_base + HD64 + offs_h, x1.to(tl.bfloat16))

    @triton.jit(do_not_specialize=["L", "Hkv", "TOT_L", "SLOT_OFF", "R_PRE"])
    def _g28b2_fa3d_kv_prep_stage_bhld_kernel(
        k_ptr,          # [B, L, Hkv, D] (contiguous if PACKED_KV=False, or [B, L, 2, Hkv, D] base if PACKED_KV=True!)
        v_ptr,          # [B, L, Hkv, D] (unused when PACKED_KV=True)
        k_norm_w_ptr,   # [D] fp32/bf16
        cos_ptr,        # [L - R_PRE, D//2] fp32
        sin_ptr,        # [L - R_PRE, D//2] fp32
        v0_bhld_ptr,    # [B, Hkv, L, D] bf16 (when HAS_V0)
        v_lam_ptr,      # [Hkv] or [1] (when HAS_V0)
        buf_k_ptr,      # [B, Hkv, TOT_L, D] bf16 KV bank!
        buf_v_ptr,      # [B, Hkv, TOT_L, D] bf16 KV bank!
        v_save_ptr,     # [B, Hkv, L, D] bf16 (when SAVE_V_BHLD)
        L,
        Hkv,
        TOT_L,
        SLOT_OFF,
        R_PRE,
        eps,
        PACKED_KV: tl.constexpr,
        USE_K_NORM: tl.constexpr,
        USE_V_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        HAS_V0: tl.constexpr,
        LAM_PER_HEAD: tl.constexpr,
        SAVE_V_BHLD: tl.constexpr,
        HALF_D: tl.constexpr,
        stage_ptr=None,
    ):
        """Fused `K-Norm + K-RoPE + V-RMSNorm + v0_resid + Direct BHLD KV-Bank Stage`!

        When `PACKED_KV=True`, reads `k` and `v` directly from `[B, L, 2, Hkv, D]` (`F.linear(h_kv, w_kv_cat)`),
        eliminating BOTH `kv_cat[:, :, 0].contiguous()` and `kv_cat[:, :, 1].contiguous()` split copies (`sweep3` §B.1)!
        """
        pid_l = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_b = tl.program_id(2)

        l64 = pid_l.to(tl.int64)
        h64 = pid_h.to(tl.int64)
        b64 = pid_b.to(tl.int64)
        L64 = tl.full((), L, tl.int64)
        H64 = tl.full((), Hkv, tl.int64)
        TOT64 = tl.full((), TOT_L, tl.int64)
        OFF64 = tl.full((), SLOT_OFF, tl.int64)
        if stage_ptr is not None:
            OFF64 += tl.load(stage_ptr + b64).to(tl.int64) * L64
        D64 = tl.full((), 2 * HALF_D, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)
        d_f = tl.full((), 2 * HALF_D, tl.float32)

        offs_h = tl.arange(0, HALF_D).to(tl.int64)
        if PACKED_KV:
            bl64 = (b64 * L64 + l64) * (2 * H64)
            k_in_off = (bl64 + h64) * D64
            v_in_off = (bl64 + H64 + h64) * D64
            k0 = tl.load(k_ptr + k_in_off + offs_h).to(tl.float32)
            k1 = tl.load(k_ptr + k_in_off + HD64 + offs_h).to(tl.float32)
            v0 = tl.load(k_ptr + v_in_off + offs_h).to(tl.float32)
            v1 = tl.load(k_ptr + v_in_off + HD64 + offs_h).to(tl.float32)
        else:
            in_off = ((b64 * L64 + l64) * H64 + h64) * D64
            k0 = tl.load(k_ptr + in_off + offs_h).to(tl.float32)
            k1 = tl.load(k_ptr + in_off + HD64 + offs_h).to(tl.float32)
            v0 = tl.load(v_ptr + in_off + offs_h).to(tl.float32)
            v1 = tl.load(v_ptr + in_off + HD64 + offs_h).to(tl.float32)

        if USE_K_NORM:
            kmsq = tl.sum(k0 * k0 + k1 * k1, axis=0) / d_f
            krstd = tl.rsqrt(kmsq + eps)
            kw0 = tl.load(k_norm_w_ptr + offs_h).to(tl.float32)
            kw1 = tl.load(k_norm_w_ptr + HD64 + offs_h).to(tl.float32)
            k0 = k0 * krstd * kw0
            k1 = k1 * krstd * kw1

        if USE_ROPE:
            is_pat = pid_l >= R_PRE
            pat_idx = tl.maximum(pid_l - R_PRE, 0).to(tl.int64)
            c_v = tl.load(cos_ptr + pat_idx * HD64 + offs_h, mask=is_pat, other=1.0).to(tl.float32)
            s_v = tl.load(sin_ptr + pat_idx * HD64 + offs_h, mask=is_pat, other=0.0).to(tl.float32)
            rk0 = k0 * c_v - k1 * s_v
            rk1 = k1 * c_v + k0 * s_v
            k0 = tl.where(is_pat, rk0, k0)
            k1 = tl.where(is_pat, rk1, k1)

        if USE_V_NORM:
            vmsq = tl.sum(v0 * v0 + v1 * v1, axis=0) / d_f
            vrstd = tl.rsqrt(vmsq + eps)
            v0 = (v0 * vrstd).to(tl.bfloat16).to(tl.float32)
            v1 = (v1 * vrstd).to(tl.bfloat16).to(tl.float32)

        if HAS_V0:
            lam = tl.sigmoid(tl.load(v_lam_ptr + (h64 if LAM_PER_HEAD else 0)).to(tl.float32))
            v0_off = ((b64 * H64 + h64) * L64 + l64) * D64
            rv0 = tl.load(v0_bhld_ptr + v0_off + offs_h).to(tl.float32)
            rv1 = tl.load(v0_bhld_ptr + v0_off + HD64 + offs_h).to(tl.float32)
            v0 = (1.0 - lam) * v0 + lam * rv0
            v1 = (1.0 - lam) * v1 + lam * rv1

        vb0 = v0.to(tl.bfloat16)
        vb1 = v1.to(tl.bfloat16)

        dst_off = ((b64 * H64 + h64) * TOT64 + (OFF64 + l64)) * D64
        tl.store(buf_k_ptr + dst_off + offs_h, k0.to(tl.bfloat16))
        tl.store(buf_k_ptr + dst_off + HD64 + offs_h, k1.to(tl.bfloat16))
        tl.store(buf_v_ptr + dst_off + offs_h, vb0)
        tl.store(buf_v_ptr + dst_off + HD64 + offs_h, vb1)

        if SAVE_V_BHLD:
            sv_off = ((b64 * H64 + h64) * L64 + l64) * D64
            tl.store(v_save_ptr + sv_off + offs_h, vb0)
            tl.store(v_save_ptr + sv_off + HD64 + offs_h, vb1)

    @triton.jit
    def _g28b2_age_plan_kernel(step, phys, qual, now, quality, threshold,
                               next_step, next_phys, next_qual, next_valid, keep, accept, fifo_dst=None,
                               PROTECT_RECENT: tl.constexpr = 0):
        """One warp per object. The prompt is timestamp zero, empty rows are -1."""
        tl.static_assert(0 <= PROTECT_RECENT and PROTECT_RECENT < 14)
        b = tl.program_id(0)
        j = tl.arange(0, 16)
        off = b * 14 + j
        live = j < 14
        t = tl.load(now)
        s = tl.load(step + off, live, -1)
        p = tl.load(phys + off, live, 0)
        q = tl.load(qual + off, live, 0.)
        n = tl.sum((s >= 0).to(tl.int32), 0)
        if fifo_dst is not None:
            # FIFO always keeps valid entries right-aligned in chronological
            # order. The first row is either empty or the oldest live row.
            victim = 0
            spare = tl.load(phys + b * 14)
        else:
            left = tl.load(step + off - 1, (j > 0) & live, 0)
            right = tl.load(step + off + 1, j < 13, t)
            # z = age**(5/8), with integer subtraction before FP64 conversion.
            a = (t - tl.maximum(left, 0)).to(tl.float64)
            c = (t - tl.maximum(right, 0)).to(tl.float64)
            za = tl.sqrt(a) * tl.sqrt(tl.sqrt(tl.sqrt(a)))
            zc = tl.sqrt(c) * tl.sqrt(tl.sqrt(tl.sqrt(c)))
            score = (za - zc) * (0.25 + 0.75 * q.to(tl.float64))
            rank = tl.where(j < 14 - PROTECT_RECENT, tl.where(s < 0, -1., score), float("inf"))
            victim = tl.argmin(rank, axis=0, tie_break_left=True)
            spare = tl.where(n < 14, n.to(tl.int64), 105 - tl.sum(p, 0))
        x = tl.load(quality + b).to(tl.float32)
        ok = (x >= threshold) & (x <= 1.)
        src = j + (j >= victim).to(tl.int32)
        tl.store(keep + b * 13 + j, src, j < 13)
        tl.store(accept + b, ok)
        if fifo_dst is not None:
            tl.store(fifo_dst + b, tl.where(ok & (n == 14), spare, -1))
        src_off = b * 14 + src
        ns = tl.load(step + src_off, j < 13, t)
        np = tl.load(phys + src_off, j < 13, spare)
        nq = tl.load(qual + src_off, j < 13, x)
        result = tl.where(ok, ns, s)
        tl.store(next_step + off, result, live)
        tl.store(next_valid + off, result >= 0, live)
        tl.store(next_phys + off, tl.where(ok, np, p), live)
        tl.store(next_qual + off, tl.where(ok, nq, q), live)

    @triton.jit(do_not_specialize=["Hkv", "TOT_L", "L0", "L_SLOT", "M_CAP", "D_DIM"])
    def _g28b2_kv_bank_commit_slot_kernel(
        buf_k_ptr,      # [B, Hkv, TOT_L, D] bf16
        buf_v_ptr,      # [B, Hkv, TOT_L, D] bf16
        dst_slot_ptr,   # [B] int64 evicted physical slot in [0, M-1]
        Hkv,
        TOT_L,
        L0,
        L_SLOT,
        M_CAP,
        D_DIM,
        PER_SAMPLE_SLOT: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Zero-`scatter_` `6 TB/s` coalesced KV-bank slot copy from scratch slot `M` to evicted slot `p[b]`."""
        pid_e = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        pid_b = tl.program_id(2).to(tl.int64)

        slot_idx = tl.load(dst_slot_ptr + (pid_b if PER_SAMPLE_SLOT else 0)).to(tl.int64)
        M64 = tl.full((), M_CAP, tl.int64)
        slot_ok = (slot_idx >= 0) & (slot_idx < M64)
        slot_safe = tl.where(slot_ok, slot_idx, 0)
        D64 = tl.full((), D_DIM, tl.int64)
        SLOT_LD64 = tl.full((), L_SLOT, tl.int64) * D64
        TOT_LD64 = tl.full((), TOT_L, tl.int64) * D64
        L0_D64 = tl.full((), L0, tl.int64) * D64
        SRC_OFF64 = L0_D64 + M64 * SLOT_LD64

        offs_e64 = pid_e * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)
        mask_e = (offs_e64 < SLOT_LD64) & slot_ok
        bh64 = pid_b * tl.full((), Hkv, tl.int64) + pid_h

        src_base = bh64 * TOT_LD64 + SRC_OFF64 + offs_e64
        dst_base = bh64 * TOT_LD64 + L0_D64 + slot_safe * SLOT_LD64 + offs_e64

        vk = tl.load(buf_k_ptr + src_base, mask=mask_e, other=0.0)
        vv = tl.load(buf_v_ptr + src_base, mask=mask_e, other=0.0)
        tl.store(buf_k_ptr + dst_base, vk, mask=mask_e)
        tl.store(buf_v_ptr + dst_base, vv, mask=mask_e)

    @triton.jit(do_not_specialize=["E", "CAP"])
    def _g28b2_mf_slot_write_kernel(
        dst_bank_ptr,   # [B, CAP, E]
        src_ptr,        # [B, E]
        slot_ptr,       # [B] or [1] int64/int32 precomputed target slot index (`0` div64!)
        E,
        CAP,
        PER_BATCH_SLOT: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Zero-`scatter_` physical slot write into `dst_bank[b, slot[b], :]` (`0` div64!)."""
        pid_e = tl.program_id(0).to(tl.int64)
        b64 = tl.program_id(1).to(tl.int64)
        slot = tl.load(slot_ptr + (b64 if PER_BATCH_SLOT else 0)).to(tl.int64)

        E64 = tl.full((), E, tl.int64)
        CAP64 = tl.full((), CAP, tl.int64)
        slot_ok = (slot >= 0) & (slot < CAP64)
        slot_safe = tl.where(slot_ok, slot, 0)
        offs_e64 = pid_e * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)
        mask = (offs_e64 < E64) & slot_ok

        val = tl.load(src_ptr + b64 * E64 + offs_e64, mask=mask)
        tl.store(dst_bank_ptr + (b64 * CAP64 + slot_safe) * E64 + offs_e64, val, mask=mask)

    @triton.jit
    def _mf_weighted_mask(prev, best, wp, wb):
        if _TRITON_INTERPRET:
            return _cast_rn(prev * wp + best * wb, tl.bfloat16)
        else:
            # PR-2K applies two separate torch multiplies before the add.
            return (libdevice.mul_rn(prev, wp) + libdevice.mul_rn(best, wb)).to(tl.bfloat16)

    @triton.jit(do_not_specialize=["M_cap", "N"])
    def _g28b2_mf_bank_stream_t1_fwd_kernel(
        q_ptr,          # [B, N, C] bf16
        k_bank_ptr,     # [B, M_cap, N, C] bf16
        m_bank_ptr,     # [B, M_cap, N, 2] fp32
        tp_ptr,         # [B] int32
        tb_ptr,         # [B] int32
        wp_ptr,         # [B] fp32
        wb_ptr,         # [B] fp32
        scale_ptr,      # [1] fp32
        zdust_ptr,      # [1] fp32
        out_ptr,        # [B, N, C + 6] bf16
        pmid_ptr,       # [B, N] fp32
        M_cap,
        N,
        FG_THRESH: tl.constexpr,
        C: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Low-register (`<= 128` regs!) Flash `MFBank` `T=1` online-softmax readout (`0/0/0 B` spills, `0` div64).

        Register-cliff fixes vs `G28-B1` (`254` regs -> `64-110` regs, `2x-4x` higher SM warp occupancy):
          1. Use PR-2K's 64-key reduction and tune query rows and warps by channel count.
          2. Runtime `for half in range(0, 2):` instead of `tl.static_range(0, 2)` eliminates dual loop unrolling,
             while hoisting per-batch slot bounds (`tp_ok`, `tb_ok`, `np_lim`, `nb_lim`) keeps `start_k` loop bounds
             uniform (`0` load-tainted barrier branches) and masks out-of-range slots (`0` cross-batch/OOB reads).
          3. In-place MMA accumulator `acc_f = tl.dot(p_bf, k_tile, acc_f * alpha[:, None])` avoids allocating a
             second live `[BLOCK_Q, C]` FP32 register tile (`-32` regs/thread).
          4. Checked 32-bit intra-slot offsets `offs_k[:, None] * C + offs_c[None, :]` (`N * C < 2^31` host-verified)
             added to 64-bit scalar `k_base` / `m_base` eliminates 2D 64-bit pointer tiles (`-1,500+` `.b64` vregs).
        """
        pid_q = tl.program_id(0)
        b = tl.program_id(1).to(tl.int64)
        N32 = tl.full((), N, tl.int32)
        N64 = tl.full((), N, tl.int64)
        M64 = tl.full((), M_cap, tl.int64)
        C64 = tl.full((), C, tl.int64)

        offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
        mask_q = offs_q < N32
        offs_c = tl.arange(0, C)

        q_base = q_ptr + b * N64 * C64
        q_off32 = offs_q[:, None] * C + offs_c[None, :]
        q = tl.load(q_base + q_off32, mask=mask_q[:, None], other=0.0)

        scale2 = tl.load(scale_ptr).to(tl.float32) * 1.4426950408889634
        zdust2 = tl.load(zdust_ptr).to(tl.float32) * 1.4426950408889634

        tp_raw = tl.load(tp_ptr + b).to(tl.int64)
        tb_raw = tl.load(tb_ptr + b).to(tl.int64)
        tp_ok = (tp_raw >= 0) & (tp_raw < M64)
        tb_ok = (tb_raw >= 0) & (tb_raw < M64)
        tp = tl.where(tp_ok, tp_raw, 0)
        tb = tl.where(tb_ok, tb_raw, 0)
        np_lim = tl.where(tp_ok, N32, 0)
        nb_lim = tl.where(tb_ok, N32, 0)
        wp = tl.where(tp_ok, tl.load(wp_ptr + b).to(tl.float32), 0.0)
        wb = tl.where(tb_ok, tl.load(wb_ptr + b).to(tl.float32), 0.0)

        m_i = tl.full((BLOCK_Q,), zdust2, dtype=tl.float32)
        l_i = tl.full((BLOCK_Q,), 1.0, dtype=tl.float32)
        prev0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        prev1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        best0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        best1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        acc_f = tl.zeros((BLOCK_Q, C), dtype=tl.float32)

        s_fg_max = tl.full((BLOCK_Q,), -2.0, dtype=tl.float32)
        s_bg_max = tl.full((BLOCK_Q,), -2.0, dtype=tl.float32)
        any_fg = tl.full((), 0, dtype=tl.int32)
        any_bg = tl.full((), 0, dtype=tl.int32)

        for half in range(0, 2):
            is_h0 = half == 0
            slot = tl.where(is_h0, tp, tb)
            w_slot = tl.where(is_h0, wp, wb)
            n_eff = tl.where(is_h0, np_lim, nb_lim)
            k_base = k_bank_ptr + (b * M64 + slot) * N64 * C64
            m_base = m_bank_ptr + (b * M64 + slot) * N64 * 2

            for start_k in range(0, N32, BLOCK_K):
                offs_k = start_k + tl.arange(0, BLOCK_K)
                mask_k = offs_k < n_eff
                k_off32 = offs_k[:, None] * C + offs_c[None, :]
                k_tile = tl.load(k_base + k_off32, mask=mask_k[:, None], other=0.0)

                m_off32 = offs_k * 2
                m0 = tl.load(m_base + m_off32 + 0, mask=mask_k, other=0.0).to(tl.float32)
                m1 = tl.load(m_base + m_off32 + 1, mask=mask_k, other=0.0).to(tl.float32)

                cos_qk = tl.dot(q, tl.trans(k_tile))
                is_fg = (m1 * w_slot > FG_THRESH) & mask_k
                is_bg = (~(m1 * w_slot > FG_THRESH)) & mask_k

                any_fg = any_fg | tl.max(is_fg.to(tl.int32), axis=0)
                any_bg = any_bg | tl.max(is_bg.to(tl.int32), axis=0)

                s_fg_max = tl.maximum(s_fg_max, tl.max(tl.where(is_fg[None, :], cos_qk, -2.0), axis=1))
                s_bg_max = tl.maximum(s_bg_max, tl.max(tl.where(is_bg[None, :], cos_qk, -2.0), axis=1))

                scores2 = tl.where(mask_k[None, :], cos_qk * scale2, -1.0e20)
                m_new = tl.maximum(m_i, tl.max(scores2, axis=1))
                alpha = tl.math.exp2(m_i - m_new)
                p = tl.math.exp2(scores2 - m_new[:, None])

                l_i = l_i * alpha + tl.sum(p, axis=1)
                # Q2 keeps the two unweighted mask sums separate through normalization.
                sum0 = tl.sum(p * m0[None, :], axis=1)
                sum1 = tl.sum(p * m1[None, :], axis=1)
                prev0 = prev0 * alpha + tl.where(is_h0, sum0, 0.)
                prev1 = prev1 * alpha + tl.where(is_h0, sum1, 0.)
                best0 = best0 * alpha + tl.where(is_h0, 0., sum0)
                best1 = best1 * alpha + tl.where(is_h0, 0., sum1)
                acc_f = tl.dot(p.to(k_tile.dtype), k_tile, acc_f * alpha[:, None])
                m_i = m_new

        inv_l = 1.0 / tl.maximum(l_i, 1e-30)
        pw0 = _mf_weighted_mask(prev0 * inv_l, best0 * inv_l, wp, wb)
        pw1 = _mf_weighted_mask(prev1 * inv_l, best1 * inv_l, wp, wb)
        fw = acc_f * inv_l[:, None]
        lse2 = m_i + tl.math.log2(tl.maximum(l_i, 1e-30))
        p_dust = tl.math.exp2(zdust2 - lse2)

        has_fg_b = any_fg > 0
        has_bg_b = any_bg > 0
        s_fg_out = tl.where(has_fg_b, s_fg_max, 0.0)
        margin_out = tl.where(has_fg_b & has_bg_b, s_fg_max - s_bg_max, 0.0)
        pmid_v = tl.load(pmid_ptr + b * N64 + offs_q, mask=mask_q, other=0.0).to(tl.float32)

        out_stride = C + 6
        out_base = out_ptr + b * N64 * tl.full((), out_stride, tl.int64)
        out_row32 = offs_q * out_stride
        tl.store(out_base + out_row32 + 0, pw0.to(tl.bfloat16), mask=mask_q)
        tl.store(out_base + out_row32 + 1, pw1.to(tl.bfloat16), mask=mask_q)
        tl.store(out_base + out_row32[:, None] + 2 + offs_c[None, :], fw.to(tl.bfloat16), mask=mask_q[:, None])
        tl.store(out_base + out_row32 + (2 + C), margin_out.to(tl.bfloat16), mask=mask_q)
        tl.store(out_base + out_row32 + (3 + C), s_fg_out.to(tl.bfloat16), mask=mask_q)
        tl.store(out_base + out_row32 + (4 + C), p_dust.to(tl.bfloat16), mask=mask_q)
        tl.store(out_base + out_row32 + (5 + C), pmid_v.to(tl.bfloat16), mask=mask_q)


# =============================================================================
# 3. Public Kernel Wrappers (With Exact CPU / Non-BF16 Device-Side Fallbacks)
# =============================================================================


def g28b2_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Zero-spill 1-kernel `RMSNorm` (`x.shape[-1] <= 2048`) with exact FP32 device fallback."""
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a torch.Tensor, got {type(x)!r}")
    if x.is_complex() or not x.is_floating_point():
        raise TypeError(f"x must be a real floating-point tensor, got {x.dtype}")
    if x.ndim < 1:
        raise ValueError("x must have >= 1 dimension")
    eps_f = float(eps)
    if (not math.isfinite(eps_f)) or eps_f < 0.0:
        raise ValueError(f"eps must be finite and >= 0, got {eps!r}")
    _check_tensor_storage_bounds(x, "x")
    C = int(x.shape[-1])
    wc = _clean_contig_param(weight, "weight", (C,), x.device)
    orig_shape = x.shape
    M = int(x.numel() // C) if C > 0 else 0
    if M == 0 or C == 0:
        return _materialize_clean(x).clone()
    if (
        _HAS_TRITON
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float32)
        and wc.dtype in (torch.bfloat16, torch.float32)
        and C <= 2048
        and M <= ((1 << 31) - 1)
    ):
        xc = _materialize_clean_contig(x.reshape(M, C))
        out = torch.empty((M, C), device=x.device, dtype=x.dtype)
        blk_c = max(64, triton.next_power_of_2(C))
        nw = 8 if blk_c >= 1024 else 4
        with torch.cuda.device(x.device):
            _launch_g28b2(
                _g28b2_rmsnorm_fwd_kernel,
                "_g28b2_rmsnorm_fwd_kernel",
                (M,),
                xc,
                wc,
                out,
                M,
                C,
                eps_f,
                BLOCK_C=blk_c,
                num_warps=nw,
            )
        _bump_stat("rmsnorm_triton")
        return out.view(orig_shape)
    xf = _materialize_clean(x).float()
    rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps_f)
    return (xf * rstd * wc.float()).to(dtype=x.dtype)


def g28b2_relu2(x: torch.Tensor) -> torch.Tensor:
    """1-pass `F.relu(x).square()` (`0.0`-ULP BF16 parity, eliminates intermediate `F.relu` HBM round-trip)."""
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a torch.Tensor, got {type(x)!r}")
    if x.is_complex() or not x.is_floating_point():
        raise TypeError(f"x must be a real floating-point tensor, got {x.dtype}")
    _check_tensor_storage_bounds(x, "x")
    n_el = int(x.numel())
    if n_el == 0:
        return _materialize_clean(x).clone()
    BLOCK_E = 512
    if (
        _HAS_TRITON
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float32)
        and ((n_el + BLOCK_E - 1) // BLOCK_E) <= ((1 << 31) - 1)
    ):
        xc = _materialize_clean_contig(x)
        out = torch.empty_like(xc)
        with torch.cuda.device(x.device):
            _launch_g28b2(
                _g28b2_relu2_fwd_kernel,
                "_g28b2_relu2_fwd_kernel",
                (triton.cdiv(n_el, BLOCK_E),),
                xc,
                out,
                n_el,
                BLOCK_E=BLOCK_E,
                num_warps=4,
            )
        _bump_stat("relu2_triton")
        return out.view(x.shape)
    r = F.relu(_materialize_clean(x))
    return r * r


def g28b2_hyena_t1_pre_fft(
    qkv_blc: torch.Tensor,          # [B, H, W, 3*C] bf16
    hist_ring: torch.Tensor,        # [2, B, H, W, 3*C] bf16 (mutated in-place at step & 1)
    w2d_9c: torch.Tensor,           # [9, 3*C] fp32
    b2d: torch.Tensor,              # [3*C] fp32
    wt_3c: torch.Tensor,            # [3, 3*C] fp32
    bt: torch.Tensor,               # [3*C] fp32
    in_norm_w: torch.Tensor,        # [C] fp32/bf16
    step_t: torch.Tensor,           # [1] int64/int32 device scalar
    eps: float,
    *,
    qk_scratch: torch.Tensor | None = None,
    v_out: torch.Tensor | None = None,
    z_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused `T=1` Hyena Pre-FFT (`C <= 2048`) with zero temporary ATen `%` launches."""
    if not isinstance(qkv_blc, torch.Tensor):
        raise TypeError(f"qkv_blc must be a torch.Tensor, got {type(qkv_blc)!r}")
    if qkv_blc.ndim != 4:
        raise ValueError(f"qkv_blc expected 4D [B, H, W, 3*C], got shape {tuple(qkv_blc.shape)}")
    dev = qkv_blc.device
    B, H, W, C3 = (int(d) for d in qkv_blc.shape)
    if C3 % 3 != 0:
        raise ValueError(f"qkv_blc last dim C3={C3} must be divisible by 3")
    eps_f = float(eps)
    if (not math.isfinite(eps_f)) or eps_f < 0.0:
        raise ValueError(f"eps must be finite and >= 0, got {eps!r}")
    _validate_dense_tensor(qkv_blc, "qkv_blc", (B, H, W, C3), dev, _REAL_FLOAT_DTYPES, writable=False)
    dt = qkv_blc.dtype
    C = C3 // 3
    C2 = 2 * C
    HW = H * W
    BHW = B * HW

    _validate_dense_tensor(hist_ring, "hist_ring", (2, B, H, W, C3), dev, (dt,), writable=True)
    w2d_c = _clean_contig_param(w2d_9c, "w2d_9c", (9, C3), dev)
    b2d_c = _clean_contig_param(b2d, "b2d", (C3,), dev)
    wt_c = _clean_contig_param(wt_3c, "wt_3c", (3, C3), dev)
    bt_c = _clean_contig_param(bt, "bt", (C3,), dev)
    inw_c = _clean_contig_param(in_norm_w, "in_norm_w", (C,), dev)
    if not isinstance(step_t, torch.Tensor) or step_t.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"step_t must be an int32/int64 torch.Tensor, got {type(step_t)!r}")
    if step_t.device != dev or int(step_t.numel()) != 1:
        raise ValueError(f"step_t must have numel()==1 on {dev}, got shape {tuple(step_t.shape)} on {step_t.device}")
    _check_tensor_storage_bounds(step_t, "step_t")

    writables: list[tuple[str, torch.Tensor]] = [("hist_ring", hist_ring)]
    if qk_scratch is not None:
        _validate_dense_tensor(qk_scratch, "qk_scratch", (BHW, C2), dev, (dt,), writable=True)
        writables.append(("qk_scratch", qk_scratch))
    if v_out is not None:
        _validate_dense_tensor(v_out, "v_out", (BHW, C), dev, (dt,), writable=True)
        writables.append(("v_out", v_out))
    if z_out is not None:
        _validate_dense_tensor(z_out, "z_out", (B, C, 1, H, W), dev, (dt,), writable=True)
        writables.append(("z_out", z_out))
    _check_writable_disjoint(
        writables,
        [
            ("qkv_blc", qkv_blc),
            ("w2d_9c", w2d_9c),
            ("b2d", b2d),
            ("wt_3c", wt_3c),
            ("bt", bt),
            ("in_norm_w", in_norm_w),
            ("step_t", step_t),
        ],
    )

    if B == 0 or HW == 0 or C == 0:
        z_e = z_out if z_out is not None else torch.empty((B, C, 1, H, W), device=dev, dtype=dt)
        v_e = v_out if v_out is not None else torch.empty((BHW, C), device=dev, dtype=dt)
        return z_e, v_e

    if (
        _HAS_TRITON
        and qkv_blc.is_cuda
        and dt == torch.bfloat16
        and hist_ring.dtype == torch.bfloat16
        and w2d_c.dtype == torch.float32
        and b2d_c.dtype == torch.float32
        and wt_c.dtype == torch.float32
        and bt_c.dtype == torch.float32
        and inw_c.dtype in (torch.bfloat16, torch.float32)
        and step_t.dtype in (torch.int32, torch.int64)
        and C <= 2048
        and B <= 65535
        and BHW <= ((1 << 31) - 1)
    ):
        qkv_c = _materialize_clean_contig(qkv_blc)
        step_c = _materialize_clean_contig(step_t)
        if qk_scratch is None:
            qk_scratch = torch.empty((BHW, C2), device=dev, dtype=torch.bfloat16)
        if v_out is None:
            v_out = torch.empty((BHW, C), device=dev, dtype=torch.bfloat16)
        if z_out is None:
            z_out = torch.empty((B, C, 1, H, W), device=dev, dtype=torch.bfloat16)
        blk_c1 = 256
        blk_c2 = max(64, triton.next_power_of_2(C))
        nw2 = 8 if blk_c2 >= 1024 else 4
        with torch.cuda.device(dev):
            _launch_g28b2(
                _g28b2_hyena_dw3x3_kt3_ring_kernel,
                "_g28b2_hyena_dw3x3_kt3_ring_kernel",
                (HW, triton.cdiv(C3, blk_c1), B),
                qkv_c,
                hist_ring,
                w2d_c,
                b2d_c,
                wt_c,
                bt_c,
                step_c,
                qk_scratch,
                v_out,
                H,
                W,
                C,
                C3,
                C2,
                HW,
                BHW,
                BLOCK_C=blk_c1,
                num_warps=4,
            )
            _launch_g28b2(
                _g28b2_hyena_qknorm_gate_nchw_kernel,
                "_g28b2_hyena_qknorm_gate_nchw_kernel",
                (HW, B),
                qk_scratch,
                inw_c,
                z_out,
                C,
                HW,
                eps_f,
                BLOCK_C=blk_c2,
                num_warps=nw2,
            )
        _bump_stat("hyena_pre_fft_triton")
        return z_out, v_out

    work_dt = torch.float64 if dt == torch.float64 else torch.float32
    qkv_nchw = _materialize_clean(qkv_blc).permute(0, 3, 1, 2).contiguous()
    w2 = w2d_c.transpose(0, 1).contiguous().view(C3, 1, 3, 3).to(dtype=work_dt)
    b2 = b2d_c.to(dtype=work_dt)
    wt_m = wt_c.to(dtype=work_dt)
    bt_m = bt_c.to(dtype=work_dt)
    inw_m = inw_c.to(dtype=work_dt)
    cur_2d = (
        F.conv2d(qkv_nchw.to(dtype=work_dt), w2, b2, padding=1, groups=C3)
        .to(dtype=dt)
        .permute(0, 2, 3, 1)
        .contiguous()
    )
    slot_cur_t = (_materialize_clean(step_t).to(torch.int64).reshape(1) & 1)
    slot_prv_t = (1 - slot_cur_t)
    lag2 = hist_ring.index_select(0, slot_cur_t).squeeze(0).to(dtype=work_dt)
    lag1 = hist_ring.index_select(0, slot_prv_t).squeeze(0).to(dtype=work_dt)
    st_f = (
        lag2 * wt_m[0].view(1, 1, 1, C3)
        + lag1 * wt_m[1].view(1, 1, 1, C3)
        + cur_2d.to(dtype=work_dt) * wt_m[2].view(1, 1, 1, C3)
        + bt_m.view(1, 1, 1, C3)
    ).to(dtype=dt)
    is_s0 = (slot_cur_t == 0).view(1, 1, 1, 1)
    cur_2d = torch.where(torch.isfinite(cur_2d), cur_2d, lag2.to(dt))
    hist_ring[0].copy_(torch.where(is_s0, cur_2d, hist_ring[0]))
    hist_ring[1].copy_(torch.where(is_s0, hist_ring[1], cur_2d))
    q, k, v = st_f.chunk(3, dim=-1)
    qf, kf = q.to(dtype=work_dt), k.to(dtype=work_dt)
    q_hat = qf * torch.rsqrt(qf.square().sum(dim=-1, keepdim=True).clamp_min(1e-24))
    g = q_hat * F.silu(kf)
    rstd = torch.rsqrt(g.square().mean(dim=-1, keepdim=True) + eps_f)
    z_blc = (g * rstd * inw_m.view(1, 1, 1, C)).to(dtype=dt)
    z_nchw = z_blc.permute(0, 3, 1, 2).contiguous().unsqueeze(2)
    v_flat = v.reshape(BHW, C).contiguous()
    if z_out is not None:
        z_out.copy_(z_nchw)
        z_nchw = z_out
    if v_out is not None:
        v_out.copy_(v_flat)
        v_flat = v_out
    return z_nchw, v_flat


def g28b2_hyena_t1_post_fft(
    h_nchw: torch.Tensor,           # [B, C, 1, H, W] bf16
    h_ring_blc: torch.Tensor,       # [W_t, B*H*W, C] bf16/fp32
    kt_table: torch.Tensor,         # [W_t, W_t, C] fp32
    shortcut_t: torch.Tensor,       # [C] fp32
    v_blc: torch.Tensor,            # [B*H*W, C] bf16
    out_norm_w: torch.Tensor,       # [C] fp32/bf16
    step_t: torch.Tensor,           # [1] int64/int32 device scalar
    eps: float,
    *,
    y_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused `T=1` Hyena Post-FFT (`C <= 2048`) with zero 15-frame ring shifts and zero ATen `%` launches."""
    if not isinstance(h_nchw, torch.Tensor):
        raise TypeError(f"h_nchw must be a torch.Tensor, got {type(h_nchw)!r}")
    if h_nchw.ndim != 5 or int(h_nchw.shape[2]) != 1:
        raise ValueError(f"h_nchw expected 5D [B, C, 1, H, W], got shape {tuple(h_nchw.shape)}")
    eps_f = float(eps)
    if (not math.isfinite(eps_f)) or eps_f < 0.0:
        raise ValueError(f"eps must be finite and >= 0, got {eps!r}")
    dev = h_nchw.device
    B, C, _one, H, W = (int(d) for d in h_nchw.shape)
    _validate_dense_tensor(h_nchw, "h_nchw", (B, C, 1, H, W), dev, _REAL_FLOAT_DTYPES, writable=False)
    dt = h_nchw.dtype
    HW = H * W
    BHW = B * HW
    if not isinstance(h_ring_blc, torch.Tensor) or h_ring_blc.ndim != 3 or int(h_ring_blc.shape[0]) < 1:
        raise ValueError(
            f"h_ring_blc must be a 3D [W_t, B*H*W, C] tensor with W_t>=1, got {getattr(h_ring_blc, 'shape', type(h_ring_blc))}"
        )
    W_t = int(h_ring_blc.shape[0])
    _validate_dense_tensor(h_ring_blc, "h_ring_blc", (W_t, BHW, C), dev, _REAL_FLOAT_DTYPES, writable=True)
    kt_c = _clean_contig_param(kt_table, "kt_table", (W_t, W_t, C), dev)
    sc_c = _clean_contig_param(shortcut_t, "shortcut_t", (C,), dev)
    v_c = _clean_contig_param(v_blc, "v_blc", (BHW, C), dev, allowed_dtypes=(dt,))
    outw_c = _clean_contig_param(out_norm_w, "out_norm_w", (C,), dev)
    if not isinstance(step_t, torch.Tensor) or step_t.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"step_t must be an int32/int64 torch.Tensor, got {type(step_t)!r}")
    if step_t.device != dev or int(step_t.numel()) != 1:
        raise ValueError(f"step_t must have numel()==1 on {dev}, got shape {tuple(step_t.shape)} on {step_t.device}")
    _check_tensor_storage_bounds(step_t, "step_t")

    writables_post: list[tuple[str, torch.Tensor]] = [("h_ring_blc", h_ring_blc)]
    if y_out is not None:
        _validate_dense_tensor(y_out, "y_out", (BHW, C), dev, (dt,), writable=True)
        writables_post.append(("y_out", y_out))
    _check_writable_disjoint(
        writables_post,
        [
            ("h_nchw", h_nchw),
            ("kt_table", kt_table),
            ("shortcut_t", shortcut_t),
            ("v_blc", v_blc),
            ("out_norm_w", out_norm_w),
            ("step_t", step_t),
        ],
    )

    if B == 0 or HW == 0 or C == 0:
        return y_out if y_out is not None else torch.empty((BHW, C), device=dev, dtype=dt)

    if (
        _HAS_TRITON
        and h_nchw.is_cuda
        and dt == torch.bfloat16
        and h_ring_blc.dtype in (torch.bfloat16, torch.float32)
        and kt_c.dtype == torch.float32
        and sc_c.dtype == torch.float32
        and v_c.dtype == torch.bfloat16
        and outw_c.dtype in (torch.bfloat16, torch.float32)
        and step_t.dtype in (torch.int32, torch.int64)
        and W_t in (2, 4, 8, 16)
        and C <= 2048
        and B <= 65535
        and BHW <= ((1 << 31) - 1)
    ):
        h_c = _materialize_clean_contig(h_nchw)
        step_c = _materialize_clean_contig(step_t)
        if y_out is None:
            y_out = torch.empty((BHW, C), device=dev, dtype=torch.bfloat16)
        BLOCK_HW = 32
        BLOCK_CT = 32
        blk_c = max(64, triton.next_power_of_2(C))
        nw = 8 if blk_c >= 1024 else 4
        with torch.cuda.device(dev):
            _launch_g28b2(
                _g28b2_nchw_to_blc_ring_write_kernel,
                "_g28b2_nchw_to_blc_ring_write_kernel",
                (triton.cdiv(HW, BLOCK_HW), triton.cdiv(C, BLOCK_CT), B),
                h_c,
                h_ring_blc,
                step_c,
                C,
                HW,
                BHW,
                W_T=W_t,
                BLOCK_HW=BLOCK_HW,
                BLOCK_C=BLOCK_CT,
                num_warps=4,
            )
            _launch_g28b2(
                _g28b2_hyena_t1_post_fft_kernel,
                "_g28b2_hyena_t1_post_fft_kernel",
                (BHW,),
                h_ring_blc,
                kt_c,
                sc_c,
                v_c,
                outw_c,
                step_c,
                y_out,
                C,
                BHW,
                eps_f,
                W_T=W_t,
                BLOCK_C=blk_c,
                num_warps=nw,
            )
        _bump_stat("hyena_post_fft_triton")
        return y_out

    work_dt = (
        torch.float64 if (dt == torch.float64 or h_ring_blc.dtype == torch.float64) else torch.float32
    )
    s64 = _materialize_clean(step_t).to(torch.int64).reshape(1)
    head_slot_t = (((s64 % W_t) + W_t) % W_t)
    h_blc = _materialize_clean(h_nchw).squeeze(2).permute(0, 2, 3, 1).reshape(BHW, C).contiguous()
    slot_ids = torch.arange(W_t, device=dev, dtype=torch.int64).view(W_t, 1, 1)
    h_cur = h_blc.to(dtype=h_ring_blc.dtype).unsqueeze(0)
    write = (slot_ids == head_slot_t.view(1, 1, 1)) & torch.isfinite(h_cur)
    h_ring_blc.copy_(torch.where(write, h_cur, h_ring_blc))
    kt_w = kt_c.index_select(0, head_slot_t).squeeze(0).to(dtype=work_dt).unsqueeze(1)
    h_conv = (h_ring_blc.to(dtype=work_dt) * kt_w).sum(dim=0)
    h_cur_f = h_ring_blc.index_select(0, head_slot_t).squeeze(0).to(dtype=work_dt)
    sc_m = sc_c.to(dtype=work_dt).view(1, C)
    outw_m = outw_c.to(dtype=work_dt).view(1, C)
    gated = torch.sigmoid(v_c.to(dtype=work_dt)) * (h_conv + sc_m * h_cur_f)
    rstd = torch.rsqrt(gated.square().mean(dim=-1, keepdim=True) + eps_f)
    y_res = (gated * rstd * outw_m).to(dtype=dt)
    if y_out is not None:
        y_out.copy_(y_res)
        return y_out
    return y_res


def g28b2_mf_bank_stream_t1(
    q_bnc: torch.Tensor,            # [B, N, C] bf16
    k_bank: torch.Tensor,           # [B, M_cap, N, C] bf16
    m_bank: torch.Tensor,           # [B, M_cap, N, 2] fp32
    tp_slot: torch.Tensor,          # [B] int32
    tb_slot: torch.Tensor,          # [B] int32
    w_prev: torch.Tensor,           # [B] fp32 (`conf_prev^2`)
    w_best: torch.Tensor,           # [B] fp32 (`conf_best^2`)
    scale_t: torch.Tensor,          # [1] fp32
    zdust_t: torch.Tensor,          # [1] fp32
    pmid_bn: torch.Tensor,          # [B, N] fp32
    *,
    fg_thresh: float = 0.05,
    scale_norm_dustbin: bool = False,
    out_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch `<= 128`-register `_g28b2_mf_bank_stream_t1_fwd_kernel` (`[B, N, C + 6]`), with exact FP32 fallback."""
    fg_t = float(fg_thresh)
    if not math.isfinite(fg_t):
        raise ValueError(f"fg_thresh must be finite, got {fg_thresh!r}")
    if not isinstance(q_bnc, torch.Tensor) or q_bnc.ndim != 3:
        raise ValueError(f"q_bnc must be a 3D [B, N, C] tensor, got {getattr(q_bnc, 'shape', type(q_bnc))}")
    B, N, C = (int(s) for s in q_bnc.shape)
    if C < 1:
        raise ValueError(f"q_bnc channel dim C must be >= 1, got C={C}")
    dev = q_bnc.device
    _validate_dense_tensor(q_bnc, "q_bnc", (B, N, C), dev, _REAL_FLOAT_DTYPES, writable=False)
    dt = q_bnc.dtype

    if not isinstance(k_bank, torch.Tensor) or k_bank.ndim != 4 or int(k_bank.shape[1]) < 1:
        raise ValueError(f"k_bank must be a 4D [B, M_cap>=1, N, C] tensor, got {getattr(k_bank, 'shape', type(k_bank))}")
    M_cap = int(k_bank.shape[1])
    _validate_dense_tensor(k_bank, "k_bank", (B, M_cap, N, C), dev, (dt,), writable=False)
    _validate_dense_tensor(m_bank, "m_bank", (B, M_cap, N, 2), dev, _REAL_FLOAT_DTYPES, writable=False)
    _validate_dense_tensor(tp_slot, "tp_slot", (B,), dev, (torch.int32, torch.int64), writable=False)
    _validate_dense_tensor(tb_slot, "tb_slot", (B,), dev, (torch.int32, torch.int64), writable=False)
    _validate_dense_tensor(w_prev, "w_prev", (B,), dev, _REAL_FLOAT_DTYPES, writable=False)
    _validate_dense_tensor(w_best, "w_best", (B,), dev, _REAL_FLOAT_DTYPES, writable=False)
    _validate_dense_tensor(pmid_bn, "pmid_bn", (B, N), dev, _REAL_FLOAT_DTYPES, writable=False)
    for s_name, s_val in (("scale_t", scale_t), ("zdust_t", zdust_t)):
        if not isinstance(s_val, torch.Tensor) or s_val.is_complex() or not s_val.is_floating_point():
            raise TypeError(f"{s_name} must be a real floating-point Tensor, got {type(s_val)!r}")
        if s_val.device != dev or int(s_val.numel()) != 1:
            raise ValueError(f"{s_name} must have numel()==1 on {dev}, got shape {tuple(s_val.shape)} on {s_val.device}")
        _check_tensor_storage_bounds(s_val, s_name)

    if out_buf is not None:
        _validate_dense_tensor(out_buf, "out_buf", (B, N, C + 6), dev, (dt,), writable=True)
        _check_writable_disjoint(
            [("out_buf", out_buf)],
            [
                ("q_bnc", q_bnc),
                ("k_bank", k_bank),
                ("m_bank", m_bank),
                ("tp_slot", tp_slot),
                ("tb_slot", tb_slot),
                ("w_prev", w_prev),
                ("w_best", w_best),
                ("scale_t", scale_t),
                ("zdust_t", zdust_t),
                ("pmid_bn", pmid_bn),
            ],
        )

    if B == 0 or N == 0:
        return out_buf if out_buf is not None else torch.empty((B, N, C + 6), device=dev, dtype=dt)

    if (
        _HAS_TRITON
        and q_bnc.is_cuda
        and dt == torch.bfloat16
        and k_bank.dtype == torch.bfloat16
        and m_bank.dtype == torch.float32
        and C in (32, 64, 128)
        and B <= 65535
        and (N * (C + 6)) < ((1 << 31) - 1)
    ):
        qc = _materialize_clean_contig_aligned16(q_bnc)
        kc = _materialize_clean_contig_aligned16(k_bank)
        mc = _materialize_clean_contig_aligned16(m_bank)
        tp64 = _materialize_clean(tp_slot).to(torch.int64)
        tb64 = _materialize_clean(tb_slot).to(torch.int64)
        tpc = _materialize_clean_contig_aligned16(
            torch.where((tp64 >= 0) & (tp64 < M_cap), tp64, torch.full_like(tp64, -1)).to(torch.int32)
        )
        tbc = _materialize_clean_contig_aligned16(
            torch.where((tb64 >= 0) & (tb64 < M_cap), tb64, torch.full_like(tb64, -1)).to(torch.int32)
        )
        wpc = _materialize_clean_contig_aligned16(w_prev.to(torch.float32))
        wbc = _materialize_clean_contig_aligned16(w_best.to(torch.float32))
        scc = _materialize_clean_contig_aligned16(scale_t.to(torch.float32).reshape(1))
        zdc = _materialize_clean_contig_aligned16(zdust_t.to(torch.float32).reshape(1))
        pmc = _materialize_clean_contig_aligned16(pmid_bn.to(torch.float32))
        need_out_bounce = out_buf is not None and (int(out_buf.data_ptr()) % 16 != 0)
        out = (
            torch.empty((B, N, C + 6), device=dev, dtype=torch.bfloat16)
            if (out_buf is None or need_out_bounce)
            else out_buf
        )
        # PR-2K Q2 uses 64-key reductions with either dustbin policy.
        BLOCK_Q, BLOCK_K, warps = (64, 64, 8) if C == 128 else (16, 64, C // 16)
        with torch.cuda.device(dev):
            _launch_g28b2(
                _g28b2_mf_bank_stream_t1_fwd_kernel,
                "_g28b2_mf_bank_stream_t1_fwd_kernel",
                (triton.cdiv(N, BLOCK_Q), B),
                qc,
                kc,
                mc,
                tpc,
                tbc,
                wpc,
                wbc,
                scc,
                zdc,
                out,
                pmc,
                M_cap,
                N,
                FG_THRESH=fg_t,
                C=C,
                BLOCK_Q=BLOCK_Q,
                BLOCK_K=BLOCK_K,
                num_warps=warps,
                num_stages=1,
                maxnreg=MF_BANK_REG_CAP,
            )
        if need_out_bounce and out_buf is not None:
            out_buf.copy_(out)
            out = out_buf
        _bump_stat("mf_bank_stream_t1")
        return out

    # Exact device-side reference (`0` host syncs, identical out-of-range slot masking as Triton kernel!)
    # PR-2K's CPU fallback uses the activation dtype for scale/dust and
    # lets autocast round the two BMM operands, including the weighted mask.
    cpu_amp = dev.type == "cpu" and torch.is_autocast_enabled("cpu")
    work_dt = dt if cpu_amp else torch.float32
    qc_f = _materialize_clean(q_bnc).to(work_dt)
    kc_f = _materialize_clean(k_bank).to(work_dt)
    mc_f = _materialize_clean(m_bank).float()
    b_ar = torch.arange(B, device=dev, dtype=torch.long)
    tp_raw = _materialize_clean(tp_slot).to(torch.long).reshape(B)
    tb_raw = _materialize_clean(tb_slot).to(torch.long).reshape(B)
    tp_ok = (tp_raw >= 0) & (tp_raw < M_cap)
    tb_ok = (tb_raw >= 0) & (tb_raw < M_cap)
    tp_safe = torch.where(tp_ok, tp_raw, torch.zeros_like(tp_raw))
    tb_safe = torch.where(tb_ok, tb_raw, torch.zeros_like(tb_raw))
    wp_f = torch.where(tp_ok, _materialize_clean(w_prev).float(), torch.zeros((B,), device=dev, dtype=torch.float32))
    wb_f = torch.where(tb_ok, _materialize_clean(w_best).float(), torch.zeros((B,), device=dev, dtype=torch.float32))

    k_prev = torch.where(tp_ok.view(B, 1, 1), kc_f[b_ar, tp_safe], 0.)
    k_best = torch.where(tb_ok.view(B, 1, 1), kc_f[b_ar, tb_safe], 0.)
    m_prev = torch.where(
        tp_ok.view(B, 1, 1),
        mc_f[b_ar, tp_safe] * wp_f.view(B, 1, 1),
        torch.zeros((B, N, 2), device=dev, dtype=torch.float32),
    )
    m_best = torch.where(
        tb_ok.view(B, 1, 1),
        mc_f[b_ar, tb_safe] * wb_f.view(B, 1, 1),
        torch.zeros((B, N, 2), device=dev, dtype=torch.float32),
    )
    kb = torch.cat([k_prev, k_best], dim=1)
    mb = torch.cat([m_prev, m_best], dim=1)
    valid_2n = torch.cat([tp_ok.view(B, 1).expand(B, N), tb_ok.view(B, 1).expand(B, N)], dim=1)  # [B, 2*N]
    with torch.amp.autocast(device_type=dev.type, enabled=cpu_amp):
        cos_sim = torch.bmm(qc_f, kb.transpose(1, 2))
        sc_f = _materialize_clean(scale_t).to(work_dt).reshape(1, 1, 1)
        zd_f = _materialize_clean(zdust_t).to(work_dt).reshape(1, 1, 1).expand(B, N, 1)
        sim_masked = torch.where(valid_2n.unsqueeze(1), cos_sim * sc_f, torch.full_like(cos_sim, -1.0e20))
        attn_ext = torch.softmax(torch.cat([sim_masked, zd_f], dim=-1), dim=-1)
        attn = attn_ext[..., : 2 * N]
        p_dust = attn_ext[..., 2 * N :]
        p_warp = torch.bmm(attn, mb.to(work_dt))
        f_warp = torch.bmm(attn, kb)
        fg_b = ((mb[..., 1] > fg_t) & valid_2n).unsqueeze(1)
        bg_b = ((~(mb[..., 1] > fg_t)) & valid_2n).unsqueeze(1)
        has_fg = fg_b.any(dim=-1, keepdim=True)
        has_bg = bg_b.any(dim=-1, keepdim=True)
        neg_two = cos_sim.new_full((), -2.0)
        z_one = cos_sim.new_zeros((B, N, 1))
        s_fg = torch.where(has_fg, torch.where(fg_b, cos_sim, neg_two).amax(dim=-1, keepdim=True), z_one)
        s_bg = torch.where(has_bg, torch.where(bg_b, cos_sim, neg_two).amax(dim=-1, keepdim=True), z_one)
        margin = torch.where(has_fg & has_bg, s_fg - s_bg, z_one)
        pm_f = _materialize_clean(pmid_bn).to(work_dt).reshape(B, N, 1)
        dense = torch.cat([p_warp, f_warp, margin, s_fg, p_dust, pm_f], dim=-1).to(dtype=dt)
    if out_buf is not None:
        out_buf.copy_(dense)
        return out_buf
    return dense


# =============================================================================
# 4. Part 1 — `G28B2SlimB128MStreamEngine` (`SlimB+IC2-128M + QM-K2`, `250+ FPS @ 512^2`, `100+ FPS @ 1024^2`)
# =============================================================================


def _validate_protect_recent(value: int, m_rec: int) -> None:
    if m_rec == 0 and type(value) is int and value == 0:
        return
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < m_rec:
        raise ValueError(f"protect_recent must be an integer in [0, {m_rec}), got {value!r}")


@dataclass(frozen=True)
class G28B2StreamConfig:
    """Configuration for `G28B2SlimB128MStreamEngine` (compatible superset of `Phase7StreamConfig`)."""

    k_mem: int = 16
    hyena_history: int | None = None
    mf_recent_cap: int | None = None
    mf_num_mature: int = 0
    """Mature `MFBank` champion slots (`0` matches `Phase7OnlineStreamer` recent-only ring bit-for-bit;
    `4` retains long-occlusion `t_prev` champions per `sweep3_stream_tta_400m_128m.md` §4)."""
    kv_policy: Literal["two_timescale", "fifo", "recent_fifo", "quality", "spread", "transformed_age_qual"] = "two_timescale"
    num_key: int = 2
    mem_min_gap: int = 4
    quality_mode: Literal["fg_conf", "occ_fg_conf"] = "fg_conf"
    asym_kv_mode: Literal["match_causal_full", "pool_t_gt_0"] = "match_causal_full"
    """`match_causal_full` (default) preserves exact causal parity vs `CorrHyena4DV3(causal_temporal=True)` & `G17`;
    `pool_t_gt_0` activates `2x2` `AsymKV` on `t > 0` with cached `AsymKV` RoPE (`0` per-tick `build_3d_rope_cos_sin`)."""
    min_commit_qual: float = 0.12
    zero_copy_kv: bool = False
    qm_prompt_alpha: float = 0.0
    qm_vis_gate: bool = False
    mf_delayed_rel: bool = False
    ic2_slot_aligned: bool = False
    ic2_dyn_decay: float = 1.0
    use_qm: bool = True
    qm_loop_k: int | None = None
    compile_regions: bool = True
    """Compile stateless `QM-K2` + `Stem` + `Decoder` sub-blocks with `QM_INDUCTOR_OPTIONS_SPILL_FREE` (`0` spills)."""
    use_nvsubq_fft: bool = True
    cuda_graph: bool = True
    graph_warmup: int | None = None
    prefix_mode: Literal["reject", "off"] = "reject"
    """`reject` (default on `G28B2SlimB128MStreamEngine`) fails fast if `num_registers > 0` or `anchor_tok is not None`;
    `off` matches `Phase7OnlineStreamer(prefix_mode='auto')` for Phase-7 causal `QM-K2` students (`alf_module.py:685`)."""
    protect_recent: int = 0
    area_rescue: bool = False
    """Allow stable, high-confidence out-of-band masks after two ticks in occ_fg_conf mode."""
    anchor_warp_min_dice: float = 0.0
    """Minimum prompt-warp Dice for KV and pending IC2 writes, also applied to optional visibility gates."""

    def __post_init__(self) -> None:
        _validate_protect_recent(self.protect_recent, self.cap_dyn)
        if type(self.area_rescue) is not bool:
            raise TypeError("area_rescue must be bool")
        if type(self.anchor_warp_min_dice) is not float:
            raise TypeError("anchor_warp_min_dice must be float")
        for key in ("min_commit_qual", "qm_prompt_alpha", "ic2_dyn_decay", "anchor_warp_min_dice"):
            if not 0 <= getattr(self, key) <= 1:
                raise ValueError(f"{key} must be in [0,1]")
        if int(self.k_mem) < 2:
            raise ValueError(f"k_mem must be >= 2, got {self.k_mem}")
        if self.kv_policy not in KV_POLICIES:
            raise ValueError(f"kv_policy must be one of {KV_POLICIES}, got {self.kv_policy!r}")
        if int(self.num_key) < 1:
            raise ValueError(f"num_key must be >= 1, got {self.num_key}")
        if int(self.mem_min_gap) < 1:
            raise ValueError(f"mem_min_gap must be >= 1, got {self.mem_min_gap}")
        if int(self.mf_num_mature) < 0:
            raise ValueError(f"mf_num_mature must be >= 0, got {self.mf_num_mature}")
        if self.asym_kv_mode not in ("match_causal_full", "pool_t_gt_0"):
            raise ValueError(f"asym_kv_mode must be 'match_causal_full' or 'pool_t_gt_0', got {self.asym_kv_mode!r}")
        if self.quality_mode not in ("fg_conf", "occ_fg_conf"):
            raise ValueError(f"quality_mode must be 'fg_conf' or 'occ_fg_conf', got {self.quality_mode!r}")
        if self.prefix_mode not in ("reject", "off"):
            raise ValueError(f"prefix_mode must be 'reject' or 'off', got {self.prefix_mode!r}")

    @property
    def eff_hyena_history(self) -> int:
        return max(1, int(self.hyena_history if self.hyena_history is not None else self.k_mem))

    @property
    def eff_mf_recent_cap(self) -> int:
        return max(1, int(self.mf_recent_cap if self.mf_recent_cap is not None else self.k_mem))

    @property
    def cap_dyn(self) -> int:
        return max(0, int(self.k_mem) - 2)

    @property
    def gated_kv(self) -> bool:
        # Every policy can reject a nonfinite frame. Stage at the actual
        # per-object length so a rejected prefix never enters attention.
        return self.cap_dyn > 0

    @property
    def eff_graph_warmup(self) -> int:
        if self.graph_warmup is not None:
            return max(2, int(self.graph_warmup))
        return max(int(self.k_mem), self.eff_hyena_history, self.eff_mf_recent_cap) + 1


def _compute_kv_evict_idx_int64(
    *,
    policy: str,
    fifo_valid: torch.Tensor,        # [B, K, M] bool
    fifo_step: torch.Tensor,         # [B, K, M] int64/int32
    prompt_step: torch.Tensor,       # [B, K] int64/int32
    cur_step: torch.Tensor,          # [1] or [B, K] int64/int32 device tensor
    fifo_qual: torch.Tensor | None = None,
    min_gap: int = 4,
    num_key: int = 2,
    protect_recent: int = 0,
) -> torch.Tensor:
    """64-bit timestamp-safe (`0` `2**31` signed int32 overflow!) per-`(B, K)` KV eviction slot in `[0, M-1]`."""
    pol = str(policy).strip().lower()
    if pol not in KV_POLICIES:
        raise ValueError(f"Unsupported KV policy {policy!r}; expected one of {KV_POLICIES}")
    b, k, m_rec = (int(s) for s in fifo_valid.shape)
    _validate_protect_recent(protect_recent, m_rec)
    # Keep the protected right neighbor in span calculations.
    eligible = m_rec - protect_recent
    dev = fifo_valid.device
    recency = (torch.arange(m_rec, device=dev, dtype=torch.float64) * (1e-9 / float(max(m_rec, 1)))).view(1, 1, m_rec)
    if pol in ("fifo", "recent_fifo"):
        return torch.where(fifo_valid, recency, -1e9 + recency)[..., :eligible].argmin(dim=2)

    f_step64 = fifo_step.to(dtype=torch.int64)
    p_step64 = prompt_step.to(dtype=torch.int64)
    cur_t64 = (
        cur_step.to(dtype=torch.int64).reshape(1, 1, 1).expand(b, k, 1)
        if int(cur_step.numel()) == 1
        else cur_step.to(dtype=torch.int64).reshape(b, k, 1)
    )
    prev_t = torch.cat([p_step64.unsqueeze(2), f_step64[:, :, :-1]], dim=2)
    next_t = torch.cat([f_step64[:, :, 1:], cur_t64], dim=2)
    span = (next_t - prev_t).clamp_min(0).to(dtype=torch.float64)
    q_slot = (
        fifo_qual.detach().to(dtype=torch.float64).clamp(0.0, 1.0)
        if fifo_qual is not None
        else torch.zeros((b, k, m_rec), device=dev, dtype=torch.float64)
    )

    if pol == "spread":
        # Phase7 uses quality only to break equal integer spans.
        valid_score = span + 1e-2 * q_slot + recency
    elif pol == "transformed_age_qual":
        # Subtract in int64 before converting even for very large timestamps.
        # Match _g28b2_age_plan_kernel exactly. Only exact ties go
        # to the leftmost slot, without perturbing the score by recency.
        def transformed_age(t):
            root = (cur_t64 - t).clamp_min(0).double().sqrt()
            return root * root.sqrt().sqrt()

        span = transformed_age(prev_t) - transformed_age(next_t)
        valid_score = span * (0.25 + 0.75 * q_slot)
    elif pol == "quality":
        gap_thr = float(2 * max(int(min_gap), 1))
        crowded = (span < gap_thr).to(dtype=torch.float64)
        span_tie = 1e-5 * (span.clamp_max(10000.0) / 10000.0)
        valid_score = q_slot - 2.0 * crowded + span_tie + recency
    else:  # two_timescale
        if m_rec <= 1:
            valid_score = recency.expand(b, k, m_rec)
        else:
            m_key = min(max(int(num_key), 1), m_rec - 1)
            eff_gap = max(int(min_gap), 1)
            pin_steps = f_step64[:, :, :m_key]
            pin_quals = q_slot[:, :, :m_key]
            cand_step = f_step64[:, :, m_key]
            cand_qual = q_slot[:, :, m_key]
            gaps = (cand_step.unsqueeze(2) - pin_steps).clamp_min(0)
            min_gap_found, closest_idx = gaps.min(dim=2)
            is_crowded = min_gap_found < eff_gap
            closest_qual = pin_quals.gather(2, closest_idx.unsqueeze(2)).squeeze(2)
            prom_crowded = cand_qual > closest_qual + 1e-12
            age_pin = gaps.to(dtype=torch.float64)
            eff_pin_qual = pin_quals - 0.05 * (1.0 - torch.exp(-age_pin / 32.0))
            worst_idx = (eff_pin_qual + recency[:, :, :m_key]).argmin(dim=2)
            worst_eff_qual = eff_pin_qual.gather(2, worst_idx.unsqueeze(2)).squeeze(2)
            prom_spaced = cand_qual > worst_eff_qual + 1e-12
            cand_idx_t = torch.full((b, k), m_key, device=dev, dtype=torch.long)
            target_pin = torch.where(is_crowded, closest_idx, worst_idx)
            do_promote = torch.where(is_crowded, prom_crowded, prom_spaced)
            chosen = torch.where(do_promote, target_pin, cand_idx_t)
            valid_score = torch.ones((b, k, m_rec), device=dev, dtype=torch.float64) + recency
            valid_score = valid_score.scatter(
                2, chosen.unsqueeze(2), torch.zeros((b, k, 1), device=dev, dtype=torch.float64)
            )

    is_stale = fifo_valid & (f_step64 <= p_step64.unsqueeze(2))
    slot_scores = torch.where(fifo_valid, torch.where(is_stale, -1e6 + recency, valid_score), -1e9 + recency)
    return slot_scores[..., :eligible].argmin(dim=2)


@dataclass
class _G28B2HyenaState:
    """Recurrent temporal buffers + per-frame workspaces for one Hyena block (separate from immutable weight cache!)."""

    hist_ring: torch.Tensor             # [2, B, Hp, Wp, 3*C] bf16/fp32
    h_ring_blc: torch.Tensor            # [W_t, B*Hp*Wp, C] bf16/fp32
    qk_scratch: torch.Tensor            # [B*Hp*Wp, 2*C]
    v_scratch: torch.Tensor             # [B*Hp*Wp, C]
    z_scratch: torch.Tensor             # [B, C, 1, Hp, Wp]
    y_scratch: torch.Tensor             # [B*Hp*Wp, C]


@dataclass
class _G28B2HyenaWeights:
    """Derived immutable weight/FFT tables for one Hyena block (invalidated independently of recurrent state!)."""

    sig: tuple[Any, ...]
    w_qkv_cat: torch.Tensor             # [3*C, C]
    w2d_9c: torch.Tensor                # [9, 3*C] fp32
    b2d: torch.Tensor                   # [3*C] fp32
    wt_3c: torch.Tensor                 # [3, 3*C] fp32
    bt: torch.Tensor                    # [3*C] fp32
    kt_table: torch.Tensor              # [W_t, W_t, C] fp32
    shortcut_t: torch.Tensor            # [C] fp32
    kern_hw: torch.Tensor
    shortcut: torch.Tensor
    kf_nvsubq: Any
    ks_ri_cufft: torch.Tensor | None
    cufft_hw: tuple[int, int] | None


def _launch_age_plan(step, phys, qual, valid, now, quality, threshold, *, fifo_copy=False, protect_recent: int = 0):
    """Launch with dense [B, 14] metadata. Return the compiled specialization for PTX audit."""
    _validate_protect_recent(protect_recent, 14)
    batch = step.shape[0]
    if any(t.shape != (batch, 14) or t.device != step.device for t in (step, phys, qual, valid)):
        raise ValueError("age plan requires device-local [B, 14] metadata")
    if quality.numel() != batch or now.numel() != 1 or quality.device != step.device or now.device != step.device:
        raise ValueError("age plan requires one device timestamp and one quality per object")
    # Validity is derived from timestamps. Only the output validity tensor
    # crosses the boundary. new_empty gives dense rows for every output.
    plan = dict(step=step.new_empty(step.shape), phys=phys.new_empty(phys.shape),
                qual=qual.new_empty(qual.shape), valid=valid.new_empty(valid.shape),
                keep=step.new_empty((batch, 13)), accept=valid.new_empty((batch, 1)),
                zero_copy=not fifo_copy)
    if fifo_copy:
        plan["p"] = step.new_empty(batch)
    with _maybe_cuda_device(step.device):
        kernel = _launch_g28b2(
            _g28b2_age_plan_kernel, "_g28b2_age_plan_kernel", (batch,),
            step.contiguous(), phys.contiguous(), qual.contiguous(), now, quality.contiguous(),
            0. if fifo_copy else float(threshold), plan["step"], plan["phys"], plan["qual"],
            plan["valid"], plan["keep"], plan["accept"], fifo_dst=plan.get("p"),
            PROTECT_RECENT=protect_recent, num_warps=1)
    return plan, kernel


@dataclass
class _G28B2KVBankBHLD:
    """In-place persistent `BHLD` KV bank (`0` pointer rebinding across CUDAGraph replays & `reset()`!)."""

    cap_dyn: int
    buf_k: torch.Tensor | None = None       # [B, Hkv, L0 + (M + 1)*L, D]
    buf_v: torch.Tensor | None = None
    v_scratch: torch.Tensor | None = None   # [B, Hkv, L, D]
    phys: torch.Tensor | None = None        # [B, M] int64
    step: torch.Tensor | None = None        # [B, M] int64
    valid: torch.Tensor | None = None       # [B, M] bool
    qual: torch.Tensor | None = None        # [B, M] fp32
    prompt_step: torch.Tensor | None = None # [B, 1] int64
    t0_k: torch.Tensor | None = None
    t0_v: torch.Tensor | None = None
    L0: int = 0
    L: int = 0
    n_valid: int = 0  # Host prefix length for staging/capture. Only valid tracks admissions.
    cur_slot: int = 0
    has_t0: bool = False
    pending: bool = False

    def reset_inplace(self) -> None:
        """Reset metadata in-place WITHOUT freeing `buf_k`/`buf_v`/`phys`/`step`/`valid`/`qual` (preserves CUDAGraph!)."""
        self.t0_k = None
        self.t0_v = None
        self.n_valid = 0
        self.cur_slot = 0
        self.has_t0 = False
        self.pending = False
        with torch.inference_mode(False), torch.no_grad():
            if self.buf_k is not None and self.buf_v is not None:
                self.buf_k.zero_()
                self.buf_v.zero_()
            if self.phys is not None:
                M = int(self.cap_dyn)
                B = int(self.phys.shape[0])
                self.phys.copy_(torch.arange(M, device=self.phys.device, dtype=torch.long).view(1, M).expand(B, M))
            if self.step is not None:
                self.step.fill_(-1)
            if self.valid is not None:
                self.valid.zero_()
            if self.qual is not None:
                self.qual.fill_(-1.0)
            if self.prompt_step is not None:
                self.prompt_step.zero_()

    def stage_t0(self, k0_bhld: torch.Tensor, v0_bhld: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _require_finite_prompt("KV", k0_bhld, v0_bhld)
        self.L0 = int(k0_bhld.shape[2])
        self.has_t0 = True
        self.pending = False
        if (
            self.buf_k is not None
            and self.buf_v is not None
            and int(self.buf_k.shape[0]) == int(k0_bhld.shape[0])
            and int(self.buf_k.shape[1]) == int(k0_bhld.shape[1])
            and int(self.buf_k.shape[3]) == int(k0_bhld.shape[3])
            and int(self.buf_k.shape[2]) >= self.L0
            and self.buf_k.device == k0_bhld.device
            and self.buf_k.dtype == k0_bhld.dtype
        ):
            with torch.inference_mode(False), torch.no_grad():
                self.buf_k[:, :, : self.L0].copy_(k0_bhld.detach())
                self.buf_v[:, :, : self.L0].copy_(v0_bhld.detach())
            return self.buf_k[:, :, : self.L0], self.buf_v[:, :, : self.L0]
        with torch.inference_mode(False), torch.no_grad():
            self.t0_k = k0_bhld.detach().clone()
            self.t0_v = v0_bhld.detach().clone()
        return self.t0_k, self.t0_v

    def ensure_allocated(self, B: int, Hkv: int, L: int, D: int, dev: torch.device, dt: torch.dtype) -> None:
        M = int(self.cap_dyn)
        tot = self.L0 + (M + 1) * L
        if (
            self.buf_k is not None
            and self.buf_v is not None
            and tuple(int(s) for s in self.buf_k.shape) == (B, Hkv, tot, D)
            and self.buf_k.device == dev
            and self.buf_k.dtype == dt
            and self.L == L
        ):
            if self.t0_k is not None and self.t0_v is not None:
                with torch.inference_mode(False), torch.no_grad():
                    self.buf_k[:, :, : self.L0].copy_(self.t0_k)
                    self.buf_v[:, :, : self.L0].copy_(self.t0_v)
                self.t0_k = None
                self.t0_v = None
            return
        assert self.t0_k is not None and self.t0_v is not None
        with torch.inference_mode(False), torch.no_grad():
            self.buf_k = torch.zeros((B, Hkv, tot, D), device=dev, dtype=dt)
            self.buf_v = torch.zeros((B, Hkv, tot, D), device=dev, dtype=dt)
            self.buf_k[:, :, : self.L0].copy_(self.t0_k)
            self.buf_v[:, :, : self.L0].copy_(self.t0_v)
            self.t0_k = None
            self.t0_v = None
            self.L = L
            self.phys = torch.arange(M, device=dev, dtype=torch.long).view(1, M).expand(B, M).contiguous()
            self.step = torch.full((B, M), -1, device=dev, dtype=torch.int64)
            self.valid = torch.zeros((B, M), device=dev, dtype=torch.bool)
            self.qual = torch.full((B, M), -1.0, device=dev, dtype=torch.float32)
            self.prompt_step = torch.zeros((B, 1), device=dev, dtype=torch.int64)
            self.n_valid = 0

    def can_triton_commit(self) -> bool:
        if int(self.cap_dyn) == 0:
            return True
        if self.buf_k is None or self.buf_v is None:
            return False
        B, Hkv, _tot_l, D = (int(s) for s in self.buf_k.shape)
        slot_ld = self.L * D
        BLOCK_E = 256
        return bool(
            _HAS_TRITON
            and self.buf_k.is_cuda
            and self.buf_k.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and self.buf_v.dtype == self.buf_k.dtype
            and self.buf_k.is_contiguous()
            and self.buf_v.is_contiguous()
            and Hkv <= 65535
            and B <= 65535
            and ((slot_ld + BLOCK_E - 1) // BLOCK_E) <= ((1 << 31) - 1)
        )

    def next_stage_offset(self) -> tuple[int, int]:
        cur = min(self.n_valid, self.cap_dyn)
        off = self.L0 + cur * self.L
        self.cur_slot = cur
        self.pending = True
        return off, off + self.L

    def staging_slot(self, zero_copy: bool) -> torch.Tensor:
        # Physical slots stay dense while filling, including after rejection.
        # Once full the sole free address is the complement of the live set.
        count = self.valid.sum(1)
        if not zero_copy:
            return count
        m = self.cap_dyn
        spare = m * (m + 1) // 2 - self.phys.sum(1)
        return torch.where(count < m, count, spare)

    def plan_commit(
        self,
        q_new: torch.Tensor,
        cur_step_t: torch.Tensor,
        *,
        policy: str,
        min_gap: int,
        num_key: int,
        min_commit_qual: float = 0.12,
        zero_copy: bool = False,
        admissible: torch.Tensor | None = None,
        protect_recent: int = 0,
    ) -> dict[str, Any]:
        assert self.phys is not None and self.step is not None and self.valid is not None and self.qual is not None
        assert self.prompt_step is not None
        M = int(self.cap_dyn)
        B = int(self.phys.shape[0])
        dev = self.phys.device
        _validate_protect_recent(protect_recent, M)
        if M == 0:
            return {"noop": True}
        fifo_copy = policy in ("fifo", "recent_fifo") and not zero_copy
        if (M == 14 and _HAS_TRITON and self.step.is_cuda
                and (fifo_copy or (policy == "transformed_age_qual" and zero_copy))):
            if admissible is not None:
                # Zero is a valid quality when the threshold is disabled.
                q_new = torch.where(admissible, q_new, -1.)
            plan, _ = _launch_age_plan(self.step, self.phys, self.qual, self.valid, cur_step_t, q_new,
                                       min_commit_qual, fifo_copy=fifo_copy, protect_recent=protect_recent)
            return plan
        if M > 1:
            evict = _compute_kv_evict_idx_int64(
                policy=policy,
                cur_step=cur_step_t,
                prompt_step=self.prompt_step,
                fifo_step=self.step.unsqueeze(1),
                fifo_valid=self.valid.unsqueeze(1),
                fifo_qual=self.qual.unsqueeze(1),
                min_gap=min_gap,
                protect_recent=protect_recent,
                num_key=num_key,
            )[:, 0]
        else:
            evict = torch.zeros((B,), device=dev, dtype=torch.long)
        p = self.phys.gather(1, evict.unsqueeze(1))
        r = torch.arange(M - 1, device=dev, dtype=torch.long).view(1, M - 1)
        keep = r + (r >= evict.unsqueeze(1)).to(dtype=torch.long)
        cur_col = cur_step_t.reshape(1, 1).to(dtype=torch.int64).expand(B, 1)
        q_clean = torch.nan_to_num(q_new.detach().float().view(B, 1), nan=0., posinf=0., neginf=0.).clamp(0., 1.)
        accept = torch.isfinite(q_new.view(B, 1)) & (
            q_clean >= (min_commit_qual if policy == "transformed_age_qual" else 0.))
        if admissible is not None:
            accept = accept & admissible[:, None]
        dst = self.staging_slot(True)[:, None] if zero_copy else p

        def advance(old, value):
            return torch.where(accept, torch.cat((old.gather(1, keep), value), 1), old)

        # The copy kernel ignores -1. Before saturation the current KV is
        # already at the first empty address, even if the host prefix is full.
        copy_slot = torch.where(accept & self.valid.all(1, keepdim=True), p, -1)
        return dict(p=copy_slot.flatten(), zero_copy=zero_copy, keep=keep, accept=accept,
                    phys=advance(self.phys, dst), step=advance(self.step, cur_col),
                    valid=advance(self.valid, torch.ones_like(accept)), qual=advance(self.qual, q_clean))

    def apply_commit_inplace(self, plan: dict[str, Any]) -> None:
        if not self.pending:
            return
        self.pending = False
        assert self.buf_k is not None and self.buf_v is not None
        assert self.phys is not None and self.step is not None and self.valid is not None and self.qual is not None
        M = int(self.cap_dyn)
        if M == 0 or plan.get("noop", False):
            return
        B, Hkv, tot_l, D = (int(s) for s in self.buf_k.shape)
        if self.cur_slot == M and not plan["zero_copy"]:
            p_slot = plan["p"]
            slot_ld = self.L * D
            BLOCK_E = 256
            if self.can_triton_commit() and p_slot.dtype == torch.int64 and p_slot.is_contiguous():
                with torch.cuda.device(self.buf_k.device):
                    _launch_g28b2(
                        _g28b2_kv_bank_commit_slot_kernel,
                        "_g28b2_kv_bank_commit_slot_kernel",
                        (triton.cdiv(slot_ld, BLOCK_E), Hkv, B),
                        self.buf_k,
                        self.buf_v,
                        p_slot,
                        Hkv,
                        tot_l,
                        self.L0,
                        self.L,
                        M,
                        D,
                        PER_SAMPLE_SLOT=(B > 1),
                        BLOCK_E=BLOCK_E,
                        num_warps=4,
                    )
                _bump_stat("bank_slot_copy")
            else:
                # Zero-`.item()` device-masked fallback (`0` host syncs!)
                src_off = self.L0 + M * self.L
                dyn_end = self.L0 + M * self.L
                src_k = self.buf_k[:, :, src_off : src_off + self.L].unsqueeze(2)
                src_v = self.buf_v[:, :, src_off : src_off + self.L].unsqueeze(2)
                dst_k = self.buf_k[:, :, self.L0 : dyn_end].view(B, Hkv, M, self.L, D)
                dst_v = self.buf_v[:, :, self.L0 : dyn_end].view(B, Hkv, M, self.L, D)
                s_grid = torch.arange(M, device=self.buf_k.device, dtype=torch.int64).view(1, 1, M, 1, 1)
                sel = s_grid == p_slot.to(dtype=torch.int64).view(B, 1, 1, 1, 1)
                self.buf_k[:, :, self.L0 : dyn_end].copy_(torch.where(sel, src_k, dst_k).reshape(B, Hkv, M * self.L, D))
                self.buf_v[:, :, self.L0 : dyn_end].copy_(torch.where(sel, src_v, dst_v).reshape(B, Hkv, M * self.L, D))
        # Strictly IN-PLACE metadata updates (`0` pointer rebinding inside CUDAGraph!)
        self.phys.copy_(plan["phys"])
        self.step.copy_(plan["step"])
        self.valid.copy_(plan["valid"])
        self.qual.copy_(plan["qual"])
        if self.n_valid < M:
            self.n_valid += 1


@dataclass
class _G28B2MFBankRingState:
    """In-place static `MFBank` bank: `[slot 0 = pinned t0 | slots 1..R = circular recent | slots R+1..R+M = mature | slot last = running best]`."""

    recent_dyn_cap: int                 # R = max(0, mf_recent_cap - 1)
    num_mature: int                     # M_mat >= 0
    k_bank: torch.Tensor                # [B, TOT_SLOTS, N, C] bf16/fp32
    m_bank: torch.Tensor                # [B, TOT_SLOTS, N, 2] fp32
    conf_bank: torch.Tensor             # [B, CAND_SLOTS] fp32 (excludes running best slot)
    step_bank: torch.Tensor             # [B, CAND_SLOTS] int64 (-1 = empty)
    best_conf: torch.Tensor             # [B] fp32
    best_score: torch.Tensor            # [B] fp32
    scale_buf: torch.Tensor             # [1] fp32
    zdust_buf: torch.Tensor             # [1] fp32
    dense_out_buf: torch.Tensor         # [B, N, C + 6]

    @property
    def cand_slots(self) -> int:
        return 1 + self.recent_dyn_cap + self.num_mature

    @property
    def best_slot_idx(self) -> int:
        return self.cand_slots

    @property
    def total_slots(self) -> int:
        return self.cand_slots + 1

    def reset_inplace(self) -> None:
        with torch.inference_mode(False), torch.no_grad():
            self.k_bank.zero_()
            self.m_bank.zero_()
            self.conf_bank.zero_()
            self.step_bank.fill_(-1)
            self.best_conf.zero_()
            self.best_score.fill_(-1e9)


@dataclass
class _G28B2MotionState:
    has_t0: torch.Tensor
    c_vis: torch.Tensor
    c_vis_prev2: torch.Tensor
    var_vis: torch.Tensor
    gap: torch.Tensor
    v_prev: torch.Tensor
    c_prev_step: torch.Tensor
    var_prev_step: torch.Tensor


class _StatelessStemPropagate(nn.Module):
    """Compiled stateless `T=1` `t >= 1` RGB Stem + PatchEmbed + `corr_enc` + L2-norm (`0` graph breaks)."""

    def __init__(self, stem: nn.Module, patch_embed: nn.Module, corr_enc: nn.Module) -> None:
        super().__init__()
        self.stem = stem
        self.patch_embed = patch_embed
        self.corr_enc = corr_enc
        self.training = False  # non-recursive: never mutates caller child `.training` flags!

    def forward(self, x_rgb: torch.Tensor, *, raw_patch: bool = False
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, _C3, H, W = x_rgb.shape
        stem = self.stem
        x_in = x_rgb.to(memory_format=torch.channels_last) if getattr(stem, "_channels_last_input", False) else x_rgb
        f_s2 = stem.s2_blk(stem.s2_in(x_in))
        f_s4 = stem.s4_blk(stem.s4_in(f_s2))
        pe = self.patch_embed
        p = pe.patch_size
        Hp_e, Wp_e = H // p, W // p
        if pe._can_use_patch_linear(pe.rgb_proj, p, H, W) and (not _has_module_hooks(pe.rgb_proj)):
            x_raw = pe._patch_conv2d_linear(pe.rgb_proj, x_rgb, p).view(B, 1, Hp_e, Wp_e, pe.rgb_proj.out_channels)
        else:
            x_raw = pe.rgb_proj(x_rgb).view(B, 1, -1, Hp_e, Wp_e).permute(0, 1, 3, 4, 2).contiguous()
        x = x_raw if raw_patch else x_raw + pe.prop_frame_emb.to(dtype=x_raw.dtype)
        phi_map = self.corr_enc(f_s4)
        if phi_map.shape[-2:] != (Hp_e, Wp_e):
            phi_map = F.interpolate(phi_map, size=(Hp_e, Wp_e), mode="bilinear", align_corners=False)
        phi_in = phi_map.view(B, 1, -1, Hp_e, Wp_e).permute(0, 1, 3, 4, 2).contiguous()
        phi_in_n = F.normalize(phi_in.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=phi_in.dtype)
        return f_s2, f_s4, x, phi_in_n


class _StatelessQMCarryStep(nn.Module):
    """Compiled stateless `T=1` `t >= 1` `G3QueryMaskRefinerLoop` step (`QM_INDUCTOR_OPTIONS_SPILL_FREE`, `0` spills)."""

    def __init__(self, qm: nn.Module, loop_k: int) -> None:
        super().__init__()
        self.qm = _inference_qm(qm)
        self.loop_k = int(loop_k)
        self.training = False  # non-recursive: never mutates caller child `.training` flags!

    def forward(self, x_top: torch.Tensor, q_prev_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qm = self.qm
        B, _one, Hp, Wp, D = x_top.shape
        N = Hp * Wp
        x_flat = x_top.reshape(B, N, D)
        k_sp = qm.sp_k_norm(qm.sp_k_proj(x_flat))
        v_sp = qm.sp_v_proj(x_flat)
        q_prev = q_prev_in.to(dtype=k_sp.dtype)
        q_next, coarse_t, _ = qm._step_single_frame_g3(q_prev, k_sp, v_sp, loop_k=self.loop_k)
        H, Dh = qm.num_heads, qm.head_dim
        q_bt = qm.p2q_norm(q_next)
        rk = qm.p2q_k_proj(q_bt).view(B, qm.num_queries, H, Dh).transpose(1, 2)
        rv = qm.p2q_v_proj(q_bt).view(B, qm.num_queries, H, Dh).transpose(1, 2)
        rq = k_sp.view(B, N, H, Dh).transpose(1, 2)
        readout = F.scaled_dot_product_attention(rq, rk, rv).transpose(1, 2).reshape(B, N, qm.d_q)
        coarse_prob = torch.sigmoid(coarse_t.reshape(B, N, 1)).to(dtype=readout.dtype)
        readout = readout + qm.mask_to_readout(coarse_prob)
        delta_x = qm.sp_out_proj(qm.p2q_out_norm(readout)).view(B, 1, Hp, Wp, D)
        og = qm.out_gate.to(dtype=x_top.dtype).view(1, 1, 1, 1, D)
        x_top_refined = x_top + og * delta_x.to(dtype=x_top.dtype)
        return x_top_refined, coarse_t.view(B, 1, 1, Hp, Wp), q_next


class _StatelessDecoderTop(nn.Module):
    """Compiled stateless `T=1` decoder top (`tap_projs -> tap_fuse -> up16_8 -> occ_head`)."""

    def __init__(self, dec: nn.Module) -> None:
        super().__init__()
        self.dec = dec
        self.training = False  # non-recursive: never mutates caller child `.training` flags!

    def forward(self, tap0: torch.Tensor, tap1: torch.Tensor, occ_stats_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dec = self.dec
        B, _one, Hp, Wp, _ = tap1.shape
        p0 = dec.tap_projs[0](tap0).permute(0, 1, 4, 2, 3).reshape(B, dec.dec_dim, Hp, Wp)
        p1 = dec.tap_projs[1](tap1).permute(0, 1, 4, 2, 3).reshape(B, dec.dec_dim, Hp, Wp)
        f16 = dec.tap_fuse(torch.cat([p0, p1], dim=1))
        f8 = dec.up16_8(f16)
        f16_occ = f16.detach() if dec.occ_detach_trunk else f16
        gap = f16_occ.mean(dim=(-2, -1))
        gmp = f16_occ.flatten(-2).max(dim=-1).values
        if dec.occ_stats_dim > 0:
            occ_in = torch.cat([gap, gmp, occ_stats_t.reshape(B, dec.occ_stats_dim).to(dtype=gap.dtype)], dim=-1)
        else:
            occ_in = torch.cat([gap, gmp], dim=-1)
        occ_logits = dec.occ_head(occ_in).view(B, 1, 1)
        return f16, f8, occ_logits


class _StatelessDecoderBottom(nn.Module):
    """Compiled stateless `T=1` decoder bottom (`fuse_s2 -> s2_convex_up`)."""

    def __init__(self, dec: nn.Module) -> None:
        super().__init__()
        self.dec = dec
        self.training = False  # non-recursive: never mutates caller child `.training` flags!

    def forward(self, f4: torch.Tensor, f_s2_t: torch.Tensor, frame_rgb_t: torch.Tensor) -> torch.Tensor:
        dec = self.dec
        out_hw = (int(frame_rgb_t.shape[-2]), int(frame_rgb_t.shape[-1]))
        f2 = dec.fuse_s2[0](f4, f_s2_t)
        for i in range(1, len(dec.fuse_s2)):
            f2 = dec.fuse_s2[i](f2)
        if isinstance(dec.s2_convex_up, SobelBoundaryConvexUpsample2x):
            return dec.s2_convex_up(f2, out_hw, frames_rgb=frame_rgb_t)
        if dec.s2_convex_up is not None:
            return dec.s2_convex_up(f2, out_hw)
        return F.interpolate(dec.mask_head(f2), size=out_hw, mode="bilinear", align_corners=False)


class G28B2SlimB128MStreamEngine:
    """Pure-BF16 `sm_103a` `O(1)` Streaming Engine for `SlimB+IC2-128M + QM-K2` (`129.0M` params).

    Key Guarantees:
      - ZERO parameter/buffer/cache/training-flag mutations on `model` (`model.train()` + `backward()` unaffected!).
      - Persistent `reset()`: zeroes/re-seeds static device buffers in-place WITHOUT tearing down captured CUDA graphs!
      - Zero host syncs (`.item()`, `.tolist()`, pageable `torch.tensor(..., device="cuda")`) during steady-state ticks.
      - Per-instance `threading.RLock` + cross-stream `torch.cuda.Event` + `record_stream` + teardown fence.
      - Weakref finalizer hook cleanup (`0` leaked hooks on `model` even if engine is GC'd without `close()`).
    """

    def __init__(self, model: nn.Module, cfg: G28B2StreamConfig | Any | None = None) -> None:
        if cfg is None:
            eff_cfg = G28B2StreamConfig()
        elif isinstance(cfg, G28B2StreamConfig):
            eff_cfg = cfg
        else:
            # Seamlessly accept `Phase7StreamConfig` / `StatefulStreamConfig` for drop-in `G17` compatibility!
            eff_cfg = G28B2StreamConfig(
                k_mem=int(getattr(cfg, "k_mem", 16)),
                hyena_history=getattr(cfg, "hyena_history", None),
                mf_recent_cap=getattr(cfg, "mf_recent_cap", None),
                mf_num_mature=int(getattr(cfg, "mf_num_mature", 0)),
                kv_policy=getattr(cfg, "kv_policy", "two_timescale"),
                protect_recent=getattr(cfg, "protect_recent", 0),
                num_key=int(getattr(cfg, "num_key", 2)),
                mem_min_gap=int(getattr(cfg, "mem_min_gap", 4)),
                quality_mode=getattr(cfg, "quality_mode", "fg_conf"),
                asym_kv_mode=getattr(cfg, "asym_kv_mode", "match_causal_full"),
                ic2_dyn_decay=float(getattr(cfg, "ic2_dyn_decay", 1.0)),
                use_qm=bool(getattr(cfg, "use_qm", True)),
                qm_loop_k=getattr(cfg, "qm_loop_k", None),
                compile_regions=bool(getattr(cfg, "compile_regions", True)),
                use_nvsubq_fft=bool(getattr(cfg, "use_nvsubq_fft", True)),
                cuda_graph=bool(getattr(cfg, "cuda_graph", True)),
                graph_warmup=getattr(cfg, "graph_warmup", None),
                prefix_mode=(
                    "off"
                    if getattr(cfg, "prefix_mode", "reject") in ("auto", "off")
                    else "reject"
                ),
            )
        self._engine_lock = threading.RLock()
        self.model = model
        self.cfg: G28B2StreamConfig = eff_cfg
        self._frozen_cfg_sig = dataclasses.astuple(eff_cfg)
        self._validate_model_once()

        # Weakref dirty-epoch hook + GC finalizer so hooks never leak on `model` if engine is discarded without `close()`!
        self._cache_gen: int = 0
        self._dirty_epoch: int = 0
        self._synced_epoch: int = -1
        self._session_dirty_epoch: int = 0
        self._last_model_sig: tuple[Any, ...] | None = None
        self._session_model_sig: tuple[Any, ...] | None = None
        self._needs_reset_after_weight_refresh: bool = False
        self._inf_tensor_snaps: dict[tuple[int, str, str], tuple[tuple[Any, ...], torch.Tensor]] = {}
        self._hook_handles: list[Any] = []
        self._hook_finalizer: weakref.finalize | None = None
        self._install_dirty_hooks()

        # Compiled stateless sub-modules (lazily initialized on first CUDA steady-state tick)
        self._stem_prop_fn: Any = None
        self._qm_carry_fn: Any = None
        self._dec_top_fn: Any = None
        self._dec_bot_fn: Any = None
        self._compiled_raw_mods: list[nn.Module] = []
        self._compiled_key: tuple[Any, ...] | None = None

        # Derived immutable weight & coordinate caches (engine-owned; separate from recurrent temporal state!)
        self._lin_w_cache: dict[tuple[int, torch.dtype, torch.device], tuple[tuple[Any, ...], torch.Tensor, torch.Tensor | None]] = {}
        self._gdn2_w_qkv: dict[int, tuple[tuple[Any, ...], torch.Tensor]] = {}
        self._fa3d_w_kv: dict[int, tuple[tuple[Any, ...], torch.Tensor]] = {}
        self._hyena_w_cache: dict[int, _G28B2HyenaWeights] = {}
        self.rope_q_table: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int]] = {}
        self.rope_k_table: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int]] = {}
        self._gdn2_rope_cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}
        self._engine_coord_cache: dict[tuple[int, int, torch.device], torch.Tensor] = {}
        self._engine_yx_cache: dict[tuple[int, int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}
        self._engine_base_yx_cache: dict[tuple[int, int, torch.device], torch.Tensor] = {}

        # Persistent streaming state buffers (allocated at fixed addresses for CUDAGraph persistence across resets!)
        self.step_idx: int = 0
        self.frame_idx: int = 0
        self.step_t: torch.Tensor | None = None                 # [1] int64 device tick counter
        self._bound_shape: tuple[int, int, int, int, int] | None = None
        self._bound_dtype: torch.dtype | None = None
        self._bound_comp_dtype: tuple[bool, torch.dtype] | None = None
        self._bound_device: torch.device | None = None
        self._prompt_mask_t0: torch.Tensor | None = None        # [B, 1, H, W] fp32
        self._prompt_area_t: torch.Tensor | None = None         # [B] fp32
        self._last_q: torch.Tensor | None = None                # [B] fp32
        self._rescue_streak: torch.Tensor | None = None        # [B] int32
        self._rescue_prev_area: torch.Tensor | None = None     # [B] fp32
        self._last_anchor_dice: torch.Tensor | None = None     # [B] fp32, for commit audits

        self.phi0_in: torch.Tensor | None = None
        self.m0_2ch_in: torch.Tensor | None = None
        self.phi_prev_in: torch.Tensor | None = None
        self.phi0_mid: torch.Tensor | None = None
        self.m0_2ch_mid: torch.Tensor | None = None
        self.phi_prev_mid: torch.Tensor | None = None

        self.hyena_states: dict[int, _G28B2HyenaState] = {}
        self.gdn2_states: dict[int, torch.Tensor] = {}
        self.gdn2_gluon_calls = self.gdn2_wave6_calls = 0
        self.qm_seed = self.ic2_slots = self.mf_reliability = None
        self.kv_banks: dict[int, _G28B2KVBankBHLD] = {}
        self.q_bhld_bufs: dict[int, torch.Tensor] = {}
        self.mf_state: _G28B2MFBankRingState | None = None
        self.motion_state: _G28B2MotionState | None = None
        self.qm_state: torch.Tensor | None = None               # [B, Q, D_q] static address!
        self.dec_state: _DecoderState = _DecoderState()

        # Persistent CUDAGraph workspace (survives `reset()` whenever `(B, H, W, dtype, device, cfg)` matches!)
        self._cg: torch.cuda.CUDAGraph | None = None
        self._cg_stream: torch.cuda.Stream | None = None
        self._cg_key: tuple[Any, ...] | None = None
        self._cg_frame_in: torch.Tensor | None = None
        self._cg_out: dict[str, torch.Tensor] | None = None
        self._last_done_event: torch.cuda.Event | None = None
        self._last_event_device: torch.device | None = None
        self._last_stream_id: int | None = None
        self._recorded_stream_ids: set[int] = set()
        self._closed: bool = False

    def __copy__(self) -> G28B2SlimB128MStreamEngine:
        raise TypeError("G28B2SlimB128MStreamEngine holds live CUDA graph/stream/hook state and cannot be copied")

    def __deepcopy__(self, _memo: Any) -> G28B2SlimB128MStreamEngine:
        raise TypeError("G28B2SlimB128MStreamEngine holds live CUDA graph/stream/hook state and cannot be deep-copied")

    def __enter__(self) -> G28B2SlimB128MStreamEngine:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    @property
    def hyena_slots(self) -> dict[int, _G28B2HyenaState]:
        """Backwards-compatible read-only alias for recurrent `self.hyena_states`."""
        return self.hyena_states

    def _install_dirty_hooks(self) -> None:
        self_ref = weakref.ref(self)

        def _on_load(_module: nn.Module, _incompatible: Any) -> None:
            eng = self_ref()
            if eng is not None:
                eng._dirty_epoch += 1

        try:
            h = self.model.register_load_state_dict_post_hook(_on_load)
            self._hook_handles.append(h)
            self._hook_finalizer = weakref.finalize(self, _cleanup_hook_handles, self._hook_handles)
        except Exception:
            pass

    def mark_weights_dirty(self) -> None:
        """Notify engine if model weights were mutated in-place outside `load_state_dict`."""
        with self._engine_lock:
            self._dirty_epoch += 1

    def _fence_before_storage_release(self, *, suppress_errors: bool = False) -> None:
        """Ensure any asynchronous GPU work recorded on `_last_done_event` finishes before freeing/reusing storage."""
        ev = self._last_done_event
        if ev is not None:
            if suppress_errors:
                try:
                    ev.synchronize()
                except Exception:
                    return
            else:
                ev.synchronize()
        self._recorded_stream_ids.clear()

    def _drop_cudagraph_locked(self, *, suppress_fence_errors: bool = False) -> None:
        self._cache_gen += 1
        if self._cg is not None or self._cg_frame_in is not None or self._cg_out is not None:
            self._fence_before_storage_release(suppress_errors=suppress_fence_errors)
        self._cg = None
        self._cg_key = None
        self._cg_frame_in = None
        self._cg_out = None

    def _invalidate_weight_caches(self, *, suppress_fence_errors: bool = False) -> None:
        """Drop captured CUDAGraph & derived weight caches AFTER fencing `_last_done_event` (`0` UAF, preserves recurrent state!)."""
        self._cache_gen += 1
        self._fence_before_storage_release(suppress_errors=suppress_fence_errors)
        self._cg = None
        self._cg_key = None
        self._cg_frame_in = None
        self._cg_out = None
        self._lin_w_cache.clear()
        self._gdn2_w_qkv.clear()
        self._fa3d_w_kv.clear()
        self._hyena_w_cache.clear()
        self.rope_q_table.clear()
        self.rope_k_table.clear()
        self._gdn2_rope_cache.clear()
        self._stem_prop_fn = None
        self._qm_carry_fn = None
        self._dec_top_fn = None
        self._dec_bot_fn = None
        for w_mod in self._compiled_raw_mods:
            w_mod._modules.clear()
        self._compiled_raw_mods.clear()
        self._compiled_key = None

    def _drop_recurrent_state_buffers(self, *, suppress_fence_errors: bool = False) -> None:
        self._fence_before_storage_release(suppress_errors=suppress_fence_errors)
        self.hyena_states.clear()
        self.gdn2_states.clear()
        self.kv_banks.clear()
        self.q_bhld_bufs.clear()
        self.mf_state = None
        self.motion_state = None
        self.qm_state = None
        self.qm_seed = self.ic2_slots = self.mf_reliability = None
        self.dec_state = _DecoderState()
        self.phi0_in = None
        self.m0_2ch_in = None
        self.phi_prev_in = None
        self.phi0_mid = None
        self.m0_2ch_mid = None
        self.phi_prev_mid = None
        self._prompt_area_t = None
        self._last_q = None
        self._rescue_streak = self._rescue_prev_area = self._last_anchor_dice = None

    def close(self) -> None:
        """Release all hooks, CUDAGraph pools, compiled callables, model refs, and state buffers (`0` reference leaks)."""
        with self._engine_lock:
            dev = self._bound_device
            with _maybe_cuda_device(dev):
                if self._hook_finalizer is not None and self._hook_finalizer.alive:
                    self._hook_finalizer()
                else:
                    _cleanup_hook_handles(self._hook_handles)
                self._hook_finalizer = None
                self._invalidate_weight_caches(suppress_fence_errors=True)
                self._drop_recurrent_state_buffers(suppress_fence_errors=True)
                self._inf_tensor_snaps.clear()
                self._engine_coord_cache.clear()
                self._engine_yx_cache.clear()
                self._engine_base_yx_cache.clear()
                self._cg_stream = None
                self._prompt_mask_t0 = None
                self.step_t = None
                self._last_done_event = None
                self._last_event_device = None
                self._last_stream_id = None
                self._bound_device = None
                self._bound_shape = None
                self._bound_dtype = None
                self._bound_comp_dtype = None
                self._last_model_sig = None
                self._session_model_sig = None
                self.model = None  # type: ignore[assignment]
                self._closed = True

    @staticmethod
    def _registered_float(module: nn.Module, name: str) -> torch.Tensor | None:
        value = getattr(module, name, None)
        if (isinstance(value, torch.Tensor) and value.is_floating_point()
                and (module._parameters.get(name) is value or module._buffers.get(name) is value)):
            return value
        return None

    def _validate_model_once(self) -> None:
        m = self.model
        if m.training:
            raise ValueError("G28B2SlimB128MStreamEngine requires model.eval() (got model.training=True)")
        qm = getattr(m, "qm_refiner", None)
        model_device = next(m.parameters()).device
        if type(getattr(m, "mid_requery_idx", None)) is not int:
            raise UnsupportedStreamingConfigError("mid_requery_idx must be an integer")
        if qm is not None and (hasattr(qm, "absent_null_sink") or "_cross_attn" in vars(qm)):
            token = self._registered_float(qm, "absent_null_sink")
            if (token is None or token.shape != (qm.d_q,) or token.layout != torch.strided
                    or token.device != model_device or not _valid_sink_attention(qm)):
                raise UnsupportedStreamingConfigError(
                    "QM absent_null_sink requires a registered floating [d_q] tensor and a _cross_attn override"
                )
            _validate_ablation_tensor(token, "absent_null_sink")
        cfg_m = getattr(m, "config", None)
        if cfg_m is not None and not bool(getattr(cfg_m, "causal_temporal", True)):
            raise UnsupportedStreamingConfigError(
                "G28B2SlimB128MStreamEngine requires config.causal_temporal=True on CorrHyena4DV3"
            )
        if self.cfg.prefix_mode != "off":
            if getattr(m, "registers", None) is not None or int(getattr(cfg_m, "num_registers", 0) or 0) > 0:
                raise UnsupportedStreamingConfigError(
                    "CorrHyena4DV3 with active num_registers > 0 / registers is not supported by G28B2SlimB128MStreamEngine "
                    "(pass G28B2StreamConfig(prefix_mode='off') only when matching Phase-7 causal students that disable registers)"
                )
            if getattr(m, "anchor_tok", None) is not None or int(getattr(cfg_m, "delta_num_anchors", 0) or 0) > 0:
                raise UnsupportedStreamingConfigError(
                    "CorrHyena4DV3 with active anchor_tok (delta_num_anchors > 0) is not supported by G28B2SlimB128MStreamEngine"
                )
        mid = getattr(m, "mid_corr_block", None)
        if (
            getattr(m, "vis_pre_head", None) is not None
            or bool(getattr(cfg_m, "vis_pre_head", False))
            or bool(getattr(cfg_m, "vis_pre_into_mfbank", False))
            or (
                mid is not None
                and (
                    getattr(mid, "vis_pre_head", None) is not None
                    or bool(getattr(mid, "vis_pre_into_mfbank", False))
                )
            )
        ):
            raise UnsupportedStreamingConfigError(
                "CorrHyena4DV3 with vis_pre_head / vis_pre_into_mfbank is not supported by G28B2SlimB128MStreamEngine"
            )
        mf = getattr(mid, "mf_bank", None) if mid is not None else None
        if (
            bool(getattr(cfg_m, "use_ptr_dist_bank", False))
            or getattr(m, "ptr_dist_bank", None) is not None
            or (
                mid is not None
                and (
                    bool(getattr(mid, "use_ptr_dist_bank", False))
                    or getattr(mid, "ptr_dist_bank", None) is not None
                )
            )
            or (
                mf is not None
                and (
                    bool(getattr(mf, "use_ptr_dist_bank", False))
                    or getattr(mf, "ptr_dist_bank", None) is not None
                )
            )
        ):
            raise UnsupportedStreamingConfigError(
                "SelfBootstrappedMultiFrameBank(use_ptr_dist_bank=True) is not supported by G28B2SlimB128MStreamEngine"
            )
        if (
            getattr(m, "pointrend_head", None) is not None
            or getattr(m, "pointrend", None) is not None
            or bool(getattr(cfg_m, "use_pointrend", False))
        ):
            raise UnsupportedStreamingConfigError(
                "CorrHyena4DV3 with use_pointrend / pointrend_head is not supported by G28B2SlimB128MStreamEngine"
            )
        if getattr(m, "roi_refiner", None) is not None or bool(getattr(cfg_m, "use_roi_refiner", False)):
            raise UnsupportedStreamingConfigError(
                "CorrHyena4DV3 with use_roi_refiner / roi_refiner is not supported by G28B2SlimB128MStreamEngine"
            )
        if getattr(m, "cutie_drm", None) is not None or bool(getattr(cfg_m, "use_cutie_drm", False)):
            raise UnsupportedStreamingConfigError(
                "CorrHyena4DV3 with use_cutie_drm / cutie_drm is not supported by G28B2SlimB128MStreamEngine"
            )
        if getattr(m, "id_bank", None) is not None or bool(getattr(cfg_m, "use_multi_obj_idbank", False)):
            raise UnsupportedStreamingConfigError(
                "CorrHyena4DV3 with MultiObjIDBank is not supported by single-object G28B2SlimB128MStreamEngine"
            )
        if str(getattr(m, "attnres_mode", getattr(cfg_m, "attnres_mode", "none")) or "none") != "none":
            raise UnsupportedStreamingConfigError(
                "CorrHyena4DV3 with attnres_mode != 'none' is not supported by G28B2SlimB128MStreamEngine"
            )
        if bool(getattr(cfg_m, "use_mem_quality_head", False)):
            raise UnsupportedStreamingConfigError("use_mem_quality_head requires calibrated midpoint occupancy")
        for attr_un in ("mem_quality", "objbank_mid", "obj_dist_q8",
                        "trunk_fb", "obj_ptr_cross", "ptr_to_trunk", "disc_mf", "disc_to_trunk", "recycle_conv", "recycle_to_trunk"):
            if getattr(m, attr_un, None) is not None or (mid is not None and getattr(mid, attr_un, None) is not None):
                raise UnsupportedStreamingConfigError(
                    f"CorrHyena4DV3 with {attr_un} is not supported by G28B2SlimB128MStreamEngine"
                )
        if bool(getattr(cfg_m, "use_s8_win_fusion", False)) or bool(getattr(cfg_m, "use_s8_recmem", False)):
            raise UnsupportedStreamingConfigError(
                "CorrHyena4DV3 with use_s8_win_fusion / use_s8_recmem is not supported by G28B2SlimB128MStreamEngine"
            )
        alf = getattr(m, "alf", None)
        if (
            alf is not None
            and bool(getattr(alf, "active", False))
            and getattr(getattr(alf, "cfg", None), "mode", "none") != "none"
        ):
            raise UnsupportedStreamingConfigError(
                "Active ALF cross-layer residual state is not supported by G28B2SlimB128MStreamEngine"
            )
        dec = getattr(m, "decoder", None)
        if dec is not None:
            if (
                getattr(dec, "s4_occ_iou_head", None) is not None
                or bool(getattr(dec, "use_s4_occ_iou_head", False))
                or bool(getattr(cfg_m, "use_s4_occ_iou_head", False))
            ):
                raise UnsupportedStreamingConfigError(
                    "Decoder s4_occ_iou_head / use_s4_occ_iou_head=True is not supported by G28B2SlimB128MStreamEngine"
                )
            if getattr(dec, "pointrend", None) is not None or getattr(dec, "pointrend_head", None) is not None:
                raise UnsupportedStreamingConfigError(
                    "Decoder PointRend is not supported by G28B2SlimB128MStreamEngine"
                )
            if getattr(dec, "roi_refiner", None) is not None:
                raise UnsupportedStreamingConfigError(
                    "Decoder ROIRefiner is not supported by G28B2SlimB128MStreamEngine"
                )
            if getattr(dec, "ring_proto_s4", None) is not None:
                raise UnsupportedStreamingConfigError(
                    "Decoder ring_proto_s4 is not supported by G28B2SlimB128MStreamEngine"
                )
            if bool(getattr(dec, "use_occ_head_v2", False)) or getattr(dec, "occ_head_v2", None) is not None:
                raise UnsupportedStreamingConfigError(
                    "Decoder use_occ_head_v2=True is not supported by G28B2SlimB128MStreamEngine"
                )
            if (
                bool(getattr(dec, "use_convex_upsample", False))
                or bool(getattr(dec, "use_pixelshuffle_4x", False))
                or bool(getattr(cfg_m, "use_convex_upsample", False))
                or bool(getattr(cfg_m, "use_pixelshuffle_4x", False))
                or (
                    getattr(dec, "s2_convex_up", None) is not None
                    and not isinstance(getattr(dec, "s2_convex_up", None), SobelBoundaryConvexUpsample2x)
                )
            ):
                raise UnsupportedStreamingConfigError(
                    "Decoder use_convex_upsample / use_pixelshuffle_4x is not supported by G28B2SlimB128MStreamEngine"
                )
            if (
                getattr(dec, "s8_win_fusion", None) is not None
                or getattr(dec, "s8_recmem", None) is not None
                or bool(getattr(dec, "use_s8_win_fusion", False))
                or bool(getattr(dec, "use_s8_recmem", False))
            ):
                raise UnsupportedStreamingConfigError(
                    "Decoder s8_win_fusion / s8_recmem is not supported by G28B2SlimB128MStreamEngine"
                )
        for b_idx, blk in enumerate(getattr(m, "blocks", [])):
            orig = getattr(blk, "_orig_mod", blk)
            kind = getattr(orig, "kind", "H")
            if kind not in ("H", "G", "A"):
                raise UnsupportedStreamingConfigError(
                    f"Unsupported block[{b_idx}] kind={kind!r}; expected 'H'|'G'|'A'"
                )
            if kind == "H":
                mx = orig.mixer
                if not bool(getattr(mx, "causal_temporal", False)):
                    raise UnsupportedStreamingConfigError(
                        f"Hyena block[{b_idx}] has causal_temporal=False (non-causal model)"
                    )
                if getattr(mx, "short_conv", None) is None or getattr(mx, "short_conv_t", None) is None:
                    raise UnsupportedStreamingConfigError(
                        f"Hyena block[{b_idx}] lacks separable short_conv + short_conv_t required by G28-B2"
                    )
            elif kind == "G":
                mx = orig.mixer
                if bool(getattr(mx, "bidirectional", False)):
                    raise UnsupportedStreamingConfigError(
                        f"GDN2 block[{b_idx}] has bidirectional=True (non-causal model)"
                    )
                if bool(getattr(mx, "use_m3", False)):
                    raise UnsupportedStreamingConfigError(
                        f"GDN2 block[{b_idx}] use_m3=True is not supported by G28B2SlimB128MStreamEngine"
                    )
                freeze = getattr(mx, "use_occ_freeze", False)
                accepts = getattr(orig, "_gdn2_accepts_occ_freeze", False)
                qkv = getattr(orig, "_gdn2_qkv_accepts_occ_freeze", False)
                if type(freeze) is not bool or type(accepts) is not bool or type(qkv) is not bool:
                    raise UnsupportedStreamingConfigError("GDN2 occupancy flags must be bool")
                if freeze:
                    if not accepts or mf is None or not 0 <= m.mid_requery_idx < b_idx:
                        raise UnsupportedStreamingConfigError(
                            f"GDN2 block[{b_idx}] use_occ_freeze requires midpoint occupancy before this block"
                        )
                    for name in ("occ_freeze_scale", "occ_freeze_bias"):
                        value = self._registered_float(mx, name)
                        if (value is None or value.shape not in ((), (1,)) or value.layout != torch.strided
                                or value.device != model_device):
                            raise UnsupportedStreamingConfigError(
                                f"GDN2 block[{b_idx}] requires a registered one-element floating {name}"
                            )
                        _validate_ablation_tensor(value, name)
            elif kind == "A":
                mx = orig.mixer
                if int(getattr(mx, "asym_kv_topk_k", 0) or 0) > 0:
                    raise UnsupportedStreamingConfigError(
                        f"FA3D block[{b_idx}] asym_kv_topk_k > 0 is not supported by G28B2SlimB128MStreamEngine"
                    )

    def _iter_persistent_cuda_tensors(self):
        seen: set[int] = set()

        def _walk(obj: Any):
            if isinstance(obj, torch.Tensor):
                if obj.is_cuda and id(obj) not in seen and not _is_zero_tensor(obj):
                    seen.add(id(obj))
                    yield obj
            elif isinstance(obj, dict):
                for v in obj.values():
                    yield from _walk(v)
            elif isinstance(obj, (list, tuple)):
                for v in obj:
                    yield from _walk(v)
            elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
                for f_i in dataclasses.fields(obj):
                    yield from _walk(getattr(obj, f_i.name))

        for root_obj in (
            self.step_t,
            self._prompt_mask_t0,
            self._prompt_area_t,
            self._last_q,
            self._rescue_streak, self._rescue_prev_area, self._last_anchor_dice,
            self.phi0_in,
            self.m0_2ch_in,
            self.phi_prev_in,
            self.phi0_mid,
            self.m0_2ch_mid,
            self.phi_prev_mid,
            self.hyena_states,
            self._hyena_w_cache,
            self._lin_w_cache,
            self._gdn2_w_qkv,
            self._fa3d_w_kv,
            self.rope_q_table,
            self.rope_k_table,
            self._gdn2_rope_cache,
            self._engine_coord_cache,
            self._engine_yx_cache,
            self._engine_base_yx_cache,
            self.gdn2_states,
            self.kv_banks,
            self.q_bhld_bufs,
            self.mf_state,
            self.motion_state,
            self.qm_state, self.qm_seed, self.ic2_slots, self.mf_reliability,
            self.dec_state,
            self._cg_frame_in,
            self._cg_out,
        ):
            yield from _walk(root_obj)

    def _handle_device_migration_locked(self, target_dev: torch.device | None) -> None:
        """Fence old CUDA device and clear bound event/stream/graph state before entering a new device (`[P1-6]`)."""
        if target_dev is None:
            return
        old_dev = self._last_event_device if self._last_event_device is not None else self._bound_device
        if old_dev is None or (old_dev == target_dev and (self._bound_device is None or self._bound_device == target_dev)):
            return
        with _maybe_cuda_device(old_dev):
            self._fence_before_storage_release()
            self._invalidate_weight_caches()
            self._drop_recurrent_state_buffers()
        self._inf_tensor_snaps.clear()
        self._engine_coord_cache.clear()
        self._engine_yx_cache.clear()
        self._engine_base_yx_cache.clear()
        self._cg_stream = None
        self.step_t = None
        self._prompt_mask_t0 = None
        self._last_done_event = None
        self._last_event_device = None
        self._last_stream_id = None
        self._recorded_stream_ids.clear()
        self._bound_device = target_dev
        self._bound_shape = None

    def _sync_stream_entry(self, dev: torch.device) -> torch.cuda.Stream | None:
        if dev.type != "cuda":
            return None
        if self._last_event_device is not None and self._last_event_device != dev:
            self._handle_device_migration_locked(dev)
        cur_s = torch.cuda.current_stream(dev)
        cur_sid = int(cur_s.cuda_stream)
        if (
            self._last_done_event is not None
            and self._last_event_device == dev
            and self._last_stream_id is not None
            and self._last_stream_id != cur_sid
        ):
            cur_s.wait_event(self._last_done_event)
            if cur_sid not in self._recorded_stream_ids:
                for t in self._iter_persistent_cuda_tensors():
                    if _normalize_device(t.device) == dev:
                        t.record_stream(cur_s)
                self._recorded_stream_ids.add(cur_sid)
        else:
            self._recorded_stream_ids.add(cur_sid)
        return cur_s

    def _sync_stream_exit(self, cur_s: torch.cuda.Stream | None, dev: torch.device) -> None:
        if cur_s is None or dev.type != "cuda":
            return
        if self._last_done_event is None or self._last_event_device != dev:
            with _maybe_cuda_device(dev):
                self._last_done_event = torch.cuda.Event(enable_timing=False)
            self._last_event_device = dev
        self._last_done_event.record(cur_s)
        self._last_stream_id = int(cur_s.cuda_stream)

    def _get_engine_coords(self, Hp: int, Wp: int, dev: torch.device) -> torch.Tensor:
        """Engine-owned `[1, 1, Hp*Wp, 2]` FP32 coordinates (`0` inference-tensor pollution of caller `model`!)."""
        key = (int(Hp), int(Wp), dev)
        cached = self._engine_coord_cache.get(key)
        if cached is not None:
            return cached
        with torch.inference_mode(False), torch.no_grad():
            ys = torch.linspace(-1.0, 1.0, Hp, device=dev, dtype=torch.float32)
            xs = torch.linspace(-1.0, 1.0, Wp, device=dev, dtype=torch.float32)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            coords = torch.stack([yy, xx], dim=-1).reshape(1, 1, Hp * Wp, 2).contiguous()
        self._engine_coord_cache[key] = coords
        return coords

    def _get_engine_yx(self, Hp: int, Wp: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Engine-owned `(yy, xx)` `[Hp, Wp]` FP32 grid (`0` inference-tensor pollution of caller `model`!)."""
        key = (int(Hp), int(Wp), dev)
        cached = self._engine_yx_cache.get(key)
        if cached is not None:
            return cached
        with torch.inference_mode(False), torch.no_grad():
            ys = torch.linspace(-1.0, 1.0, Hp, device=dev, dtype=torch.float32)
            xs = torch.linspace(-1.0, 1.0, Wp, device=dev, dtype=torch.float32)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            pair = (yy.contiguous(), xx.contiguous())
        self._engine_yx_cache[key] = pair
        return pair

    def _get_engine_base_yx(self, H8: int, W8: int, dev: torch.device) -> torch.Tensor:
        """Engine-owned `[1, 2, H8, W8]` FP32 grid (`0` growth of caller `dec.s8_anchor_corr._grid_cache`!)."""
        key = (int(H8), int(W8), dev)
        cached = self._engine_base_yx_cache.get(key)
        if cached is not None:
            return cached
        with torch.inference_mode(False), torch.no_grad():
            ys = torch.linspace(-1.0, 1.0, H8, device=dev, dtype=torch.float32)
            xs = torch.linspace(-1.0, 1.0, W8, device=dev, dtype=torch.float32)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            grid = torch.stack([yy, xx], dim=0).unsqueeze(0).contiguous()
        self._engine_base_yx_cache[key] = grid
        return grid

    def _get_gdn2_rope(self, mixer: Any, Hp: int, Wp: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Engine-owned `T=1` GDN2 3D-RoPE cache (`0` growth of caller `mixer._rope_tables`!)."""
        grid_thw = (1, int(Hp), int(Wp))
        if (
            getattr(mixer, "_default_grid_thw", None) == grid_thw
            and getattr(mixer, "_default_rope_cos", None) is not None
            and mixer._default_rope_cos.device == dev
        ):
            return mixer._default_rope_cos, mixer._default_rope_sin
        eff_ref_hw = getattr(mixer, "_rope_ref_hw", None) if getattr(mixer, "_fov_norm_rope", False) else None
        key = (
            1,
            int(Hp),
            int(Wp),
            int(mixer.head_dim),
            mixer.rope_dims,
            mixer.rope_mode,
            None if mixer.rope_theta is None else float(mixer.rope_theta),
            None if mixer.temporal_theta is None else float(mixer.temporal_theta),
            bool(mixer.temporal_rope),
            eff_ref_hw,
            dev,
        )
        pair = self._gdn2_rope_cache.get(key)
        if pair is None:
            with torch.inference_mode(False), torch.no_grad():
                pair = build_3d_rope_cos_sin(
                    grid_thw,
                    mixer.head_dim,
                    rope_dims=mixer.rope_dims,
                    rope_mode=mixer.rope_mode,
                    rope_theta=mixer.rope_theta,
                    temporal_theta=mixer.temporal_theta,
                    temporal_rope=mixer.temporal_rope,
                    t_offset=0,
                    ref_hw=eff_ref_hw,
                    device=dev,
                )
            self._gdn2_rope_cache[key] = pair
        return pair

    def _s8_anchor_corr_step_owned(
        self,
        mod: Any,
        f8_t: torch.Tensor,
        f_s4_t: torch.Tensor,
        prompt_mask: torch.Tensor | None,
        u_flow_s16_t: torch.Tensor | None,
        dec_state: _DecoderState,
        *,
        step_idx: int,
    ) -> torch.Tensor:
        """Exact single-frame `FlowGuidedS8AnchorCorr` using engine-owned `_get_engine_base_yx` (`0` caller cache growth!)."""
        B = int(f8_t.shape[0])
        H8, W8 = int(f8_t.shape[-2]), int(f8_t.shape[-1])
        dtype = _autocast_compute_dtype(f8_t)
        f_s8 = mod.s8_enc(f_s4_t)
        if f_s8.shape[-2:] != (H8, W8):
            f_s8 = F.interpolate(f_s8, size=(H8, W8), mode="bilinear", align_corners=False)
        C = int(mod.c_s8)
        phi_bt = F.normalize(f_s8.float(), p=2.0, dim=1, eps=1e-6).to(dtype=dtype)
        if step_idx == 0 or dec_state.s8_phi0 is None or dec_state.s8_m0 is None:
            assert prompt_mask is not None
            _require_finite_prompt("S8 correlation", phi_bt)
            dec_state.s8_phi0 = phi_bt.detach()
            dec_state.s8_m0 = _dual_area_max_prompt(prompt_mask, H8, W8).to(dtype=dtype).detach()

        phi0 = dec_state.s8_phi0
        m0_s8 = dec_state.s8_m0
        if getattr(mod, "inward_logit_scale", False):
            scale = _clamp_with_inward_grad(mod.logit_scale.float(), 0.0, math.log(50.0)).exp()
        else:
            scale = mod.logit_scale.float().exp().clamp(max=40.0)
        r = int(mod.r_loc)
        k2 = int(mod.k_loc) * int(mod.k_loc)
        phi0_u = (
            F.pad(phi0, (r, r, r, r))
            .unfold(2, H8, 1)
            .unfold(3, W8, 1)
            .permute(0, 4, 5, 1, 2, 3)
            .reshape(B * H8 * W8, C, k2)
        )
        phi_q = phi_bt.permute(0, 2, 3, 1).reshape(B * H8 * W8, 1, C)
        m0_u = F.pad(m0_s8, (r, r, r, r)).unfold(2, H8, 1).unfold(3, W8, 1).reshape(B, 2, k2, H8, W8)

        with torch.amp.autocast(device_type=f8_t.device.type, enabled=False):
            c_loc_f = torch.matmul(phi_q.float(), phi0_u.float()).view(B, H8, W8, k2).permute(0, 3, 1, 2)
            attn_loc_f = torch.softmax(c_loc_f * scale, dim=1)
            p_s8_loc = torch.einsum("buhw,bmuhw->bmhw", attn_loc_f, m0_u.float()).to(dtype=dtype)
            c_loc = c_loc_f.to(dtype=dtype)
            loc_max = c_loc_f.amax(dim=1, keepdim=True).to(dtype=dtype)

        base_yx = self._get_engine_base_yx(H8, W8, f8_t.device)
        if u_flow_s16_t is not None:
            Hp, Wp = int(u_flow_s16_t.shape[2]), int(u_flow_s16_t.shape[3])
            u_s8 = F.interpolate(
                u_flow_s16_t.detach().float().permute(0, 1, 4, 2, 3).reshape(B, 2, Hp, Wp),
                size=(H8, W8),
                mode="bilinear",
                align_corners=True,
            )
            src_yx = (base_yx + u_s8).clamp(-1.5, 1.5)
        else:
            src_yx = base_yx.expand(B, -1, -1, -1)
        grid_xy = src_yx.permute(0, 2, 3, 1).flip(-1).contiguous()
        phi0_w = F.normalize(
            F.grid_sample(phi0.float(), grid_xy, mode="bilinear", padding_mode="border", align_corners=True),
            p=2.0,
            dim=1,
            eps=1e-6,
        ).to(dtype=dtype)
        m0_w = F.grid_sample(m0_s8.float(), grid_xy, mode="bilinear", padding_mode="zeros", align_corners=True).to(dtype=dtype)

        with torch.amp.autocast(device_type=f8_t.device.type, enabled=False):
            phi_bt_f = phi_bt.float()
            phi0_wp_f = F.pad(phi0_w.float(), (1, 1, 1, 1))
            m0_wp_f = F.pad(m0_w.float(), (1, 1, 1, 1))
            c_w_list = [(phi_bt_f * phi0_wp_f[:, :, dy : dy + H8, dx : dx + W8]).sum(dim=1) for dy in range(3) for dx in range(3)]
            m_w_list = [m0_wp_f[:, :, dy : dy + H8, dx : dx + W8] for dy in range(3) for dx in range(3)]
            c_warp_f = torch.stack(c_w_list, dim=1)
            attn_w_f = torch.softmax(c_warp_f * scale, dim=1)
            p_s8_warp = (attn_w_f.unsqueeze(1) * torch.stack(m_w_list, dim=2)).sum(dim=2).to(dtype=dtype)
            c_warp = c_warp_f.to(dtype=dtype)
            warp_max = c_warp_f.amax(dim=1, keepdim=True).to(dtype=dtype)

            m_fg = (m0_s8[:, 1:2].float() > 0.05).float()
            m_bg = (1.0 - m_fg).clamp(0.0, 1.0)
            has_fg = m_fg.sum(dim=(-2, -1), keepdim=True) > 0.5
            has_bg = m_bg.sum(dim=(-2, -1), keepdim=True) > 0.5
            p_fg = F.normalize(
                (phi0.float() * m_fg).sum(dim=(-2, -1), keepdim=True) / m_fg.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-4),
                p=2.0,
                dim=1,
                eps=1e-6,
            )
            p_bg = F.normalize(
                (phi0.float() * m_bg).sum(dim=(-2, -1), keepdim=True) / m_bg.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-4),
                p=2.0,
                dim=1,
                eps=1e-6,
            )
            s_fg = torch.where(has_fg, (phi_bt_f * p_fg).sum(dim=1, keepdim=True), torch.zeros((B, 1, H8, W8), device=f8_t.device))
            s_bg = torch.where(has_bg, (phi_bt_f * p_bg).sum(dim=1, keepdim=True), torch.zeros((B, 1, H8, W8), device=f8_t.device))
            s_diff = torch.where(has_fg & has_bg, s_fg - s_bg, torch.zeros_like(s_fg))
            proto_3 = torch.cat([s_fg, s_bg, s_diff], dim=1).to(dtype=dtype)

        corr_cat = torch.cat([c_loc, p_s8_loc, loc_max, c_warp, p_s8_warp, warp_max, proto_3], dim=1)
        return f8_t + mod.fuse(corr_cat).to(dtype=f8_t.dtype) + mod.feat_skip(f_s8.to(dtype=dtype)).to(dtype=f8_t.dtype)

    @property
    def _state(self) -> G28B2SlimB128MStreamEngine:
        """`Phase7OnlineStreamer` / `G17` drop-in compatibility (`st._state.qm_state`)."""
        return self

    @property
    def graph_active(self) -> bool:
        with self._engine_lock:
            return self._cg is not None

    @property
    def graph_warmup_ticks(self) -> int:
        return max(self.cfg.eff_graph_warmup, int(self.cfg.k_mem) - 1)

    def clear(self) -> None:
        """Reset state AND release any captured CUDAGraph pool (explicit pool drop, unlike persistent `reset()`)."""
        with self._engine_lock:
            self.reset()
            with _maybe_cuda_device(self._bound_device):
                self._drop_cudagraph_locked()

    def reset(
        self,
        prompt_frame_or_mask: torch.Tensor | None = None,
        prompt_mask: torch.Tensor | None = None,
        *,
        prompt_frame_idx: int = 0,
        frame_idx: int | None = None,
    ) -> dict[str, Any] | None:
        """Reset per-video state **in-place** while preserving any compatible captured `CUDAGraph` (`0 ms` recapture!).

        Supports BOTH calling conventions seamlessly:
          1. `Phase7OnlineStreamer` / `G17` style: `out0 = engine.reset(prompt_frame, prompt_mask, prompt_frame_idx=0)`
             (resets in-place, runs `t=0`, and returns `t=0` prediction dict).
          2. `G28-B1` style: `engine.reset()` or `engine.reset(prompt_mask)` (resets in-place and returns `None`;
             the next `engine.step(frame0, prompt_mask)` runs `t=0`).
        """
        with self._engine_lock:
            if self._closed:
                raise RuntimeError("G28B2SlimB128MStreamEngine.close() was already called")
            _validate_protect_recent(self.cfg.protect_recent, self.cfg.cap_dyn)
            if dataclasses.astuple(self.cfg) != self._frozen_cfg_sig:
                raise RuntimeError("G28B2StreamConfig was mutated after initialization; build a new engine instead")
            if self.model.training:
                raise ValueError("G28B2SlimB128MStreamEngine requires model.eval()")
            self._validate_model_once()

            eff_f_idx = int(prompt_frame_idx if frame_idx is None else frame_idx)
            run_t0_now = prompt_mask is not None and prompt_frame_or_mask is not None
            pm_only = prompt_frame_or_mask if (prompt_mask is None and prompt_frame_or_mask is not None) else prompt_mask

            dev = self._bound_device
            if run_t0_now and isinstance(prompt_frame_or_mask, torch.Tensor):
                dev = _normalize_device(prompt_frame_or_mask.device)
            elif pm_only is not None and isinstance(pm_only, torch.Tensor) and pm_only.device.type == "cuda":
                dev = _normalize_device(pm_only.device)
            else:
                for t_mb in self.model.parameters():
                    if t_mb is not None:
                        m_dev = _normalize_device(t_mb.device)
                        if self._bound_device is not None and m_dev != self._bound_device:
                            dev = m_dev
                        break
            self._handle_device_migration_locked(dev)

            with _maybe_cuda_device(dev):
                cur_model_sig = _compute_modules_signature((self.model,))
                inf_changed, pending_snaps = _inf_tensors_changed_and_refresh((self.model,), self._inf_tensor_snaps, commit=False)
                if (
                    (self._last_model_sig is not None and (inf_changed or cur_model_sig != self._last_model_sig))
                    or (self._synced_epoch >= 0 and self._synced_epoch != self._dirty_epoch)
                ):
                    self._invalidate_weight_caches()
                if pending_snaps is not None:
                    self._inf_tensor_snaps.clear()
                    self._inf_tensor_snaps.update(pending_snaps)
                self._last_model_sig = cur_model_sig
                self._session_model_sig = cur_model_sig
                self._synced_epoch = self._dirty_epoch
                self._session_dirty_epoch = self._dirty_epoch

                cur_s = self._sync_stream_entry(self._bound_device) if self._bound_device is not None else None
                try:
                    self.step_idx = 0
                    self.frame_idx = eff_f_idx
                    with torch.inference_mode(False), torch.no_grad():
                        if self.step_t is not None:
                            self.step_t.zero_()

                        # Zero persistent state buffers IN-PLACE so existing `self._cg` addresses remain 100% valid!
                        for hs in self.hyena_states.values():
                            hs.hist_ring.zero_()
                            hs.h_ring_blc.zero_()
                        for s_buf in self.gdn2_states.values():
                            s_buf.zero_()
                        for bank in self.kv_banks.values():
                            bank.reset_inplace()
                        if self.mf_state is not None:
                            self.mf_state.reset_inplace()
                        if self.qm_state is not None:
                            self.qm_state.zero_()
                        if self._last_q is not None:
                            self._last_q.zero_()
                        for state in (self._rescue_streak, self._rescue_prev_area, self._last_anchor_dice):
                            if state is not None:
                                state.zero_()
                        if self.phi0_in is not None:
                            self.phi0_in.zero_()
                        if self.m0_2ch_in is not None:
                            self.m0_2ch_in.zero_()
                        if self.phi_prev_in is not None:
                            self.phi_prev_in.zero_()
                        if self.phi0_mid is not None:
                            self.phi0_mid.zero_()
                        if self.m0_2ch_mid is not None:
                            self.m0_2ch_mid.zero_()
                        if self.phi_prev_mid is not None:
                            self.phi_prev_mid.zero_()
                        if self.motion_state is not None:
                            self.motion_state.has_t0.zero_()
                            self.motion_state.c_vis.zero_()
                            self.motion_state.c_vis_prev2.zero_()
                            self.motion_state.var_vis.zero_()
                            self.motion_state.gap.zero_()
                            self.motion_state.v_prev.zero_()
                            self.motion_state.c_prev_step.zero_()
                            self.motion_state.var_prev_step.zero_()
                        ds = self.dec_state
                        for attr in (
                            "s8_phi0",
                            "s8_m0",
                            "fg_proto_s4",
                            "bg_proto_s4",
                            "ic2_m0_s4",
                            "ic2_e_fg0",
                            "ic2_e_bg0",
                            "ic2_has_fg0",
                            "ic2_has_bg0",
                            "ic2_fg_dyn_num",
                            "ic2_fg_dyn_den",
                            "ic2_bg_dyn_num",
                            "ic2_bg_dyn_den",
                            "ic2_phi_prev",
                            "ic2_p1_prev_s8",
                        ):
                            t_buf = getattr(ds, attr, None)
                            if isinstance(t_buf, torch.Tensor):
                                t_buf.zero_()

                    if pm_only is not None and not run_t0_now:
                        self._bind_prompt_mask(pm_only, target_device=self._bound_device)
                    else:
                        self._prompt_mask_t0 = None

                    if self._cg is not None:
                        _bump_stat("persistent_graph_resets")
                finally:
                    if cur_s is not None and self._bound_device is not None:
                        self._sync_stream_exit(cur_s, self._bound_device)

            self._needs_reset_after_weight_refresh = False
            if run_t0_now:
                assert prompt_frame_or_mask is not None and prompt_mask is not None
                return self.step(prompt_frame_or_mask, prompt_mask, frame_idx=eff_f_idx)
            return None

    def _bind_prompt_mask(self, prompt_mask: torch.Tensor, *, target_device: torch.device | None = None) -> torch.Tensor:
        if not isinstance(prompt_mask, torch.Tensor):
            raise TypeError(f"prompt_mask must be a torch.Tensor, got {type(prompt_mask)!r}")
        if prompt_mask.is_complex():
            raise TypeError(f"prompt_mask must be real-valued, got {prompt_mask.dtype}")
        _check_tensor_storage_bounds(prompt_mask, "prompt_mask")
        pm = _materialize_clean(prompt_mask)
        if pm.ndim == 5:
            if int(pm.shape[1]) != 1 or int(pm.shape[2]) != 1:
                raise ValueError(
                    f"G28B2SlimB128MStreamEngine expects single-frame single-object prompt_mask [B, 1, 1, H, W], got {tuple(pm.shape)}"
                )
            pm4 = pm[:, 0]
        elif pm.ndim == 4:
            if int(pm.shape[1]) != 1:
                raise ValueError(
                    f"G28B2SlimB128MStreamEngine expects single-object prompt_mask [B, 1, H, W] (channel dim 1), got {tuple(pm.shape)}"
                )
            pm4 = pm
        elif pm.ndim == 3:
            pm4 = pm.unsqueeze(1)
        else:
            raise ValueError(f"Unsupported prompt_mask shape {tuple(pm.shape)}; expected 3D/4D/5D single-object mask")
        dst_dev = pm4.device if target_device is None else target_device
        with torch.inference_mode(False), torch.no_grad():
            pm_f = pm4.detach().to(device=dst_dev, dtype=torch.float32).contiguous()
            # Treat invalid pixels as background before any prompt consumer
            # (stem, anchors, IC2, QM or area). Never edit the caller's mask.
            pm_f = torch.nan_to_num(pm_f, nan=0., posinf=0., neginf=0.)
            self._prompt_mask_t0 = pm_f
            B = int(pm_f.shape[0])
            # Use strict `> 0.5` binarization matching `eval_vos_streaming.py:1317` (`sweep3` §3)
            pa = (pm_f.reshape(B, -1) > 0.5).float().sum(dim=-1)
            if self._prompt_area_t is not None and self._prompt_area_t.shape == (B,) and self._prompt_area_t.device == dst_dev:
                self._prompt_area_t.copy_(pa)
            else:
                self._prompt_area_t = pa.clone()
                if self.cfg.area_rescue:
                    self._rescue_streak = torch.zeros_like(pa, dtype=torch.int32)
                    self._rescue_prev_area = torch.zeros_like(pa)
                if self.cfg.anchor_warp_min_dice:
                    self._last_anchor_dice = torch.zeros_like(pa)
        return pm_f

    def _lin(self, x2d: torch.Tensor, lin_mod: nn.Linear, dt: torch.dtype) -> torch.Tensor:
        if _has_module_hooks(lin_mod):
            x_h = x2d if (torch.is_autocast_enabled(x2d.device.type) or x2d.dtype == lin_mod.weight.dtype) else x2d.to(dtype=lin_mod.weight.dtype)
            return lin_mod(x_h).to(dtype=dt)
        x_in = x2d if x2d.dtype == dt else x2d.to(dtype=dt)
        w = lin_mod.weight
        b = lin_mod.bias
        if w.dtype == dt and (b is None or b.dtype == dt) and not (_is_zero_tensor(w) or w.is_neg()):
            return F.linear(x_in, w, b)
        key = (id(lin_mod), dt, x_in.device)
        sig = (_tensor_meta_sig(w), _tensor_meta_sig(b) if b is not None else None)
        ent = self._lin_w_cache.get(key)
        if ent is None or ent[0] != sig:
            if ent is not None:
                self._drop_cudagraph_locked()
            with torch.inference_mode(False), torch.no_grad():
                wc = _materialize_clean_contig(w.detach()).to(device=x_in.device, dtype=dt)
                bc = _materialize_clean_contig(b.detach()).to(device=x_in.device, dtype=dt) if b is not None else None
            self._lin_w_cache[key] = (sig, wc, bc)
        else:
            _, wc, bc = ent
        return F.linear(x_in, wc, bc)

    def _norm(self, norm_mod: nn.Module, x: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        if _has_module_hooks(norm_mod) or not hasattr(norm_mod, "weight"):
            w_n = getattr(norm_mod, "weight", None)
            x_n = (
                x.to(dtype=w_n.dtype)
                if (isinstance(w_n, torch.Tensor) and not torch.is_autocast_enabled(x.device.type) and x.dtype != w_n.dtype)
                else x
            )
            return norm_mod(x_n).to(dtype=dt)
        eps = getattr(norm_mod, "eps", 1e-6)
        eps_f = 1e-6 if eps is None else float(eps)
        return g28b2_rmsnorm(x if x.dtype == dt else x.to(dtype=dt), norm_mod.weight, eps=eps_f)

    def _run_block_mlp(self, blk: Any, x_3d: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        B, L, C = (int(s) for s in x_3d.shape)
        h_n = self._norm(blk.norm2, x_3d, dt)
        mlp = blk.mlp
        if (
            hasattr(mlp, "w1")
            and hasattr(mlp, "w2")
            and getattr(mlp, "w3", None) is None
            and getattr(mlp, "mlp_type", "relu2") == "relu2"
            and (not _has_module_hooks(mlp))
        ):
            h2 = h_n.reshape(B * L, C)
            mid = g28b2_relu2(self._lin(h2, mlp.w1, dt))
            return self._lin(mid, mlp.w2, dt).view(B, L, C)
        w1 = getattr(mlp, "w1", None)
        w_m = getattr(w1, "weight", None)
        h_mlp = (
            h_n.to(dtype=w_m.dtype)
            if (isinstance(w_m, torch.Tensor) and not torch.is_autocast_enabled(h_n.device.type) and h_n.dtype != w_m.dtype)
            else h_n
        )
        return mlp(h_mlp).to(dtype=dt)

    def _ensure_compiled_helpers(self, dev: torch.device, dt: torch.dtype) -> None:
        m = self.model
        qm = getattr(m, "qm_refiner", None) if self.cfg.use_qm else None
        loop_k = (
            int(self.cfg.qm_loop_k)
            if self.cfg.qm_loop_k is not None
            else int(getattr(qm, "active_loop_k", 2))
        ) if qm is not None else 0
        has_hooks = _model_has_any_hooks(m)
        ckey = (dev, dt, bool(self.cfg.compile_regions), bool(has_hooks), id(qm), loop_k, len(m.tap_indices),
                hasattr(qm, "absent_null_sink"), _attention_key(qm))
        if self._compiled_key == ckey:
            return

        stem_mod = _StatelessStemPropagate(m.stem, m.patch_embed, m.corr_enc)
        qm_mod = _StatelessQMCarryStep(qm, loop_k) if isinstance(qm, nn.Module) else None
        can_dec_top = (
            len(m.decoder.tap_projs) == 2
            and not bool(getattr(m.decoder, "use_occ_head_v2", False))
            and getattr(m.decoder, "s8_anchor_corr", None) is None
        )
        dec_top_mod = _StatelessDecoderTop(m.decoder) if can_dec_top else None
        dec_bot_mod = _StatelessDecoderBottom(m.decoder)
        for old_w in self._compiled_raw_mods:
            old_w._modules.clear()
        self._compiled_raw_mods = [w for w in (stem_mod, qm_mod, dec_top_mod, dec_bot_mod) if w is not None]

        use_comp = bool(self.cfg.compile_regions and (not has_hooks) and dev.type == "cuda" and dt == torch.bfloat16)
        opts = dict(QM_INDUCTOR_OPTIONS_SPILL_FREE)
        if use_comp:
            self._stem_prop_fn = torch.compile(stem_mod, fullgraph=True, dynamic=False, options=opts)
            self._qm_carry_fn = (
                torch.compile(qm_mod, fullgraph=True, dynamic=False, options=opts) if qm_mod is not None else None
            )
            self._dec_top_fn = (
                torch.compile(dec_top_mod, fullgraph=True, dynamic=False, options=opts)
                if dec_top_mod is not None
                else None
            )
            self._dec_bot_fn = torch.compile(dec_bot_mod, fullgraph=True, dynamic=False, options=opts)
        else:
            self._stem_prop_fn = stem_mod
            self._qm_carry_fn = qm_mod
            self._dec_top_fn = dec_top_mod
            self._dec_bot_fn = dec_bot_mod
        self._compiled_key = ckey

    def _ensure_hyena_state(
        self, idx: int, B: int, Hp: int, Wp: int, C: int, dev: torch.device, dt: torch.dtype
    ) -> _G28B2HyenaState:
        C3 = 3 * C
        BHW = B * Hp * Wp
        W_t = int(self.cfg.eff_hyena_history)
        st = self.hyena_states.get(idx)
        if (
            st is None
            or tuple(int(s) for s in st.hist_ring.shape) != (2, B, Hp, Wp, C3)
            or tuple(int(s) for s in st.h_ring_blc.shape) != (W_t, BHW, C)
            or st.hist_ring.device != dev
            or st.hist_ring.dtype != dt
        ):
            with torch.inference_mode(False), torch.no_grad():
                st = _G28B2HyenaState(
                    hist_ring=torch.zeros((2, B, Hp, Wp, C3), device=dev, dtype=dt),
                    h_ring_blc=torch.zeros((W_t, BHW, C), device=dev, dtype=dt),
                    qk_scratch=torch.empty((BHW, 2 * C), device=dev, dtype=dt),
                    v_scratch=torch.empty((BHW, C), device=dev, dtype=dt),
                    z_scratch=torch.empty((B, C, 1, Hp, Wp), device=dev, dtype=dt),
                    y_scratch=torch.empty((BHW, C), device=dev, dtype=dt),
                )
            self.hyena_states[idx] = st
        return st

    def _ensure_hyena_weights(
        self, idx: int, mixer: Any, B: int, Hp: int, Wp: int, dev: torch.device, dt: torch.dtype
    ) -> _G28B2HyenaWeights:
        w_sig = (B, Hp, Wp, int(self.cfg.eff_hyena_history), dev, dt,
                 bool(self.cfg.use_nvsubq_fft), _compute_modules_signature((mixer,)))
        cached = self._hyena_w_cache.get(idx)
        if cached is not None and cached.sig == w_sig:
            return cached
        if cached is not None:
            self._drop_cudagraph_locked()

        entry = self._build_hyena_weights(mixer, w_sig)
        self._hyena_w_cache[idx] = entry
        return entry

    @staticmethod
    def _build_hyena_weights(mixer: Any, w_sig: tuple[Any, ...]) -> _G28B2HyenaWeights:
        B, Hp, Wp, W_t, dev, dt, use_nvsubq, _ = w_sig
        C = int(mixer.d_model)
        C3 = 3 * C
        use_tri = dev.type == "cuda"
        with torch.inference_mode(False), torch.no_grad():
            w_qkv = torch.cat(
                [
                    _materialize_clean_contig(mixer.wq.weight.detach()),
                    _materialize_clean_contig(mixer.wk.weight.detach()),
                    _materialize_clean_contig(mixer.wv.weight.detach()),
                ],
                dim=0,
            ).to(device=dev, dtype=dt).contiguous()
            w2d_9c = (
                _materialize_clean_contig(mixer.short_conv.weight.detach())
                .to(device=dev, dtype=torch.float32)
                .reshape(C3, 9)
                .transpose(0, 1)
                .contiguous()
            )
            b2d = (
                _materialize_clean_contig(mixer.short_conv.bias.detach()).to(device=dev, dtype=torch.float32)
                if mixer.short_conv.bias is not None
                else torch.zeros((C3,), device=dev, dtype=torch.float32)
            )
            wt_3c = (
                _materialize_clean_contig(mixer.short_conv_t.weight.detach())
                .to(device=dev, dtype=torch.float32)
                .reshape(C3, 3)
                .transpose(0, 1)
                .contiguous()
            )
            bt = (
                _materialize_clean_contig(mixer.short_conv_t.bias.detach()).to(device=dev, dtype=torch.float32)
                if mixer.short_conv_t.bias is not None
                else torch.zeros((C3,), device=dev, dtype=torch.float32)
            )
            if use_tri and mixer._can_use_fused_siren3_mask(None, True):
                kern_hw = mixer._run_fused_siren3_mask_bhl((1, Hp, Wp), out_is_bf16=False).squeeze(2).contiguous()
            else:
                kern_blh, coords = mixer.kernel_gen((1, Hp, Wp), conditioning=None, use_triton=use_tri)
                kern_hw = mixer.mask.apply_and_to_bhl(kern_blh, coords, use_triton=use_tri).squeeze(2).contiguous()
            kern_hw = _materialize_clean_contig(kern_hw.detach()).to(device=dev, dtype=torch.float32)
            shortcut = _materialize_clean_contig(mixer.shortcut.detach()).to(device=dev)

            kern_t = mixer.temporal_kernel(W_t, conditioning=None, causal=True, out_dtype=torch.float32).contiguous()
            kt_f = _materialize_clean_contig(kern_t.detach()).to(device=dev, dtype=torch.float32)
            if getattr(mixer, "kernel_group_size", 1) > 1 and int(kt_f.shape[1]) < C:
                kt_f = kt_f.repeat_interleave(C // int(kt_f.shape[1]), dim=1)
            kt_exp = kt_f.squeeze(0)  # [C, W_t]
            kt_table = torch.empty((W_t, W_t, C), device=dev, dtype=torch.float32)
            slots_ar = torch.arange(W_t, device=dev)
            for h_i in range(W_t):
                lags = (h_i - slots_ar) % W_t
                kt_table[h_i].copy_(kt_exp[:, lags].transpose(0, 1).contiguous())
            sc_t_f = _materialize_clean_contig(mixer.temporal_kernel.shortcut_t.detach()).to(device=dev, dtype=torch.float32).reshape(-1)
            if int(sc_t_f.numel()) < C:
                sc_t_f = sc_t_f.repeat_interleave(C // int(sc_t_f.numel()))

            kf_nvsubq = None
            ks_ri_cufft = None
            cufft_hw = None
            KH, KW = int(kern_hw.shape[-2]), int(kern_hw.shape[-1])
            tile = (
                nvsubq_fft2d_eligible(
                    Hp, Wp, KH, KW, Hp - 1, Wp - 1, B, 1, dt, dev,
                    channels=C, bk=int(kern_hw.shape[0]),
                    allow_reduced_precision=bool(getattr(mixer, "allow_reduced_precision", True)),
                    is_eval_cached=True,
                )
                if (use_tri and use_nvsubq)
                else None
            )
            if tile is not None:
                kf_nvsubq = nvsubq_build_eval_kf(kern_hw, mixer.shortcut, Hp - 1, Wp - 1, tile, dt)
            elif use_tri:
                FH = _w10_min_alias_free_fft_len(Hp, KH, Hp - 1)
                FW = _w10_min_alias_free_fft_len(Wp, KW, Wp - 1)
                cufft_hw = (FH, FW)
                ks_ri_cufft = torch.view_as_real(torch.fft.rfft2(kern_hw.float(), s=(FH, FW), dim=(2, 3))).contiguous()

            hw_entry = _G28B2HyenaWeights(
                sig=w_sig,
                w_qkv_cat=w_qkv,
                w2d_9c=w2d_9c,
                b2d=b2d,
                wt_3c=wt_3c,
                bt=bt,
                kt_table=kt_table,
                shortcut_t=sc_t_f.contiguous(),
                kern_hw=kern_hw,
                shortcut=shortcut,
                kf_nvsubq=kf_nvsubq,
                ks_ri_cufft=ks_ri_cufft,
                cufft_hw=cufft_hw,
            )
        return hw_entry

    def refresh_weight_caches_inplace(self) -> None:
        """Refresh packed weights under the caller's capture autocast policy. Reset before reuse."""
        error = "model structure changed during in-place weight refresh"

        def refresh(dst, src):
            # Includes optional FFT tensors and the (kf, scale, fft_size, Bk, C_k) tuple.
            if isinstance(dst, torch.Tensor):
                if (not isinstance(src, torch.Tensor) or dst.shape != src.shape
                        or dst.device != src.device or dst.dtype != src.dtype):
                    raise RuntimeError(error)
                if dst.data_ptr() != src.data_ptr():
                    dst.copy_(src)
            elif isinstance(dst, tuple):
                if not isinstance(src, tuple) or len(dst) != len(src):
                    raise RuntimeError(error)
                for old, new in zip(dst, src):
                    refresh(old, new)
            elif type(dst) is not type(src) or dst != src:
                raise RuntimeError(error)

        with self._engine_lock, torch.inference_mode(False), torch.no_grad():
            if self._closed or self.model.training or self._cg is not None:
                raise RuntimeError("weight refresh requires an open eval engine without an internal graph")
            self._needs_reset_after_weight_refresh = True
            self._fence_before_storage_release()
            linears = {id(m): m for m in self.model.modules() if isinstance(m, nn.Linear)}
            for key, (_, wc, bc) in self._lin_w_cache.items():
                mid, dt, dev = key
                layer = linears.get(mid)
                if layer is None:
                    raise RuntimeError(error)
                w, b = layer.weight, layer.bias
                if w.device != dev or (b is not None and b.device != dev):
                    raise RuntimeError(error)
                refresh(wc, _materialize_clean_contig(w.detach()).to(dtype=dt))
                refresh(bc, _materialize_clean_contig(b.detach()).to(dtype=dt) if b is not None else None)
                sig = (_tensor_meta_sig(w), _tensor_meta_sig(b) if b is not None else None)
                self._lin_w_cache[key] = (sig, wc, bc)

            for cache, names in ((self._gdn2_w_qkv, ("wq", "wk", "wv")), (self._fa3d_w_kv, ("wk", "wv"))):
                for idx, (meta, dst) in cache.items():
                    mixer = self.model.blocks[idx].mixer
                    weights = [getattr(mixer, name).weight for name in names]
                    if any(w.device != dst.device or w.shape != old[2] for w, old in zip(weights, meta)):
                        raise RuntimeError(error)
                    src = torch.cat([_materialize_clean_contig(w.detach()) for w in weights], dim=0)
                    refresh(dst, src.to(dtype=dst.dtype).contiguous())
                    cache[idx] = (tuple(_tensor_meta_sig(w) for w in weights), dst)

            for idx, hw in list(self._hyena_w_cache.items()):
                mixer = self.model.blocks[idx].mixer
                fresh = self._build_hyena_weights(mixer, hw.sig)
                for field in dataclasses.fields(hw):
                    if field.name != "sig":
                        refresh(getattr(hw, field.name), getattr(fresh, field.name))
                # Some contiguous shortcuts alias model parameters. Sign only after all copies.
                hw.sig = (*fresh.sig[:-1], _compute_modules_signature((mixer,)))

            self._last_model_sig = self._session_model_sig = _compute_modules_signature((self.model,))
            self._synced_epoch = self._session_dirty_epoch = self._dirty_epoch
            _inf_tensors_changed_and_refresh((self.model,), self._inf_tensor_snaps, commit=True)

    def _hyena_step(self, idx: int, blk: Any, x_in: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        mixer = blk.mixer
        B, _one, Hp, Wp, C = (int(s) for s in x_in.shape)
        assert self.step_t is not None
        st = self._ensure_hyena_state(idx, B, Hp, Wp, C, x_in.device, dt)
        hw = self._ensure_hyena_weights(idx, mixer, B, Hp, Wp, x_in.device, dt)

        h_in = self._norm(blk.norm1, x_in, dt)
        x_flat = h_in.reshape(B * Hp * Wp, C)
        if (
            _has_module_hooks(mixer.wq)
            or _has_module_hooks(mixer.wk)
            or _has_module_hooks(mixer.wv)
            or mixer.wq.bias is not None
            or mixer.wk.bias is not None
            or mixer.wv.bias is not None
        ):
            qkv_blc = torch.cat(
                [self._lin(x_flat, mixer.wq, dt), self._lin(x_flat, mixer.wk, dt), self._lin(x_flat, mixer.wv, dt)],
                dim=-1,
            ).view(B, Hp, Wp, 3 * C)
        else:
            qkv_blc = F.linear(x_flat, hw.w_qkv_cat).view(B, Hp, Wp, 3 * C)

        z_nchw, v_blc = g28b2_hyena_t1_pre_fft(
            qkv_blc,
            st.hist_ring,
            hw.w2d_9c,
            hw.b2d,
            hw.wt_3c,
            hw.bt,
            mixer.in_norm_w,
            self.step_t,
            mixer.rms_norm_eps,
            qk_scratch=st.qk_scratch,
            v_out=st.v_scratch,
            z_out=st.z_scratch,
        )

        if hw.kf_nvsubq is not None:
            h_hw = nvsubq_eval_fftconv2d_btchw(z_nchw.view(B, 1, C, Hp, Wp), hw.kf_nvsubq).view(B, C, 1, Hp, Wp)
        elif z_nchw.is_cuda and hw.ks_ri_cufft is not None and hw.cufft_hw is not None:
            FH, FW = hw.cufft_hw
            FW_half = FW // 2 + 1
            M_f = FH * FW_half
            C_k = int(hw.kern_hw.shape[1])
            group_size = C // C_k
            xs_ri = torch.view_as_real(torch.fft.rfft2(z_nchw.float(), s=(FH, FW), dim=(3, 4))).contiguous()
            ys_ri = torch.empty_like(xs_ri)
            BLOCK_M = 256
            key_cm = ("cufft_cmul_fwd_g28b2", z_nchw.device.index, group_size, False, False, True, True, False, M_f % 16 == 0)
            _w10_fast_triton_launch(
                _w10_cufft_cmul_2d_fwd_safe_kernel,
                "cufft_cmul_fwd",
                key_cm,
                ((M_f + BLOCK_M - 1) // BLOCK_M, C_k),
                (xs_ri, hw.ks_ri_cufft, ys_ri, B, C, C_k, 1, M_f),
                {"GROUP_SIZE": group_size, "FILM_BATCHED": False, "BLOCK_M": BLOCK_M, "num_warps": 4},
                z_nchw.device,
                allow_fast=False,
            )
            y_full = torch.fft.irfft2(torch.view_as_complex(ys_ri), s=(FH, FW), dim=(3, 4))
            h_hw = _hyena640_crop_cast_add_shortcut_safe_op(
                y_full, z_nchw, hw.shortcut, Hp - 1, Wp - 1, Hp, Wp, _w10_dtype_to_code(dt)
            )
        else:
            h_hw = _hyena640_fftconv2d_fwd_op(z_nchw, hw.kern_hw, hw.shortcut, Hp - 1, Wp - 1)

        y_blc = g28b2_hyena_t1_post_fft(
            h_hw,
            st.h_ring_blc,
            hw.kt_table,
            hw.shortcut_t,
            v_blc,
            mixer.out_norm_w,
            self.step_t,
            mixer.rms_norm_eps,
            y_out=st.y_scratch,
        )
        mix_out = self._lin(y_blc, mixer.wo, dt).view(B, 1, Hp, Wp, C)
        x_mid = x_in + mix_out
        return x_mid + self._run_block_mlp(blk, x_mid.view(B, Hp * Wp, C), dt).view(B, 1, Hp, Wp, C)

    def _gdn2_step(
        self, idx: int, blk: Any, x_in: torch.Tensor, is_step0: bool, dt: torch.dtype,
        *, occ_logit: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mixer = blk.mixer
        B, _one, Hp, Wp, C = (int(s) for s in x_in.shape)
        N = Hp * Wp
        H = int(mixer.n_heads)
        D = int(mixer.head_dim)
        h_cat = self._norm(blk.norm1, x_in.reshape(B, N, C), dt)
        h_2d = h_cat.reshape(B * N, C)

        if (
            _has_module_hooks(mixer.wq)
            or _has_module_hooks(mixer.wk)
            or _has_module_hooks(mixer.wv)
            or mixer.wq.bias is not None
            or mixer.wk.bias is not None
            or mixer.wv.bias is not None
        ):
            q_all = _clean_contig_param(self._lin(h_2d, mixer.wq, dt).reshape(B, N, H, D), "gdn2.q", (B, N, H, D), x_in.device)
            k_all = _clean_contig_param(self._lin(h_2d, mixer.wk, dt).reshape(B, N, H, D), "gdn2.k", (B, N, H, D), x_in.device)
            v_all = _clean_contig_param(self._lin(h_2d, mixer.wv, dt).reshape(B, N, H, D), "gdn2.v", (B, N, H, D), x_in.device)
        else:
            w_meta = (
                _tensor_meta_sig(mixer.wq.weight),
                _tensor_meta_sig(mixer.wk.weight),
                _tensor_meta_sig(mixer.wv.weight),
            )
            cached = self._gdn2_w_qkv.get(idx)
            if cached is None or cached[0] != w_meta or cached[1].dtype != dt or cached[1].device != x_in.device:
                if cached is not None:
                    self._drop_cudagraph_locked()
                with torch.inference_mode(False), torch.no_grad():
                    w_cat = torch.cat(
                        [
                            _materialize_clean_contig(mixer.wq.weight.detach()),
                            _materialize_clean_contig(mixer.wk.weight.detach()),
                            _materialize_clean_contig(mixer.wv.weight.detach()),
                        ],
                        dim=0,
                    ).to(device=x_in.device, dtype=dt).contiguous()
                self._gdn2_w_qkv[idx] = (w_meta, w_cat)
            else:
                w_cat = cached[1]
            qkv_cat = F.linear(h_2d, w_cat).view(B, N, 3, H, D)
            q_all = qkv_cat[:, :, 0].contiguous()
            k_all = qkv_cat[:, :, 1].contiguous()
            v_all = qkv_cat[:, :, 2].contiguous()

        x_pool = h_cat.view(B, 1, N, C).mean(dim=2)
        raw_g = self._lin(F.silu(self._lin(x_pool.reshape(B, C), mixer.gate_down, dt)), mixer.gate_up, dt).view(B, 1, -1)
        pin_here = bool(is_step0 and mixer.pin_t0_vis)
        o_nw_c = _clean_contig_param(mixer.o_norm_w, "gdn2.o_norm_w", (D,), x_in.device)
        d_sk_c = _clean_contig_param(mixer.d_skip, "gdn2.d_skip", (H,), x_in.device)

        S_buf = self.gdn2_states.get(idx)
        if S_buf is None or S_buf.shape != (B, H, D, D) or S_buf.device != x_in.device:
            with torch.inference_mode(False), torch.no_grad():
                S_buf = torch.zeros((B, H, D, D), device=x_in.device, dtype=torch.float32)
            self.gdn2_states[idx] = S_buf

        # Gluon requires BF16. Keep the independent FP32 reference in PyTorch.
        fused = x_in.is_cuda and dt == torch.bfloat16 and (not mixer.use_m3) and (D == 128)
        if fused:
            if pin_here:
                vis_in = torch.ones((B, 1), device=x_in.device, dtype=torch.float32)
                vis_is_logit = False
            else:
                vis_in = self._lin(x_pool.reshape(B, C), mixer.vis_proj, dt).reshape(B, 1)
                vis_is_logit = True
            a_t, sb_t, w_t = _GDN2GateVisFn.apply(raw_g, vis_in, H, D, pin_here, vis_is_logit)
        else:
            rg_f = raw_g.view(B, 1, H, 3, D).float()
            a_t = torch.sigmoid(rg_f[:, :, :, 0, :])
            sb_base = torch.sqrt(2.0 * torch.sigmoid(rg_f[:, :, :, 1, :]))
            w_base = torch.sigmoid(rg_f[:, :, :, 2, :])
            vis_f = (
                torch.ones((B, 1), device=x_in.device, dtype=torch.float32)
                if pin_here
                else torch.sigmoid(self._lin(x_pool.reshape(B, C), mixer.vis_proj, dt).reshape(B, 1).float())
            )
            vis_4d = vis_f.view(B, 1, 1, 1)
            sb_t = vis_4d * sb_base
            w_t = vis_4d * w_base

        # Both gate producers return contiguous FP32 [B, 1, H, D]. Keep t=0
        # untouched, including the rounding of the native retention gate.
        occ_ok = None
        if getattr(mixer, "use_occ_freeze", False) and occ_logit is not None and not is_step0:
            occ_ok = _gdn2_occ_freeze_(a_t, sb_t, w_t, occ_logit, mixer.occ_freeze_scale, mixer.occ_freeze_bias)

        if fused:
            sal_all = self._lin(h_2d, mixer.salience_proj, dt).view(B, N, H)
            sqrt_pi = _GDN2SalSqrtPiFn.apply(sal_all, 0, 1, N)
            if mixer.use_2d_rope:
                cos, sin = self._get_gdn2_rope(mixer, Hp, Wp, x_in.device)
            else:
                cos = sin = torch.empty((1,), device=x_in.device, dtype=torch.float32)
            gluon_mod = _get_gdn2_gluon_sm103() if bool(getattr(mixer, "use_gluon_gdn2", True)) else None
            init_opt = S_buf if (not is_step0) else None
            if gluon_mod is not None and gluon_mod._can_use_gluon_gdn2_core(q_all, N, D):
                # cache_fwd_intermediates=False forces Wave6 for any grad input.
                needs_grad = any(t is not None and t.requires_grad for t in
                                 (q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_nw_c, d_sk_c, init_opt))
                self.gdn2_gluon_calls += int(not needs_grad)
                self.gdn2_wave6_calls += int(needs_grad)
                out_4d, S_next = gluon_mod.gdn2_gluon_core(
                    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_nw_c, d_sk_c,
                    cos, sin, init_opt,
                    R=0, T=1, N=N, n_fwd_heads=H,
                    use_rope=bool(mixer.use_2d_rope), rms_norm_eps=float(mixer.rms_norm_eps),
                    cache_fwd_intermediates=False,
                )
            else:
                init_arg = S_buf if (not is_step0) else torch.empty((1,), device=x_in.device, dtype=torch.float32)
                self.gdn2_wave6_calls += 1
                out_4d, S_next = _GDN2CoreWave6Fn.apply(
                    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_nw_c, d_sk_c,
                    cos, sin, init_arg, (not is_step0), 0, 1, N, H, bool(mixer.use_2d_rope), float(mixer.rms_norm_eps),
                    False,
                )
            if is_step0:
                _require_finite_prompt("GDN2 state", S_next)
            _commit_gdn2_state(S_buf, S_next, occ_ok)
            o_flat = out_4d.reshape(B * N, mixer.d_attn)
        else:
            sal_logits = self._lin(h_2d, mixer.salience_proj, dt).view(B, 1, N, H).float()
            sqrt_pi = torch.sqrt(torch.softmax(sal_logits, dim=2).clamp_min(1e-12))
            q_sp = F.normalize(F.silu(q_all.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=dt)
            k_sp = F.normalize(F.silu(k_all.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=dt)
            if mixer.use_2d_rope:
                cos, sin = self._get_gdn2_rope(mixer, Hp, Wp, x_in.device)
                q_sp = apply_3d_rope_pytorch(q_sp, cos, sin)
                k_sp = apply_3d_rope_pytorch(k_sp, cos, sin)
            q_f = q_sp.view(B, 1, N, H, D).permute(0, 1, 3, 2, 4).contiguous()
            k_f = k_sp.view(B, 1, N, H, D).permute(0, 1, 3, 2, 4).contiguous()
            v_f = v_all.view(B, 1, N, H, D).permute(0, 1, 3, 2, 4).contiguous()
            spi_bth = sqrt_pi.permute(0, 1, 3, 2).unsqueeze(-1).to(dtype=dt)
            k_w = k_f * spi_bth
            v_w = v_f * spi_bth
            G_t = torch.matmul(k_w.transpose(-1, -2), k_w)
            U_scan = torch.matmul(k_w.transpose(-1, -2), v_w)
            eff_init = None if is_step0 else S_buf
            S_all, S_next = gdn2_state_scan_pytorch(G_t, U_scan, a_t, sb_t, w_t, init_state=eff_init)
            if is_step0:
                _require_finite_prompt("GDN2 state", S_next)
            _commit_gdn2_state(S_buf, S_next, occ_ok)
            o_mem = torch.matmul(q_f, S_all.to(dtype=dt))
            o_flat = (
                mixer._head_rms_norm(o_mem.float() + d_sk_c.float().view(1, 1, H, 1, 1) * v_f.float())
                .to(dtype=dt)
                .permute(0, 1, 3, 2, 4)
                .reshape(B * N, mixer.d_attn)
            )

        mix_out = self._lin(o_flat, mixer.wo, dt).view(B, N, C) if mixer.wo is not None else o_flat.view(B, N, C)
        x_mid = x_in.view(B, N, C) + mix_out
        return (x_mid + self._run_block_mlp(blk, x_mid, dt)).view(B, 1, Hp, Wp, C)

    def _get_step_rope(
        self,
        mixer: Any,
        Hp: int,
        Wp: int,
        pool_kv: bool,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Cached 2D/3D-RoPE tables (including cached `AsymKV` RoPE — fixes `C2-B3` `~100` kernels/frame waste!)."""
        eff_ref_hw = getattr(mixer, "_rope_ref_hw", None) if getattr(mixer, "_fov_norm_rope", False) else None
        r_dims = getattr(mixer, "rope_dims", None)
        key = (
            id(mixer),
            int(Hp),
            int(Wp),
            bool(pool_kv),
            device,
            int(mixer.head_dim),
            mixer.rope_mode,
            tuple(r_dims) if isinstance(r_dims, (list, tuple)) else r_dims,
            mixer.rope_theta,
            mixer.temporal_theta,
            bool(mixer.temporal_rope),
            tuple(eff_ref_hw) if isinstance(eff_ref_hw, (list, tuple)) else eff_ref_hw,
            int(getattr(mixer, "asym_kv_stride", 1) or 1),
        )
        if key not in self.rope_q_table:
            eff_mode = (
                "2d_spatial"
                if (mixer.rope_mode == "2d_spatial" or (not mixer.temporal_rope and mixer.rope_dims is None))
                else mixer.rope_mode
            )
            d_t, _, _ = resolve_3d_rope_dims(mixer.head_dim, mixer.rope_dims, rope_mode=eff_mode)
            ht = (d_t // 2) if (bool(mixer.temporal_rope) and eff_mode != "2d_spatial" and d_t > 0) else 0
            with torch.inference_mode(False), torch.no_grad():
                inv_freq_t: torch.Tensor | None = None
                if ht > 0:
                    t_base = float(mixer.rope_theta if mixer.temporal_theta is None else mixer.temporal_theta)
                    inv_freq_t = (
                        1.0 / (t_base ** (torch.arange(0, ht, device=device, dtype=torch.float32) / float(ht)))
                    ).view(1, ht)
                q_cos0, q_sin0 = build_3d_rope_cos_sin(
                    (1, Hp, Wp),
                    mixer.head_dim,
                    rope_dims=mixer.rope_dims,
                    rope_mode=mixer.rope_mode,
                    rope_theta=mixer.rope_theta,
                    temporal_theta=mixer.temporal_theta,
                    temporal_rope=mixer.temporal_rope,
                    t_offset=0,
                    ref_hw=eff_ref_hw,
                    device=device,
                )
                HW = Hp * Wp
                qc0 = q_cos0.view(HW, -1).contiguous()
                qs0 = q_sin0.view(HW, -1).contiguous()
                self.rope_q_table[key] = (
                    qc0[:, ht:].contiguous() if ht > 0 else qc0,
                    qs0[:, ht:].contiguous() if ht > 0 else qs0,
                    inv_freq_t,
                    ht,
                )
                if pool_kv:
                    s = int(mixer.asym_kv_stride)
                    Hp_k, Wp_k = (Hp + s - 1) // s, (Wp + s - 1) // s
                    k_cos0, k_sin0 = build_3d_rope_cos_sin(
                        (1, Hp_k, Wp_k),
                        mixer.head_dim,
                        rope_dims=mixer.rope_dims,
                        rope_mode=mixer.rope_mode,
                        rope_theta=mixer.rope_theta,
                        temporal_theta=mixer.temporal_theta,
                        temporal_rope=mixer.temporal_rope,
                        t_offset=0,
                        ref_hw=eff_ref_hw,
                        spatial_stride=float(s),
                        spatial_offset=0.5 * (s - 1),
                        spatial_full_hw=(Hp, Wp),
                        device=device,
                    )
                    HW_k = Hp_k * Wp_k
                    kc0 = k_cos0.view(HW_k, -1).contiguous()
                    ks0 = k_sin0.view(HW_k, -1).contiguous()
                    self.rope_k_table[key] = (
                        kc0[:, ht:].contiguous() if ht > 0 else kc0,
                        ks0[:, ht:].contiguous() if ht > 0 else ks0,
                        inv_freq_t,
                        ht,
                    )
                else:
                    self.rope_k_table[key] = self.rope_q_table[key]

        qc_sp, qs_sp, inv_f, ht = self.rope_q_table[key]
        kc_sp, ks_sp, _, _ = self.rope_k_table[key]
        if ht == 0 or inv_f is None:
            return qc_sp, qs_sp, kc_sp, ks_sp

        assert self.step_t is not None
        ang_t = self.step_t.reshape(1, 1).to(dtype=torch.float32) * inv_f
        ct = ang_t.cos()
        st_v = ang_t.sin()
        HW_q = int(qc_sp.shape[0])
        qc = torch.cat([ct.expand(HW_q, ht), qc_sp], dim=-1).contiguous()
        qs = torch.cat([st_v.expand(HW_q, ht), qs_sp], dim=-1).contiguous()
        if pool_kv:
            HW_k = int(kc_sp.shape[0])
            kc = torch.cat([ct.expand(HW_k, ht), kc_sp], dim=-1).contiguous()
            ks = torch.cat([st_v.expand(HW_k, ht), ks_sp], dim=-1).contiguous()
        else:
            kc, ks = qc, qs
        return qc, qs, kc, ks

    def _dynamic_kv_stride(self, mixer, hp: int, wp: int) -> int:
        if (self.cfg.asym_kv_mode == "pool_t_gt_0" and mixer.asym_kv_pool
                and mixer.asym_kv_stride > 1 and min(hp, wp) >= mixer.asym_kv_min_hw):
            return int(mixer.asym_kv_stride)
        return 1

    def _materialize_prompt_kv(self) -> None:
        """Move staged prompt KV to the same persistent storage the first query uses."""
        for idx, bank in self.kv_banks.items():
            key = bank.t0_k
            if key is None:
                continue
            assert self.phi_prev_in is not None
            hp, wp = self.phi_prev_in.shape[2:4]
            stride = self._dynamic_kv_stride(self.model.blocks[idx].mixer, hp, wp)
            length = ((hp + stride - 1) // stride) * ((wp + stride - 1) // stride)
            b, heads, _, dim = key.shape
            bank.ensure_allocated(b, heads, length, dim, key.device, key.dtype)

    def _fa3d_step(
        self,
        idx: int,
        blk: Any,
        x_in: torch.Tensor,
        v0_bhld: torch.Tensor | None,
        need_v0: bool,
        is_step0: bool,
        dt: torch.dtype,
        staging: dict,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        mixer = blk.mixer
        B, _one, Hp, Wp, C = (int(s) for s in x_in.shape)
        HW = Hp * Wp
        Hq = int(mixer.n_heads)
        Hkv = int(mixer.n_kv_heads)
        D = int(mixer.head_dim)
        use_v_norm = bool(getattr(mixer, "use_v_rmsnorm", False))
        bank = self.kv_banks.get(idx)
        if bank is None:
            bank = _G28B2KVBankBHLD(cap_dyn=self.cfg.cap_dyn)
            self.kv_banks[idx] = bank

        q_nw_c = _clean_contig_param(mixer.q_norm_w, "fa3d.q_norm_w", (D,), x_in.device) if mixer.use_qk_norm else None
        k_nw_c = _clean_contig_param(mixer.k_norm_w, "fa3d.k_norm_w", (D,), x_in.device) if mixer.use_qk_norm else None
        has_v0 = bool(v0_bhld is not None and blk.use_value_resid and blk.v_resid_logit is not None)
        lam_c = _clean_contig_param(blk.v_resid_logit, "fa3d.v_resid_logit", None, x_in.device) if has_v0 else None

        can_tri_fa = bool(
            _HAS_TRITON
            and x_in.is_cuda
            and dt == torch.bfloat16
            and D in (32, 64, 128, 256)
            and max(Hq, Hkv) <= 65535
            and B <= 65535
            and (not use_v_norm or getattr(mixer, "v_norm_w", None) is None)
        )

        h_q = self._norm(blk.norm1, x_in.reshape(B, HW, C), dt)
        s = 1 if is_step0 else self._dynamic_kv_stride(mixer, Hp, Wp)
        pool_kv = s > 1
        q_cos, q_sin, k_cos, k_sin = self._get_step_rope(mixer, Hp, Wp, pool_kv, x_in.device)

        q_blhd = _clean_contig_param(self._lin(h_q.reshape(B * HW, C), mixer.wq, dt).reshape(B, HW, Hq, D), "fa3d.q", (B, HW, Hq, D), x_in.device)
        if pool_kv:
            if s == 2 and (Hp % 2 == 0) and (Wp % 2 == 0):
                h_kv = (
                    h_q.view(B, Hp // 2, 2, Wp // 2, 2, C)
                    .mean(dim=(2, 4), dtype=torch.float32)
                    .to(dtype=dt)
                    .reshape(B, (Hp // 2) * (Wp // 2), C)
                )
            else:
                h_4d = h_q.view(B, Hp, Wp, C).permute(0, 3, 1, 2).contiguous()
                h_kv = F.avg_pool2d(h_4d, kernel_size=s, stride=s, ceil_mode=True, count_include_pad=False).permute(0, 2, 3, 1).reshape(B, -1, C)
        else:
            h_kv = h_q
        L_kv_t = int(h_kv.shape[1])
        h_kv_2d = h_kv.reshape(B * L_kv_t, C)

        packed_kv = not (
            _has_module_hooks(mixer.wk)
            or _has_module_hooks(mixer.wv)
            or mixer.wk.bias is not None
            or mixer.wv.bias is not None
        )
        if packed_kv:
            kv_meta = (_tensor_meta_sig(mixer.wk.weight), _tensor_meta_sig(mixer.wv.weight))
            cached_kv = self._fa3d_w_kv.get(idx)
            if cached_kv is None or cached_kv[0] != kv_meta or cached_kv[1].dtype != dt or cached_kv[1].device != x_in.device:
                if cached_kv is not None:
                    self._drop_cudagraph_locked()
                with torch.inference_mode(False), torch.no_grad():
                    w_kv = torch.cat(
                        [
                            _materialize_clean_contig(mixer.wk.weight.detach()),
                            _materialize_clean_contig(mixer.wv.weight.detach()),
                        ],
                        dim=0,
                    ).to(device=x_in.device, dtype=dt).contiguous()
                self._fa3d_w_kv[idx] = (kv_meta, w_kv)
            else:
                w_kv = cached_kv[1]
            kv_cat = F.linear(h_kv_2d, w_kv).view(B, L_kv_t, 2, Hkv, D)
            k_blhd = kv_cat
            v_blhd = kv_cat
        else:
            k_blhd = _clean_contig_param(self._lin(h_kv_2d, mixer.wk, dt).reshape(B, L_kv_t, Hkv, D), "fa3d.k", (B, L_kv_t, Hkv, D), x_in.device)
            v_blhd = _clean_contig_param(self._lin(h_kv_2d, mixer.wv, dt).reshape(B, L_kv_t, Hkv, D), "fa3d.v", (B, L_kv_t, Hkv, D), x_in.device)

        v0_aligned = v0_bhld
        if has_v0 and v0_aligned is not None and int(v0_aligned.shape[2]) != L_kv_t and pool_kv:
            s = max(1, int(mixer.asym_kv_stride))
            if s == 2 and (Hp % 2 == 0) and (Wp % 2 == 0):
                v0_aligned = (
                    v0_aligned.view(B, Hkv, Hp // 2, 2, Wp // 2, 2, D)
                    .mean(dim=(3, 5), dtype=torch.float32)
                    .to(dtype=dt)
                    .reshape(B, Hkv, L_kv_t, D)
                )
            else:
                v0_4d = v0_aligned.permute(0, 1, 3, 2).reshape(B * Hkv * D, 1, Hp, Wp)
                v0_aligned = (
                    F.avg_pool2d(v0_4d, kernel_size=s, stride=s, ceil_mode=True, count_include_pad=False)
                    .reshape(B, Hkv, D, L_kv_t)
                    .permute(0, 1, 3, 2)
                    .contiguous()
                )

        if is_step0:
            if can_tri_fa and HW <= ((1 << 31) - 1):
                q_bhld = torch.empty((B, Hq, HW, D), device=x_in.device, dtype=dt)
                k0_bhld = torch.empty((B, Hkv, HW, D), device=x_in.device, dtype=dt)
                v0_cur = torch.empty((B, Hkv, HW, D), device=x_in.device, dtype=dt)
                hd = D // 2
                nw = 2 if hd <= 64 else 4
                lam_per_head = bool(has_v0 and lam_c is not None and int(lam_c.numel()) == Hkv and Hkv > 1)
                with torch.cuda.device(x_in.device):
                    _launch_g28b2(
                        _g28b2_fa3d_q_prep_bhld_kernel,
                        "_g28b2_fa3d_q_prep_bhld_kernel",
                        (HW, Hq, B),
                        q_blhd,
                        q_nw_c if (mixer.use_qk_norm and q_nw_c is not None) else q_blhd,
                        q_cos,
                        q_sin,
                        q_bhld,
                        HW,
                        Hq,
                        0,
                        float(mixer.rms_norm_eps),
                        USE_NORM=bool(mixer.use_qk_norm),
                        USE_ROPE=bool(mixer.use_3d_rope),
                        HALF_D=hd,
                        num_warps=nw,
                    )
                    _launch_g28b2(
                        _g28b2_fa3d_kv_prep_stage_bhld_kernel,
                        "_g28b2_fa3d_kv_prep_stage_bhld_kernel",
                        (HW, Hkv, B),
                        k_blhd,
                        v_blhd,
                        k_nw_c if (mixer.use_qk_norm and k_nw_c is not None) else q_blhd,
                        q_cos,
                        q_sin,
                        v0_aligned if (has_v0 and v0_aligned is not None) else q_bhld,
                        lam_c if (has_v0 and lam_c is not None) else q_cos,
                        k0_bhld,
                        v0_cur,
                        v0_cur,
                        HW,
                        Hkv,
                        HW,
                        0,
                        0,
                        float(mixer.rms_norm_eps),
                        PACKED_KV=packed_kv,
                        USE_K_NORM=bool(mixer.use_qk_norm),
                        USE_V_NORM=use_v_norm,
                        USE_ROPE=bool(mixer.use_3d_rope),
                        HAS_V0=has_v0,
                        LAM_PER_HEAD=lam_per_head,
                        SAVE_V_BHLD=False,
                        HALF_D=hd,
                        num_warps=nw,
                    )
                _bump_stat("fa3d_q_prep_bhld")
                _bump_stat("fa3d_kv_prep_stage_bhld")
            else:
                k_src = kv_cat[:, :, 0].contiguous() if packed_kv else k_blhd
                v_src = kv_cat[:, :, 1].contiguous() if packed_kv else v_blhd
                q_p = _apply_norm_and_3d_rope(q_blhd, q_nw_c, q_cos if mixer.use_3d_rope else None, q_sin if mixer.use_3d_rope else None, mixer.rms_norm_eps, False)
                k_p = _apply_norm_and_3d_rope(k_src, k_nw_c, q_cos if mixer.use_3d_rope else None, q_sin if mixer.use_3d_rope else None, mixer.rms_norm_eps, False)
                q_bhld = q_p.transpose(1, 2).contiguous()
                k0_bhld = k_p.transpose(1, 2).contiguous()
                v0_cur = v_src.transpose(1, 2).contiguous()
                if has_v0 and v0_aligned is not None and lam_c is not None:
                    lam_f = torch.sigmoid(lam_c.float())
                    lam_v = lam_f.view(1, Hkv, 1, 1) if lam_f.numel() == Hkv else lam_f.reshape(1, 1, 1, 1)
                    v0_cur = ((1.0 - lam_v) * v0_cur.float() + lam_v * v0_aligned.float()).to(dtype=dt)

            v_ret = v0_cur if need_v0 else None
            k_all, v_all = bank.stage_t0(k0_bhld, v0_cur)
            attn_out = F.scaled_dot_product_attention(q_bhld, k_all, v_all, is_causal=False, enable_gqa=mixer.enable_gqa)
            o_flat = attn_out.transpose(1, 2).reshape(B * HW, mixer.d_attn)
            mix_out = self._lin(o_flat, mixer.wo, dt).view(B, 1, Hp, Wp, C) if mixer.wo is not None else o_flat.view(B, 1, Hp, Wp, C)
            x_mid = x_in + mix_out
            return x_mid + self._run_block_mlp(blk, x_mid.view(B, HW, C), dt).view(B, 1, Hp, Wp, C), v_ret

        # Steady-state `t >= 1`: direct strided `kv_cat -> BHLD` staging (`0` `.contiguous()` split copies!)
        bank.ensure_allocated(B, Hkv, L_kv_t, D, x_in.device, dt)
        assert bank.buf_k is not None and bank.buf_v is not None
        slot_off, end_off = bank.next_stage_offset()
        gated = self.cfg.gated_kv
        stage = None
        if gated or self.cfg.zero_copy_kv:
            if "slot" not in staging:
                staging["slot"] = bank.staging_slot(self.cfg.zero_copy_kv)
            stage = staging["slot"]
            slot_off = bank.L0
        tot_l = int(bank.buf_k.shape[2])

        if can_tri_fa and max(HW, L_kv_t) <= ((1 << 31) - 1):
            q_bhld = self.q_bhld_bufs.get(idx)
            if q_bhld is None or q_bhld.shape != (B, Hq, HW, D) or q_bhld.device != x_in.device or q_bhld.dtype != dt:
                with torch.inference_mode(False), torch.no_grad():
                    q_bhld = torch.empty((B, Hq, HW, D), device=x_in.device, dtype=dt)
                self.q_bhld_bufs[idx] = q_bhld
            if need_v0:
                if (
                    bank.v_scratch is None
                    or bank.v_scratch.shape != (B, Hkv, L_kv_t, D)
                    or bank.v_scratch.device != x_in.device
                    or bank.v_scratch.dtype != dt
                ):
                    with torch.inference_mode(False), torch.no_grad():
                        bank.v_scratch = torch.empty((B, Hkv, L_kv_t, D), device=x_in.device, dtype=dt)
                v_save = bank.v_scratch
            else:
                v_save = q_bhld
            hd = D // 2
            nw = 2 if hd <= 64 else 4
            lam_per_head = bool(has_v0 and lam_c is not None and int(lam_c.numel()) == Hkv and Hkv > 1)
            with torch.cuda.device(x_in.device):
                _launch_g28b2(
                    _g28b2_fa3d_q_prep_bhld_kernel,
                    "_g28b2_fa3d_q_prep_bhld_kernel",
                    (HW, Hq, B),
                    q_blhd,
                    q_nw_c if (mixer.use_qk_norm and q_nw_c is not None) else q_blhd,
                    q_cos,
                    q_sin,
                    q_bhld,
                    HW,
                    Hq,
                    0,
                    float(mixer.rms_norm_eps),
                    USE_NORM=bool(mixer.use_qk_norm),
                    USE_ROPE=bool(mixer.use_3d_rope),
                    HALF_D=hd,
                    num_warps=nw,
                )
                _launch_g28b2(
                    _g28b2_fa3d_kv_prep_stage_bhld_kernel,
                    "_g28b2_fa3d_kv_prep_stage_bhld_kernel",
                    (L_kv_t, Hkv, B),
                    k_blhd,
                    v_blhd,
                    k_nw_c if (mixer.use_qk_norm and k_nw_c is not None) else q_blhd,
                    k_cos,
                    k_sin,
                    v0_aligned if (has_v0 and v0_aligned is not None) else q_bhld,
                    lam_c if (has_v0 and lam_c is not None) else k_cos,
                    bank.buf_k,
                    bank.buf_v,
                    v_save,
                    L_kv_t,
                    Hkv,
                    tot_l,
                    slot_off,
                    0,
                    float(mixer.rms_norm_eps),
                    PACKED_KV=packed_kv,
                    USE_K_NORM=bool(mixer.use_qk_norm),
                    USE_V_NORM=use_v_norm,
                    USE_ROPE=bool(mixer.use_3d_rope),
                    HAS_V0=has_v0,
                    LAM_PER_HEAD=lam_per_head,
                    SAVE_V_BHLD=bool(need_v0),
                    stage_ptr=stage,
                    HALF_D=hd,
                    num_warps=nw,
                )
            _bump_stat("fa3d_q_prep_bhld")
            _bump_stat("fa3d_kv_prep_stage_bhld")
            v_ret = v_save if need_v0 else None
        else:
            k_src = kv_cat[:, :, 0].contiguous() if packed_kv else k_blhd
            v_src = kv_cat[:, :, 1].contiguous() if packed_kv else v_blhd
            q_p = _apply_norm_and_3d_rope(q_blhd, q_nw_c, q_cos if mixer.use_3d_rope else None, q_sin if mixer.use_3d_rope else None, mixer.rms_norm_eps, False)
            k_p = _apply_norm_and_3d_rope(k_src, k_nw_c, k_cos if mixer.use_3d_rope else None, k_sin if mixer.use_3d_rope else None, mixer.rms_norm_eps, False)
            q_bhld = q_p.transpose(1, 2).contiguous()
            k_cur = k_p.transpose(1, 2).contiguous()
            v_cur = v_src.transpose(1, 2).contiguous()
            if has_v0 and v0_aligned is not None and lam_c is not None:
                lam_f = torch.sigmoid(lam_c.float())
                lam_v = lam_f.view(1, Hkv, 1, 1) if lam_f.numel() == Hkv else lam_f.reshape(1, 1, 1, 1)
                v_cur = ((1.0 - lam_v) * v_cur.float() + lam_v * v0_aligned.float()).to(dtype=dt)
            for buf, value in ((bank.buf_k, k_cur), (bank.buf_v, v_cur)):
                if stage is None:
                    buf[:, :, slot_off:end_off].copy_(value)
                else:
                    slots = buf[:, :, bank.L0:].view(B, Hkv, -1, bank.L, D)
                    select = torch.arange(slots.size(2), device=stage.device) == stage[:, None]
                    slots.copy_(torch.where(select[:, None, :, None, None], value[:, :, None], slots))
            v_ret = v_cur if need_v0 else None

        k_all = bank.buf_k[:, :, :end_off]
        v_all = bank.buf_v[:, :, :end_off]
        if gated:
            if bank.L not in staging:
                lengths = bank.L0 + (bank.valid.sum(1, dtype=torch.int32) + 1) * bank.L
                cu_q = torch.arange(2, device=x_in.device, dtype=torch.int32) * HW
                staging[bank.L] = cu_q, torch.stack((torch.zeros_like(lengths), lengths), 1)
            cu_q, cu_k = staging[bank.L]
            if can_tri_fa:
                # Device-resident cumulative lengths exclude rejected slots without
                # materializing a quadratic attention mask or unpacking BHLD.
                # For short queries cuDNN can split the key reduction when
                # given the explicit used length. Each call has one sequence,
                # so its cumulative endpoint is also its used length.
                rows = [torch.ops.aten._cudnn_attention_forward(
                    q_bhld[i].transpose(0, 1), k_all[i].transpose(0, 1), v_all[i].transpose(0, 1),
                    None, cu_q, cu_k[i], HW, end_off, False,
                    seqused_k=cu_k[i, 1:] if HW <= 1024 and D == 128 else None)[0] for i in range(B)]
                attn_out = (rows[0][None] if B == 1 else torch.stack(rows)).transpose(1, 2)
            else:
                mask = torch.arange(end_off, device=x_in.device) < cu_k[:, 1, None, None, None]
                attn_out = F.scaled_dot_product_attention(q_bhld, k_all, v_all, attn_mask=mask, enable_gqa=mixer.enable_gqa)
        else:
            attn_out = F.scaled_dot_product_attention(q_bhld, k_all, v_all, is_causal=False, enable_gqa=mixer.enable_gqa)
        o_flat = attn_out.transpose(1, 2).reshape(B * HW, mixer.d_attn)
        mix_out = self._lin(o_flat, mixer.wo, dt).view(B, 1, Hp, Wp, C) if mixer.wo is not None else o_flat.view(B, 1, Hp, Wp, C)
        x_mid = x_in + mix_out
        return x_mid + self._run_block_mlp(blk, x_mid.view(B, HW, C), dt).view(B, 1, Hp, Wp, C), v_ret

    def _anchor_cv_step(self, mod: Any, phi_t: torch.Tensor, phi0: torch.Tensor, m0_2ch: torch.Tensor, dt: torch.dtype) -> dict[str, torch.Tensor]:
        B, _one, Hp, Wp, C = (int(s) for s in phi_t.shape)
        N = Hp * Wp
        if getattr(mod, "inward_logit_scale", False):
            scale = _clamp_with_inward_grad(mod.logit_scale.float(), 0.0, math.log(50.0)).exp()
            z_dust = _clamp_with_inward_grad(mod.dustbin_cos.float(), -0.5, 0.95) * scale if mod.dustbin_cos is not None else None
        else:
            scale = mod.logit_scale.float().exp().clamp(max=50.0)
            z_dust = mod.dustbin_cos.float().clamp(-0.5, 0.95) * scale if mod.dustbin_cos is not None else None
        ref_tok = max(1, int(getattr(mod, "dustbin_ref_tokens", 1024)))
        if getattr(mod, "scale_norm_dustbin", False) and z_dust is not None and N != ref_tok:
            z_dust = z_dust + math.log(float(max(1, N)) / float(ref_tok))

        if _HAS_TRITON and phi_t.is_cuda and hasattr(_ck_mod, "triton_anchor_cv_q2"):
            coords = self._get_engine_coords(Hp, Wp, phi_t.device).to(dtype=dt).squeeze(0).squeeze(0)
            tr_out = _ck_mod.triton_anchor_cv_q2(
                phi_t.to(dtype=dt).view(B, 1, N, C),
                phi0.to(dtype=dt).squeeze(1),
                m0_2ch,
                z_dust,
                scale,
                coords=coords,
                grid_hw=(Hp, Wp),
                compute_f_warp=True,
                use_dual_softmax_cycle=mod.use_dual_softmax_cycle,
                return_aux_maps=False,
            )
            pw, fw, uf, ufg = tr_out["p_warp"], tr_out["f_warp"], tr_out["u_flow"], tr_out["u_fg_flow"]
            mrg, sfg, sbg, pd, pc = tr_out["fg_bg_margin"], tr_out["s_fg_max"], tr_out["s_bg_max"], tr_out["p_dust"], tr_out["p_cycle"]
            dense = torch.cat([pw, fw, uf, ufg, mrg, sfg, sbg, pd, pc], dim=-1).view(B, 1, Hp, Wp, -1)
            return {
                "dense": dense,
                "p_warp": pw.view(B, 1, Hp, Wp, 2),
                "u_flow": uf.view(B, 1, Hp, Wp, 2),
                "occ_stats": tr_out["occ_stats"].to(dtype=dt),
            }

        q = phi_t.to(dtype=dt).reshape(B, 1, N, C)
        coords = self._get_engine_coords(Hp, Wp, phi_t.device).to(dtype=dt)
        with torch.amp.autocast(device_type=phi_t.device.type, enabled=False):
            cos_raw = torch.matmul(q, phi0.transpose(-1, -2)).float()
            sim = cos_raw * scale
            if z_dust is not None:
                dust_col = z_dust.view(1, 1, 1, 1).expand(B, 1, N, 1)
                a_ext = torch.softmax(torch.cat([sim, dust_col], dim=-1), dim=-1)
                a_f = a_ext[..., :N]
                p_dust = a_ext[..., N:].to(dtype=dt)
            else:
                a_f = torch.softmax(sim, dim=-1)
                p_dust = q.new_zeros((B, 1, N, 1))
            a_fwd = a_f.to(dtype=dt)
            p_warp = torch.matmul(a_fwd, m0_2ch.unsqueeze(1))
            f_warp = torch.matmul(a_fwd, phi0)
            inv_non_dust = 1.0 / (1.0 - p_dust.float()).clamp_min(1e-4)
            u_flow = ((torch.matmul(a_fwd, coords).float() * inv_non_dust) - coords.float()).to(dtype=dt)
            fg_m = (m0_2ch[..., 1].float() > 0.05).view(B, 1, 1, N)
            bg_m = ~fg_m
            has_fg = fg_m.any(dim=-1, keepdim=True)
            has_bg = bg_m.any(dim=-1, keepdim=True)
            neg_two = cos_raw.new_full((), -2.0)
            z_s = cos_raw.new_zeros((B, 1, N, 1))
            s_fg = torch.where(has_fg, cos_raw.masked_fill(~fg_m, neg_two).amax(dim=-1, keepdim=True), z_s)
            s_bg = torch.where(has_bg, cos_raw.masked_fill(~bg_m, neg_two).amax(dim=-1, keepdim=True), z_s)
            mrg = torch.where(has_fg & has_bg, (s_fg - s_bg).to(dtype=dt), q.new_zeros((B, 1, N, 1)))
            s_fg_d, s_bg_d = s_fg.to(dtype=dt), s_bg.to(dtype=dt)
            attn_fg = torch.softmax(sim.masked_fill(~fg_m, -1e4), dim=-1).to(dtype=dt)
            u_fg_raw = torch.matmul(attn_fg, coords) - coords
            u_fg = torch.where(has_fg, u_fg_raw, torch.zeros_like(u_fg_raw))
            if mod.use_dual_softmax_cycle:
                a_rev = torch.softmax(sim, dim=-2)
                p_cyc = (a_f * a_rev).sum(dim=-1, keepdim=True).to(dtype=dt)
            else:
                p_cyc = q.new_zeros((B, 1, N, 1))
            pw_area_f, pw_max_f = p_warp[..., 0].float(), p_warp[..., 1].float()
            pd_f, pc_f = p_dust[..., 0].float(), p_cyc[..., 0].float()
            sfg_f, mrg_f = s_fg[..., 0].float(), (s_fg - s_bg).masked_fill(~(has_fg & has_bg), 0.0)[..., 0].float()
            k8 = min(8, N)
            occ_stats = torch.stack(
                [
                    sfg_f.amax(dim=-1),
                    torch.topk(sfg_f, k=k8, dim=-1).values.mean(dim=-1),
                    mrg_f.amax(dim=-1),
                    torch.topk(mrg_f, k=k8, dim=-1).values.mean(dim=-1),
                    pw_max_f.amax(dim=-1),
                    pw_area_f.mean(dim=-1),
                    pc_f.amax(dim=-1),
                    pd_f.mean(dim=-1),
                ],
                dim=-1,
            ).to(dtype=dt)
        dense = torch.cat([p_warp, f_warp, u_flow, u_fg, mrg, s_fg_d, s_bg_d, p_dust, p_cyc], dim=-1).view(B, 1, Hp, Wp, -1)
        return {"dense": dense, "p_warp": p_warp.view(B, 1, Hp, Wp, 2), "u_flow": u_flow.view(B, 1, Hp, Wp, 2), "occ_stats": occ_stats}

    def _adj_corr_step(self, adj_mod: Any, phi_prev_n: torch.Tensor, phi_cur_n: torch.Tensor, dt: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        B, _one, Hp, Wp, _C = (int(s) for s in phi_cur_n.shape)
        pa = phi_prev_n.to(dtype=dt)
        pb = phi_cur_n.to(dtype=dt)
        if _HAS_TRITON and pb.is_cuda and hasattr(_ck_mod, "triton_local_4d_corr"):
            res = _ck_mod.triton_local_4d_corr(pa, pb, radius=adj_mod.radius, return_c2d=True)
            if isinstance(res, tuple) and len(res) == 2:
                c4d, c2d = res
            else:
                c4d = res
                k2 = adj_mod.k_sz * adj_mod.k_sz
                c2d = c4d.view(B, 1, Hp, Wp, k2, 9)[..., 4]
        else:
            c2d, c4d = adj_mod._corr_pair(pa, pb)

        if getattr(adj_mod, "inward_logit_scale", False):
            scale_adj = _clamp_with_inward_grad(adj_mod.logit_scale.float(), 0.0, math.log(50.0)).exp()
        else:
            scale_adj = adj_mod.logit_scale.float().exp().clamp(max=40.0)

        if _HAS_TRITON and c2d.is_cuda and hasattr(_ck_mod, "triton_adj_c2d_stats_flow"):
            adj_aux = _ck_mod.triton_adj_c2d_stats_flow(c2d, scale_adj, radius=adj_mod.radius).to(dtype=dt)
        else:
            with torch.amp.autocast(device_type=phi_cur_n.device.type, enabled=False):
                c2d_f = c2d.float()
                attn_adj = torch.softmax(c2d_f * scale_adj, dim=-1)
                grid = adj_mod._offset_grid.to(device=phi_cur_n.device, dtype=torch.float32)
                u_adj = torch.matmul(attn_adj, grid)
                top2 = c2d_f.topk(k=min(2, c2d_f.shape[-1]), dim=-1).values
                s_adj_max = top2[..., 0:1]
                s_adj_mrg = top2[..., 0:1] - top2[..., 1:2] if top2.shape[-1] == 2 else torch.zeros_like(s_adj_max)
                adj_aux = torch.cat([u_adj, s_adj_max, s_adj_mrg], dim=-1).to(dtype=dt)
        e_motion = adj_mod.mlp(c4d).to(dtype=dt)
        return e_motion, adj_aux

    def _ensure_mf_state(self, B: int, N: int, c_mf: int, dev: torch.device, dt: torch.dtype) -> _G28B2MFBankRingState:
        r_cap = max(0, int(self.cfg.eff_mf_recent_cap) - 1)
        m_mat = int(self.cfg.mf_num_mature)
        tot = 1 + r_cap + m_mat + 1
        cand = 1 + r_cap + m_mat
        st = self.mf_state
        if (
            st is None
            or st.recent_dyn_cap != r_cap
            or st.num_mature != m_mat
            or tuple(int(s) for s in st.k_bank.shape) != (B, tot, N, c_mf)
            or st.k_bank.device != dev
            or st.k_bank.dtype != dt
        ):
            with torch.inference_mode(False), torch.no_grad():
                st = _G28B2MFBankRingState(
                    recent_dyn_cap=r_cap,
                    num_mature=m_mat,
                    k_bank=torch.zeros((B, tot, N, c_mf), device=dev, dtype=dt),
                    m_bank=torch.zeros((B, tot, N, 2), device=dev, dtype=torch.float32),
                    conf_bank=torch.zeros((B, cand), device=dev, dtype=torch.float32),
                    step_bank=torch.full((B, cand), -1, device=dev, dtype=torch.int64),
                    best_conf=torch.zeros((B,), device=dev, dtype=torch.float32),
                    best_score=torch.full((B,), -1e9, device=dev, dtype=torch.float32),
                    scale_buf=torch.zeros((1,), device=dev, dtype=torch.float32),
                    zdust_buf=torch.zeros((1,), device=dev, dtype=torch.float32),
                    dense_out_buf=torch.empty((B, N, c_mf + 6), device=dev, dtype=dt),
                )
            self.mf_state = st
        return st

    def _mf_slot_copy_inplace(
        self,
        st: _G28B2MFBankRingState,
        slot_idx_t: torch.Tensor,       # [B] or [1] int64
        phi_cur_bnc: torch.Tensor,      # [B, N, C]
        m_mem_cur: torch.Tensor,        # [B, N, 2] fp32
        per_batch: bool,
    ) -> None:
        B, N, C = (int(s) for s in phi_cur_bnc.shape)
        tot = st.total_slots
        BLOCK_E = 256
        if (
            _HAS_TRITON
            and phi_cur_bnc.is_cuda
            and phi_cur_bnc.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and phi_cur_bnc.is_contiguous()
            and m_mem_cur.is_contiguous()
            and B <= 65535
        ):
            e_k = N * C
            e_m = N * 2
            with torch.cuda.device(phi_cur_bnc.device):
                _launch_g28b2(
                    _g28b2_mf_slot_write_kernel,
                    "_g28b2_mf_slot_write_kernel",
                    (triton.cdiv(e_k, BLOCK_E), B),
                    st.k_bank.view(B, tot, e_k),
                    phi_cur_bnc.view(B, e_k),
                    slot_idx_t,
                    e_k,
                    tot,
                    PER_BATCH_SLOT=per_batch,
                    BLOCK_E=BLOCK_E,
                    num_warps=4,
                )
                _launch_g28b2(
                    _g28b2_mf_slot_write_kernel,
                    "_g28b2_mf_slot_write_kernel",
                    (triton.cdiv(e_m, BLOCK_E), B),
                    st.m_bank.view(B, tot, e_m),
                    m_mem_cur.view(B, e_m),
                    slot_idx_t,
                    e_m,
                    tot,
                    PER_BATCH_SLOT=per_batch,
                    BLOCK_E=BLOCK_E,
                    num_warps=4,
                )
            return

        # Device-side `0`-`.item()` masked slot write fallback
        s_b = slot_idx_t.reshape(B, 1, 1, 1) if per_batch else slot_idx_t.reshape(1, 1, 1, 1).expand(B, 1, 1, 1)
        slots_grid = torch.arange(tot, device=phi_cur_bnc.device, dtype=slot_idx_t.dtype).view(1, tot, 1, 1)
        sel = slots_grid == s_b
        st.k_bank.copy_(torch.where(sel, phi_cur_bnc.unsqueeze(1), st.k_bank))
        st.m_bank.copy_(torch.where(sel, m_mem_cur.unsqueeze(1), st.m_bank))

    def _mf_bank_step(
        self,
        mf: Any,
        x_mid_t: torch.Tensor,
        phi_mid_n_t: torch.Tensor,
        prompt_mask: torch.Tensor | None,
        occ_stats_in_t: torch.Tensor | None,
        is_step0: bool,
        dt: torch.dtype,
    ) -> dict[str, torch.Tensor]:
        assert self.step_t is not None
        B, _one, Hp, Wp, D_in = (int(s) for s in x_mid_t.shape)
        N = Hp * Wp
        c_mf = int(mf.c_mf)
        st = self._ensure_mf_state(B, N, c_mf, x_mid_t.device, dt)

        mid_mask_logits = self._lin(x_mid_t.reshape(B * N, D_in), mf.mid_mask_head, dt).view(B, 1, Hp, Wp)
        mask_finite = _finite_rows(mid_mask_logits)
        p_mid_raw = torch.where(mask_finite[:, None, None, None], torch.sigmoid(mid_mask_logits.float()), 0.)

        if is_step0:
            assert prompt_mask is not None
            m0_2ch = _dual_area_max_prompt(prompt_mask, Hp, Wp).float()
            p_mid = m0_2ch[:, 0:1]
            p_mid_max = m0_2ch[:, 1:2]
        else:
            p_mid = p_mid_raw
            p_mid_max = p_mid_raw

        phi_slice = phi_mid_n_t[..., :c_mf]
        if phi_slice.is_cuda and hasattr(_ck_mod, "l2_normalize_last_fast"):
            phi_mf_d = _ck_mod.l2_normalize_last_fast(phi_slice.contiguous(), dt).reshape(B, 1, N, c_mf)
        else:
            phi_mf_d = F.normalize(phi_slice.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=dt).reshape(B, 1, N, c_mf)
        gap_phi = phi_mf_d.mean(dim=2, dtype=torch.float32)
        # A nonfinite normalized key also makes its channel mean nonfinite.
        keys_finite = _finite_rows(gap_phi)
        if is_step0:
            # The standalone MF seed can itself be captured. Keep its row
            # guard on device, including both channels of the prompt mask.
            keys_finite = keys_finite & _finite_rows(m0_2ch)
            p_mid = torch.where(keys_finite[:, None, None, None], p_mid, 0.)
            p_mid_max = torch.where(keys_finite[:, None, None, None], p_mid_max, 0.)
        phi_mf_d = torch.where(keys_finite[:, None, None, None], phi_mf_d, 0.)

        if occ_stats_in_t is not None:
            os_in = occ_stats_in_t.float()
            if int(os_in.shape[-1]) > mf.occ_stats_in_dim:
                os_in = os_in[..., : mf.occ_stats_in_dim]
            elif int(os_in.shape[-1]) < mf.occ_stats_in_dim:
                os_in = F.pad(os_in, (0, mf.occ_stats_in_dim - int(os_in.shape[-1])))
        else:
            os_in = gap_phi.new_zeros((B, 1, mf.occ_stats_in_dim))

        occ_in = torch.cat([gap_phi, os_in], dim=-1).reshape(B, -1)
        conf_logits = self._lin(occ_in, mf.mid_occ_head, dt).view(B, 1)
        finite = mask_finite & keys_finite & _finite_rows(conf_logits)
        conf_raw = torch.where(finite[:, None], torch.sigmoid(conf_logits.float()), 0.)
        conf = keys_finite[:, None].to(conf_raw.dtype) if is_step0 else conf_raw
        m_mem_cur = torch.stack([p_mid.detach().reshape(B, N), p_mid_max.detach().reshape(B, N)], dim=-1).contiguous()
        phi_cur_bnc = phi_mf_d[:, 0].contiguous()
        conf_cur_b = conf[:, 0]

        if getattr(mf, "inward_logit_scale", False):
            scale_f = _clamp_with_inward_grad(mf.logit_scale.float(), 0.0, math.log(50.0)).exp()
            z_dust_f = _clamp_with_inward_grad(mf.dustbin_cos.float(), -0.5, 0.95) * scale_f
        else:
            scale_f = mf.logit_scale.float().exp().clamp(max=50.0)
            z_dust_f = mf.dustbin_cos.float().clamp(-0.5, 0.95) * scale_f
        ref_tok = max(1, int(getattr(mf, "dustbin_ref_tokens", 1024)))
        if getattr(mf, "scale_norm_dustbin", False) and z_dust_f is not None and N != ref_tok:
            z_dust_f = z_dust_f + math.log(float(max(1, N)) / float(ref_tok))
        st.scale_buf.copy_(scale_f.reshape(1))
        st.zdust_buf.copy_(z_dust_f.reshape(1))
        best_slot = st.best_slot_idx

        if is_step0:
            # Seed slot 0 (`t=0`) AND running-best slot `best_slot` with `t=0`, then read `(0, best_slot)`!
            z_slot = torch.zeros((1,), device=x_mid_t.device, dtype=torch.int64)
            b_slot = torch.full((1,), best_slot, device=x_mid_t.device, dtype=torch.int64)
            self._mf_slot_copy_inplace(st, z_slot, phi_cur_bnc, m_mem_cur, per_batch=False)
            self._mf_slot_copy_inplace(st, b_slot, phi_cur_bnc, m_mem_cur, per_batch=False)
            st.conf_bank[:, 0].copy_(conf_cur_b)
            st.step_bank[:, 0].zero_()
            st.best_conf.copy_(conf_cur_b)
            st.best_score.copy_(conf_cur_b - 0.05)

            tp_slot = torch.zeros((B,), device=x_mid_t.device, dtype=torch.int32)
            tb_slot = torch.full((B,), best_slot, device=x_mid_t.device, dtype=torch.int32)
            w_prev = conf_cur_b.square()
            w_best = w_prev
        else:
            # 1. Select causal `t_prev` winner over valid slots in `[0 .. cand_slots - 1]` using device `step_t`!
            valid_c = st.step_bank >= 0
            if self.cfg.mf_delayed_rel:
                # A second head already reads the immutable prompt. Reuse it
                # only if no completed, reliable history is available.
                scores = torch.where(st.step_bank > 0, st.conf_bank, 0.)
                best = scores.amax(1, keepdim=True)
                tied = valid_c & (scores == best)
                tp_slot_l = torch.where(tied, st.step_bank, torch.iinfo(torch.int64).max).argmin(1)
            else:
                # PR-2K rounds the lag penalty and each subtraction in FP32.
                lag = (self.step_t.reshape(1, 1) - 1 - st.step_bank).clamp_min(0).float()
                pen = 0.08 * lag.clamp_max(6.0) + 1e-4 * lag
                raw_sc = st.conf_bank - pen
                raw_sc[:, 0] = raw_sc[:, 0] - 0.10
                # Order candidates by chronological `step_bank` via tiny separated tie-break OR explicit chronological rank
                # Note: `Phase7OnlineStreamer` orders `[t0_entry, *recent_ring]` in strictly ascending `step_idx`, where
                # `argmax` picks the first (earliest `step_idx`) maximum on exact FP32 ties!
                # Sorting `cand_slots <= 20` by `(valid ? step : INT64_MAX)` reproduces exact chronological `argmax` tie-breaking!
                order_key = torch.where(valid_c, st.step_bank, torch.full_like(st.step_bank, torch.iinfo(torch.int64).max))
                chron_perm = torch.argsort(order_key, dim=1)
                sc_chron = torch.where(valid_c.gather(1, chron_perm), raw_sc.gather(1, chron_perm), torch.full_like(raw_sc, -1e9))
                win_chron = sc_chron.argmax(dim=1, keepdim=True)
                tp_slot_l = chron_perm.gather(1, win_chron).squeeze(1)  # [B] int64 physical slot!
            tp_slot = tp_slot_l.to(torch.int32)
            tb_slot = torch.full((B,), best_slot, device=x_mid_t.device, dtype=torch.int32)
            w_prev = st.conf_bank.gather(1, tp_slot_l.unsqueeze(1)).squeeze(1).square()
            w_best = st.best_conf.square()

        dense_mf = g28b2_mf_bank_stream_t1(
            phi_cur_bnc,
            st.k_bank,
            st.m_bank,
            tp_slot,
            tb_slot,
            w_prev,
            w_best,
            st.scale_buf,
            st.zdust_buf,
            p_mid_raw.reshape(B, N),
            fg_thresh=0.05,
            scale_norm_dustbin=getattr(mf, "scale_norm_dustbin", False),
            out_buf=st.dense_out_buf,
        ).view(B, 1, Hp, Wp, c_mf + 6)

        if not is_step0:
            # 2. Update running causal champion `best_slot` (strict `>` preserves first tie)
            if not self.cfg.mf_delayed_rel:
                score_cur = conf_cur_b
                better = finite & (score_cur > st.best_score)
                # Update `best` slice in-place via `torch.where` on `[B, N, C]` (`best_slot` is 1 single slot!)
                b3 = better.view(B, 1, 1)
                st.k_bank[:, best_slot].copy_(torch.where(b3, phi_cur_bnc, st.k_bank[:, best_slot]))
                st.m_bank[:, best_slot].copy_(torch.where(b3, m_mem_cur, st.m_bank[:, best_slot]))
                st.best_conf.copy_(torch.where(better, conf_cur_b, st.best_conf))
                st.best_score.copy_(torch.where(better, score_cur, st.best_score))

            # 3. Optional mature-champion promotion before overwriting the oldest recent ring slot (`sweep3` §4)
            r_cap = st.recent_dyn_cap
            if r_cap > 0:
                rem_r = ((self.step_t.reshape(1).to(torch.int64) - 1) % r_cap)
                rec_slot_1 = 1 + rem_r  # [1] physical slot in `[1 .. r_cap]`
                if st.num_mature > 0:
                    mat_start = 1 + r_cap
                    mat_end = mat_start + st.num_mature
                    ev_step = st.step_bank.index_select(1, rec_slot_1).squeeze(1)  # [B]
                    ev_conf = st.conf_bank.index_select(1, rec_slot_1).squeeze(1)  # [B]
                    ev_valid = ev_step > 0
                    mat_steps = st.step_bank[:, mat_start:mat_end]
                    mat_confs = st.conf_bank[:, mat_start:mat_end]
                    mat_valid = mat_steps >= 0
                    mat_rank = torch.where(mat_valid, mat_confs, torch.full_like(mat_confs, -1e9))
                    worst_m_rel = mat_rank.argmin(dim=1)  # [B]
                    worst_m_sc = mat_rank.gather(1, worst_m_rel.unsqueeze(1)).squeeze(1)
                    do_mat = finite & ev_valid & (ev_conf > worst_m_sc)
                    ev_k = st.k_bank.index_select(1, rec_slot_1).squeeze(1)
                    ev_m = st.m_bank.index_select(1, rec_slot_1).squeeze(1)
                    m_grid = torch.arange(st.num_mature, device=x_mid_t.device, dtype=torch.int64).view(1, st.num_mature)
                    m_sel = do_mat.unsqueeze(1) & (m_grid == worst_m_rel.unsqueeze(1))
                    st.k_bank[:, mat_start:mat_end].copy_(
                        torch.where(m_sel[:, :, None, None], ev_k.unsqueeze(1), st.k_bank[:, mat_start:mat_end])
                    )
                    st.m_bank[:, mat_start:mat_end].copy_(
                        torch.where(m_sel[:, :, None, None], ev_m.unsqueeze(1), st.m_bank[:, mat_start:mat_end])
                    )
                    st.conf_bank[:, mat_start:mat_end].copy_(
                        torch.where(m_sel, ev_conf.unsqueeze(1), st.conf_bank[:, mat_start:mat_end])
                    )
                    st.step_bank[:, mat_start:mat_end].copy_(
                        torch.where(m_sel, ev_step.unsqueeze(1), st.step_bank[:, mat_start:mat_end])
                    )

                # 4. Write current frame into circular recent slot `1 + ((step_t - 1) % r_cap)` (`0` ring shifts!)
                write_slot = torch.where(finite, rec_slot_1, -1)
                self._mf_slot_copy_inplace(st, write_slot, phi_cur_bnc, m_mem_cur, per_batch=True)
                r_grid = torch.arange(st.cand_slots, device=x_mid_t.device, dtype=torch.int64).view(1, st.cand_slots)
                r_sel = r_grid == write_slot[:, None]
                cur_s64 = self.step_t.reshape(1, 1).to(torch.int64).expand(B, st.cand_slots)
                st.conf_bank.copy_(torch.where(r_sel, conf_cur_b.unsqueeze(1), st.conf_bank))
                st.step_bank.copy_(torch.where(r_sel, cur_s64, st.step_bank))

        return {
            "dense": dense_mf,
            "finite": finite,
            "mid_mask_logits": mid_mask_logits.unsqueeze(2),
            "p_mid": p_mid,
            "conf": conf,
            "conf_logits": conf_logits,
            "fg_bg_margin": dense_mf[..., c_mf + 2],
        }

    def _motion_gate_step(self, mg: Any, p_mid_t: torch.Tensor, vis_prob_t: torch.Tensor, is_step0: bool, dt: torch.dtype) -> torch.Tensor:
        B, _one, Hp, Wp = (int(s) for s in p_mid_t.shape)
        yy, xx = self._get_engine_yx(Hp, Wp, p_mid_t.device)
        yy_b = yy.view(1, 1, Hp, Wp)
        xx_b = xx.view(1, 1, Hp, Wp)
        with torch.amp.autocast(device_type=p_mid_t.device.type, enabled=False):
            p_f = p_mid_t.float().clamp(0.0, 1.0)
            mass = p_f.sum(dim=(-2, -1))
            has_mass = mass > 1e-3
            mass_safe = mass.clamp_min(1e-4)
            cy = torch.where(has_mass, (p_f * yy_b).sum(dim=(-2, -1)) / mass_safe, torch.zeros_like(mass))
            cx = torch.where(has_mass, (p_f * xx_b).sum(dim=(-2, -1)) / mass_safe, torch.zeros_like(mass))
            c_cur = torch.stack([cy[:, 0], cx[:, 0]], dim=-1)
            dist2 = (yy_b - cy.view(B, 1, 1, 1)).square() + (xx_b - cx.view(B, 1, 1, 1)).square()
            var_raw = (p_f * dist2).sum(dim=(-2, -1)) / mass_safe
            var_cur = torch.where(has_mass, var_raw.clamp(0.01, 0.35), torch.full_like(var_raw, 0.15))[:, 0]

            if getattr(mg, "inward_logit_scale", False):
                sb2 = _clamp_with_inward_grad(mg.log_sigma_base.float(), math.log(0.05), 0.0).exp().square()
                sr2 = _clamp_with_inward_grad(mg.log_sigma_reappear.float(), math.log(0.10), math.log(2.5)).exp().square()
            else:
                sb2 = mg.log_sigma_base.float().exp().clamp(0.05, 1.0).square()
                sr2 = mg.log_sigma_reappear.float().exp().clamp(0.10, 2.5).square()
            vel_damp = torch.sigmoid(mg.vel_damp_logit.float())
            v_cur = (vis_prob_t.float().clamp(0.0, 1.0) * has_mass.float())[:, 0]

            mst = self.motion_state
            if is_step0 or mst is None or mst.c_vis.shape != (B, 2) or mst.c_vis.device != p_mid_t.device:
                if is_step0:
                    _require_finite_prompt("motion", c_cur, var_cur)
                c_hat = c_cur
                se2 = (var_cur + sb2).clamp_min(1e-4)
                if mst is not None and mst.c_vis.shape == (B, 2) and mst.c_vis.device == p_mid_t.device:
                    mst.has_t0.copy_(has_mass[:, 0].detach())
                    mst.c_vis.copy_(c_cur.detach())
                    mst.c_vis_prev2.copy_(c_cur.detach())
                    mst.var_vis.copy_(var_cur.detach())
                    mst.gap.zero_()
                    mst.v_prev.copy_(has_mass[:, 0].float().detach())
                    mst.c_prev_step.copy_(c_cur.detach())
                    mst.var_prev_step.copy_(var_cur.detach())
                else:
                    with torch.inference_mode(False), torch.no_grad():
                        self.motion_state = _G28B2MotionState(
                            has_t0=has_mass[:, 0].detach().clone(),
                            c_vis=c_cur.detach().clone(),
                            c_vis_prev2=c_cur.detach().clone(),
                            var_vis=var_cur.detach().clone(),
                            gap=torch.zeros_like(var_cur),
                            v_prev=has_mass[:, 0].float().detach().clone(),
                            c_prev_step=c_cur.detach().clone(),
                            var_prev_step=var_cur.detach().clone(),
                        )
            else:
                vel = (mst.c_vis - mst.c_vis_prev2).clamp(-0.45, 0.45) * vel_damp
                c_hat = (mst.c_vis + mst.v_prev.unsqueeze(-1) * vel).clamp(-1.0, 1.0)
                se2 = (mst.var_vis + sb2 + ((1.0 - mst.v_prev) + 0.25 * mst.gap).clamp_min(0.0) * sr2).clamp_min(1e-4)
                v_upd = v_cur
                if getattr(mg, "adaptive", False) and mg.jump_thresh_logit is not None and mg.jump_suppress_logit is not None:
                    jump_dist = torch.sqrt(((c_cur - mst.c_prev_step).square().sum(dim=-1)) + 1e-6)
                    rad_prev = torch.sqrt(mst.var_prev_step.clamp_min(1e-4))
                    thresh = 0.25 + 0.50 * torch.sigmoid(mg.jump_thresh_logit.float())
                    alpha_sup = torch.sigmoid(mg.jump_suppress_logit.float())
                    jump_pen = alpha_sup * torch.sigmoid(8.0 * (jump_dist - (rad_prev + thresh)))
                    v_upd = (v_upd * (1.0 - jump_pen)).clamp(0.0, 1.0)
                a_t = 1.0 - v_upd
                c_vis_prev2_new = a_t.unsqueeze(-1) * mst.c_vis_prev2 + v_upd.unsqueeze(-1) * mst.c_vis
                c_vis_new = a_t.unsqueeze(-1) * mst.c_vis + v_upd.unsqueeze(-1) * c_cur
                var_vis_new = a_t * mst.var_vis + v_upd * var_cur
                gap_new = a_t * mst.gap + a_t
                mst.c_vis_prev2.copy_(c_vis_prev2_new)
                mst.c_vis.copy_(c_vis_new)
                mst.var_vis.copy_(var_vis_new)
                mst.gap.copy_(gap_new)
                mst.v_prev.copy_(v_upd)
                mst.c_prev_step.copy_(c_cur)
                mst.var_prev_step.copy_(var_cur)

            mst_cur = self.motion_state
            assert mst_cur is not None
            dy = yy_b - c_hat[:, 0].view(B, 1, 1, 1)
            dx = xx_b - c_hat[:, 1].view(B, 1, 1, 1)
            log_g = (-(dy.square() + dx.square()) / (2.0 * se2.view(B, 1, 1, 1))).clamp(-12.0, 0.0)
            has_t0_4d = mst_cur.has_t0.view(B, 1, 1, 1)
            log_g = torch.where(has_t0_4d, log_g, torch.zeros_like(log_g))
            sig_eff = torch.sqrt(se2).view(B, 1, 1, 1)
            ny = torch.where(has_t0_4d, (dy / sig_eff).clamp(-4.0, 4.0), torch.zeros_like(dy))
            nx = torch.where(has_t0_4d, (dx / sig_eff).clamp(-4.0, 4.0), torch.zeros_like(dx))
            return torch.stack([torch.exp(log_g), ny, nx], dim=-1).to(dtype=dt)

    def _mid_trunk_step(
        self,
        mid: Any,
        x_t: torch.Tensor,
        prompt_mask: torch.Tensor | None,
        occ_stats_in_t: torch.Tensor,
        is_step0: bool,
        dt: torch.dtype,
    ) -> dict[str, Any]:
        B, _one, Hp, Wp, D = (int(s) for s in x_t.shape)
        N = Hp * Wp
        x_norm = self._norm(mid.mid_q_norm, x_t, dt)
        phi_mid = self._lin(x_norm.reshape(B * N, D), mid.mid_to_corr, dt).view(B, 1, Hp, Wp, mid.c_mid)
        if phi_mid.is_cuda and hasattr(_ck_mod, "l2_normalize_last_fast"):
            phi_mid_n = _ck_mod.l2_normalize_last_fast(phi_mid, dt)
        else:
            phi_mid_n = F.normalize(phi_mid.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=dt)

        if is_step0:
            assert prompt_mask is not None
            p0 = phi_mid_n.reshape(B, 1, N, mid.c_mid).detach()
            m0 = _dual_area_max_prompt(prompt_mask, Hp, Wp).flatten(2).transpose(1, 2).to(dtype=dt).detach()
            _require_finite_prompt("mid correlation", phi_mid, p0, m0)
            if (
                self.phi0_mid is not None
                and self.m0_2ch_mid is not None
                and self.phi_prev_mid is not None
                and self.phi0_mid.shape == p0.shape
                and self.m0_2ch_mid.shape == m0.shape
                and self.phi_prev_mid.shape == phi_mid_n.shape
                and self.phi0_mid.device == p0.device
                and self.phi0_mid.dtype == dt
            ):
                self.phi0_mid.copy_(p0)
                self.m0_2ch_mid.copy_(m0)
                self.phi_prev_mid.copy_(phi_mid_n.detach())
            else:
                with torch.inference_mode(False), torch.no_grad():
                    self.phi0_mid = p0.clone()
                    self.m0_2ch_mid = m0.clone()
                    self.phi_prev_mid = phi_mid_n.detach().clone()

        assert self.phi0_mid is not None and self.m0_2ch_mid is not None
        cv = self._anchor_cv_step(mid.anchor_cv_mid, phi_mid_n, self.phi0_mid, self.m0_2ch_mid, dt)
        feats: list[torch.Tensor] = [cv["dense"]]
        if mid.adj_corr_mid is not None:
            assert self.phi_prev_mid is not None
            e_adj, adj_aux = self._adj_corr_step(mid.adj_corr_mid, self.phi_prev_mid, phi_mid_n, dt)
            if not is_step0:
                self.phi_prev_mid.copy_(phi_mid_n.nan_to_num(nan=0., posinf=0., neginf=0.))
            feats.extend([e_adj, adj_aux])

        p_mid = conf = fg_bg_margin = None
        if mid.mf_bank is not None:
            mf_out = self._mf_bank_step(mid.mf_bank, x_norm, phi_mid_n, prompt_mask, occ_stats_in_t, is_step0, dt)
            feats.append(mf_out["dense"])
            p_mid = mf_out["p_mid"]
            conf = mf_out["conf"]
            fg_bg_margin = mf_out["fg_bg_margin"]
        if p_mid is None:
            if is_step0:
                assert prompt_mask is not None
                p_mid = _dual_area_max_prompt(prompt_mask, Hp, Wp)[:, 0].float().unsqueeze(1)
            else:
                p_mid = cv["p_warp"][..., 0].float()
        if conf is None:
            pw_max = cv["p_warp"][..., 1].float().amax(dim=(-2, -1)).clamp(0.0, 1.0)
            conf = torch.ones_like(pw_max) if is_step0 else pw_max
        if mid.motion_gate is not None:
            if self.cfg.mf_delayed_rel and not is_step0:
                conf = self.mf_reliability[:, None]
            feats.append(self._motion_gate_step(mid.motion_gate, p_mid, conf, is_step0, dt))

        cat_mid = torch.cat(feats, dim=-1)
        mid_normed = self._norm(mid.mid_out_norm, cat_mid, dt)
        proj_mid = self._lin(mid_normed.reshape(B * N, -1), mid.mid_proj_back, dt).view(B, 1, Hp, Wp, D)
        delta_x = torch.tanh(mid.gamma_mid.to(dtype=dt)) * proj_mid
        return {
            "delta_x": delta_x,
            "u_flow": cv["u_flow"],
            "occ_stats": cv["occ_stats"],
            "dist_margin": fg_bg_margin,
            "mf_finite": mf_out["finite"] if mid.mf_bank is not None else None,
            "mid_occ_logit": mf_out["conf_logits"] if mid.mf_bank is not None else None,
        }

    def _iter_corr_2pass_step(
        self,
        ic: Any,
        f4_1_t: torch.Tensor,
        prompt_mask: torch.Tensor | None,
        occ_logits_t: torch.Tensor,
        is_step0: bool,
        dt: torch.dtype,
        pending=None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, _d4, H4, W4 = (int(s) for s in f4_1_t.shape)
        finite = None
        # The stream passes a list so writes can wait for final logits.
        # Standalone training calls use the same candidates immediately.
        writes = [] if pending is None else pending
        f4_1 = f4_1_t if f4_1_t.dtype == dt else f4_1_t.to(dtype=dt)
        ds = self.dec_state

        logits_s4_1 = ic.pass1_mask_head(f4_1)
        p1_raw = torch.sigmoid(logits_s4_1.detach().float())
        p1_ent = p1_raw * (1.0 - p1_raw)
        p1_grad = _spatial_grad_mag(p1_raw)
        if ic.fast_v2:
            p_cues_8 = f4_1.new_zeros((B, 8, H4, W4))
            p_cues_8[:, 0:1] = p1_raw.to(dtype=dt)
            p_cues_8[:, 1:2] = p1_ent.to(dtype=dt)
            p_cues_8[:, 2:3] = p1_grad.to(dtype=dt)
            unc_logits = _seq_forward_zero_cat(ic.unc_head, f4_1, p_cues_8)
        else:
            p_cues_3 = torch.cat([p1_raw, p1_ent, p1_grad], dim=1).to(dtype=dt)
            unc_logits = _seq_forward_zero_cat(ic.unc_head, f4_1, p_cues_3)
        u1_raw = torch.sigmoid(unc_logits.detach().float())

        if is_step0:
            occ_1 = torch.ones((B, 1, 1, 1, 1), device=f4_1.device, dtype=torch.float32)
            m0_s4 = _dual_area_max_prompt(prompt_mask, H4, W4).float()[:, 0:1] if prompt_mask is not None else p1_raw
            if ds.ic2_m0_s4 is not None and ds.ic2_m0_s4.shape == m0_s4.shape and ds.ic2_m0_s4.device == m0_s4.device:
                ds.ic2_m0_s4.copy_(m0_s4.detach())
            else:
                with torch.inference_mode(False), torch.no_grad():
                    ds.ic2_m0_s4 = m0_s4.detach().clone()
            p1_eff = m0_s4.unsqueeze(1)
            u1_eff = torch.zeros_like(p1_eff)
        else:
            p1_eff = p1_raw.unsqueeze(1)
            u1_eff = u1_raw.unsqueeze(1)

        sem_s8 = ic.s8_sem_proj(f4_1)
        H8, W8 = int(sem_s8.shape[-2]), int(sem_s8.shape[-1])
        c_corr = int(ic.c_corr)
        p1_s8 = F.interpolate(p1_eff.reshape(B, 1, H4, W4), size=(H8, W8), mode="area").view(B, 1, 1, H8, W8)
        u1_s8 = F.interpolate(u1_eff.reshape(B, 1, H4, W4), size=(H8, W8), mode="area").view(B, 1, 1, H8, W8)

        with torch.amp.autocast(device_type=sem_s8.device.type, enabled=False):
            phi_s8_f = F.normalize(sem_s8.float(), p=2.0, dim=1, eps=1e-6).view(B, 1, c_corr, H8, W8)
            if is_step0:
                _require_finite_prompt("IC2 correlation", phi_s8_f)
            phi_bhwc_f = phi_s8_f.permute(0, 1, 3, 4, 2).contiguous()
            phi_bhwc = phi_bhwc_f.to(dtype=dt)
            z_aff = phi_bhwc_f.new_zeros((B, 1, 1, H8, W8))

            if not is_step0:
                # Validate each object before decay, including raw logits whose
                # infinities disappear under sigmoid. Never update half a row.
                occ = occ_logits_t.detach().float().reshape(B)
                finite = ((occ.abs() < float("inf")) & _finite_rows(f4_1) & _finite_rows(logits_s4_1)
                          & _finite_rows(unc_logits) & _finite_rows(phi_s8_f))
                occ_1 = torch.where(finite, occ.sigmoid(), 0.).view(B, 1, 1, 1, 1)

            if is_step0 or ds.ic2_e_fg0 is None or ds.ic2_e_bg0 is None:
                if prompt_mask is not None:
                    m_fg0, m_bg0 = _extract_s4_fg_bg_masks(prompt_mask, H8, W8)
                else:
                    m_fg0 = sem_s8.new_zeros((B, 1, H8, W8), dtype=torch.float32)
                    m_bg0 = sem_s8.new_ones((B, 1, H8, W8), dtype=torch.float32)
                has_fg0 = m_fg0.sum(dim=(-2, -1), keepdim=True) > 0.5
                has_bg0 = m_bg0.sum(dim=(-2, -1), keepdim=True) > 0.5
                phi0 = phi_s8_f[:, 0]
                e_fg0 = F.normalize((phi0 * m_fg0).sum(dim=(-2, -1)) / m_fg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
                e_bg0 = F.normalize((phi0 * m_bg0).sum(dim=(-2, -1)) / m_bg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)

                _require_finite_prompt("IC2 prototypes", e_fg0, e_bg0, phi_bhwc, p1_s8)
                if (
                    ds.ic2_e_fg0 is not None
                    and ds.ic2_e_bg0 is not None
                    and ds.ic2_has_fg0 is not None
                    and ds.ic2_has_bg0 is not None
                    and ds.ic2_fg_dyn_num is not None
                    and ds.ic2_fg_dyn_den is not None
                    and ds.ic2_bg_dyn_num is not None
                    and ds.ic2_bg_dyn_den is not None
                    and ds.ic2_phi_prev is not None
                    and ds.ic2_p1_prev_s8 is not None
                    and ds.ic2_e_fg0.shape == e_fg0.shape
                    and ds.ic2_phi_prev.shape == phi_bhwc.shape
                    and ds.ic2_p1_prev_s8.shape == p1_s8.shape
                    and ds.ic2_e_fg0.device == e_fg0.device
                    and ds.ic2_phi_prev.dtype == phi_bhwc.dtype
                ):
                    ds.ic2_e_fg0.copy_(e_fg0.detach())
                    ds.ic2_e_bg0.copy_(e_bg0.detach())
                    ds.ic2_has_fg0.copy_(has_fg0.detach())
                    ds.ic2_has_bg0.copy_(has_bg0.detach())
                    ds.ic2_fg_dyn_num.zero_()
                    ds.ic2_fg_dyn_den.zero_()
                    ds.ic2_bg_dyn_num.zero_()
                    ds.ic2_bg_dyn_den.zero_()
                    ds.ic2_phi_prev.copy_(phi_bhwc.detach())
                    ds.ic2_p1_prev_s8.copy_(p1_s8.detach())
                else:
                    with torch.inference_mode(False), torch.no_grad():
                        ds.ic2_e_fg0 = e_fg0.detach().clone()
                        ds.ic2_e_bg0 = e_bg0.detach().clone()
                        ds.ic2_has_fg0 = has_fg0.detach().clone()
                        ds.ic2_has_bg0 = has_bg0.detach().clone()
                        ds.ic2_fg_dyn_num = torch.zeros((B, c_corr), device=sem_s8.device, dtype=torch.float32)
                        ds.ic2_fg_dyn_den = torch.zeros((B, 1), device=sem_s8.device, dtype=torch.float32)
                        ds.ic2_bg_dyn_num = torch.zeros((B, c_corr), device=sem_s8.device, dtype=torch.float32)
                        ds.ic2_bg_dyn_den = torch.zeros((B, 1), device=sem_s8.device, dtype=torch.float32)
                        ds.ic2_phi_prev = phi_bhwc.detach().clone()
                        ds.ic2_p1_prev_s8 = p1_s8.detach().clone()

                if self.cfg.ic2_slot_aligned:
                    shape = (B, self.cfg.cap_dyn, 2 * c_corr + 2)
                    if self.ic2_slots is None or self.ic2_slots.shape != shape or self.ic2_slots.device != e_fg0.device:
                        self.ic2_slots = e_fg0.new_zeros(shape, dtype=torch.float32)
                    else:
                        self.ic2_slots.zero_()
                proto_mat2 = torch.stack([e_fg0, e_bg0], dim=2)
                sims2 = torch.bmm(phi_bhwc_f.reshape(B, H8 * W8, c_corr), proto_mat2).view(B, 1, H8, W8, 2)
                sim_fg0 = torch.where(has_fg0.unsqueeze(1), sims2[..., 0].unsqueeze(2), z_aff)
                sim_bg0 = torch.where(has_bg0.unsqueeze(1), sims2[..., 1].unsqueeze(2), z_aff)
                sim_diff0 = torch.where((has_fg0 & has_bg0).unsqueeze(1), sim_fg0 - sim_bg0, z_aff)
                sim_fg_dyn, sim_bg_dyn, sim_diff_dyn = sim_fg0, sim_bg0, sim_diff0
            else:
                assert ds.ic2_has_fg0 is not None and ds.ic2_has_bg0 is not None
                assert ds.ic2_fg_dyn_num is not None and ds.ic2_fg_dyn_den is not None
                assert ds.ic2_bg_dyn_num is not None and ds.ic2_bg_dyn_den is not None
                e_fg0, e_bg0 = ds.ic2_e_fg0, ds.ic2_e_bg0
                has_fg0, has_bg0 = ds.ic2_has_fg0, ds.ic2_has_bg0

                cert_t = 1.0 - u1_s8
                w_fg = p1_s8 * cert_t * occ_1
                p1_dil = F.max_pool2d(p1_s8.reshape(B, 1, H8, W8), kernel_size=9, stride=1, padding=4).view(B, 1, 1, H8, W8)
                w_bg = (p1_dil - p1_s8).clamp(0.0, 1.0) * cert_t

                decay = self.cfg.ic2_dyn_decay
                if decay < 1.0 or self.cfg.ic2_slot_aligned:
                    w_bg = w_bg * occ_1
                updates = ((phi_s8_f * w_fg).sum((1, 3, 4)), w_fg.sum((1, 3, 4)),
                           (phi_s8_f * w_bg).sum((1, 3, 4)), w_bg.sum((1, 3, 4)))
                buffers = (ds.ic2_fg_dyn_num, ds.ic2_fg_dyn_den, ds.ic2_bg_dyn_num, ds.ic2_bg_dyn_den)
                eff = 1.0 - (1.0 - decay) * occ_1.view(B, 1) if decay < 1.0 else None
                if self.cfg.ic2_slot_aligned:
                    slots = self.ic2_slots
                    if eff is not None:
                        slots = slots * eff[:, None]
                        if pending is None:
                            # Training binds functional writes for decoder
                            # buffers only. Slot decay is separate from them.
                            self.ic2_slots.copy_(slots)
                        else:
                            writes.append((self.ic2_slots, slots))
                    prior = slots.sum(1)
                    writes.extend(zip(buffers, updates))
                    obs = torch.where(finite[:, None], torch.cat(updates, 1), 0.)
                    fg_num, fg_den, bg_num, bg_den = (prior + obs).split((c_corr, 1, c_corr, 1), 1)
                else:
                    candidates = []
                    for buf, value in zip(buffers, updates):
                        prior = buf if eff is None else buf * eff
                        candidate = torch.where(finite[:, None], prior + value, buf)
                        writes.append((buf, candidate))
                        candidates.append(candidate)
                    fg_num, fg_den, bg_num, bg_den = candidates

                has_fg_dyn = fg_den > 1e-3
                has_bg_dyn = bg_den > 1e-3
                e_fg_dyn_raw = F.normalize(fg_num / fg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
                e_bg_dyn_raw = F.normalize(bg_num / bg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
                e_fg_dyn = torch.where(has_fg_dyn, e_fg_dyn_raw, e_fg0)
                e_bg_dyn = torch.where(has_bg_dyn, e_bg_dyn_raw, e_bg0)
                valid_fg_dyn = has_fg_dyn.view(B, 1, 1, 1, 1) | has_fg0.unsqueeze(1)
                valid_bg_dyn = has_bg_dyn.view(B, 1, 1, 1, 1) | has_bg0.unsqueeze(1)

                proto_mat = torch.stack([e_fg0, e_bg0, e_fg_dyn, e_bg_dyn], dim=2)
                sims4 = torch.bmm(phi_bhwc_f.reshape(B, H8 * W8, c_corr), proto_mat).view(B, 1, H8, W8, 4)
                sim_fg0 = torch.where(has_fg0.unsqueeze(1), sims4[..., 0].unsqueeze(2), z_aff)
                sim_bg0 = torch.where(has_bg0.unsqueeze(1), sims4[..., 1].unsqueeze(2), z_aff)
                sim_diff0 = torch.where((has_fg0 & has_bg0).unsqueeze(1), sim_fg0 - sim_bg0, z_aff)
                sim_fg_dyn = torch.where(valid_fg_dyn, sims4[..., 2].unsqueeze(2), z_aff)
                sim_bg_dyn = torch.where(valid_bg_dyn, sims4[..., 3].unsqueeze(2), z_aff)
                sim_diff_dyn = torch.where(valid_fg_dyn & valid_bg_dyn, sim_fg_dyn - sim_bg_dyn, z_aff)

            proto_aff_6 = torch.cat([sim_fg0, sim_bg0, sim_diff0, sim_fg_dyn, sim_bg_dyn, sim_diff_dyn], dim=2).reshape(B, 6, H8, W8).to(dtype=dt)

        assert ds.ic2_phi_prev is not None and ds.ic2_p1_prev_s8 is not None
        r = int(ic.radius)
        k2 = (2 * r + 1) ** 2
        fgn = _get_fused_gn()
        if ic.fast_v2:
            if _HAS_TRITON and phi_bhwc.is_cuda and fgn is not None and hasattr(fgn, "triton_local_2d_corr_only"):
                c2d = fgn.triton_local_2d_corr_only(phi_bhwc, ds.ic2_phi_prev, radius=r)
            elif _HAS_TRITON and phi_bhwc.is_cuda and hasattr(_ck_mod, "triton_local_4d_corr"):
                _, c2d = _ck_mod.triton_local_4d_corr(phi_bhwc, ds.ic2_phi_prev, radius=r, return_c2d=True)
            else:
                with torch.amp.autocast(device_type=phi_bhwc.device.type, enabled=False):
                    pa_n = phi_bhwc.reshape(B, H8, W8, c_corr).permute(0, 3, 1, 2).float()
                    pb_n = ds.ic2_phi_prev.reshape(B, H8, W8, c_corr).permute(0, 3, 1, 2).float()
                    pb_u = F.pad(pb_n, (r, r, r, r)).unfold(2, H8, 1).unfold(3, W8, 1)
                    c2d_n = torch.einsum("nchw,ncuvhw->nuvhw", pa_n, pb_u).reshape(B, k2, H8, W8).to(dtype=dt)
                c2d = c2d_n.permute(0, 2, 3, 1).contiguous().reshape(B, 1, H8, W8, k2)
            c2d_nchw = c2d.reshape(B, H8, W8, k2).permute(0, 3, 1, 2)
            e_adj = ic.adj_s8_conv(c2d_nchw).to(dtype=dt)
        else:
            if _HAS_TRITON and phi_bhwc.is_cuda and hasattr(_ck_mod, "triton_local_4d_corr"):
                c4d, c2d = _ck_mod.triton_local_4d_corr(phi_bhwc, ds.ic2_phi_prev, radius=r, return_c2d=True)
            else:
                with torch.amp.autocast(device_type=phi_bhwc.device.type, enabled=False):
                    pa_n = phi_bhwc.reshape(B, H8, W8, c_corr).permute(0, 3, 1, 2).float()
                    pb_n = ds.ic2_phi_prev.reshape(B, H8, W8, c_corr).permute(0, 3, 1, 2).float()
                    pb_u = F.pad(pb_n, (r, r, r, r)).unfold(2, H8, 1).unfold(3, W8, 1)
                    c2d_n = torch.einsum("nchw,ncuvhw->nuvhw", pa_n, pb_u).reshape(B, k2, H8, W8).to(dtype=dt)
                c4d = F.unfold(c2d_n, kernel_size=3, padding=1).transpose(1, 2).reshape(B, 1, H8, W8, 9 * k2)
                c2d = c2d_n.permute(0, 2, 3, 1).contiguous().reshape(B, 1, H8, W8, k2)
            e_adj = ic.adj_s8_mlp(c4d).permute(0, 1, 4, 2, 3).reshape(B, 32, H8, W8).to(dtype=dt)

        if _HAS_TRITON and c2d.is_cuda and hasattr(_ck_mod, "triton_ic2_c2d_stats_warp"):
            stats_3 = _ck_mod.triton_ic2_c2d_stats_warp(c2d, ds.ic2_p1_prev_s8, radius=r, temp=10.0).to(dtype=dt)
        else:
            with torch.amp.autocast(device_type=phi_bhwc.device.type, enabled=False):
                c2d_f = c2d.reshape(B, H8, W8, k2).permute(0, 3, 1, 2).float()
                top2 = torch.topk(c2d_f, k=2, dim=1).values
                c2d_max = top2[:, 0:1]
                c2d_margin = top2[:, 0:1] - top2[:, 1:2]
                p1_prev_4d = ds.ic2_p1_prev_s8.reshape(B, 1, H8, W8)
                p1_prev_u = F.pad(p1_prev_4d, (r, r, r, r)).unfold(2, H8, 1).unfold(3, W8, 1).reshape(B, k2, H8, W8)
                w_adj = torch.softmax(10.0 * c2d_f, dim=1)
                p1_warp_adj = (w_adj * p1_prev_u).sum(dim=1, keepdim=True)
                stats_3 = torch.cat([p1_warp_adj, c2d_max, c2d_margin], dim=1).to(dtype=dt)

        if not is_step0:
            writes.extend(((ds.ic2_phi_prev, phi_bhwc), (ds.ic2_p1_prev_s8, p1_s8)))
            if pending is None:
                for buf, value in writes:
                    valid = finite.view(B, *([1] * (buf.ndim - 1)))
                    torch.where(valid, value, buf, out=buf)

        if ic.fast_v2:
            cat_s8_41 = torch.cat([e_adj, proto_aff_6, stats_3], dim=1)
            if H4 == H8 * 2 and W4 == W8 * 2 and _HAS_TRITON and cat_s8_41.is_cuda and fgn is not None and hasattr(fgn, "triton_bilinear_2x"):
                up_41 = fgn.triton_bilinear_2x(cat_s8_41)
            else:
                up_41 = _bilinear_keep_dtype(cat_s8_41, size=(H4, W4))
            e_adj_s4, aux_s4_9 = up_41[:, :32], up_41[:, 32:]
        else:
            e_adj_s4 = _bilinear_keep_dtype(e_adj, size=(H4, W4))
            aux_s4_9 = _bilinear_keep_dtype(torch.cat([proto_aff_6, stats_3], dim=1), size=(H4, W4))

        p1_eff_flat = p1_eff.reshape(B, 1, H4, W4)
        u1_eff_flat = u1_eff.reshape(B, 1, H4, W4)
        occ_map = occ_1.reshape(B, 1, 1, 1).expand(B, 1, H4, W4)
        s4_cues_5 = torch.cat(
            [p1_eff_flat, p1_eff_flat * (1.0 - p1_eff_flat), u1_eff_flat, _spatial_grad_mag(p1_eff_flat), occ_map],
            dim=1,
        ).to(dtype=dt)

        if ic.fast_v2:
            ring_2 = f4_1.new_zeros((B, 2, H4, W4))
            delta_f4 = _seq_forward_zero_cat(ic.iter_fb_s4, e_adj_s4, torch.cat([aux_s4_9, s4_cues_5, ring_2], dim=1))
        else:
            delta_f4 = _seq_forward_zero_cat(ic.iter_fb_s4, e_adj_s4, torch.cat([aux_s4_9, s4_cues_5], dim=1))

        gate_map = (0.25 + 0.75 * u1_eff_flat) * ic._pass2_gate
        refined = f4_1_t + (gate_map.to(dtype=delta_f4.dtype) * delta_f4).to(dtype=f4_1_t.dtype)
        return refined, finite

    def _decoder_step(
        self,
        taps_t: list[torch.Tensor],
        f_s2_t: torch.Tensor,
        f_s4_t: torch.Tensor,
        out_hw: tuple[int, int],
        prompt_mask: torch.Tensor | None,
        frame_rgb_t: torch.Tensor,
        u_flow_s16_t: torch.Tensor,
        occ_stats_t: torch.Tensor,
        is_step0: bool,
        dt: torch.dtype,
        pending=None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
        dec = self.model.decoder
        dec_has_hooks = _model_has_any_hooks(dec)
        B, _one, Hp, Wp, _ = (int(s) for s in taps_t[-1].shape)
        step_int = 0 if is_step0 else 1

        if (not is_step0) and (not dec_has_hooks) and self._dec_top_fn is not None and len(taps_t) == 2:
            _f16, f8, occ_logits = self._dec_top_fn(taps_t[0], taps_t[1], occ_stats_t)
        else:
            proj_maps = [proj(t).permute(0, 1, 4, 2, 3).reshape(B, dec.dec_dim, Hp, Wp) for proj, t in zip(dec.tap_projs, taps_t)]
            f16 = dec.tap_fuse(torch.cat(proj_maps, dim=1))
            f8 = dec.up16_8(f16)
            f16_occ = f16.detach() if dec.occ_detach_trunk else f16
            gap = f16_occ.mean(dim=(-2, -1))
            gmp = f16_occ.flatten(-2).max(dim=-1).values
            if dec.occ_stats_dim > 0:
                occ_in = torch.cat([gap, gmp, occ_stats_t.reshape(B, dec.occ_stats_dim).to(dtype=gap.dtype)], dim=-1)
            else:
                occ_in = torch.cat([gap, gmp], dim=-1)
            occ_logits = dec.occ_head(occ_in).view(B, 1, 1)

        if dec.s8_anchor_corr is not None:
            if is_step0 and self.dec_state.s8_phi0 is not None and self.dec_state.s8_m0 is not None:
                s8_phi_bak, s8_m0_bak = self.dec_state.s8_phi0, self.dec_state.s8_m0
                f8 = self._s8_anchor_corr_step_owned(dec.s8_anchor_corr, f8, f_s4_t, prompt_mask, u_flow_s16_t, self.dec_state, step_idx=0)
                if (
                    self.dec_state.s8_phi0 is not None
                    and self.dec_state.s8_m0 is not None
                    and s8_phi_bak.shape == self.dec_state.s8_phi0.shape
                    and s8_phi_bak.device == self.dec_state.s8_phi0.device
                    and s8_phi_bak.dtype == self.dec_state.s8_phi0.dtype
                    and s8_m0_bak.shape == self.dec_state.s8_m0.shape
                    and s8_m0_bak.device == self.dec_state.s8_m0.device
                    and s8_m0_bak.dtype == self.dec_state.s8_m0.dtype
                ):
                    with torch.inference_mode(False), torch.no_grad():
                        s8_phi_bak.copy_(self.dec_state.s8_phi0)
                        s8_m0_bak.copy_(self.dec_state.s8_m0)
                    self.dec_state.s8_phi0 = s8_phi_bak
                    self.dec_state.s8_m0 = s8_m0_bak
            else:
                f8 = self._s8_anchor_corr_step_owned(dec.s8_anchor_corr, f8, f_s4_t, prompt_mask, u_flow_s16_t, self.dec_state, step_idx=step_int)
                if is_step0:
                    with torch.inference_mode(False), torch.no_grad():
                        if self.dec_state.s8_phi0 is not None:
                            self.dec_state.s8_phi0 = self.dec_state.s8_phi0.detach().clone()
                        if self.dec_state.s8_m0 is not None:
                            self.dec_state.s8_m0 = self.dec_state.s8_m0.detach().clone()

        f_s4_eff = f_s4_t
        if dec.s4_prompt_skip is not None:
            # The native helper writes prototypes into its argument. Stage
            # those writes until validated, preserving captured addresses.
            state = _DecoderState() if is_step0 else self.dec_state
            f_s4_eff = _dual_path_s4_step(dec.s4_prompt_skip, f_s4_eff, prompt_mask, state, step_idx=step_int)
            if is_step0:
                _require_finite_prompt("S4 prototypes", state.fg_proto_s4, state.bg_proto_s4)
                with torch.inference_mode(False), torch.no_grad():
                    for key in ("fg_proto_s4", "bg_proto_s4"):
                        value = getattr(state, key)
                        buf = getattr(self.dec_state, key)
                        if (buf is not None and buf.shape == value.shape and buf.device == value.device
                                and buf.dtype == value.dtype):
                            buf.copy_(value)
                        else:
                            setattr(self.dec_state, key, value.clone())

        if getattr(dec, "devos_skip", None) is not None:
            f_s4_eff = dec.devos_skip(f8, None, f_s4_eff)
        f4 = dec.fuse_s4[1](dec.fuse_s4[0](f8, f_s4_eff))

        ic2_finite = None
        if dec.iter_corr is not None:
            f4, ic2_finite = self._iter_corr_2pass_step(
                dec.iter_corr, f4, prompt_mask, occ_logits, is_step0=is_step0, dt=dt, pending=pending)

        if (not is_step0) and (not dec_has_hooks) and self._dec_bot_fn is not None:
            logits_full = self._dec_bot_fn(f4, f_s2_t, frame_rgb_t)
        else:
            f2 = dec.fuse_s2[0](f4, f_s2_t)
            for i in range(1, len(dec.fuse_s2)):
                f2 = dec.fuse_s2[i](f2)
            if isinstance(dec.s2_convex_up, SobelBoundaryConvexUpsample2x):
                logits_full = dec.s2_convex_up(f2, out_hw, frames_rgb=frame_rgb_t)
            elif dec.s2_convex_up is not None:
                logits_full = dec.s2_convex_up(f2, out_hw)
            else:
                logits_full = F.interpolate(dec.mask_head(f2), size=out_hw, mode="bilinear", align_corners=False)

        return {
            "mask_logits": logits_full.view(B, 1, 1, out_hw[0], out_hw[1]),
            "occ_logits": occ_logits.view(B, 1, 1),
        }, ic2_finite

    def _run_tick_body(
        self,
        frame_5d: torch.Tensor,
        prompt_mask: torch.Tensor | None,
        is_step0: bool,
        dt: torch.dtype,
        cached_rgb_stem: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        m = self.model
        B, _one, C_rgb, H, W = (int(s) for s in frame_5d.shape)
        x_rgb = frame_5d.reshape(B, C_rgb, H, W)
        assert self.step_t is not None

        if is_step0:
            assert prompt_mask is not None
            if cached_rgb_stem is None:
                f_s2, f_s4 = m.stem(frame_5d, prompt_mask)
                x = m.patch_embed(frame_5d, prompt_mask)
            else:
                # The prompt is object-specific, including its correlation map.
                f_s2, f4_rgb, x_raw, _ = cached_rgb_stem
                f_s4 = m.stem.add_prompt_to_f4(f4_rgb.unsqueeze(1), prompt_mask)
                x = m.patch_embed.add_prompt_to_tokens(x_raw, prompt_mask)
            Hp, Wp = int(x.shape[2]), int(x.shape[3])
            phi_map = m.corr_enc(f_s4)
            if phi_map.shape[-2:] != (Hp, Wp):
                phi_map = F.interpolate(phi_map, size=(Hp, Wp), mode="bilinear", align_corners=False)
            phi_in = phi_map.view(B, 1, -1, Hp, Wp).permute(0, 1, 3, 4, 2).contiguous()
            if frame_5d.is_cuda and hasattr(_ck_mod, "l2_normalize_last_fast"):
                phi_in_n = _ck_mod.l2_normalize_last_fast(phi_in, dt)
            else:
                phi_in_n = F.normalize(phi_in.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=dt)
        else:
            self._ensure_compiled_helpers(frame_5d.device, dt)
            if cached_rgb_stem is None:
                f_s2, f_s4, x, phi_in_n = self._stem_prop_fn(x_rgb)
            else:
                f_s2, f_s4, x_raw, phi_in_n = cached_rgb_stem
                x = x_raw + m.patch_embed.prop_frame_emb.to(dtype=x_raw.dtype)
            phi_in_n = phi_in_n.to(dtype=dt)
            Hp, Wp = int(x.shape[2]), int(x.shape[3])

        N = Hp * Wp
        C_dim = int(x.shape[4])
        if is_step0:
            assert prompt_mask is not None
            p0_in = phi_in_n.reshape(B, 1, N, int(phi_in_n.shape[-1])).detach()
            m0_in = _dual_area_max_prompt(prompt_mask, Hp, Wp).flatten(2).transpose(1, 2).to(dtype=dt).detach()
            _require_finite_prompt("input correlation", phi_in, p0_in, m0_in, x)
            if (
                self.phi0_in is not None
                and self.m0_2ch_in is not None
                and self.phi_prev_in is not None
                and self.phi0_in.shape == p0_in.shape
                and self.m0_2ch_in.shape == m0_in.shape
                and self.phi_prev_in.shape == phi_in_n.shape
                and self.phi0_in.device == p0_in.device
                and self.phi0_in.dtype == dt
            ):
                self.phi0_in.copy_(p0_in)
                self.m0_2ch_in.copy_(m0_in)
                self.phi_prev_in.copy_(phi_in_n.detach())
            else:
                with torch.inference_mode(False), torch.no_grad():
                    self.phi0_in = p0_in.clone()
                    self.m0_2ch_in = m0_in.clone()
                    self.phi_prev_in = phi_in_n.detach().clone()

        assert self.phi0_in is not None and self.m0_2ch_in is not None and self.phi_prev_in is not None
        cv_in = self._anchor_cv_step(m.anchor_cv_in, phi_in_n, self.phi0_in, self.m0_2ch_in, dt)
        e_adj_in, adj_aux_in = self._adj_corr_step(m.adj_corr_in, self.phi_prev_in, phi_in_n, dt)
        if not is_step0:
            self.phi_prev_in.copy_(phi_in_n.nan_to_num(nan=0., posinf=0., neginf=0.))

        corr_cat = torch.cat([cv_in["dense"], e_adj_in, adj_aux_in], dim=-1)
        corr_n = self._norm(m.corr_in_norm, corr_cat, dt)
        gamma_in = torch.tanh(m.gamma_in.to(dtype=dt)) if hasattr(m, "gamma_in") else 1.0
        x_cur = x.to(dtype=dt) + gamma_in * self._lin(corr_n.reshape(B * N, -1), m.corr_to_trunk, dt).view(B, 1, Hp, Wp, C_dim)

        u_flow_s16 = cv_in["u_flow"]
        occ_stats_in = cv_in["occ_stats"]
        occ_stats_mid: torch.Tensor | None = None
        mid_occ_logit: torch.Tensor | None = None
        mf_finite = None
        v0_t: torch.Tensor | None = None
        taps: list[torch.Tensor] = []
        tap_set = set(m.tap_indices)
        n_blocks = len(m.blocks)

        staging = {}
        for b_idx, blk in enumerate(m.blocks):
            orig = getattr(blk, "_orig_mod", blk)
            kind = getattr(orig, "kind", "H")
            need_v0 = bool(m.use_value_resid and (b_idx == m.first_a_idx))
            if kind == "H":
                x_cur = self._hyena_step(b_idx, orig, x_cur, dt)
            elif kind == "G":
                x_cur = self._gdn2_step(
                    b_idx, orig, x_cur, is_step0=is_step0, dt=dt,
                    occ_logit=mid_occ_logit if bool(getattr(orig, "_gdn2_accepts_occ_freeze", False)) else None,
                )
            elif kind == "A":
                use_v0 = bool(orig.use_value_resid and v0_t is not None)
                x_cur, v_cap = self._fa3d_step(
                    b_idx, orig, x_cur, v0_bhld=(v0_t if use_v0 else None), need_v0=need_v0, is_step0=is_step0, dt=dt, staging=staging
                )
                if need_v0 and v_cap is not None:
                    v0_t = v_cap
            else:
                raise ValueError(f"Unsupported block kind {kind!r}")

            if b_idx == m.mid_requery_idx and getattr(m, "mid_corr_block", None) is not None:
                mid_out = self._mid_trunk_step(m.mid_corr_block, x_cur, prompt_mask, occ_stats_in, is_step0=is_step0, dt=dt)
                x_cur = x_cur + mid_out["delta_x"]
                u_flow_s16 = mid_out["u_flow"]
                occ_stats_mid = mid_out["occ_stats"]
                mid_occ_logit = mid_out["mid_occ_logit"]
                mf_finite = mid_out["mf_finite"]

            if b_idx in tap_set:
                taps.append(self._norm(m.norm_f, x_cur, dt) if b_idx == n_blocks - 1 else x_cur)

        qm = getattr(m, "qm_refiner", None) if self.cfg.use_qm else None
        qm_coarse: torch.Tensor | None = None
        if isinstance(qm, nn.Module):
            loop_k = int(self.cfg.qm_loop_k) if self.cfg.qm_loop_k is not None else int(getattr(qm, "active_loop_k", 2))
            if is_step0:
                assert prompt_mask is not None
                qm_res = _inference_qm(qm)(taps[-1], prompt_mask, online_state=None, loop_k=loop_k)
                taps[-1] = qm_res[0].to(dtype=dt)
                qm_coarse = qm_res[1]
                q_init = qm_res[2].detach()
                # Reset has no previous carry to fall back to. Clear just the
                # affected object, checking the seed storage precision too.
                finite = _finite_rows(q_init)
                if self.cfg.qm_prompt_alpha and q_init.dtype != dt:
                    finite = finite & _finite_rows(q_init.to(dt))
                q_init = torch.where(finite[:, None, None], q_init, 0.)
                if self.qm_state is not None and self.qm_state.shape == q_init.shape and self.qm_state.device == q_init.device and self.qm_state.dtype == q_init.dtype:
                    self.qm_state.copy_(q_init)
                else:
                    with torch.inference_mode(False), torch.no_grad():
                        self.qm_state = q_init.clone()
                if self.cfg.qm_prompt_alpha:
                    if self.qm_seed is None or self.qm_seed.shape != q_init.shape or self.qm_seed.device != q_init.device:
                        self.qm_seed = torch.empty_like(q_init, dtype=dt)
                    self.qm_seed.copy_(q_init)
            else:
                assert self.qm_state is not None
                if _has_module_hooks(qm):
                    z_pm = torch.zeros((B, 1, H, W), device=frame_5d.device, dtype=torch.float32)
                    qm_res = _inference_qm(qm)(taps[-1], z_pm, online_state=self.qm_state, loop_k=loop_k)
                    ref_top, qm_coarse, q_next = qm_res[0], qm_res[1], qm_res[2]
                else:
                    self._ensure_compiled_helpers(frame_5d.device, dt)
                    ref_top, qm_coarse, q_next = self._qm_carry_fn(taps[-1], self.qm_state)
                taps[-1] = ref_top.to(dtype=dt)


        occ_stats = torch.cat([occ_stats_in, occ_stats_mid], dim=-1) if occ_stats_mid is not None else occ_stats_in
        pending = []
        out_d, ic2_finite = self._decoder_step(
            taps, f_s2, f_s4, (H, W), prompt_mask, frame_5d, u_flow_s16, occ_stats,
            is_step0=is_step0, dt=dt, pending=pending
        )
        if qm_coarse is not None:
            out_d["qm_coarse_logits"] = qm_coarse

        rescue = None
        if not is_step0:
            admissible = _finite_rows(out_d["mask_logits"]) & _finite_rows(out_d["occ_logits"])
            if mf_finite is not None:
                admissible = admissible & mf_finite
            if ic2_finite is not None:
                admissible = admissible & ic2_finite
            if self.cfg.area_rescue and self.cfg.quality_mode == "occ_fg_conf":
                rescue = self._rescue_streak, self._rescue_prev_area, admissible
        q_t = g28b2_frame_quality(
            out_d["mask_logits"],
            out_d.get("occ_logits"),
            mode=self.cfg.quality_mode,
            prompt_area=self._prompt_area_t,
            _rescue=rescue,
        )
        if is_step0:
            q_t = torch.ones_like(q_t)
            if self.cfg.mf_delayed_rel:
                if self.mf_reliability is None or self.mf_reliability.shape != q_t.shape or self.mf_reliability.device != q_t.device:
                    self.mf_reliability = torch.ones_like(q_t)
                else:
                    self.mf_reliability.fill_(1.)
        else:
            if self.cfg.mf_delayed_rel or self.cfg.anchor_warp_min_dice:
                anchor = cv_in["p_warp"][..., 0].float().reshape(B, -1)
                pred = F.interpolate(out_d["mask_logits"].reshape(B, 1, H, W).float().sigmoid(),
                                     size=(Hp, Wp), mode="area").flatten(1)
                agreement = 2 * (anchor * pred).sum(1) / (anchor + pred).sum(1).clamp_min(1e-6)
            commit_ok = admissible
            if self.cfg.anchor_warp_min_dice:
                # Even an empty anchor can veto. Keep this separate from numeric
                # validity and rescue streaks. FIFO and threshold zero accept q=0.
                self._last_anchor_dice.copy_(agreement.nan_to_num(nan=0., posinf=0., neginf=0.))
                commit_ok = admissible & (self._last_anchor_dice >= self.cfg.anchor_warp_min_dice)
            for buf, value in pending:
                valid = commit_ok.view(B, *([1] * (buf.ndim - 1)))
                torch.where(valid, value, buf, out=buf)
            # Both optional visibility consumers see the post-rescue, vetoed
            # score. Ungated QM carry and the independent seed blend are unchanged.
            q_t = torch.where(commit_ok, q_t, 0.)
            q_occ = q_t
            if (self.cfg.qm_vis_gate or self.cfg.mf_delayed_rel) and self.cfg.quality_mode != "occ_fg_conf":
                q_occ = g28b2_frame_quality(out_d["mask_logits"], out_d["occ_logits"],
                                             mode="occ_fg_conf", prompt_area=self._prompt_area_t)
                if self.cfg.anchor_warp_min_dice:
                    q_occ = torch.where(commit_ok, q_occ, 0.)
            if isinstance(qm, nn.Module):
                carry = q_next.detach()
                carry_finite = (_finite_rows(carry) & admissible)[:, None, None]
                # Zero visibility cannot mask a NaN in lerp. Substitute the
                # previous state before interpolation and guard the seed blend.
                carry = torch.where(carry_finite, carry, self.qm_state)
                if self.cfg.qm_vis_gate:
                    occ = out_d["occ_logits"].float().reshape(B, 1, 1)
                    vis = (occ.sigmoid() * q_occ[:, None, None]).nan_to_num().clamp(0, 1)
                    carry = torch.lerp(self.qm_state.float(), carry.float(), vis)
                if self.cfg.qm_prompt_alpha:
                    alpha = (self.step_t > 15).float() * self.cfg.qm_prompt_alpha
                    carry = torch.lerp(carry.float(), self.qm_seed.float(), alpha)
                carry = carry.to(self.qm_state.dtype)
                carry_finite = carry_finite & _finite_rows(carry)[:, None, None]
                torch.where(carry_finite, carry, self.qm_state, out=self.qm_state)
            if self.cfg.mf_delayed_rel:
                # Only the following tick can read this score.
                self.mf_reliability.copy_(torch.where(admissible, q_occ * agreement, 0.).nan_to_num().clamp(0, 1))
                st = self.mf_state
                torch.where(st.step_bank == self.step_t, self.mf_reliability[:, None], st.conf_bank, out=st.conf_bank)
        banks = list(self.kv_banks.values())
        if (not is_step0) and banks:
            plan = banks[0].plan_commit(
                q_t,
                self.step_t,
                policy=self.cfg.kv_policy,
                protect_recent=self.cfg.protect_recent,
                min_gap=int(self.cfg.mem_min_gap),
                num_key=int(self.cfg.num_key),
                min_commit_qual=self.cfg.min_commit_qual,
                zero_copy=self.cfg.zero_copy_kv,
                admissible=commit_ok,
            )
            if self.cfg.ic2_slot_aligned and not plan.get("noop"):
                ds = self.dec_state
                obs = torch.cat((ds.ic2_fg_dyn_num, ds.ic2_fg_dyn_den, ds.ic2_bg_dyn_num, ds.ic2_bg_dyn_den), 1)
                slots = self.ic2_slots
                kept = slots.gather(1, plan["keep"][:, :, None].expand(-1, -1, slots.size(2)))
                torch.where(plan["accept"][:, :, None], torch.cat((kept, obs[:, None]), 1), slots, out=slots)
            for bank in banks:
                bank.apply_commit_inplace(plan)

        if self._last_q is not None and self._last_q.shape == q_t.shape and self._last_q.device == q_t.device:
            self._last_q.copy_(q_t)
        else:
            with torch.inference_mode(False), torch.no_grad():
                self._last_q = q_t.clone()
        out_d["q_score"] = self._last_q

        # Advance device step counter IN-PLACE inside the tick so CUDAGraph replay increments `step_t` on GPU (`0` host fill_!)
        self.step_t.add_(1)
        return out_d

    def _anchor_ptr_sig(self) -> tuple[int, ...]:
        """Collect `data_ptr()`s of persistent anchor/state tensors referenced by a captured steady-state CUDAGraph."""
        ptrs: list[int] = []

        def _p(t: Any) -> None:
            ptrs.append(int(t.data_ptr()) if isinstance(t, torch.Tensor) else 0)

        for t_root in (
            self.step_t,
            self._prompt_area_t,
            self._last_q,
            self._rescue_streak, self._rescue_prev_area, self._last_anchor_dice,
            self.phi0_in,
            self.m0_2ch_in,
            self.phi_prev_in,
            self.phi0_mid,
            self.m0_2ch_mid,
            self.phi_prev_mid,
            self.qm_state, self.qm_seed, self.ic2_slots, self.mf_reliability,
        ):
            _p(t_root)
        for _i, hs in sorted(self.hyena_states.items()):
            _p(hs.hist_ring)
            _p(hs.h_ring_blc)
        for _i, sb in sorted(self.gdn2_states.items()):
            _p(sb)
        for _i, b in sorted(self.kv_banks.items()):
            for bt in (b.buf_k, b.buf_v, b.phys, b.step, b.valid, b.qual, b.prompt_step):
                _p(bt)
        if self.mf_state is not None:
            for mt in (self.mf_state.k_bank, self.mf_state.m_bank, self.mf_state.conf_bank, self.mf_state.step_bank):
                _p(mt)
        if self.motion_state is not None:
            for f_i in dataclasses.fields(self.motion_state):
                _p(getattr(self.motion_state, f_i.name))
        ds = self.dec_state
        for attr in (
            "s8_phi0",
            "s8_m0",
            "fg_proto_s4",
            "bg_proto_s4",
            "ic2_m0_s4",
            "ic2_e_fg0",
            "ic2_e_bg0",
            "ic2_has_fg0",
            "ic2_has_bg0",
            "ic2_fg_dyn_num",
            "ic2_fg_dyn_den",
            "ic2_bg_dyn_num",
            "ic2_bg_dyn_den",
            "ic2_phi_prev",
            "ic2_p1_prev_s8",
        ):
            _p(getattr(ds, attr, None))
        return tuple(ptrs)

    def _snapshot_mutable_state(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        snaps: list[tuple[torch.Tensor, torch.Tensor]] = []
        seen: set[int] = set()

        def _rec(t: Any) -> None:
            if isinstance(t, torch.Tensor) and id(t) not in seen:
                seen.add(id(t))
                snaps.append((t, t.clone()))

        _rec(self.step_t)
        _rec(self._last_q)
        _rec(self._rescue_streak)
        _rec(self._rescue_prev_area)
        _rec(self._last_anchor_dice)
        _rec(self.phi_prev_in)
        _rec(self.phi_prev_mid)
        _rec(self.qm_state)
        _rec(self.qm_seed)
        _rec(self.ic2_slots)
        _rec(self.mf_reliability)
        for hs in self.hyena_states.values():
            _rec(hs.hist_ring)
            _rec(hs.h_ring_blc)
        for sb in self.gdn2_states.values():
            _rec(sb)
        for bank in self.kv_banks.values():
            _rec(bank.buf_k)
            _rec(bank.buf_v)
            _rec(bank.phys)
            _rec(bank.step)
            _rec(bank.valid)
            _rec(bank.qual)
            _rec(bank.prompt_step)
        if self.mf_state is not None:
            _rec(self.mf_state.k_bank)
            _rec(self.mf_state.m_bank)
            _rec(self.mf_state.conf_bank)
            _rec(self.mf_state.step_bank)
            _rec(self.mf_state.best_conf)
            _rec(self.mf_state.best_score)
        if self.motion_state is not None:
            for f_info in dataclasses.fields(self.motion_state):
                _rec(getattr(self.motion_state, f_info.name))
        ds = self.dec_state
        for attr in ("ic2_fg_dyn_num", "ic2_fg_dyn_den", "ic2_bg_dyn_num", "ic2_bg_dyn_den", "ic2_phi_prev", "ic2_p1_prev_s8"):
            _rec(getattr(ds, attr, None))
        return snaps

    @staticmethod
    def _clean_rgb(frame: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        # Eager ticks and initial capture need a private, contiguous input.
        rgb = torch.empty(frame.shape, device=frame.device, dtype=dt)
        return rgb.copy_(frame).nan_to_num_(nan=0., posinf=0., neginf=0.)

    def _capture_steady_cudagraph(self, frame_5d: torch.Tensor, dt: torch.dtype, cg_key: tuple[Any, ...]) -> None:
        dev = frame_5d.device
        with torch.cuda.device(dev):
            if self._cg_stream is None or self._cg_stream.device != dev:
                self._cg_stream = torch.cuda.Stream(device=dev)
            gs = self._cg_stream

            # Snapshot all mutable state tensors so warmup + capture leaves state untouched before actual replay!
            snaps = self._snapshot_mutable_state()
            n_val_bak = {k: b.n_valid for k, b in self.kv_banks.items()}
            with torch.inference_mode(False), torch.no_grad():
                static_in = self._clean_rgb(frame_5d, dt)

            cur_s = torch.cuda.current_stream(dev)
            gs.wait_stream(cur_s)
            with torch.cuda.stream(gs):
                # 2 warmup runs compile Inductor / cuDNN / cuBLAS workspaces on the capture stream
                for _ in range(2):
                    _ = self._run_tick_body(static_in, None, is_step0=False, dt=dt)
                    for dst, bak in snaps:
                        dst.copy_(bak)
                    for k, nv in n_val_bak.items():
                        self.kv_banks[k].n_valid = nv

            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg, stream=gs):
                cg_out = self._run_tick_body(static_in, None, is_step0=False, dt=dt)
                if self.cfg.gated_kv and self.kv_banks:
                    # Include the per-object admission count in the graph so
                    # borrowed-output replay needs no allocator calls.
                    first = next(iter(self.kv_banks.values()))
                    cg_out["kv_slots_stored"] = 1 + first.valid.sum(dim=1)
            cur_s.wait_stream(gs)

            # Restore pre-capture state so the immediate `cg.replay()` executes THIS tick cleanly!
            for dst, bak in snaps:
                dst.copy_(bak)
            for k, nv in n_val_bak.items():
                self.kv_banks[k].n_valid = nv

            self._cg = cg
            self._cg_key = cg_key
            self._cg_frame_in = static_in
            self._cg_out = cg_out
            _bump_stat("cudagraph_captures")

    @torch.inference_mode()
    def step(
        self,
        frame: torch.Tensor,
        prompt_mask: torch.Tensor | None = None,
        *,
        frame_idx: int | None = None,
        clone_outputs: bool = True,
    ) -> dict[str, Any]:
        """Advance 1 causal video frame in `O(1)` time & memory (`CUDAGraph` replay after warmup).

        `info["kv_slots_stored"]` includes the prompt. With gated writes it
        reports per-object counts as a device tensor [B] (int for CPU B=1).
        Unconditional writes use a shared integer count.

        Note on `clone_outputs`:
            By default (`clone_outputs=True`), returned tensors (`mask_logits`, `occ_logits`, `qm_coarse_logits`,
            `info['q_score']`, `info['mem_steps']`) own fresh buffers safe to retain across subsequent `step()` calls.
            Passing `clone_outputs=False` returns zero-copy views into the engine's static CUDAGraph output buffers,
            which are overwritten on the next `step()` / `reset()` / `close()` call.
        """
        with self._engine_lock:
            if self._closed:
                raise RuntimeError("G28B2SlimB128MStreamEngine.close() was already called")
            if self._needs_reset_after_weight_refresh:
                raise RuntimeError("reset() must be called after refresh_weight_caches_inplace() before stepping")
            _validate_protect_recent(self.cfg.protect_recent, self.cfg.cap_dyn)
            if dataclasses.astuple(self.cfg) != self._frozen_cfg_sig:
                raise RuntimeError("G28B2StreamConfig was mutated after initialization; build a new engine instead")
            if self.model.training:
                raise ValueError("G28B2SlimB128MStreamEngine requires model.eval()")

            if not isinstance(frame, torch.Tensor):
                raise TypeError(f"frame must be a torch.Tensor, got {type(frame)!r}")
            if frame.dtype not in _REAL_FLOAT_DTYPES:
                raise TypeError(f"frame must be a real floating-point Tensor, got {frame.dtype}")
            _check_tensor_storage_bounds(frame, "frame")
            if frame.ndim == 4:
                frame_5d = frame.unsqueeze(1)
            elif frame.ndim == 5 and int(frame.shape[1]) == 1:
                frame_5d = frame
            else:
                raise ValueError(f"Expected 4D [B, 3, H, W] or 5D [B, 1, 3, H, W] RGB frame, got {tuple(frame.shape)}")

            B, _one, C3, H, W = (int(s) for s in frame_5d.shape)
            if B <= 0:
                raise ValueError(f"Batch size B must be >= 1, got B={B}")
            if C3 != 3:
                raise ValueError(f"Expected 3-channel RGB frame [B, 1, 3, H, W] (rejecting 1-ch broadcast), got C={C3}")
            if H < 16 or W < 16 or (H % 16 != 0) or (W % 16 != 0):
                raise ValueError(f"Spatial dims (H={H}, W={W}) must be >= 16 and multiples of patch_size=16")

            dev = _normalize_device(frame_5d.device)
            cur_step_idx = self.step_idx
            if cur_step_idx > 0 and self._bound_device is not None and dev != self._bound_device:
                raise ValueError(
                    f"Frame device changed mid-stream from {self._bound_device} to {dev}; call engine.reset() first!"
                )
            if cur_step_idx == 0:
                self._handle_device_migration_locked(dev)

            with _maybe_cuda_device(dev):
                cur_model_sig = _compute_modules_signature((self.model,))
                if cur_step_idx == 0:
                    self._validate_model_once()
                    inf_changed, pending_snaps = _inf_tensors_changed_and_refresh((self.model,), self._inf_tensor_snaps, commit=False)
                    if (
                        (self._last_model_sig is not None and (inf_changed or cur_model_sig != self._last_model_sig))
                        or (self._synced_epoch >= 0 and self._synced_epoch != self._dirty_epoch)
                    ):
                        self._invalidate_weight_caches()
                    if pending_snaps is not None:
                        self._inf_tensor_snaps.clear()
                        self._inf_tensor_snaps.update(pending_snaps)
                    self._last_model_sig = cur_model_sig
                    self._session_model_sig = cur_model_sig
                    self._synced_epoch = self._dirty_epoch
                    self._session_dirty_epoch = self._dirty_epoch
                else:
                    if cur_model_sig != self._session_model_sig or self._dirty_epoch != self._session_dirty_epoch:
                        self._invalidate_weight_caches()
                        self._last_model_sig = cur_model_sig
                        self._synced_epoch = self._dirty_epoch
                        raise RuntimeError(
                            "Model weights, buffers, or execution policies changed mid-clip (step_idx > 0); "
                            "call engine.reset() before streaming with modified weights or policies"
                        )

                cur_s = self._sync_stream_entry(dev)
                try:
                    param_dt = _first_floating_param_dtype((self.model,), default=torch.float32)
                    ext_ac_en = bool(torch.is_autocast_enabled(dev.type))
                    if ext_ac_en:
                        ac_en = True
                        comp_dt = torch.get_autocast_dtype(dev.type)
                    elif (
                        dev.type == "cuda"
                        and param_dt in (torch.bfloat16, torch.float32)
                        and frame_5d.dtype in (torch.bfloat16, torch.float32)
                    ):
                        ac_en = True
                        comp_dt = torch.bfloat16
                    else:
                        ac_en = False
                        comp_dt = param_dt
                    comp_mode = (ac_en, comp_dt)
                    f_idx = self.frame_idx if frame_idx is None else int(frame_idx)

                    if cur_step_idx == 0:
                        pm_in = prompt_mask if prompt_mask is not None else self._prompt_mask_t0
                        if pm_in is None:
                            raise ValueError(
                                "Frame t=0 requires prompt_mask (either in reset(prompt_mask) or step(frame, prompt_mask))"
                            )
                        new_shape = (B, 1, 3, H, W)
                        if (
                            self._bound_shape is not None
                            and (
                                self._bound_shape != new_shape
                                or self._bound_dtype != frame_5d.dtype
                                or self._bound_comp_dtype != comp_mode
                                or self._bound_device != dev
                            )
                        ):
                            # Shape/dtype/device changed across videos -> fence, drop old graph, & clear ALL geometry buffers!
                            self._drop_cudagraph_locked()
                            self._drop_recurrent_state_buffers()

                        pm_f = self._bind_prompt_mask(pm_in, target_device=dev)
                        if int(pm_f.shape[0]) != B or tuple(int(s) for s in pm_f.shape[-2:]) != (H, W):
                            raise ValueError(
                                f"prompt_mask shape {tuple(pm_f.shape)} incompatible with frame shape {tuple(frame_5d.shape)}"
                            )

                        self._bound_shape = new_shape
                        self._bound_dtype = frame_5d.dtype
                        self._bound_comp_dtype = comp_mode
                        self._bound_device = dev
                        with torch.inference_mode(False), torch.no_grad():
                            if self.step_t is None or self.step_t.device != dev:
                                self.step_t = torch.zeros((1,), device=dev, dtype=torch.int64)
                            else:
                                self.step_t.zero_()
                            # A rejected prompt must not turn the next query into a new t=0.
                            self._prompt_mask_t0 = None
                            with torch.amp.autocast(device_type=dev.type, dtype=comp_dt, enabled=ac_en):
                                raw_out = self._run_tick_body(
                                    self._clean_rgb(frame_5d, comp_dt),
                                    pm_f,
                                    is_step0=True,
                                    dt=comp_dt,
                                )
                            self._prompt_mask_t0 = pm_f
                        self._synced_epoch = self._dirty_epoch
                        self._session_dirty_epoch = self._dirty_epoch
                        used_cg = False
                    else:
                        if prompt_mask is not None:
                            raise ValueError("Mid-stream prompt_mask at step_idx > 0 requires calling engine.reset(prompt_mask) first")
                        if (
                            self._bound_shape != (B, 1, 3, H, W)
                            or self._bound_dtype != frame_5d.dtype
                            or self._bound_comp_dtype != comp_mode
                            or self._bound_device != dev
                        ):
                            raise ValueError(
                                f"Frame shape/dtype/device changed mid-stream from "
                                f"{(self._bound_shape, self._bound_dtype, self._bound_comp_dtype, self._bound_device)} to "
                                f"{((B, 1, 3, H, W), frame_5d.dtype, comp_mode, dev)}; call engine.reset() first!"
                            )

                        min_steady_tick = max(self.cfg.eff_graph_warmup, int(self.cfg.k_mem) - 1)
                        banks_full_and_cg_ready = all(
                            b.buf_k is not None and b.n_valid == b.cap_dyn and b.can_triton_commit()
                            for b in self.kv_banks.values()
                        )
                        can_use_cg = bool(
                            self.cfg.cuda_graph
                            and dev.type == "cuda"
                            and cur_step_idx >= min_steady_tick
                            and banks_full_and_cg_ready
                            and (not torch.cuda.is_current_stream_capturing())
                            and (not _model_has_any_hooks(self.model))
                        )
                        if can_use_cg:
                            cg_key = (
                                self._bound_shape,
                                comp_mode,
                                dev,
                                self._frozen_cfg_sig,
                                self._synced_epoch,
                                cur_model_sig,
                                ext_ac_en,
                                torch.get_autocast_dtype("cuda"),
                                self._anchor_ptr_sig(),
                            )
                            if self._cg is None or self._cg_key != cg_key:
                                with torch.amp.autocast(device_type="cuda", dtype=comp_dt, enabled=ac_en):
                                    self._capture_steady_cudagraph(frame_5d, comp_dt, cg_key)
                            assert self._cg is not None and self._cg_frame_in is not None and self._cg_out is not None
                            self._cg_frame_in.copy_(frame_5d).nan_to_num_(nan=0., posinf=0., neginf=0.)
                            self._cg.replay()
                            _bump_stat("cudagraph_replays")
                            raw_out = self._cg_out
                            used_cg = True
                        else:
                            with torch.amp.autocast(device_type=dev.type, dtype=comp_dt, enabled=ac_en):
                                raw_out = self._run_tick_body(
                                    self._clean_rgb(frame_5d, comp_dt), None, is_step0=False, dt=comp_dt
                                )
                            used_cg = False

                    self.step_idx = cur_step_idx + 1
                    self.frame_idx = f_idx + 1
                    first_bank = self.kv_banks.get(getattr(self.model, "first_a_idx", 2))
                    kv_stored = 0
                    if first_bank is not None and first_bank.has_t0:
                        kv_stored = 1 + first_bank.n_valid
                        # Conditional admission can differ across objects even
                        # after capture. Keep counts on device to avoid a fence.
                        if used_cg and self.cfg.gated_kv:
                            counts = raw_out["kv_slots_stored"]
                            kv_stored = counts.clone() if clone_outputs else counts
                        elif self.cfg.gated_kv:
                            counts = (1 + first_bank.valid.sum(dim=1) if first_bank.valid is not None
                                      else torch.ones(B, dtype=torch.long, device=dev))
                            kv_stored = int(counts[0]) if B == 1 and dev.type == "cpu" else counts

                    res: dict[str, Any] = {}
                    for k in ("mask_logits", "occ_logits", "qm_coarse_logits"):
                        v = raw_out.get(k)
                        if isinstance(v, torch.Tensor):
                            res[k] = v.clone() if clone_outputs else v
                    q_out = raw_out["q_score"]
                    res["info"] = {
                        "step_idx": int(cur_step_idx),
                        "frame_idx": int(f_idx),
                        "q_score": q_out.clone() if clone_outputs else q_out,
                        "kv_slots_stored": kv_stored,
                        "mem_steps": (
                            (first_bank.step.clone() if clone_outputs else first_bank.step)
                            if (first_bank is not None and first_bank.step is not None and first_bank.n_valid > 0)
                            else None
                        ),
                        "window_len": min(int(self.cfg.k_mem), cur_step_idx + 1),
                        "cuda_graph": bool(used_cg),
                    }
                    return res
                finally:
                    self._sync_stream_exit(cur_s, dev)

    @torch.inference_mode()
    def run_clip(self, frames: torch.Tensor, prompt_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        with self._engine_lock:
            if not isinstance(frames, torch.Tensor) or frames.ndim != 5 or int(frames.shape[1]) < 1:
                raise ValueError(
                    f"frames must be a 5D Tensor [B, T>=1, 3, H, W], got {type(frames)!r} {getattr(frames, 'shape', None)}"
                )
            _check_tensor_storage_bounds(frames, "frames")
            T = int(frames.shape[1])
            out0 = self.reset(frames[:, 0], prompt_mask, prompt_frame_idx=0)
            assert isinstance(out0, dict)
            outs = [out0]
            for t in range(1, T):
                outs.append(self.step(frames[:, t], frame_idx=t))
            res: dict[str, torch.Tensor] = {
                "mask_logits": torch.cat([o["mask_logits"] for o in outs], dim=1),
                "occ_logits": torch.cat([o["occ_logits"] for o in outs], dim=1),
                "q_score": torch.stack([o["info"]["q_score"] for o in outs], dim=1),
            }
            if all("qm_coarse_logits" in o for o in outs):
                res["qm_coarse_logits"] = torch.cat([o["qm_coarse_logits"] for o in outs], dim=1)
            return res

    def state_breakdown(self) -> dict[str, int]:
        with self._engine_lock:
            def _nb(obj: Any, seen: set[int]) -> int:
                if isinstance(obj, torch.Tensor):
                    if id(obj) in seen:
                        return 0
                    seen.add(id(obj))
                    return int(obj.numel() * obj.element_size())
                if isinstance(obj, dict):
                    return sum(_nb(v, seen) for v in obj.values())
                if isinstance(obj, (list, tuple)):
                    return sum(_nb(v, seen) for v in obj)
                if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
                    return sum(_nb(getattr(obj, f.name), seen) for f in dataclasses.fields(obj))
                return 0

            s: set[int] = set()
            b_hy = sum(_nb((v.hist_ring, v.h_ring_blc), s) for v in self.hyena_states.values())
            b_gd = _nb(self.gdn2_states, s)
            b_kv = sum(_nb((b.buf_k, b.buf_v, b.phys, b.step, b.valid, b.qual, b.prompt_step), s) for b in self.kv_banks.values())
            b_mf = _nb((self.mf_state.k_bank, self.mf_state.m_bank, self.mf_state.conf_bank, self.mf_state.step_bank), s) if self.mf_state is not None else 0
            b_mf += _nb(self.mf_reliability, s)
            b_qm = _nb((self.qm_state, self.qm_seed, self._prompt_area_t, self._last_q, self.step_t,
                        self._rescue_streak, self._rescue_prev_area, self._last_anchor_dice), s)
            b_dec = _nb((self.dec_state, self.ic2_slots), s) + _nb((self.phi0_in, self.m0_2ch_in, self.phi_prev_in, self.phi0_mid, self.m0_2ch_mid, self.phi_prev_mid, self.motion_state), s)
            return {
                "hyena": b_hy,
                "gdn2": b_gd,
                "fa3d_kv": b_kv,
                "mf_bank": b_mf,
                "qm": b_qm,
                "decoder_corr": b_dec,
                "total_bytes": b_hy + b_gd + b_kv + b_mf + b_qm + b_dec,
            }


class G28B2FastPhase7Streamer(G28B2SlimB128MStreamEngine):
    """Drop-in alias matching `Phase7OnlineStreamer(model, cfg)` / `G17FastPhase7Streamer(model, cfg)`."""

    def __init__(self, model: nn.Module, cfg: G28B2StreamConfig | Any | None = None) -> None:
        has_qm = isinstance(getattr(model, "qm_refiner", None), nn.Module)
        if cfg is None:
            eff = G28B2StreamConfig(prefix_mode=("off" if has_qm else "reject"))
        elif isinstance(cfg, G28B2StreamConfig) and cfg.prefix_mode == "reject" and has_qm:
            eff = dataclasses.replace(cfg, prefix_mode="off")
        else:
            eff = cfg
        super().__init__(model, eff)


# =============================================================================
# 5. Part 2 — Static CUDA-Graph Contract for `hyena_attn_128m` (`temporal_mem_attn.py` & `mem_policy.py`)
#    Satisfies ALL 10 Walnut `seq=36` Astra-6.3 T3 Audit Catches with ZERO Edits to `hyena_attn_128m/`!
# =============================================================================

_HY128_MODULES_CACHE: dict[str, Any] | None = None


def load_hyena128m_propagator_modules() -> dict[str, Any]:
    """Import `hyena_attn_128m/src/models/{mem_policy,temporal_mem_attn,components,base_vos,sdpa_utils}` read-only
    without executing `src/models/__init__.py` (avoids `nvSubquadratic` optional-backbone dependency!)."""
    global _HY128_MODULES_CACHE
    with _LOCK:
        if _HY128_MODULES_CACHE is not None:
            return _HY128_MODULES_CACHE
        hy_src = _REPO / "hyena_attn_128m" / "src"
        if not (hy_src / "models" / "temporal_mem_attn.py").exists():
            raise FileNotFoundError(f"Expected read-only hyena_attn_128m at {hy_src / 'models'}")
        pkg_root = "_g28b2_hy128_src"
        pkg_models = "_g28b2_hy128_src.models"
        if pkg_root not in sys.modules:
            m_root = types.ModuleType(pkg_root)
            m_root.__path__ = [str(hy_src)]
            sys.modules[pkg_root] = m_root
        if pkg_models not in sys.modules:
            m_mod = types.ModuleType(pkg_models)
            m_mod.__path__ = [str(hy_src / "models")]
            sys.modules[pkg_models] = m_mod
        mp = importlib.import_module(f"{pkg_models}.mem_policy")
        tma = importlib.import_module(f"{pkg_models}.temporal_mem_attn")
        comp = importlib.import_module(f"{pkg_models}.components")
        bvos = importlib.import_module(f"{pkg_models}.base_vos")
        sdpa_u = importlib.import_module(f"{pkg_models}.sdpa_utils")
        _HY128_MODULES_CACHE = {
            "mem_policy": mp,
            "temporal_mem_attn": tma,
            "components": comp,
            "base_vos": bvos,
            "sdpa_utils": sdpa_u,
        }
        return _HY128_MODULES_CACHE


def ensure_dummy_valid_sink(slot_valid: torch.Tensor) -> torch.Tensor:
    """Guarantee every attention row has >= 1 valid key slot (`slot 0` dummy sink when `~any_valid`, `0` SDPA NaNs!).

    Closes Astra-6.3 T3 empty-attention-row catch across multi-object `K`-slot memory & pointer cross-attention
    before unseen objects receive their first prompt (`has_seen[b, k] == False` & `fifo_valid[b, k, :] == False`).
    """
    if not isinstance(slot_valid, torch.Tensor):
        raise TypeError(f"slot_valid must be a torch.Tensor, got {type(slot_valid)!r}")
    if slot_valid.is_complex() or slot_valid.ndim < 1:
        raise ValueError(f"slot_valid must be a real/bool >=1D Tensor, got {slot_valid.dtype} {tuple(slot_valid.shape)}")
    _check_tensor_storage_bounds(slot_valid, "slot_valid")
    sv = _materialize_clean(slot_valid)
    if sv.dtype != torch.bool:
        sv = sv.to(dtype=torch.bool)
    if int(sv.shape[-1]) == 0:
        raise ValueError("slot_valid must have >= 1 key slot along the last dimension")
    any_valid = sv.any(dim=-1, keepdim=True)
    slot0_safe = sv[..., :1] | (~any_valid)
    if int(sv.shape[-1]) == 1:
        return slot0_safe
    return torch.cat([slot0_safe, sv[..., 1:]], dim=-1)


def compute_eval_mem_evict_idx_static(
    *,
    policy: str,
    fifo_valid: torch.Tensor,           # [B, K, M] bool
    fifo_step: torch.Tensor,            # [B, K, M] int64/int32
    prompt_step: torch.Tensor,          # [B, K] int64/int32
    cur_step_t: torch.Tensor,           # [1] or [B, K] device int64/int32 tensor (`0` Python `int(step_idx)` freeze!)
    fifo_qual: torch.Tensor | None = None,
    min_gap: int = 4,
) -> torch.Tensor:
    """CUDA-Graph-safe 64-bit replacement for `mem_policy.compute_eval_mem_evict_idx` (`mem_policy.py:86-140`).

    Closes T3 catches at `mem_policy.py:110, 125, 221` by consuming a live device tensor `cur_step_t` instead of
    baking `torch.full(..., int(cur_step))` as a frozen Python constant during graph capture, and keeps all timestamp
    & span arithmetic in pure `torch.int64` (`0` wraparound past `2**31` frames).
    """
    pol = str(policy).strip().lower() or "fifo"
    if pol not in ("fifo", "spread", "quality", "recent_fifo"):
        raise ValueError(f"Unsupported eval_mem_policy={policy!r}")
    for nm, t_arg in (("fifo_valid", fifo_valid), ("fifo_step", fifo_step), ("prompt_step", prompt_step)):
        if not isinstance(t_arg, torch.Tensor):
            raise TypeError(f"{nm} must be a torch.Tensor, got {type(t_arg)!r}")
        if t_arg.is_complex():
            raise TypeError(f"{nm} must be real/integer/bool, got {t_arg.dtype}")
        _check_tensor_storage_bounds(t_arg, nm)
    if fifo_valid.ndim != 3 or int(fifo_valid.shape[2]) < 1:
        raise ValueError(f"fifo_valid must have shape [B, K, M>=1], got {tuple(fifo_valid.shape)}")
    b, k, m_rec = (int(s) for s in fifo_valid.shape)
    dev = fifo_valid.device
    if tuple(int(s) for s in fifo_step.shape) != (b, k, m_rec) or fifo_step.device != dev:
        raise ValueError(f"fifo_step must match {(b, k, m_rec)} on {dev}, got {tuple(fifo_step.shape)} on {fifo_step.device}")
    if tuple(int(s) for s in prompt_step.shape) != (b, k) or prompt_step.device != dev:
        raise ValueError(f"prompt_step must match {(b, k)} on {dev}, got {tuple(prompt_step.shape)} on {prompt_step.device}")
    if fifo_qual is not None:
        if not isinstance(fifo_qual, torch.Tensor) or fifo_qual.is_complex():
            raise TypeError(f"fifo_qual must be a real floating Tensor, got {type(fifo_qual)!r}")
        _check_tensor_storage_bounds(fifo_qual, "fifo_qual")
        if tuple(int(s) for s in fifo_qual.shape) != (b, k, m_rec) or fifo_qual.device != dev:
            raise ValueError(f"fifo_qual must match {(b, k, m_rec)} on {dev}, got {tuple(fifo_qual.shape)} on {fifo_qual.device}")

    fv_b = _materialize_clean(fifo_valid).to(dtype=torch.bool)
    recency = (torch.arange(m_rec, device=dev, dtype=torch.float64) * (1e-9 / float(max(m_rec, 1)))).view(1, 1, m_rec)
    if pol in ("fifo", "recent_fifo"):
        return torch.where(fv_b, recency, -1e9 + recency).argmin(dim=2)

    if not isinstance(cur_step_t, torch.Tensor):
        raise TypeError("compute_eval_mem_evict_idx_static requires a device Tensor cur_step_t (never Python int!)")
    if cur_step_t.is_complex():
        raise TypeError(f"cur_step_t must be integer/real Tensor, got {cur_step_t.dtype}")
    _check_tensor_storage_bounds(cur_step_t, "cur_step_t")
    if cur_step_t.device != dev:
        raise ValueError(f"cur_step_t device {cur_step_t.device} != fifo_valid device {dev}")
    cs_c = _materialize_clean(cur_step_t)
    if int(cs_c.numel()) == 1:
        cur_t = cs_c.to(dtype=torch.int64).reshape(1, 1, 1).expand(b, k, 1)
    elif tuple(int(s) for s in cs_c.shape) in ((b, k), (b, k, 1)):
        cur_t = cs_c.to(dtype=torch.int64).reshape(b, k, 1)
    else:
        raise ValueError(f"cur_step_t must have numel==1 or shape {(b, k)}, got {tuple(cs_c.shape)}")

    fs_64 = _materialize_clean(fifo_step).to(dtype=torch.int64)
    ps_64 = _materialize_clean(prompt_step).to(dtype=torch.int64)
    prev_t = torch.cat([ps_64.unsqueeze(2), fs_64[:, :, :-1]], dim=2)
    next_t = torch.cat([fs_64[:, :, 1:], cur_t], dim=2)
    span = (next_t - prev_t).clamp_min(0).to(dtype=torch.float64)
    q_slot = (
        _materialize_clean(fifo_qual).detach().to(dtype=torch.float64).clamp(0.0, 1.0)
        if fifo_qual is not None
        else torch.zeros((b, k, m_rec), device=dev, dtype=torch.float64)
    )
    if pol == "spread":
        valid_score = span + 1e-2 * q_slot + recency
    else:  # quality
        gap_thr = float(2 * max(int(min_gap), 1))
        crowded = (span < gap_thr).to(dtype=torch.float64)
        span_tie = 1e-5 * (span.clamp_max(10000.0) / 10000.0)
        valid_score = q_slot - 2.0 * crowded + span_tie + recency

    is_stale = fv_b & (fs_64 <= ps_64.unsqueeze(2))
    slot_scores = torch.where(fv_b, torch.where(is_stale, -1e6 + recency, valid_score), -1e9 + recency)
    return slot_scores.argmin(dim=2)


def apply_eval_mem_policy_inplace(
    *,
    policy: str,
    min_gap: int,
    static_fifo_k: torch.Tensor,              # [B, K, M, N, D] mutated in-place!
    static_fifo_v: torch.Tensor,              # [B, K, M, N, D] mutated in-place!
    static_fifo_valid: torch.Tensor,          # [B, K, M] bool mutated in-place!
    static_fifo_step: torch.Tensor,           # [B, K, M] int64 mutated in-place!
    static_prompt_step: torch.Tensor,         # [B, K] int64 mutated in-place!
    static_fifo_qual: torch.Tensor | None,    # [B, K, M] fp32/bf16 mutated in-place when non-None!
    new_k_slot: torch.Tensor,                 # [B, K, 1, N, D]
    new_v_slot: torch.Tensor,                 # [B, K, 1, N, D]
    hp_mask: torch.Tensor,                    # [B, K] bool
    wrote_mask: torch.Tensor,                 # [B, K] bool Tensor (NEVER None -> `0` Python branch!)
    cur_step_t: torch.Tensor,                 # [1] device torch.int64 Tensor
    probs: torch.Tensor | None = None,
    q_cur: torch.Tensor | None = None,
) -> None:
    """In-place static-buffer replacement for `mem_policy.apply_eval_mem_policy` (`mem_policy.py:143-316`).

    Closes T3 catches at `mem_policy.py:164, 195, 221, 252, 269, 298` and `temporal_mem_attn.py:622, 629, 7215`:
      - Zero `int(prev_mem_state.step_idx)` Python cast (`cur_step_t` is a live GPU scalar tensor).
      - Zero `if wrote_mask is None:` dynamic Python branch (`wrote_mask` is always a `[B, K]` bool tensor).
      - Zero `dataclasses.replace(...)` allocations (`static_fifo_*` mutated strictly in-place at fixed pointers).
      - Pure 64-bit `torch.int64` timestamp eviction math (`0` `2**31` overflow).
    """
    if not isinstance(static_fifo_k, torch.Tensor) or static_fifo_k.ndim != 5:
        raise ValueError(f"static_fifo_k must be a 5D Tensor [B, K, M, N, D], got {type(static_fifo_k)!r} {getattr(static_fifo_k, 'shape', None)}")
    b, k, m_rec, n, d = (int(s) for s in static_fifo_k.shape)
    if m_rec < 1:
        raise ValueError(f"static_fifo_k must have M >= 1 slots, got {tuple(static_fifo_k.shape)}")
    dev = static_fifo_k.device
    st_dtype = static_fifo_k.dtype
    _validate_dense_tensor(static_fifo_k, "static_fifo_k", (b, k, m_rec, n, d), dev, _REAL_FLOAT_DTYPES, writable=True)
    _validate_dense_tensor(static_fifo_v, "static_fifo_v", (b, k, m_rec, n, d), dev, (st_dtype,), writable=True)
    _validate_dense_tensor(static_fifo_valid, "static_fifo_valid", (b, k, m_rec), dev, (torch.bool,), writable=True)
    _validate_dense_tensor(static_fifo_step, "static_fifo_step", (b, k, m_rec), dev, (torch.int64,), writable=True)
    _validate_dense_tensor(static_prompt_step, "static_prompt_step", (b, k), dev, (torch.int64,), writable=True)
    writable_list: list[tuple[str, torch.Tensor]] = [
        ("static_fifo_k", static_fifo_k),
        ("static_fifo_v", static_fifo_v),
        ("static_fifo_valid", static_fifo_valid),
        ("static_fifo_step", static_fifo_step),
        ("static_prompt_step", static_prompt_step),
    ]
    if static_fifo_qual is not None:
        _validate_dense_tensor(static_fifo_qual, "static_fifo_qual", (b, k, m_rec), dev, _REAL_FLOAT_DTYPES, writable=True)
        writable_list.append(("static_fifo_qual", static_fifo_qual))

    for nm, t_ro, exp_sh in (
        ("new_k_slot", new_k_slot, (b, k, 1, n, d)),
        ("new_v_slot", new_v_slot, (b, k, 1, n, d)),
        ("hp_mask", hp_mask, (b, k)),
        ("wrote_mask", wrote_mask, (b, k)),
    ):
        if not isinstance(t_ro, torch.Tensor) or t_ro.is_complex():
            raise TypeError(f"{nm} must be a real/bool torch.Tensor, got {type(t_ro)!r}")
        _check_tensor_storage_bounds(t_ro, nm)
        if tuple(int(s) for s in t_ro.shape) != exp_sh or t_ro.device != dev:
            raise ValueError(f"{nm} must have shape {exp_sh} on {dev}, got {tuple(t_ro.shape)} on {t_ro.device}")
    if not isinstance(cur_step_t, torch.Tensor) or cur_step_t.is_complex():
        raise TypeError("cur_step_t must be a device torch.int64 Tensor")
    if cur_step_t.dtype != torch.int64:
        raise TypeError(f"cur_step_t expected dtype torch.int64, got {cur_step_t.dtype}")
    _check_tensor_storage_bounds(cur_step_t, "cur_step_t")
    if cur_step_t.device != dev or int(cur_step_t.numel()) != 1:
        raise ValueError(f"cur_step_t must be a 1-element Tensor on {dev}, got {tuple(cur_step_t.shape)} on {cur_step_t.device}")

    readonly_list: list[tuple[str, torch.Tensor]] = [
        ("new_k_slot", new_k_slot),
        ("new_v_slot", new_v_slot),
        ("hp_mask", hp_mask),
        ("wrote_mask", wrote_mask),
        ("cur_step_t", cur_step_t),
    ]
    if probs is not None:
        if not isinstance(probs, torch.Tensor) or probs.is_complex() or not probs.is_floating_point():
            raise TypeError(f"probs must be a real floating-point Tensor, got {type(probs)!r}")
        if probs.device != dev:
            raise ValueError(f"probs must be on {dev}, got {probs.device}")
        if (
            probs.ndim != 4
            or int(probs.shape[0]) != b
            or int(probs.shape[1]) != k
            or int(probs.shape[2]) < 1
            or int(probs.shape[3]) < 1
        ):
            raise ValueError(
                f"probs must be 4D [B={b}, K={k}, H>=1, W>=1] (broadcast shapes rejected), got {tuple(probs.shape)}"
            )
        _check_tensor_storage_bounds(probs, "probs")
        readonly_list.append(("probs", probs))
    if q_cur is not None:
        if not isinstance(q_cur, torch.Tensor) or q_cur.is_complex() or not q_cur.is_floating_point():
            raise TypeError(f"q_cur must be a real floating-point Tensor, got {type(q_cur)!r}")
        if tuple(int(s) for s in q_cur.shape) != (b, k) or q_cur.device != dev:
            raise ValueError(f"q_cur must have shape {(b, k)} on {dev}, got {tuple(q_cur.shape)} on {q_cur.device}")
        _check_tensor_storage_bounds(q_cur, "q_cur")
        readonly_list.append(("q_cur", q_cur))
    _check_writable_disjoint(writable_list, readonly_list)

    nk_c = _materialize_clean(new_k_slot)
    nv_c = _materialize_clean(new_v_slot)
    hp_b = _materialize_clean(hp_mask).to(dtype=torch.bool)
    wm_b = _materialize_clean(wrote_mask).to(dtype=torch.bool)
    cs_c = _materialize_clean(cur_step_t)

    cur_step_bk64 = cs_c.to(dtype=torch.int64).reshape(1, 1).expand(b, k)
    next_prompt_step64 = torch.where(hp_b, cur_step_bk64, static_prompt_step.to(dtype=torch.int64))

    qual_cur_f: torch.Tensor | None = static_fifo_qual.float() if static_fifo_qual is not None else None
    if qual_cur_f is not None:
        if q_cur is not None:
            q_new_f = torch.nan_to_num(_materialize_clean(q_cur).detach().float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        elif probs is not None:
            q_new_f = compute_fg_conf_quality_g28b2(probs)
        else:
            q_new_f = torch.zeros((b, k), device=dev, dtype=torch.float32)
    else:
        q_new_f = None

    if m_rec > 1:
        evict_idx = compute_eval_mem_evict_idx_static(
            policy=policy,
            fifo_valid=static_fifo_valid,
            fifo_step=static_fifo_step,
            prompt_step=next_prompt_step64,
            cur_step_t=cs_c,
            fifo_qual=qual_cur_f,
            min_gap=min_gap,
        )
        r_grid = torch.arange(m_rec - 1, device=dev, dtype=torch.long).view(1, 1, m_rec - 1)
        keep_idx = r_grid + (r_grid >= evict_idx.unsqueeze(-1)).to(dtype=torch.long)
        keep_tok = keep_idx[:, :, :, None, None].expand(b, k, m_rec - 1, n, d)

        pushed_k = torch.cat([torch.gather(static_fifo_k, 2, keep_tok), nk_c.to(dtype=st_dtype)], dim=2)
        pushed_v = torch.cat([torch.gather(static_fifo_v, 2, keep_tok), nv_c.to(dtype=st_dtype)], dim=2)
        pushed_valid = torch.cat(
            [torch.gather(static_fifo_valid, 2, keep_idx), torch.ones((b, k, 1), dtype=torch.bool, device=dev)],
            dim=2,
        )
        pushed_step = torch.cat(
            [torch.gather(static_fifo_step.to(dtype=torch.int64), 2, keep_idx), cur_step_bk64.unsqueeze(2)],
            dim=2,
        ).to(dtype=static_fifo_step.dtype)
        pushed_qual = (
            torch.cat([torch.gather(qual_cur_f, 2, keep_idx), q_new_f.unsqueeze(2)], dim=2)
            if (qual_cur_f is not None and q_new_f is not None)
            else None
        )
    else:
        pushed_k = nk_c.to(dtype=st_dtype)
        pushed_v = nv_c.to(dtype=st_dtype)
        pushed_valid = torch.ones((b, k, 1), dtype=torch.bool, device=dev)
        pushed_step = cur_step_bk64.unsqueeze(2).to(dtype=static_fifo_step.dtype)
        pushed_qual = q_new_f.unsqueeze(2) if q_new_f is not None else None

    upd_tok = wm_b[:, :, None, None, None]
    upd_v = wm_b[:, :, None]
    next_k = torch.where(upd_tok, pushed_k, static_fifo_k)
    next_v = torch.where(upd_tok, pushed_v, static_fifo_v)
    next_valid = torch.where(upd_v, pushed_valid, static_fifo_valid)
    next_step = torch.where(upd_v, pushed_step, static_fifo_step)
    next_pstep = next_prompt_step64.to(dtype=static_prompt_step.dtype)
    next_qual = (
        torch.where(upd_v, pushed_qual, qual_cur_f).to(dtype=static_fifo_qual.dtype)
        if (static_fifo_qual is not None and pushed_qual is not None and qual_cur_f is not None)
        else None
    )
    static_fifo_k.copy_(next_k)
    static_fifo_v.copy_(next_v)
    static_fifo_valid.copy_(next_valid)
    static_fifo_step.copy_(next_step)
    static_prompt_step.copy_(next_pstep)
    if static_fifo_qual is not None and next_qual is not None:
        static_fifo_qual.copy_(next_qual)


class G28B2StaticPropagatorGraphEngine:
    """Zero-Mutation Full Static CUDA-Graph Engine for `hyena_attn_128m` `MemoryBankAttentionPropagator*`.

    Closes ALL 10 Walnut `seq=36` Astra-6.3 T3 CUDA-Graph Audit Catches (`temporal_mem_attn.py` & `mem_policy.py`):
      - Fixed `m_keep = M_recent` cross-attention width (`max_active_fifo_hint=None`, `0` `.cpu().tolist()` hints).
      - Dummy valid sink (`ensure_dummy_valid_sink`) on all multi-object `K`-slot memory & pointer attention masks.
      - Precomputed static `_pos2d_buf` (`0` per-tick `build_2d_sincos_pos_emb` trig allocations).
      - Locked `st_dtype` (`0` per-tick host autocast dispatch drift).
      - Device-resident `step_t: Tensor([1], int64)` (`step_t.add_(1)` in-graph) replacing Python `int(step_idx)`
        across `mem_update_stride`, `MemV2` `long_term_stride`/`ptr_stride`, and `mem_policy.py` (`spread`/`quality`).
      - Branchless device-masked prompt & non-prompt paths (`0` `.any().item()` host syncs, `0` `_wrote is None`),
        preserving exact upstream semantics for `allow_midstream_prompts=False` (always permitting `t=0` prompts)
        and `prompt_mask=None` (`has_pm` static device flag).
      - Static buffer-swap / in-place leaf commit contract (`0` dynamic address changes) + **persistent `reset()`**
        (restoring exact `propagator.init_state(...)` values — including `MS8Corr` `disc_cov_diag = 1` — in-place
        without tearing down captured CUDA graphs!).
    """

    def __init__(
        self,
        propagator: nn.Module,
        mask_encoder: nn.Module,
        mask_decoder: nn.Module,
        *,
        mem_update_stride: int = 1,
        cuda_graph: bool = True,
        allow_midstream_prompts: bool = True,
    ) -> None:
        if propagator.training or mask_encoder.training or mask_decoder.training:
            raise ValueError("G28B2StaticPropagatorGraphEngine requires eval() modules")
        if int(mem_update_stride) < 1:
            raise ValueError(f"mem_update_stride must be >= 1, got {mem_update_stride}")
        self._engine_lock = threading.RLock()
        self.propagator = propagator
        self.mask_encoder = mask_encoder
        self.mask_decoder = mask_decoder
        self.mem_update_stride = int(mem_update_stride)
        self.cuda_graph = bool(cuda_graph)
        self.allow_midstream_prompts = bool(allow_midstream_prompts)

        mods = load_hyena128m_propagator_modules()
        self._comp = mods["components"]
        self._bvos = mods["base_vos"]
        self._sdpa_u = mods["sdpa_utils"]
        self._tma = mods["temporal_mem_attn"]
        self._validate_modules_locked()

        self._dirty_epoch: int = 0
        self._bound_dirty_epoch: int = 0
        self._inf_tensor_snaps: dict[tuple[int, str, str], tuple[tuple[Any, ...], torch.Tensor]] = {}
        self._hook_handles: list[Any] = []
        self._hook_finalizer: weakref.finalize | None = None
        self._install_dirty_hooks()

        self.step_idx: int = 0
        self.step_t: torch.Tensor | None = None                 # [1] int64 device counter
        self.state: Any = None
        self._pos2d_buf: torch.Tensor | None = None
        self._bound_sig: tuple[Any, ...] | None = None
        self._bound_state_struct_sig: tuple[Any, ...] | None = None
        self._bound_device: torch.device | None = None
        self._bound_mod_sig: tuple[Any, ...] | None = None
        self._bound_feat_shapes: tuple[tuple[int, ...], tuple[int, ...]] | None = None

        self._cg: torch.cuda.CUDAGraph | None = None
        self._cg_key: tuple[Any, ...] | None = None
        self._cg_stream: torch.cuda.Stream | None = None
        self._cg_inputs: dict[str, torch.Tensor] | None = None
        self._cg_outputs: dict[str, torch.Tensor] | None = None
        self._last_done_event: torch.cuda.Event | None = None
        self._last_event_device: torch.device | None = None
        self._last_stream_id: int | None = None
        self._recorded_stream_ids: set[int] = set()
        self._closed: bool = False

    def __copy__(self) -> G28B2StaticPropagatorGraphEngine:
        raise TypeError("G28B2StaticPropagatorGraphEngine owns stateful CUDAGraph/device buffers and cannot be copied")

    def __deepcopy__(self, _memo: Any) -> G28B2StaticPropagatorGraphEngine:
        raise TypeError("G28B2StaticPropagatorGraphEngine owns stateful CUDAGraph/device buffers and cannot be deep-copied")

    def _install_dirty_hooks(self) -> None:
        self_ref = weakref.ref(self)

        def _on_load(_module: nn.Module, _incompatible: Any) -> None:
            eng = self_ref()
            if eng is not None:
                eng._dirty_epoch += 1

        seen_m: set[int] = set()
        for mod in (self.propagator, self.mask_encoder, self.mask_decoder):
            if mod is None or id(mod) in seen_m:
                continue
            seen_m.add(id(mod))
            try:
                self._hook_handles.append(mod.register_load_state_dict_post_hook(_on_load))
            except Exception:
                pass
        if self._hook_handles:
            self._hook_finalizer = weakref.finalize(self, _cleanup_hook_handles, self._hook_handles)

    def mark_weights_dirty(self) -> None:
        """Notify engine if propagator/encoder/decoder weights were mutated in-place outside `load_state_dict`."""
        with self._engine_lock:
            self._dirty_epoch += 1

    def _state_struct_sig(self) -> tuple[Any, ...]:
        p = self.propagator
        return (
            int(p.max_recent_frames),
            int(p.mem_dim),
            getattr(p, "max_long_frames", None),
            getattr(p, "max_ptr_history", None),
            getattr(p, "num_object_slots", None),
        )

    def _exec_policy_sig(self) -> tuple[Any, ...]:
        ms = int(self.mem_update_stride)
        if ms < 1:
            raise ValueError(f"mem_update_stride must be >= 1, got {self.mem_update_stride}")
        return (
            ms,
            bool(self.allow_midstream_prompts),
            str(getattr(self.propagator, "eval_mem_policy", "fifo")),
            int(getattr(self.propagator, "eval_mem_min_gap", 3)),
        )

    def _validate_modules_locked(self) -> None:
        tma = self._tma
        prop = self.propagator
        enc = self.mask_encoder
        dec = self.mask_decoder
        base_v2_types = (
            tma.MemoryBankAttentionPropagator,
            tma.MemoryBankAttentionPropagatorV2,
        )
        s8_types = (
            tma.MemoryBankAttentionPropagatorS8Corr,
            tma.MemoryBankAttentionPropagatorMS8Corr,
            tma.MemoryBankAttentionPropagatorMemS8,
            tma.MemoryBankAttentionPropagatorReIDPtr,
        )
        supported_types = base_v2_types + s8_types
        if type(prop) not in supported_types:
            supp_names = ", ".join(cls.__name__ for cls in supported_types)
            raise UnsupportedStreamingConfigError(
                f"Unsupported propagator class {type(prop).__name__}; G28B2StaticPropagatorGraphEngine supports exact classes: {supp_names}"
            )
        if bool(getattr(dec, "supports_multimask", False)):
            raise UnsupportedStreamingConfigError(
                f"Multi-hypothesis decoder {type(dec).__name__} (supports_multimask=True) is not supported by G28B2StaticPropagatorGraphEngine"
            )
        if type(prop) in base_v2_types:
            if bool(getattr(enc, "supports_comp_mem", False)):
                raise UnsupportedStreamingConfigError(
                    f"{type(prop).__name__} does not provide comp_fg_mask required by {type(enc).__name__} (supports_comp_mem=True)"
                )
            if bool(getattr(dec, "accepts_flow_prior", False)) or bool(getattr(dec, "supports_s8_corr", False)):
                raise UnsupportedStreamingConfigError(
                    f"{type(prop).__name__} does not produce S8 flow/correlation features required by {type(dec).__name__}"
                )
        if type(prop) is tma.MemoryBankAttentionPropagatorMS8Corr:
            if bool(getattr(dec, "supports_s8_corr", False)) and not bool(getattr(dec, "supports_ms8_corr", False)):
                raise UnsupportedStreamingConfigError(
                    f"MemoryBankAttentionPropagatorMS8Corr requires a multiscale-S8 decoder (supports_ms8_corr=True), got {type(dec).__name__}"
                )
        if type(prop) is tma.MemoryBankAttentionPropagatorMemS8:
            if bool(getattr(dec, "supports_s8_corr", False)) and not bool(getattr(dec, "supports_mems8", False)):
                raise UnsupportedStreamingConfigError(
                    f"MemoryBankAttentionPropagatorMemS8 requires a MemS8 decoder (supports_mems8=True), got {type(dec).__name__}"
                )

    def _fence_before_storage_release(self, *, suppress_errors: bool = False) -> None:
        ev = self._last_done_event
        if ev is not None:
            if suppress_errors:
                try:
                    ev.synchronize()
                except Exception:
                    return
            else:
                ev.synchronize()
        self._recorded_stream_ids.clear()

    def _drop_cudagraph_locked(self, *, suppress_fence_errors: bool = False) -> None:
        if self._cg is not None or self._cg_inputs is not None or self._cg_outputs is not None:
            self._fence_before_storage_release(suppress_errors=suppress_fence_errors)
        self._cg = None
        self._cg_key = None
        self._cg_inputs = None
        self._cg_outputs = None

    def _iter_persistent_cuda_tensors(self):
        seen: set[int] = set()

        def _walk(obj: Any):
            if isinstance(obj, torch.Tensor):
                if obj.is_cuda and id(obj) not in seen and not _is_zero_tensor(obj):
                    seen.add(id(obj))
                    yield obj
            elif isinstance(obj, dict):
                for v in obj.values():
                    yield from _walk(v)
            elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
                for f_i in dataclasses.fields(obj):
                    yield from _walk(getattr(obj, f_i.name))

        for root_obj in (self.step_t, self._pos2d_buf, self.state, self._cg_inputs, self._cg_outputs):
            yield from _walk(root_obj)

    def _handle_device_migration_locked(self, target_dev: torch.device | None) -> None:
        """Fence old CUDA device and clear bound event/stream/graph state before entering a new device (`[P1-6]`)."""
        if target_dev is None:
            return
        old_dev = self._last_event_device if self._last_event_device is not None else self._bound_device
        if old_dev is None or (old_dev == target_dev and (self._bound_device is None or self._bound_device == target_dev)):
            return
        with _maybe_cuda_device(old_dev):
            self._fence_before_storage_release()
            self._drop_cudagraph_locked()
        self._inf_tensor_snaps.clear()
        self._cg_stream = None
        self.state = None
        self._pos2d_buf = None
        self.step_t = None
        self._bound_sig = None
        self._bound_state_struct_sig = None
        self._bound_feat_shapes = None
        self._last_done_event = None
        self._last_event_device = None
        self._last_stream_id = None
        self._recorded_stream_ids.clear()
        self._bound_device = target_dev

    def _sync_stream_entry(self, dev: torch.device) -> torch.cuda.Stream | None:
        if dev.type != "cuda":
            return None
        if self._last_event_device is not None and self._last_event_device != dev:
            self._handle_device_migration_locked(dev)
        cur_s = torch.cuda.current_stream(dev)
        cur_sid = int(cur_s.cuda_stream)
        if (
            self._last_done_event is not None
            and self._last_event_device == dev
            and self._last_stream_id is not None
            and self._last_stream_id != cur_sid
        ):
            cur_s.wait_event(self._last_done_event)
            if cur_sid not in self._recorded_stream_ids:
                for t in self._iter_persistent_cuda_tensors():
                    if _normalize_device(t.device) == dev:
                        t.record_stream(cur_s)
                self._recorded_stream_ids.add(cur_sid)
        else:
            self._recorded_stream_ids.add(cur_sid)
        return cur_s

    def _sync_stream_exit(self, cur_s: torch.cuda.Stream | None, dev: torch.device) -> None:
        if cur_s is None or dev.type != "cuda":
            return
        if self._last_done_event is None or self._last_event_device != dev:
            with _maybe_cuda_device(dev):
                self._last_done_event = torch.cuda.Event(enable_timing=False)
            self._last_event_device = dev
        self._last_done_event.record(cur_s)
        self._last_stream_id = int(cur_s.cuda_stream)

    def _ensure_state_metadata_tensors(self, st: Any, b: int, k: int, m_rec: int, dev: torch.device) -> None:
        m_st = st if not hasattr(st, "mem_state") else st.mem_state
        if getattr(m_st, "fifo_step", None) is None:
            m_st.fifo_step = torch.full((b, k, m_rec), -1, device=dev, dtype=torch.int64)
        elif m_st.fifo_step.dtype != torch.int64:
            m_st.fifo_step = m_st.fifo_step.to(dtype=torch.int64)
        if getattr(m_st, "prompt_step", None) is None:
            m_st.prompt_step = torch.zeros((b, k), device=dev, dtype=torch.int64)
        elif m_st.prompt_step.dtype != torch.int64:
            m_st.prompt_step = m_st.prompt_step.to(dtype=torch.int64)
        has_ext_q = (m_st is not st) and hasattr(st, "fifo_qual") and getattr(st, "fifo_qual") is not None
        pol = str(getattr(self.propagator, "eval_mem_policy", "fifo")).strip().lower() or "fifo"
        need_q = (pol == "quality") or (pol == "spread" and bool(getattr(self.propagator, "supports_quality_aux", False)))
        if (not has_ext_q) and need_q and getattr(m_st, "fifo_qual", None) is None:
            m_st.fifo_qual = torch.full((b, k, m_rec), -1.0, device=dev, dtype=torch.float32)
        elif (not has_ext_q) and (not need_q) and hasattr(m_st, "fifo_qual"):
            m_st.fifo_qual = None

    @staticmethod
    def _copy_state_tree_inplace(dst: Any, src: Any) -> bool:
        """Atomically validate & copy every leaf Tensor/scalar from `src` into `dst` preserving all container & `data_ptr()` identities."""
        tensor_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        dst_spans: list[tuple[str, int, int, int] | None] = []

        def _is_container_node(x: Any) -> bool:
            return isinstance(x, (torch.Tensor, dict, list, tuple)) or (
                dataclasses.is_dataclass(x) and not isinstance(x, type)
            )

        def _tensor_storage_valid(t: torch.Tensor) -> bool:
            try:
                _check_tensor_storage_bounds(t, "state_leaf")
                return True
            except Exception:
                return False

        def _dst_tensor_writable(d: torch.Tensor) -> bool:
            if _is_zero_tensor(d) or d.is_neg() or d.is_conj() or d.requires_grad:
                return False
            if d.is_inference() and (not torch.is_inference_mode_enabled()):
                return False
            if not _tensor_storage_valid(d):
                return False
            if d.numel() > 0:
                if int(torch._debug_has_internal_overlap(d)) != 0:
                    return False
                for sz_i, st_i in zip(d.shape, d.stride()):
                    if int(sz_i) > 1 and int(st_i) <= 0:
                        return False
                if d.device.type == "cpu":
                    sp = _storage_byte_span(d)
                    if sp is not None and not _cpu_vma_is_writable(sp[2], sp[3]):
                        return False
            return True

        def _scalars_match(a: Any, b: Any) -> bool:
            if a is None or b is None:
                return a is b
            if type(a) is not type(b):
                return False
            ok_a, na = _normalize_scalar_for_sig(a)
            ok_b, nb = _normalize_scalar_for_sig(b)
            if ok_a and ok_b:
                return bool(na == nb)
            try:
                return bool(a == b)
            except Exception:
                return False

        def _can_copy(d: Any, s: Any) -> bool:
            if isinstance(d, torch.Tensor) or isinstance(s, torch.Tensor):
                if not (isinstance(d, torch.Tensor) and isinstance(s, torch.Tensor)):
                    return False
                if d.shape != s.shape or d.device != s.device or d.dtype != s.dtype:
                    return False
                if (not _dst_tensor_writable(d)) or (not _tensor_storage_valid(s)):
                    return False
                sp_d = _storage_byte_span(d)
                for prev_sp in dst_spans:
                    if _spans_overlap(sp_d, prev_sp):
                        return False
                dst_spans.append(sp_d)
                tensor_pairs.append((d, s))
                return True
            if dataclasses.is_dataclass(d) and not isinstance(d, type):
                if not (dataclasses.is_dataclass(s) and not isinstance(s, type) and type(d) is type(s)):
                    return False
                is_frozen = bool(getattr(getattr(type(d), "__dataclass_params__", None), "frozen", False))
                for f_i in dataclasses.fields(d):
                    dv = getattr(d, f_i.name)
                    sv = getattr(s, f_i.name)
                    if _is_container_node(dv) or _is_container_node(sv):
                        if not _can_copy(dv, sv):
                            return False
                    elif is_frozen:
                        if not _scalars_match(dv, sv):
                            return False
                    else:
                        if not _can_copy(dv, sv):
                            return False
                return True
            if isinstance(d, dict):
                if not (isinstance(s, dict) and type(d) is type(s) and set(d.keys()) == set(s.keys())):
                    return False
                return all(_can_copy(d[k_i], s[k_i]) for k_i in d)
            if isinstance(d, list):
                if not (isinstance(s, list) and type(d) is type(s) and len(d) == len(s)):
                    return False
                return all(_can_copy(di, si) for di, si in zip(d, s))
            if isinstance(d, tuple):
                if not (isinstance(s, tuple) and type(d) is type(s) and len(d) == len(s)):
                    return False
                for di, si in zip(d, s):
                    if _is_container_node(di) or _is_container_node(si):
                        if not _can_copy(di, si):
                            return False
                    elif not _scalars_match(di, si):
                        return False
                return True
            if _is_container_node(s):
                return False
            if d is None or s is None:
                return d is s
            if isinstance(d, (bool, int, float, str)) and isinstance(s, (bool, int, float, str)):
                return True
            return _scalars_match(d, s)

        if not _can_copy(dst, src):
            return False

        # Stage clones for any source tensor overlapping any destination span AND stage source scalars so swaps (`[a,b] <- [b,a]`) are atomic!
        staged_srcs: list[torch.Tensor] = []
        for _d_t, s_t in tensor_pairs:
            sp_s = _storage_byte_span(s_t)
            if sp_s is not None and any(_spans_overlap(sp_s, sp_d) for sp_d in dst_spans):
                staged_srcs.append(_materialize_clean(s_t).clone())
            else:
                staged_srcs.append(s_t)
        pair_iter = iter(staged_srcs)
        staged_scalars: list[Any] = []

        def _collect_scalars(d: Any, s: Any) -> None:
            if isinstance(d, torch.Tensor):
                return
            if dataclasses.is_dataclass(d) and not isinstance(d, type):
                is_frozen = bool(getattr(getattr(type(d), "__dataclass_params__", None), "frozen", False))
                for f_i in dataclasses.fields(d):
                    dv = getattr(d, f_i.name)
                    sv = getattr(s, f_i.name)
                    if _is_container_node(dv):
                        _collect_scalars(dv, sv)
                    elif not is_frozen:
                        staged_scalars.append(sv)
                return
            if isinstance(d, dict):
                for k_i in list(d.keys()):
                    dv = d[k_i]
                    sv = s[k_i]
                    if _is_container_node(dv):
                        _collect_scalars(dv, sv)
                    else:
                        staged_scalars.append(sv)
                return
            if isinstance(d, list):
                for dv, sv in zip(d, s):
                    if _is_container_node(dv):
                        _collect_scalars(dv, sv)
                    else:
                        staged_scalars.append(sv)
                return
            if isinstance(d, tuple):
                for dv, sv in zip(d, s):
                    if _is_container_node(dv):
                        _collect_scalars(dv, sv)

        _collect_scalars(dst, src)
        scalar_iter = iter(staged_scalars)

        def _apply(d: Any) -> None:
            if isinstance(d, torch.Tensor):
                d.copy_(next(pair_iter))
                return
            if dataclasses.is_dataclass(d) and not isinstance(d, type):
                is_frozen = bool(getattr(getattr(type(d), "__dataclass_params__", None), "frozen", False))
                for f_i in dataclasses.fields(d):
                    dv = getattr(d, f_i.name)
                    if _is_container_node(dv):
                        _apply(dv)
                    elif not is_frozen:
                        setattr(d, f_i.name, next(scalar_iter))
                return
            if isinstance(d, dict):
                for k_i in list(d.keys()):
                    dv = d[k_i]
                    if _is_container_node(dv):
                        _apply(dv)
                    else:
                        d[k_i] = next(scalar_iter)
                return
            if isinstance(d, list):
                for idx_i, dv in enumerate(d):
                    if _is_container_node(dv):
                        _apply(dv)
                    else:
                        d[idx_i] = next(scalar_iter)
                return
            if isinstance(d, tuple):
                for dv in d:
                    if _is_container_node(dv):
                        _apply(dv)

        _apply(dst)
        return True

    def reset(
        self,
        batch_size: int,
        num_objects: int,
        h16: int,
        w16: int,
        out_hw: tuple[int, int],
        device: torch.device | str,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Initialize or reset static propagator buffers IN-PLACE without tearing down compatible CUDAGraphs!"""
        with self._engine_lock:
            if self._closed:
                raise RuntimeError("G28B2StaticPropagatorGraphEngine.close() was already called")
            if self.propagator.training or self.mask_encoder.training or self.mask_decoder.training:
                raise ValueError("G28B2StaticPropagatorGraphEngine requires eval() modules")
            self._validate_modules_locked()
            b, k = int(batch_size), int(num_objects)
            h16_i, w16_i = int(h16), int(w16)
            oh, ow = int(out_hw[0]), int(out_hw[1])
            if b <= 0 or k <= 0 or h16_i <= 0 or w16_i <= 0 or oh <= 0 or ow <= 0:
                raise ValueError(
                    f"reset dimensions must all be >= 1, got B={b}, K={k}, (h16,w16)={(h16_i, w16_i)}, out_hw={(oh, ow)}"
                )
            dev = _normalize_device(device)
            mods_tuple = (self.propagator, self.mask_encoder, self.mask_decoder)
            param_dt = _first_floating_param_dtype(mods_tuple, default=torch.float32)
            eff_dtype = (
                (torch.get_autocast_dtype(dev.type) if torch.is_autocast_enabled(dev.type) else param_dt)
                if dtype is None
                else dtype
            )
            if eff_dtype not in _REAL_FLOAT_DTYPES:
                raise TypeError(f"reset dtype must be a real floating dtype, got {eff_dtype}")
            if eff_dtype != param_dt and eff_dtype not in (torch.bfloat16, torch.float16):
                raise TypeError(
                    f"Incompatible state dtype {eff_dtype} for {param_dt} modules (only matching dtype or bfloat16/float16 autocast is supported)"
                )

            self._handle_device_migration_locked(dev)

            with _maybe_cuda_device(dev):
                exec_pol_sig = self._exec_policy_sig()
                struct_sig = self._state_struct_sig()
                cur_mod_sig = _compute_modules_signature(mods_tuple)
                inf_changed, pending_snaps = _inf_tensors_changed_and_refresh(mods_tuple, self._inf_tensor_snaps, commit=False)
                if (
                    (self._bound_mod_sig is not None and (inf_changed or cur_mod_sig != self._bound_mod_sig))
                    or (self._dirty_epoch != self._bound_dirty_epoch)
                ):
                    self._drop_cudagraph_locked()
                if pending_snaps is not None:
                    self._inf_tensor_snaps.clear()
                    self._inf_tensor_snaps.update(pending_snaps)
                self._bound_mod_sig = cur_mod_sig
                self._bound_dirty_epoch = self._dirty_epoch

                cur_s = self._sync_stream_entry(dev)
                try:
                    m_rec = int(self.propagator.max_recent_frames)
                    d = int(self.propagator.mem_dim)
                    sig = (b, k, h16_i, w16_i, oh, ow, dev, eff_dtype, struct_sig, exec_pol_sig)

                    self.step_idx = 0
                    self._bound_feat_shapes = None
                    with torch.inference_mode(False), torch.no_grad():
                        if self.step_t is None or self.step_t.device != dev:
                            self.step_t = torch.zeros((1,), device=dev, dtype=torch.int64)
                        else:
                            self.step_t.zero_()

                        if self._bound_sig == sig and self._bound_state_struct_sig == struct_sig and self.state is not None:
                            fresh_st = self.propagator.init_state(b, k, h16_i, w16_i, dev, eff_dtype)
                            self._ensure_state_metadata_tensors(fresh_st, b, k, m_rec, dev)
                            if self._copy_state_tree_inplace(self.state, fresh_st):
                                if self._cg is not None:
                                    _bump_stat("propagator_persistent_resets")
                                return

                        # New geometry/config -> fence, drop old graph, & allocate fresh static buffers once
                        self._drop_cudagraph_locked()
                        self._bound_sig = sig
                        self._bound_state_struct_sig = struct_sig
                        self._bound_device = dev
                        st = self.propagator.init_state(b, k, h16_i, w16_i, dev, eff_dtype)
                        self._ensure_state_metadata_tensors(st, b, k, m_rec, dev)
                        self._pos2d_buf = self._comp.build_2d_sincos_pos_emb(h16_i, w16_i, d, dev, eff_dtype).contiguous()
                        self.state = st
                finally:
                    self._sync_stream_exit(cur_s, dev)

    def _run_mem_cross_attn_static(
        self,
        q_bk: torch.Tensor,
        prompt_k: torch.Tensor,
        prompt_v: torch.Tensor,
        fifo_k: torch.Tensor,
        fifo_v: torch.Tensor,
        has_seen: torch.Tensor,
        fifo_valid: torch.Tensor,
        hw: tuple[int, int],
        st_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Fixed-width `1 + M_recent` MemCrossAttn (`0` `max_active_fifo_hint` slicing + `ensure_dummy_valid_sink`)."""
        prop = self.propagator
        bk, n, d = (int(s) for s in q_bk.shape)
        m_rec = int(prop.max_recent_frames)
        m_slots = 1 + m_rec
        mem_k = torch.cat([prompt_k.unsqueeze(2), fifo_k], dim=2).reshape(bk, m_slots * n, d)
        mem_v = (torch.cat([prompt_v.unsqueeze(2), fifo_v], dim=2) + prop.slot_time_emb.to(dtype=st_dtype).unsqueeze(0)).reshape(bk, m_slots * n, d)

        slot_valid = torch.cat([has_seen.unsqueeze(2), fifo_valid], dim=2)
        safe_valid = ensure_dummy_valid_sink(slot_valid)
        first_w = prop.layers[0].q_proj.weight if len(prop.layers) > 0 else None
        sdpa_dtype = self._sdpa_u.resolve_sdpa_dtype(q_bk, first_w)
        attn_bias = self._sdpa_u.bool_key_mask_to_additive_bias(
            safe_valid.reshape(bk, m_slots),
            repeat_per_slot=n,
            dtype=sdpa_dtype,
        )
        x = q_bk
        for layer in prop.layers:
            x = layer(x, mem_k, mem_v, attn_mask=attn_bias, hw=hw)
        return x

    def _run_static_base_or_v2_tick(
        self,
        f16: torch.Tensor,
        p8: torch.Tensor,
        p4: torch.Tensor,
        out_hw: tuple[int, int],
        prompt_mask: torch.Tensor | None,
        has_pm_t: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: torch.Tensor,
        st_dtype: torch.dtype,
        allow_prompts: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """100% branchless, zero-`.item()`, zero-Python-`%` tick for `MemoryBankAttentionPropagator` & `V2`."""
        prop = self.propagator
        st = self.state
        assert self.step_t is not None and self._pos2d_buf is not None
        b, d, h16, w16 = (int(s) for s in f16.shape)
        k = int(has_prompt.shape[1])
        bk = b * k
        n = h16 * w16

        if allow_prompts:
            hp_seen = has_prompt.to(dtype=torch.bool) & valid_objects.to(dtype=torch.bool)
            hp_inj = hp_seen & has_pm_t.to(dtype=torch.bool).view(1, 1)
        else:
            hp_seen = torch.zeros((b, k), dtype=torch.bool, device=f16.device)
            hp_inj = hp_seen
        f16_s = f16.to(dtype=st_dtype)
        pos2d = self._pos2d_buf

        k_frame = prop.key_enc(f16_s).to(dtype=st_dtype).reshape(b, d, n).transpose(1, 2) + pos2d
        q_frame = prop.query_enc(f16_s).to(dtype=st_dtype).reshape(b, d, n).transpose(1, 2) + pos2d
        k_bk = k_frame.unsqueeze(1).expand(b, k, n, d)
        q_bk = q_frame.unsqueeze(1).expand(b, k, n, d).reshape(bk, n, d)

        is_v2 = hasattr(st, "long_k") and hasattr(prop, "bidir_obj_attn")
        occ_gate: torch.Tensor | None = None
        init_slots: torch.Tensor | None = None
        slots_cand: torch.Tensor | None = None

        if not is_v2:
            x = self._run_mem_cross_attn_static(
                q_bk=q_bk,
                prompt_k=st.prompt_k,
                prompt_v=st.prompt_v,
                fifo_k=st.fifo_k,
                fifo_v=st.fifo_v,
                has_seen=st.has_seen,
                fifo_valid=st.fifo_valid,
                hw=(h16, w16),
                st_dtype=st_dtype,
            )
            x = prop.obj_summary(x)
            readout_2d = x.transpose(1, 2).reshape(bk, d, h16, w16).to(dtype=st_dtype)
            sensory_prev = st.sensory.reshape(bk, d, h16, w16)
            sensory_cand = prop.sensory_gru(readout_2d, sensory_prev).to(dtype=st_dtype)
            readout_2d = prop.sensory_fuse(torch.cat([readout_2d, sensory_cand], dim=1)).to(dtype=st_dtype)
            readout = readout_2d.reshape(b, k, d, h16, w16)
        else:
            # Fixed-width V2 `[1 prompt + M_rec + M_long]` + projected pointer bank + `bidir_obj_attn`!
            m_sp = int(prop.max_spatial_slots)
            m_ptr = int(prop.max_total_ptrs)
            sp_k = torch.cat([st.prompt_k.unsqueeze(2), st.fifo_k, st.long_k], dim=2)
            sp_v = torch.cat([st.prompt_v.unsqueeze(2), st.fifo_v, st.long_v], dim=2) + prop.slot_time_emb.to(dtype=st_dtype).unsqueeze(0)
            sp_valid = torch.cat([st.has_seen.unsqueeze(2), st.fifo_valid, st.long_valid], dim=2)

            ptr_bank = torch.cat([st.prompt_ptr.to(dtype=st_dtype), st.hist_ptr.to(dtype=st_dtype)], dim=2)
            ptr_k_bk = prop.ptr_k_proj(ptr_bank).to(dtype=st_dtype).reshape(bk, m_ptr, d)
            ptr_v_bk = (prop.ptr_v_proj(ptr_bank) + prop.ptr_time_emb.to(dtype=st_dtype).unsqueeze(0)).to(dtype=st_dtype).reshape(bk, m_ptr, d)
            ptr_valid = torch.cat([st.has_seen.unsqueeze(2), st.hist_ptr_valid], dim=2)

            any_sp = sp_valid.any(dim=2)
            safe_sp_valid = ensure_dummy_valid_sink(sp_valid)
            safe_ptr_valid = ptr_valid.clone()
            safe_ptr_valid[:, :, 0] = safe_ptr_valid[:, :, 0] | (~any_sp)

            mem_k_flat = torch.cat([sp_k.reshape(bk, m_sp * n, d), ptr_k_bk], dim=1)
            mem_v_flat = torch.cat([sp_v.reshape(bk, m_sp * n, d), ptr_v_bk], dim=1)
            sp_mask_flat = safe_sp_valid.reshape(bk, m_sp, 1).expand(bk, m_sp, n).reshape(bk, m_sp * n)
            ptr_mask_flat = safe_ptr_valid.reshape(bk, m_ptr)
            first_w = prop.layers[0].q_proj.weight if len(prop.layers) > 0 else None
            sdpa_dt = self._sdpa_u.resolve_sdpa_dtype(q_bk, first_w)
            attn_bias = self._sdpa_u.bool_mask_to_additive_bias(
                torch.cat([sp_mask_flat, ptr_mask_flat], dim=1).reshape(bk, 1, 1, m_sp * n + m_ptr),
                dtype=sdpa_dt,
            )
            x = q_bk
            for layer in prop.layers:
                x = layer(x, mem_k_flat, mem_v_flat, attn_mask=attn_bias, hw=(h16, w16))

            n_slots = int(prop.num_object_slots)
            init_slots = prop.obj_queries_init.to(dtype=st_dtype).expand(b, k, n_slots, d)
            cur_slots = torch.where(st.has_seen[:, :, None, None], st.obj_slots.to(dtype=st_dtype), init_slots)
            x, refined_slots_bk = prop.bidir_obj_attn(
                x=x,
                slots=cur_slots.reshape(bk, n_slots, d),
                ptr_k=ptr_k_bk,
                ptr_v=ptr_v_bk,
                ptr_valid=ptr_mask_flat,
            )
            readout_2d = x.transpose(1, 2).reshape(bk, d, h16, w16).to(dtype=st_dtype)
            feat_mean = readout_2d.float().mean(dim=(-2, -1)).to(dtype=st_dtype)
            slot_mean = refined_slots_bk.float().mean(dim=1).to(dtype=st_dtype)
            occ_logit = prop.occ_head(torch.cat([feat_mean, slot_mean], dim=-1))
            occ_gate = torch.sigmoid(occ_logit.float()).to(dtype=st_dtype).reshape(b, k, 1)

            sensory_prev = st.sensory.reshape(bk, d, h16, w16)
            gru_cand = prop.sensory_gru(readout_2d, sensory_prev).to(dtype=st_dtype)
            gru_alpha = (0.2 + 0.8 * occ_gate).reshape(bk, 1, 1, 1)
            sensory_cand = (sensory_prev + gru_alpha * (gru_cand - sensory_prev)).to(dtype=st_dtype)
            readout_2d = prop.sensory_fuse(torch.cat([readout_2d, sensory_cand], dim=1)).to(dtype=st_dtype)
            readout = readout_2d.reshape(b, k, d, h16, w16)

            refined_slots = refined_slots_bk.reshape(b, k, n_slots, d).to(dtype=st_dtype)
            slot_alpha = (0.2 + 0.8 * occ_gate)[:, :, :, None]
            slots_cand = (cur_slots + slot_alpha * (refined_slots - cur_slots)).to(dtype=st_dtype)

        slots_after_p: torch.Tensor | None = slots_cand
        if allow_prompts and prompt_mask is not None:
            p_m = prompt_mask.to(device=f16.device, dtype=st_dtype)
            p_other = self._bvos.compute_other_masks(p_m, valid_objects)
            f16_bk = (
                f16_s
                if getattr(self.mask_encoder, "supports_kshared_f16", False)
                else f16_s.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
            )
            p_m_bk = p_m.reshape(bk, 1, out_hw[0], out_hw[1])
            v_prompt_bk = self.mask_encoder(
                f16_bk,
                p_m_bk,
                p_other.reshape(bk, 1, out_hw[0], out_hw[1]),
            ).to(dtype=st_dtype)
            v_prompt_2d = v_prompt_bk.reshape(b, k, d, h16, w16)
            hp_sp = hp_inj[:, :, None, None, None]
            readout = torch.where(hp_sp, v_prompt_2d, readout)
            sensory_after_p = torch.where(hp_sp, v_prompt_2d, sensory_cand.reshape(b, k, d, h16, w16))
            v_prompt_tok = v_prompt_2d.reshape(b, k, d, n).transpose(-2, -1)
            hp_tok = hp_inj[:, :, None, None]
            st.prompt_k.copy_(torch.where(hp_tok, k_bk, st.prompt_k))
            st.prompt_v.copy_(torch.where(hp_tok, v_prompt_tok, st.prompt_v))
            if is_v2:
                assert init_slots is not None and slots_cand is not None
                p_16 = F.interpolate(p_m_bk, size=(h16, w16), mode="bilinear", align_corners=False)
                p_ptr = prop._extract_obj_pointer(v_prompt_bk, p_16, b, k, st_dtype)
                p_slots_cand = (init_slots + p_ptr).to(dtype=st_dtype)
                slots_after_p = torch.where(hp_tok, p_slots_cand, slots_cand)
                st.prompt_ptr.copy_(torch.where(hp_tok, p_ptr, st.prompt_ptr))
        else:
            sensory_after_p = sensory_cand.reshape(b, k, d, h16, w16)

        new_seen = st.has_seen | hp_seen
        if getattr(self.mask_decoder, "accepts_competition_masks", False):
            obj_logits, _ = self.mask_decoder(
                readout=readout, f16=f16_s, p8=p8, p4=p4, out_hw=out_hw, return_aux=False,
                valid_objects=valid_objects, seen_objects=new_seen,
            )
        else:
            obj_logits, _ = self.mask_decoder(readout=readout, f16=f16_s, p8=p8, p4=p4, out_hw=out_hw, return_aux=False)
        logits = self._bvos.soft_aggregate_logits(obj_logits, valid_objects=valid_objects, seen_objects=new_seen)

        # Device-tensor cadence predicate (`0` Python `step_idx % stride` branch!)
        eff_stride = max(1, int(getattr(prop, "train_mem_stride", 1) if prop.training else self.mem_update_stride))
        do_fifo_t = ((self.step_t.reshape(1, 1) % eff_stride) == 0)
        fifo_write_mask = new_seen & (~hp_seen) & do_fifo_t

        probs = torch.softmax(logits.float(), dim=1)[:, 1:].to(dtype=st_dtype)
        pred_other = self._bvos.compute_other_masks(probs, valid_objects)
        f16_bk = (
            f16_s
            if getattr(self.mask_encoder, "supports_kshared_f16", False)
            else f16_s.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
        )
        probs_bk = probs.reshape(bk, 1, out_hw[0], out_hw[1])
        v_pred_bk = self.mask_encoder(
            f16_bk, probs_bk, pred_other.reshape(bk, 1, out_hw[0], out_hw[1])
        ).to(dtype=st_dtype)
        v_pred_tok = v_pred_bk.reshape(b, k, d, n).transpose(-2, -1)

        if is_v2:
            assert occ_gate is not None and slots_after_p is not None
            conf_scale = (0.25 + 0.75 * occ_gate)[:, :, :, None]
            inv_conf = (1.0 - occ_gate)[:, :, :, None]
            v_pred_tok = (v_pred_tok * conf_scale + inv_conf * prop.occ_null_val.to(dtype=st_dtype)).to(dtype=st_dtype)

            # Device-tensor strided long-term & pointer bank cadence (`TMA:1195,1239,1242,1266` fix!)
            write_tick_t = self.step_t.reshape(1, 1) // eff_stride
            probs_16 = F.interpolate(probs_bk, size=(h16, w16), mode="bilinear", align_corners=False)
            fg_peak = probs_16.reshape(b, k, n).amax(dim=-1)

            l_stride = max(1, int(prop.long_term_stride))
            do_long_t = torch.ones_like(write_tick_t, dtype=torch.bool) if l_stride <= 1 else ((write_tick_t % l_stride) == 1)
            is_vis_long = (fg_peak >= prop.occ_write_thresh) | (~st.long_valid.any(dim=-1))
            long_upd = fifo_write_mask & do_long_t & is_vis_long
            if int(prop.max_long_frames) > 1:
                p_lk = torch.cat([st.long_k[:, :, 1:], k_bk.unsqueeze(2)], dim=2)
                p_lv = torch.cat([st.long_v[:, :, 1:], v_pred_tok.unsqueeze(2)], dim=2)
                p_lval = torch.cat([st.long_valid[:, :, 1:], torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)], dim=2)
            else:
                p_lk, p_lv = k_bk.unsqueeze(2), v_pred_tok.unsqueeze(2)
                p_lval = torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)
            st.long_k.copy_(torch.where(long_upd[:, :, None, None, None], p_lk, st.long_k))
            st.long_v.copy_(torch.where(long_upd[:, :, None, None, None], p_lv, st.long_v))
            st.long_valid.copy_(torch.where(long_upd[:, :, None], p_lval, st.long_valid))

            p_stride = max(1, int(prop.ptr_stride))
            do_ptr_t = torch.ones_like(write_tick_t, dtype=torch.bool) if p_stride <= 1 else ((write_tick_t % p_stride) == 1)
            pred_ptr_raw = prop._extract_obj_pointer(v_pred_bk, probs_16, b, k, st_dtype)
            pred_ptr = (pred_ptr_raw * conf_scale + inv_conf * prop.no_obj_ptr.to(dtype=st_dtype)).to(dtype=st_dtype)
            is_vis_ptr = (fg_peak >= prop.occ_write_thresh) | (~st.hist_ptr_valid.any(dim=-1))
            ptr_upd = fifo_write_mask & do_ptr_t & is_vis_ptr
            if int(prop.max_ptr_history) > 1:
                p_pt = torch.cat([st.hist_ptr[:, :, 1:], pred_ptr], dim=2)
                p_pv = torch.cat([st.hist_ptr_valid[:, :, 1:], torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)], dim=2)
            else:
                p_pt = pred_ptr
                p_pv = torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)
            st.hist_ptr.copy_(torch.where(ptr_upd[:, :, None, None], p_pt, st.hist_ptr))
            st.hist_ptr_valid.copy_(torch.where(ptr_upd[:, :, None], p_pv, st.hist_ptr_valid))
            st.obj_slots.copy_(torch.where(new_seen[:, :, None, None], slots_after_p, st.obj_slots.to(dtype=st_dtype)))

        assert st.fifo_step is not None and st.prompt_step is not None
        pol = str(getattr(prop, "eval_mem_policy", "fifo"))
        mgap = int(getattr(prop, "eval_mem_min_gap", 3))
        if pol == "fifo" and is_v2:
            if int(prop.max_recent_frames) > 1:
                p_fk = torch.cat([st.fifo_k[:, :, 1:], k_bk.unsqueeze(2)], dim=2)
                p_fv = torch.cat([st.fifo_v[:, :, 1:], v_pred_tok.unsqueeze(2)], dim=2)
                p_fval = torch.cat([st.fifo_valid[:, :, 1:], torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)], dim=2)
            else:
                p_fk, p_fv = k_bk.unsqueeze(2), v_pred_tok.unsqueeze(2)
                p_fval = torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)
            st.fifo_k.copy_(torch.where(fifo_write_mask[:, :, None, None, None], p_fk, st.fifo_k))
            st.fifo_v.copy_(torch.where(fifo_write_mask[:, :, None, None, None], p_fv, st.fifo_v))
            st.fifo_valid.copy_(torch.where(fifo_write_mask[:, :, None], p_fval, st.fifo_valid))
        else:
            apply_eval_mem_policy_inplace(
                policy=pol,
                min_gap=mgap,
                static_fifo_k=st.fifo_k,
                static_fifo_v=st.fifo_v,
                static_fifo_valid=st.fifo_valid,
                static_fifo_step=st.fifo_step,
                static_prompt_step=st.prompt_step,
                static_fifo_qual=getattr(st, "fifo_qual", None),
                new_k_slot=k_bk.unsqueeze(2),
                new_v_slot=v_pred_tok.unsqueeze(2),
                hp_mask=hp_seen,
                wrote_mask=fifo_write_mask,
                cur_step_t=self.step_t,
                probs=probs,
            )
        st.sensory.copy_(torch.where(new_seen[:, :, None, None, None], sensory_after_p, st.sensory))
        st.has_seen.copy_(new_seen)
        self.step_t.add_(1)
        return logits, obj_logits

    def _run_static_s8corr_tick(
        self,
        f16: torch.Tensor,
        p8: torch.Tensor,
        p4: torch.Tensor,
        out_hw: tuple[int, int],
        prompt_mask: torch.Tensor | None,
        has_pm_t: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: torch.Tensor,
        st_dtype: torch.dtype,
        allow_prompts: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """100% pure-static CUDAGraph-safe tick for `MemoryBankAttentionPropagatorS8Corr` / `MS8Corr` / `MemS8` / `ReIDPtr`.

        Eliminates ALL dynamic host syncs, per-tick `build_2d_sincos_pos_emb`, per-tick `maybe_enable_blackwell_cudnn_sdpa`,
        Python `m_st.step_idx % mem_update_stride` branching (`feat_2d_pred` gated with device `do_fifo_t`), and
        Python `int(step_idx)` inside `apply_eval_mem_policy`!
        """
        prop = self.propagator
        st = self.state
        assert self.step_t is not None and self._pos2d_buf is not None
        m_st = st.mem_state
        c_st = st.corr_state
        p_st = st.ptr_state
        s8_st = st.s8_state

        b, d, h16, w16 = (int(s) for s in f16.shape)
        k = int(has_prompt.shape[1])
        bk = b * k
        n = h16 * w16
        m_rec = int(prop.max_recent_frames)
        has_pm_b = has_pm_t.to(dtype=torch.bool)
        if allow_prompts:
            hp_seen = has_prompt.to(dtype=torch.bool) & valid_objects.to(dtype=torch.bool)
            hp_inj = hp_seen & has_pm_b.view(1, 1)
        else:
            hp_seen = torch.zeros((b, k), dtype=torch.bool, device=f16.device)
            hp_inj = hp_seen
        f16_s = f16.to(dtype=st_dtype)
        p8_s = p8.to(dtype=st_dtype)
        p4_s = p4.to(dtype=st_dtype)

        # 1. AnchorCorr + MFBankCorr16 + DiscMFBankCorr16 + LocalCorrS8/MS8
        phi_cur, hc, wc = prop.corr16.encode_phi(f16_s, st_dtype)
        nc = hc * wc
        corr_2d = prop.corr16.compute_correspondence_maps(
            phi_cur=phi_cur, state=c_st, has_seen=m_st.has_seen,
            hc=hc, wc=wc, h16=h16, w16=w16, st_dtype=st_dtype,
        )
        extra_2d = prop.corr16.compute_mf_extra_maps(
            phi_cur=phi_cur, state=c_st, hc=hc, wc=wc, h16=h16, w16=w16, st_dtype=st_dtype,
        )
        z_cur, _disc_s16_map = prop.corr16.encode_disc_z_with_map(f16_s, hc, wc, st_dtype)
        disc_2d, p_disc_prev = prop.corr16.compute_disc_maps(
            z_cur=z_cur, state=c_st, hc=hc, wc=wc, h16=h16, w16=w16, st_dtype=st_dtype,
        )
        corr_q_tok, corr_out_2d = prop.corr16.fuse_disc_query_and_readout(corr_2d, extra_2d, disc_2d)

        phi_cur_s8 = prop.local_corr_s8.encode_phi_s8(p8_s)
        local_corr_s8 = prop.local_corr_s8.compute_local_maps(
            phi_cur_s8=phi_cur_s8,
            prev_prob_s8=c_st.prev_prob_s8,
            has_prev=c_st.has_prev,
            valid_objects=valid_objects,
            s8_state=s8_st,
            st_dtype=st_dtype,
        )

        # 2. Static MemCrossAttn (`0` `build_2d_sincos_pos_emb`, `0` `max_active_fifo_hint`, dummy valid sink!)
        pos2d = self._pos2d_buf
        k_frame = prop.key_enc(f16_s).to(dtype=st_dtype).reshape(b, d, n).transpose(1, 2) + pos2d
        q_frame = prop.query_enc(f16_s).to(dtype=st_dtype).reshape(b, d, n).transpose(1, 2) + pos2d
        k_bk = k_frame.unsqueeze(1).expand(b, k, n, d)
        q_bk = q_frame.unsqueeze(1).expand(b, k, n, d).reshape(bk, n, d) + corr_q_tok

        x = self._run_mem_cross_attn_static(
            q_bk=q_bk,
            prompt_k=m_st.prompt_k,
            prompt_v=m_st.prompt_v,
            fifo_k=m_st.fifo_k,
            fifo_v=m_st.fifo_v,
            has_seen=m_st.has_seen,
            fifo_valid=m_st.fifo_valid,
            hw=(h16, w16),
            st_dtype=st_dtype,
        )
        x = prop.obj_summary(x)
        readout_2d = x.transpose(1, 2).reshape(bk, d, h16, w16).to(dtype=st_dtype) + corr_out_2d
        sensory_prev = m_st.sensory.reshape(bk, d, h16, w16)
        sensory_cand = prop.sensory_gru(readout_2d, sensory_prev).to(dtype=st_dtype)
        readout_2d = prop.sensory_fuse(torch.cat([readout_2d, sensory_cand], dim=1)).to(dtype=st_dtype)
        readout = readout_2d.reshape(b, k, d, h16, w16)

        # 3. Branchless Prompt Injection (`0` `.any().item()`, exact `prompt_mask=None` preservation via `hp_inj`!)
        has_prompt_buf = allow_prompts and (prompt_mask is not None)
        if has_prompt_buf:
            assert prompt_mask is not None
            p_m = prompt_mask.to(device=f16.device, dtype=st_dtype)
            p_other = self._bvos.compute_other_masks(p_m, hp_inj)
            f16_bk = (
                f16_s
                if getattr(self.mask_encoder, "supports_kshared_f16", False)
                else f16_s.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
            )
            p_m_bk = p_m.reshape(bk, 1, out_hw[0], out_hw[1])
            if getattr(self.mask_encoder, "supports_comp_mem", False):
                p_comp_fg = self._comp.compute_competitor_max_masks(p_m, valid_objects=valid_objects, seen_objects=hp_inj)
                v_prompt = self.mask_encoder(
                    f16_bk, p_m_bk, p_other.reshape(bk, 1, out_hw[0], out_hw[1]),
                    comp_fg_mask=p_comp_fg.reshape(bk, 1, out_hw[0], out_hw[1]),
                ).to(dtype=st_dtype).reshape(b, k, d, h16, w16)
            else:
                v_prompt = self.mask_encoder(
                    f16_bk, p_m_bk, p_other.reshape(bk, 1, out_hw[0], out_hw[1]),
                ).to(dtype=st_dtype).reshape(b, k, d, h16, w16)
            prompt_dual = self._tma._dual_area_max_mask(p_m_bk, hc, wc).reshape(b, k, 2, nc).transpose(-2, -1).to(dtype=st_dtype)
            prompt_mask_s16 = F.interpolate(p_m_bk.float(), size=(h16, w16), mode="area").reshape(b, k, h16, w16)
            raw_cent = self._tma.ObjPtrCrossAttnModule._mask_centroid(prompt_mask_s16, st_dtype)
            cur_prompt_centroid = torch.where(has_pm_b.view(1, 1, 1), raw_cent, torch.zeros_like(raw_cent))
            hp_sp = hp_inj[:, :, None, None, None]
            readout = torch.where(hp_sp, v_prompt, readout)
            sensory_after_p = torch.where(hp_sp, v_prompt, sensory_cand.reshape(b, k, d, h16, w16))
        else:
            v_prompt = None
            prompt_dual = None
            prompt_mask_s16 = None
            cur_prompt_centroid = torch.zeros((b, k, 2), device=f16.device, dtype=st_dtype)
            sensory_after_p = sensory_cand.reshape(b, k, d, h16, w16)

        # 3b. Long-Horizon ObjPtrBank Spatial Cross-Attn + Masked K-Object ObjCrossAttn
        new_seen = m_st.has_seen | hp_seen
        active_objects = valid_objects & new_seen
        has_seen_prev_valid = m_st.has_seen & valid_objects
        if getattr(prop.obj_ptr, "supports_reid_slots", False):
            reid_z_pix = prop.obj_ptr._encode_reid_pix(f16_s)
            readout = prop.obj_ptr.read_and_negotiate(
                readout=readout, f16=f16_s, ptr_state=p_st,
                has_seen_prev=has_seen_prev_valid, active_objects=active_objects,
                cur_prompt_centroid=cur_prompt_centroid, hp_mask=hp_seen, st_dtype=st_dtype, z_pix=reid_z_pix,
            )
        else:
            reid_z_pix = None
            readout = prop.obj_ptr.read_and_negotiate(
                readout=readout, f16=f16_s, ptr_state=p_st,
                has_seen_prev=has_seen_prev_valid, active_objects=active_objects,
                cur_prompt_centroid=cur_prompt_centroid, hp_mask=hp_seen, st_dtype=st_dtype,
            )

        # 4. Mask Decode
        h8, w8 = int(p8_s.shape[-2]), int(p8_s.shape[-1])
        if getattr(self.mask_decoder, "accepts_flow_prior", False):
            warped_prev_s8, prev_flow_conf_s8 = self._tma._warp_prev_mask_s8(
                prev_prob_s8=c_st.prev_prob_s8, corr_2d=corr_2d, has_prev=c_st.has_prev, h8=h8, w8=w8,
            )
            if getattr(self.mask_decoder, "supports_comp_ic2", False):
                obj_logits, _ = self.mask_decoder(
                    readout=readout, f16=f16_s, p8=p8_s, p4=p4_s, out_hw=out_hw,
                    return_aux=False, valid_objects=valid_objects, seen_objects=new_seen,
                    warped_prev_s8=warped_prev_s8, prev_flow_conf_s8=prev_flow_conf_s8,
                    return_pass1=False, local_corr_s8=local_corr_s8,
                    corr_2d=corr_2d, disc_2d=disc_2d, prompt_ptr=p_st.prompt_ptr,
                    has_seen_prev=has_seen_prev_valid & (~hp_seen),
                )
            elif getattr(self.mask_decoder, "supports_s8_corr", False):
                obj_logits, _ = self.mask_decoder(
                    readout=readout, f16=f16_s, p8=p8_s, p4=p4_s, out_hw=out_hw,
                    return_aux=False, valid_objects=valid_objects, seen_objects=new_seen,
                    warped_prev_s8=warped_prev_s8, prev_flow_conf_s8=prev_flow_conf_s8,
                    return_pass1=False, local_corr_s8=local_corr_s8,
                )
            else:
                obj_logits, _ = self.mask_decoder(
                    readout=readout, f16=f16_s, p8=p8_s, p4=p4_s, out_hw=out_hw,
                    return_aux=False, valid_objects=valid_objects, seen_objects=new_seen,
                    warped_prev_s8=warped_prev_s8, prev_flow_conf_s8=prev_flow_conf_s8,
                    return_pass1=False,
                )
        else:
            obj_logits, _ = self.mask_decoder(
                readout=readout, f16=f16_s, p8=p8_s, p4=p4_s, out_hw=out_hw, return_aux=False,
            )
        logits = self._bvos.soft_aggregate_logits(obj_logits, valid_objects=valid_objects, seen_objects=new_seen)

        # 5. Quality head + write modulation
        probs = torch.softmax(logits.float(), dim=1)[:, 1:].to(dtype=st_dtype)
        probs_bk = probs.reshape(bk, 1, out_hw[0], out_hw[1])
        pred_dual = self._tma._dual_area_max_mask(probs_bk, hc, wc).reshape(b, k, 2, nc).transpose(-2, -1).to(dtype=st_dtype)
        if (hc, wc) == (h16, w16):
            pred_mask_s16 = pred_dual[..., 0].reshape(b, k, h16, w16)
        else:
            pred_mask_s16 = F.interpolate(probs_bk.float(), size=(h16, w16), mode="area").reshape(b, k, h16, w16)
        max_p = pred_dual[..., 1].float().amax(dim=-1)
        area_s16 = pred_mask_s16.float().sum(dim=(-2, -1))
        pred_iou, pred_occ = prop.mem_quality(
            readout=readout, probs_s16=pred_mask_s16, max_p_s16=max_p, area_s16=area_s16,
            corr_2d=corr_2d, disc_2d=disc_2d, prompt_ptr=p_st.prompt_ptr,
            has_seen_prev=has_seen_prev_valid, active_objects=active_objects, st_dtype=st_dtype,
        )
        is_conf_vis_base = new_seen & (~hp_seen) & (max_p >= prop.prev_vis_conf_thresh) & (area_s16 >= prop.prev_vis_min_area)
        write_scale, is_conf_vis, qual_ok, q_score, gate_pos = prop.mem_quality.compute_write_modulation_v2(
            pred_iou=pred_iou, pred_occ=pred_occ, is_conf_vis_base=is_conf_vis_base,
        )

        # 6. In-place static buffer updates (`0` dynamic address changes, `0` Python `step_idx % stride`!)
        phi_cur_exp = phi_cur.unsqueeze(1).expand(b, k, nc, prop.corr16.corr_dim)
        if v_prompt is not None and prompt_dual is not None:
            v_prompt_tok = v_prompt.reshape(b, k, d, n).transpose(-2, -1)
            hp_tok = hp_inj[:, :, None, None]
            m_st.prompt_k.copy_(torch.where(hp_tok, k_bk, m_st.prompt_k))
            m_st.prompt_v.copy_(torch.where(hp_tok, v_prompt_tok, m_st.prompt_v))
            c_st.anchor_phi.copy_(torch.where(hp_tok, phi_cur_exp, c_st.anchor_phi))
            c_st.anchor_mask.copy_(torch.where(hp_tok, prompt_dual, c_st.anchor_mask))

        cur_dual = torch.where(hp_inj[:, :, None, None], prompt_dual, pred_dual) if prompt_dual is not None else pred_dual
        next_prev_mask = torch.where(new_seen[:, :, None, None], cur_dual, c_st.prev_mask)
        h8_st, w8_st = int(c_st.prev_prob_s8.shape[-2]), int(c_st.prev_prob_s8.shape[-1])
        cur_full_mask = (
            torch.where(hp_inj[:, :, None, None], prompt_mask.to(device=f16.device, dtype=torch.float32), probs.float())
            if has_prompt_buf and prompt_mask is not None
            else probs.float()
        )
        cur_prob_s8 = F.interpolate(
            cur_full_mask.reshape(bk, 1, out_hw[0], out_hw[1]), size=(h8_st, w8_st), mode="area",
        ).reshape(b, k, h8_st, w8_st).to(dtype=st_dtype)
        next_prev_prob_s8 = torch.where(new_seen[:, :, None, None], cur_prob_s8, c_st.prev_prob_s8)

        do_vis_upd = hp_seen | is_conf_vis
        vis_upd_tok = do_vis_upd[:, :, None, None]
        next_prev_vis_phi = torch.where(vis_upd_tok, phi_cur_exp, c_st.prev_vis_phi)
        next_prev_vis_mask = torch.where(vis_upd_tok, cur_dual, c_st.prev_vis_mask)
        next_has_prev_vis = c_st.has_prev_vis | do_vis_upd
        next_prev_vis_age = torch.where(
            do_vis_upd,
            torch.zeros_like(c_st.prev_vis_age),
            (c_st.prev_vis_age + c_st.has_prev_vis.to(dtype=torch.int32)).clamp_max(1000),
        )

        next_disc_w, next_disc_b, next_disc_w0, next_disc_b0, next_disc_cov = prop.corr16.update_fast_weights(
            z_cur=z_cur, cur_dual=cur_dual, p_disc_prev=p_disc_prev,
            hp_mask=hp_inj, is_conf_vis=is_conf_vis, new_seen=new_seen,
            hc=hc, wc=wc, state=c_st, st_dtype=st_dtype,
            run_imprint=has_prompt_buf, run_online=True,
        )

        # Device-tensor `do_fifo_t` cadence (`0` Python `step_idx % mem_update_stride` branch!)
        do_fifo_t = ((self.step_t.reshape(1, 1) % self.mem_update_stride) == 0)
        non_prompt_seen = new_seen & (~hp_seen)
        fifo_write_mask = non_prompt_seen & qual_ok & do_fifo_t

        pred_other = self._bvos.compute_other_masks(probs, valid_objects)
        f16_bk = (
            f16_s
            if getattr(self.mask_encoder, "supports_kshared_f16", False)
            else f16_s.unsqueeze(1).expand(b, k, d, h16, w16).reshape(bk, d, h16, w16)
        )
        if getattr(self.mask_encoder, "supports_comp_mem", False):
            pred_comp_fg = self._comp.compute_competitor_max_masks(probs, valid_objects=valid_objects, seen_objects=new_seen)
            v_pred = self.mask_encoder(
                f16_bk, probs_bk, pred_other.reshape(bk, 1, out_hw[0], out_hw[1]),
                comp_fg_mask=pred_comp_fg.reshape(bk, 1, out_hw[0], out_hw[1]),
            ).to(dtype=st_dtype).reshape(b, k, d, h16, w16)
        else:
            v_pred = self.mask_encoder(
                f16_bk, probs_bk, pred_other.reshape(bk, 1, out_hw[0], out_hw[1]),
            ).to(dtype=st_dtype).reshape(b, k, d, h16, w16)
        v_pred_gated = (v_pred * write_scale.to(dtype=st_dtype)[:, :, None, None, None]).to(dtype=st_dtype)
        v_pred_tok = v_pred_gated.reshape(b, k, d, n).transpose(-2, -1)

        pol = str(getattr(prop, "eval_mem_policy", "fifo")).strip().lower() or "fifo"
        if pol == "fifo":
            fifo_qual_cur = st.fifo_qual.to(dtype=st_dtype)
            if m_rec > 1:
                recency = (torch.arange(m_rec, device=f16.device, dtype=torch.float32) * (1e-3 / float(m_rec))).view(1, 1, m_rec)
                valid_score = gate_pos.detach() * fifo_qual_cur.float().clamp(0.0, 1.0) + recency
                slot_scores = torch.where(m_st.fifo_valid, valid_score, -2.0 + recency)
                evict_idx = slot_scores.argmin(dim=2)
                r_grid = torch.arange(m_rec - 1, device=f16.device, dtype=torch.long).view(1, 1, m_rec - 1)
                keep_idx = r_grid + (r_grid >= evict_idx.unsqueeze(-1)).to(dtype=torch.long)
                kept_k = torch.gather(m_st.fifo_k, 2, keep_idx[:, :, :, None, None].expand(b, k, m_rec - 1, n, d))
                kept_v = torch.gather(m_st.fifo_v, 2, keep_idx[:, :, :, None, None].expand(b, k, m_rec - 1, n, d))
                kept_valid = torch.gather(m_st.fifo_valid, 2, keep_idx)
                kept_qual = torch.gather(fifo_qual_cur, 2, keep_idx)
                pushed_k = torch.cat([kept_k, k_bk.unsqueeze(2)], dim=2)
                pushed_v = torch.cat([kept_v, v_pred_tok.unsqueeze(2)], dim=2)
                pushed_valid = torch.cat([kept_valid, torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)], dim=2)
                pushed_qual = torch.cat([kept_qual, q_score.detach().to(dtype=st_dtype).unsqueeze(2)], dim=2)
            else:
                pushed_k = k_bk.unsqueeze(2)
                pushed_v = v_pred_tok.unsqueeze(2)
                pushed_valid = torch.ones((b, k, 1), dtype=torch.bool, device=f16.device)
                pushed_qual = q_score.detach().to(dtype=st_dtype).unsqueeze(2)
            upd_tok = fifo_write_mask[:, :, None, None, None]
            upd_v = fifo_write_mask[:, :, None]
            m_st.fifo_k.copy_(torch.where(upd_tok, pushed_k, m_st.fifo_k))
            m_st.fifo_v.copy_(torch.where(upd_tok, pushed_v, m_st.fifo_v))
            m_st.fifo_valid.copy_(torch.where(upd_v, pushed_valid, m_st.fifo_valid))
            st.fifo_qual.copy_(torch.where(upd_v, pushed_qual, fifo_qual_cur))
        else:
            assert m_st.fifo_step is not None and m_st.prompt_step is not None
            apply_eval_mem_policy_inplace(
                policy=pol,
                min_gap=int(prop.eval_mem_min_gap),
                static_fifo_k=m_st.fifo_k,
                static_fifo_v=m_st.fifo_v,
                static_fifo_valid=m_st.fifo_valid,
                static_fifo_step=m_st.fifo_step,
                static_prompt_step=m_st.prompt_step,
                static_fifo_qual=st.fifo_qual,
                new_k_slot=k_bk.unsqueeze(2),
                new_v_slot=v_pred_tok.unsqueeze(2),
                hp_mask=hp_seen,
                wrote_mask=fifo_write_mask,
                cur_step_t=self.step_t,
                probs=probs,
                q_cur=q_score,
            )

        # Note `TMA:7090,7156`: when `do_fifo_write & has_non_prompt` is False, `v_pred_gated` was None so `feat_2d_pred = readout`!
        has_any_np = non_prompt_seen.any()
        use_v_pred = (do_fifo_t & has_any_np)[:, :, None, None, None]
        feat_2d_pred = torch.where(use_v_pred, v_pred_gated, readout)
        if getattr(prop.obj_ptr, "supports_reid_slots", False):
            next_ptr_state = prop.obj_ptr.update_ptr_state(
                ptr_state=p_st, feat_2d_prompt=v_prompt, prompt_mask_s16=prompt_mask_s16,
                feat_2d_pred=feat_2d_pred, pred_mask_s16=pred_mask_s16,
                hp_mask=hp_inj, is_conf_vis=is_conf_vis, st_dtype=st_dtype,
                run_online=True, f16=f16_s, new_seen=active_objects, q_score=q_score, z_pix=reid_z_pix,
            )
        else:
            next_ptr_state = prop.obj_ptr.update_ptr_state(
                ptr_state=p_st, feat_2d_prompt=v_prompt, prompt_mask_s16=prompt_mask_s16,
                feat_2d_pred=feat_2d_pred, pred_mask_s16=pred_mask_s16,
                hp_mask=hp_inj, is_conf_vis=is_conf_vis, st_dtype=st_dtype, run_online=True,
            )

        base_next_s8 = prop.local_corr_s8.pack_next_state(phi_cur_s8=phi_cur_s8, state=s8_st, st_dtype=st_dtype)
        if getattr(prop, "supports_mems8", False) and hasattr(prop.local_corr_s8, "push_bank"):
            q_cur_s8 = (pred_iou.float() * torch.sigmoid(pred_occ.float())).clamp(0.0, 1.0)
            q_cur_s8 = torch.where(hp_seen, torch.ones_like(q_cur_s8), q_cur_s8).detach()
            next_s8_state = prop.local_corr_s8.push_bank(
                old_state=s8_st,
                next_base=base_next_s8,
                old_prev_prob_s8=c_st.prev_prob_s8,
                old_has_prev=c_st.has_prev,
                q_cur=q_cur_s8,
                st_dtype=st_dtype,
            )
        else:
            next_s8_state = base_next_s8

        m_st.sensory.copy_(torch.where(new_seen[:, :, None, None, None], sensory_after_p, m_st.sensory))
        m_st.has_seen.copy_(new_seen)

        c_st.prev_phi.copy_(phi_cur.to(dtype=st_dtype))
        c_st.prev_mask.copy_(next_prev_mask)
        c_st.has_prev.copy_(new_seen)
        c_st.prev_vis_phi.copy_(next_prev_vis_phi)
        c_st.prev_vis_mask.copy_(next_prev_vis_mask)
        c_st.has_prev_vis.copy_(next_has_prev_vis)
        c_st.prev_vis_age.copy_(next_prev_vis_age)
        c_st.disc_w.copy_(next_disc_w)
        c_st.disc_b.copy_(next_disc_b)
        c_st.disc_w0.copy_(next_disc_w0)
        c_st.disc_b0.copy_(next_disc_b0)
        c_st.disc_cov_diag.copy_(next_disc_cov)
        c_st.prev_prob_s8.copy_(next_prev_prob_s8)

        for f_i in dataclasses.fields(p_st):
            getattr(p_st, f_i.name).copy_(getattr(next_ptr_state, f_i.name))
        for f_i in dataclasses.fields(s8_st):
            getattr(s8_st, f_i.name).copy_(getattr(next_s8_state, f_i.name))

        self.step_t.add_(1)
        return logits, obj_logits

    def _dispatch_tick(
        self,
        f16: torch.Tensor,
        p8: torch.Tensor,
        p4: torch.Tensor,
        out_hw: tuple[int, int],
        prompt_mask: torch.Tensor | None,
        has_pm_t: torch.Tensor,
        has_prompt: torch.Tensor,
        valid_objects: torch.Tensor,
        st_dtype: torch.dtype,
        allow_prompts: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if hasattr(self.state, "corr_state") and hasattr(self.state, "s8_state"):
            return self._run_static_s8corr_tick(
                f16, p8, p4, out_hw, prompt_mask, has_pm_t, has_prompt, valid_objects, st_dtype, allow_prompts
            )
        return self._run_static_base_or_v2_tick(
            f16, p8, p4, out_hw, prompt_mask, has_pm_t, has_prompt, valid_objects, st_dtype, allow_prompts
        )

    def _snapshot_state_leaves(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        snaps: list[tuple[torch.Tensor, torch.Tensor]] = []
        seen: set[int] = set()

        def _walk(obj: Any) -> None:
            if isinstance(obj, torch.Tensor):
                if id(obj) not in seen:
                    seen.add(id(obj))
                    snaps.append((obj, obj.clone()))
            elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
                for f_i in dataclasses.fields(obj):
                    _walk(getattr(obj, f_i.name))

        _walk(self.step_t)
        _walk(self.state)
        return snaps

    @torch.inference_mode()
    def step(
        self,
        f16: torch.Tensor,
        p8: torch.Tensor,
        p4: torch.Tensor,
        out_hw: tuple[int, int],
        *,
        prompt_mask: torch.Tensor | None = None,
        has_prompt: torch.Tensor,
        valid_objects: torch.Tensor | None = None,
        clone_outputs: bool = True,
    ) -> dict[str, Any]:
        """Execute 1 propagator tick under full static CUDA-Graph contract (`0.0` CG-vs-eager diff!).

        Note on `clone_outputs`:
            By default (`clone_outputs=True`), returned `logits` & `obj_logits` own fresh buffers safe to retain
            across subsequent ticks. Passing `clone_outputs=False` returns zero-copy views into static CUDAGraph
            output buffers that are overwritten on the next `step()` / `reset()` / `close()` call.
        """
        with self._engine_lock:
            if self._closed:
                raise RuntimeError("G28B2StaticPropagatorGraphEngine.close() was already called")
            if self.state is None or self._bound_sig is None or self.step_t is None:
                raise RuntimeError("Call engine.reset(...) before engine.step(...)")
            if self.propagator.training or self.mask_encoder.training or self.mask_decoder.training:
                raise ValueError("G28B2StaticPropagatorGraphEngine requires eval() modules")
            self._validate_modules_locked()

            b, k, h16, w16, oh, ow, dev, st_dtype, bound_struct_sig, bound_exec_pol_sig = self._bound_sig
            if tuple(int(s) for s in out_hw) != (oh, ow):
                raise ValueError(f"out_hw {out_hw} != bound {(oh, ow)}; call reset() first")

            for fnm, ft in (("f16", f16), ("p8", p8), ("p4", p4)):
                if not isinstance(ft, torch.Tensor):
                    raise TypeError(f"{fnm} must be a torch.Tensor, got {type(ft)!r}")
                if ft.dtype not in _REAL_FLOAT_DTYPES:
                    raise TypeError(f"{fnm} must be a real floating-point Tensor, got {ft.dtype}")
                _check_tensor_storage_bounds(ft, fnm)
                if _normalize_device(ft.device) != dev:
                    raise ValueError(f"{fnm} device {ft.device} != bound {dev}")

            d_mem = int(self.propagator.mem_dim)
            if f16.ndim != 4 or tuple(int(s) for s in f16.shape) != (b, d_mem, h16, w16):
                raise ValueError(f"Expected f16 shape {(b, d_mem, h16, w16)}, got {tuple(f16.shape)}")
            if p8.ndim != 4 or int(p8.shape[0]) != b or min(int(s) for s in p8.shape[1:]) <= 0:
                raise ValueError(f"Expected 4D p8 with batch B={b} and positive dims, got {tuple(p8.shape)}")
            if p4.ndim != 4 or int(p4.shape[0]) != b or min(int(s) for s in p4.shape[1:]) <= 0:
                raise ValueError(f"Expected 4D p4 with batch B={b} and positive dims, got {tuple(p4.shape)}")

            if not isinstance(has_prompt, torch.Tensor) or has_prompt.is_complex():
                raise TypeError(f"has_prompt must be a real/bool Tensor, got {type(has_prompt)!r}")
            _check_tensor_storage_bounds(has_prompt, "has_prompt")
            if has_prompt.ndim != 2 or tuple(int(s) for s in has_prompt.shape) != (b, k):
                raise ValueError(
                    f"Expected exact has_prompt shape {(b, k)} (broadcast shapes rejected), got {tuple(has_prompt.shape)}"
                )
            if has_prompt.device.type == "cuda" and _normalize_device(has_prompt.device) != dev:
                raise ValueError(f"has_prompt device {has_prompt.device} != bound {dev}")

            if valid_objects is not None:
                if not isinstance(valid_objects, torch.Tensor) or valid_objects.is_complex():
                    raise TypeError(f"valid_objects must be a real/bool Tensor, got {type(valid_objects)!r}")
                _check_tensor_storage_bounds(valid_objects, "valid_objects")
                if valid_objects.ndim != 2 or tuple(int(s) for s in valid_objects.shape) != (b, k):
                    raise ValueError(
                        f"Expected exact valid_objects shape {(b, k)} (broadcast shapes rejected), got {tuple(valid_objects.shape)}"
                    )
                if valid_objects.device.type == "cuda" and _normalize_device(valid_objects.device) != dev:
                    raise ValueError(f"valid_objects device {valid_objects.device} != bound {dev}")

            if prompt_mask is not None:
                if not isinstance(prompt_mask, torch.Tensor) or prompt_mask.is_complex():
                    raise TypeError(f"prompt_mask must be a real/bool Tensor, got {type(prompt_mask)!r}")
                _check_tensor_storage_bounds(prompt_mask, "prompt_mask")
                if prompt_mask.ndim != 4 or tuple(int(s) for s in prompt_mask.shape) != (b, k, oh, ow):
                    raise ValueError(
                        f"Expected exact prompt_mask shape {(b, k, oh, ow)} (broadcast shapes rejected), got {tuple(prompt_mask.shape)}"
                    )
                if prompt_mask.device.type == "cuda" and _normalize_device(prompt_mask.device) != dev:
                    raise ValueError(f"prompt_mask device {prompt_mask.device} != bound {dev}")

            cur_step = self.step_idx
            feat_shapes = (tuple(int(s) for s in p8.shape), tuple(int(s) for s in p4.shape))
            if cur_step == 0 or self._bound_feat_shapes is None:
                if self._bound_feat_shapes is not None and self._bound_feat_shapes != feat_shapes:
                    with _maybe_cuda_device(dev):
                        self._drop_cudagraph_locked()
                self._bound_feat_shapes = feat_shapes
            elif self._bound_feat_shapes != feat_shapes:
                raise ValueError(
                    f"p8/p4 feature shapes changed mid-clip from {self._bound_feat_shapes} to {feat_shapes}; call reset() first"
                )

            with _maybe_cuda_device(dev):
                mods_tuple = (self.propagator, self.mask_encoder, self.mask_decoder)
                cur_mod_sig = _compute_modules_signature(mods_tuple)
                cur_struct_sig = self._state_struct_sig()
                cur_exec_pol_sig = self._exec_policy_sig()
                if cur_struct_sig != bound_struct_sig:
                    self._drop_cudagraph_locked()
                    raise RuntimeError(
                        "Propagator state dimensions changed after reset(); call engine.reset(...) first"
                    )
                if (
                    cur_mod_sig != self._bound_mod_sig
                    or cur_exec_pol_sig != bound_exec_pol_sig
                    or self._dirty_epoch != self._bound_dirty_epoch
                ):
                    self._drop_cudagraph_locked()
                    if cur_step > 0:
                        raise RuntimeError(
                            "Propagator weights, buffers, or execution policy changed mid-clip (step_idx > 0); "
                            "call engine.reset(...) first"
                        )
                    self._bound_mod_sig = cur_mod_sig
                    self._bound_dirty_epoch = self._dirty_epoch
                    self._bound_sig = (b, k, h16, w16, oh, ow, dev, st_dtype, cur_struct_sig, cur_exec_pol_sig)
                    with torch.inference_mode(False), torch.no_grad():
                        self._ensure_state_metadata_tensors(self.state, b, k, int(self.propagator.max_recent_frames), dev)

                cur_s = self._sync_stream_entry(dev)
                try:
                    f16_c = _materialize_clean(f16)
                    p8_c = _materialize_clean(p8)
                    p4_c = _materialize_clean(p4)
                    vo = (
                        torch.ones((b, k), dtype=torch.bool, device=dev)
                        if valid_objects is None
                        else _materialize_clean(valid_objects).to(device=dev, dtype=torch.bool)
                    )
                    hp = _materialize_clean(has_prompt).to(device=dev, dtype=torch.bool)
                    allow_prompts_tick = (cur_step == 0) or self.allow_midstream_prompts
                    has_pm_bool = bool(allow_prompts_tick and (prompt_mask is not None))
                    has_pm_cur = (
                        torch.ones((1,), dtype=torch.bool, device=dev)
                        if has_pm_bool
                        else torch.zeros((1,), dtype=torch.bool, device=dev)
                    )
                    if allow_prompts_tick:
                        if self.allow_midstream_prompts:
                            pm = (
                                torch.zeros((b, k, oh, ow), device=dev, dtype=st_dtype)
                                if prompt_mask is None
                                else _materialize_clean(prompt_mask).to(device=dev, dtype=st_dtype)
                            )
                        else:
                            pm = _materialize_clean(prompt_mask).to(device=dev, dtype=st_dtype) if prompt_mask is not None else None
                    else:
                        pm = None

                    any_hooks = any(
                        _model_has_any_hooks(mod) for mod in (self.propagator, self.mask_encoder, self.mask_decoder)
                    )
                    param_dt = _first_floating_param_dtype(mods_tuple, default=st_dtype)
                    ext_ac = bool(torch.is_autocast_enabled(dev.type))
                    need_ac = ext_ac or (param_dt != st_dtype and st_dtype in (torch.bfloat16, torch.float16))
                    ac_dt = torch.get_autocast_dtype(dev.type) if ext_ac else st_dtype
                    can_cg = bool(
                        self.cuda_graph
                        and dev.type == "cuda"
                        and (self.allow_midstream_prompts or cur_step >= 1)
                        and (not torch.cuda.is_current_stream_capturing())
                        and (not any_hooks)
                    )

                    if can_cg:
                        cg_key = (
                            self._bound_sig,
                            self._bound_feat_shapes,
                            cur_mod_sig,
                            bool(need_ac),
                            ac_dt,
                            bool(allow_prompts_tick),
                        )
                        if self._cg is None or self._cg_key != cg_key:
                            self._drop_cudagraph_locked()
                            if self._cg_stream is None or self._cg_stream.device != dev:
                                self._cg_stream = torch.cuda.Stream(device=dev)
                            gs = self._cg_stream
                            snaps = self._snapshot_state_leaves()
                            with torch.inference_mode(False), torch.no_grad():
                                in_bufs: dict[str, torch.Tensor] = {
                                    "f16": f16_c.to(dtype=st_dtype).detach().clone(),
                                    "p8": p8_c.to(dtype=st_dtype).detach().clone(),
                                    "p4": p4_c.to(dtype=st_dtype).detach().clone(),
                                    "hp": hp.detach().clone(),
                                    "vo": vo.detach().clone(),
                                    "has_pm": has_pm_cur.detach().clone(),
                                }
                                if allow_prompts_tick and pm is not None:
                                    in_bufs["pm"] = pm.detach().clone()

                            assert cur_s is not None
                            gs.wait_stream(cur_s)
                            with torch.cuda.stream(gs), torch.amp.autocast(device_type="cuda", dtype=ac_dt, enabled=need_ac):
                                for _ in range(2):
                                    _ = self._dispatch_tick(
                                        in_bufs["f16"], in_bufs["p8"], in_bufs["p4"], (oh, ow),
                                        in_bufs.get("pm"), in_bufs["has_pm"], in_bufs["hp"], in_bufs["vo"],
                                        st_dtype, allow_prompts_tick,
                                    )
                                    for dst, bak in snaps:
                                        dst.copy_(bak)

                            cg = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(cg, stream=gs), torch.amp.autocast(device_type="cuda", dtype=ac_dt, enabled=need_ac):
                                g_logits, g_obj = self._dispatch_tick(
                                    in_bufs["f16"], in_bufs["p8"], in_bufs["p4"], (oh, ow),
                                    in_bufs.get("pm"), in_bufs["has_pm"], in_bufs["hp"], in_bufs["vo"],
                                    st_dtype, allow_prompts_tick,
                                )
                            cur_s.wait_stream(gs)
                            for dst, bak in snaps:
                                dst.copy_(bak)

                            self._cg = cg
                            self._cg_key = cg_key
                            self._cg_inputs = in_bufs
                            self._cg_outputs = {"logits": g_logits, "obj_logits": g_obj}
                            _bump_stat("propagator_cg_captures")

                        assert self._cg is not None and self._cg_inputs is not None and self._cg_outputs is not None
                        self._cg_inputs["f16"].copy_(f16_c.to(dtype=st_dtype))
                        self._cg_inputs["p8"].copy_(p8_c.to(dtype=st_dtype))
                        self._cg_inputs["p4"].copy_(p4_c.to(dtype=st_dtype))
                        self._cg_inputs["hp"].copy_(hp)
                        self._cg_inputs["vo"].copy_(vo)
                        self._cg_inputs["has_pm"].copy_(has_pm_cur)
                        if "pm" in self._cg_inputs:
                            if pm is not None:
                                self._cg_inputs["pm"].copy_(pm)
                            else:
                                self._cg_inputs["pm"].zero_()
                        self._cg.replay()
                        _bump_stat("propagator_cg_replays")
                        logits_out = self._cg_outputs["logits"]
                        obj_out = self._cg_outputs["obj_logits"]
                        used_cg = True
                    else:
                        with torch.amp.autocast(device_type=dev.type, dtype=ac_dt, enabled=need_ac):
                            logits_out, obj_out = self._dispatch_tick(
                                f16_c.to(dtype=st_dtype), p8_c.to(dtype=st_dtype), p4_c.to(dtype=st_dtype), (oh, ow),
                                pm, has_pm_cur, hp, vo, st_dtype, allow_prompts_tick,
                            )
                        used_cg = False

                    self.step_idx = cur_step + 1
                    m_st = self.state if not hasattr(self.state, "mem_state") else self.state.mem_state
                    m_st.step_idx = self.step_idx
                    return {
                        "logits": logits_out.clone() if clone_outputs else logits_out,
                        "obj_logits": obj_out.clone() if clone_outputs else obj_out,
                        "cuda_graph": used_cg,
                        "step_idx": cur_step,
                    }
                finally:
                    self._sync_stream_exit(cur_s, dev)

    @property
    def graph_active(self) -> bool:
        with self._engine_lock:
            return self._cg is not None

    def close(self) -> None:
        """Release captured CUDAGraphs, hooks, static state buffers, and module references (`0` reference leaks)."""
        with self._engine_lock:
            with _maybe_cuda_device(self._bound_device):
                if self._hook_finalizer is not None and self._hook_finalizer.alive:
                    self._hook_finalizer()
                else:
                    _cleanup_hook_handles(self._hook_handles)
                self._hook_finalizer = None
                self._drop_cudagraph_locked(suppress_fence_errors=True)
                self._fence_before_storage_release(suppress_errors=True)
                self._inf_tensor_snaps.clear()
                self._cg_stream = None
                self._last_done_event = None
                self._last_event_device = None
                self._last_stream_id = None
                self.state = None
                self._pos2d_buf = None
                self.step_t = None
                self._bound_sig = None
                self._bound_state_struct_sig = None
                self._bound_device = None
                self._bound_mod_sig = None
                self._bound_feat_shapes = None
                self.propagator = None  # type: ignore[assignment]
                self.mask_encoder = None  # type: ignore[assignment]
                self.mask_decoder = None  # type: ignore[assignment]
                self._closed = True

    def __enter__(self) -> G28B2StaticPropagatorGraphEngine:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


# =============================================================================
# 6. `sm_103a` PTX Hardware Audit (`ptxas -O3` & `--regAllocOptLevel=2`, 0/0/0 B Spills, <=128-Reg MFBank)
# =============================================================================

_RE_PTX_REGS = re.compile(r"Used\s+(\d+)\s+registers")
_RE_PTX_SPILL = re.compile(r"(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads")
_RE_PTX_STACK = re.compile(r"(\d+)\s+bytes\s+stack\s+frame")
_RE_PTX_SMEM = re.compile(r"(\d+)\s+bytes\s+smem")
_RE_DIV64 = re.compile(r"\b(?:div|rem)\.(?:s64|u64)\b")
_RE_ATOM = re.compile(r"\b(?:atom|red)\.")
_RE_PRED_BAR = re.compile(r"@%p\d+\s+bar\.sync\b")


def _find_ptxas_bin() -> str:
    try:
        from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_path

        p_bw = ptxas_path()
        if p_bw and os.path.isfile(p_bw) and os.access(p_bw, os.X_OK):
            return os.path.abspath(p_bw)
    except Exception:
        pass
    if _HAS_TRITON:
        for bname in ("ptxas-blackwell", "ptxas"):
            tri_ptxas = Path(triton.__file__).resolve().parent / "backends" / "nvidia" / "bin" / bname
            if tri_ptxas.is_file() and os.access(tri_ptxas, os.X_OK):
                return str(tri_ptxas)
    for cand in (
        shutil.which("ptxas-blackwell"),
        shutil.which("ptxas"),
        "/usr/local/cuda/bin/ptxas",
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return os.path.abspath(cand)
    raise FileNotFoundError("Could not locate ptxas-blackwell / ptxas binary for sm_103a PTX audit")


def _run_ptxas_check(ptxas_bin: str, ptx_path: str, extra_flags: Sequence[str]) -> dict[str, int]:
    cmd = [ptxas_bin, "-arch=sm_103a", "-O3", "-v", *extra_flags, ptx_path, "-o", os.devnull]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    msg = (proc.stderr or "") + "\n" + (proc.stdout or "")
    if proc.returncode != 0:
        raise RuntimeError(f"ptxas failed ({cmd}):\n{msg}")
    m_reg = _RE_PTX_REGS.search(msg)
    m_sp = _RE_PTX_SPILL.search(msg)
    m_st = _RE_PTX_STACK.search(msg)
    m_sm = _RE_PTX_SMEM.search(msg)
    return {
        "regs": int(m_reg.group(1)) if m_reg else 0,
        "spill_stores_B": int(m_sp.group(1)) if m_sp else 0,
        "spill_loads_B": int(m_sp.group(2)) if m_sp else 0,
        "stack_B": int(m_st.group(1)) if m_st else 0,
        "smem_B": int(m_sm.group(1)) if m_sm else 0,
    }


def _extract_nonneg_int_shared(val: Any, source_desc: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise RuntimeError(f"Invalid dynamic SMEM 'shared' metadata ({val!r}) in {source_desc}")
    return int(val)


def _read_sibling_ptx_dyn_smem(ptx_p: Path) -> int:
    meta_p = ptx_p.with_suffix(".json")
    if not meta_p.is_file():
        raise RuntimeError(f"Missing required sibling Triton/Inductor PTX metadata file: {meta_p}")
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Corrupt sibling PTX metadata JSON {meta_p}: {exc}") from exc
    if not isinstance(meta, dict) or "shared" not in meta:
        raise RuntimeError(f"Sibling PTX metadata {meta_p} missing required 'shared' integer field")
    return _extract_nonneg_int_shared(meta["shared"], str(meta_p))


def _is_bench_reference_ptx(stem: str, ptx_txt: str) -> bool:
    if stem.startswith("_g17_"):
        return True
    for ln in ptx_txt.splitlines():
        s = ln.strip()
        if s.startswith(".file") and "g17_phase9_128m_stream_gate.py" in s:
            return True
    return False


def audit_g28b2_ptx_sm103a(
    scratch_dir: str | Path | None = None,
    inductor_cache_dir: str | Path | None = None,
    triton_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Audit 100% of runtime-compiled G28-B2 Triton PTX kernels (+ optional Inductor & Triton PTX caches) under `-O3` & `RA2`.

    - Fails CLOSED on missing/corrupt sibling `.json` metadata (`"shared"`), malformed in-memory `CompiledKernel.metadata`,
      missing requested cache directories, or unreadable/non-entry `.ptx` files (`[P2-5]`).
    - Accounts for total static + dynamic SMEM (`max(o3_smem, ra2_smem) + dyn_smem <= 99 KiB`).
    - Requires `ptx_barrier_scan.scan` to execute without swallowing exceptions.
    - Enforces `sm_103a`, `0/0/0 B` spills/stack, `<= 99 KiB` SMEM, and `0` divergent barriers across BOTH native
      `_g28b2_*` kernels and Inductor `triton_*` kernels, plus `0` atomics, `0` `div64`, and `<= 128`-reg MFBank on
      native `_g28b2_*` kernels.
    - Separately inventories read-only imported `second_opt` model dependency kernels vs `G17` benchmark-harness
      reference kernels (`[P2-6]`) when `triton_cache_dir` is provided so full workload PTX provenance is exact.
    """
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import scan as _taint_scan

    if inductor_cache_dir is not None and not Path(inductor_cache_dir).is_dir():
        raise FileNotFoundError(f"Requested inductor_cache_dir does not exist: {inductor_cache_dir}")
    if triton_cache_dir is not None and not Path(triton_cache_dir).is_dir():
        raise FileNotFoundError(f"Requested triton_cache_dir does not exist: {triton_cache_dir}")

    ptxas_bin = _find_ptxas_bin()
    ver_proc = subprocess.run([ptxas_bin, "--version"], capture_output=True, text=True, check=False)
    ptxas_ver = (ver_proc.stdout or ver_proc.stderr or "").strip().splitlines()[-1] if (ver_proc.stdout or ver_proc.stderr) else ptxas_bin

    base_dir = Path(scratch_dir) if scratch_dir is not None else Path("/home/catid/gb300_runs/alf_128m/cache")
    base_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    ind_rows: list[dict[str, Any]] = []
    dep_rows: list[dict[str, Any]] = []
    bref_rows: list[dict[str, Any]] = []

    bucket_rank = {"native": 0, "inductor": 1, "bench_ref": 2, "imported": 3}
    occurrences_by_sha: dict[str, dict[str, Any]] = {}
    occ_lock = threading.Lock()

    def _register_occurrence(bucket: str, kname: str, ptx_txt: str, dyn_smem: Any, source_desc: str) -> None:
        if ".entry " not in ptx_txt:
            raise RuntimeError(f"PTX candidate {kname!r} ({source_desc}) contains no '.entry ' kernel definition")
        dyn_i = _extract_nonneg_int_shared(dyn_smem, source_desc)
        sha = hashlib.sha256(ptx_txt.encode("utf-8")).hexdigest()
        with occ_lock:
            ent = occurrences_by_sha.get(sha)
            if ent is None:
                occurrences_by_sha[sha] = {
                    "bucket": bucket,
                    "name": kname,
                    "ptx_txt": ptx_txt,
                    "max_dyn_smem": dyn_i,
                    "sha": sha,
                }
            else:
                if dyn_i > ent["max_dyn_smem"]:
                    ent["max_dyn_smem"] = dyn_i
                if bucket_rank[bucket] < bucket_rank[ent["bucket"]]:
                    ent["bucket"] = bucket
                    ent["name"] = kname

    def _assemble_unique_ptx(ent: dict[str, Any], tmpd: str) -> tuple[str, dict[str, Any]]:
        kname = str(ent["name"])
        ptx_txt = str(ent["ptx_txt"])
        sha = str(ent["sha"])
        dyn_i = int(ent["max_dyn_smem"])
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", kname)[:80]
        ptx_file = os.path.join(tmpd, f"{safe_name}_{sha[:12]}.ptx")
        with open(ptx_file, "w", encoding="utf-8") as f:
            f.write(ptx_txt)
        o3 = _run_ptxas_check(ptxas_bin, ptx_file, ())
        ra2 = _run_ptxas_check(ptxas_bin, ptx_file, ("-lineinfo", "--regAllocOptLevel=2"))
        code_lines = [ln.split("//", 1)[0] for ln in ptx_txt.splitlines()]
        clean_code = "\n".join(code_lines)
        n_taint_bar = len(_taint_scan(ptx_txt))
        static_smem = max(o3["smem_B"], ra2["smem_B"])
        return str(ent["bucket"]), {
            "name": kname,
            "ptx_sha256": sha,
            "target_sm103a": ".target sm_103a" in ptx_txt,
            "regs_o3": o3["regs"],
            "regs_ra2": ra2["regs"],
            "spill_stores_o3_B": o3["spill_stores_B"],
            "spill_loads_o3_B": o3["spill_loads_B"],
            "stack_o3_B": o3["stack_B"],
            "spill_stores_ra2_B": ra2["spill_stores_B"],
            "spill_loads_ra2_B": ra2["spill_loads_B"],
            "stack_ra2_B": ra2["stack_B"],
            "static_smem_B": static_smem,
            "dyn_smem_B": dyn_i,
            "smem_B": static_smem + dyn_i,
            "atomics": len(_RE_ATOM.findall(clean_code)),
            "div64": len(_RE_DIV64.findall(clean_code)),
            "predicated_barriers": len(_RE_PRED_BAR.findall(clean_code)) + n_taint_bar,
        }

    with tempfile.TemporaryDirectory(dir=str(base_dir), prefix="g28b2_ptx_audit_") as tmpd:
        for _kid, (kname, ck) in sorted(get_runtime_compiled_manifest().items(), key=lambda kv: kv[1][0]):
            asm = getattr(ck, "asm", None)
            if not isinstance(asm, dict) or not isinstance(asm.get("ptx"), str) or not asm["ptx"]:
                raise RuntimeError(f"CompiledKernel {kname!r} missing valid asm['ptx'] string")
            ptx_txt = asm["ptx"]
            meta_obj = getattr(ck, "metadata", None)
            if meta_obj is None or not hasattr(meta_obj, "shared"):
                raise RuntimeError(f"CompiledKernel {kname!r} missing required metadata.shared attribute")
            _register_occurrence("native", kname, ptx_txt, getattr(meta_obj, "shared"), f"CompiledKernel({kname}).metadata.shared")

        if inductor_cache_dir is not None:
            ind_cands = [
                p for p in sorted(Path(inductor_cache_dir).rglob("*.ptx"))
                if p.name.startswith("triton_")
            ]
            for ptx_p in ind_cands:
                txt = ptx_p.read_text(encoding="utf-8")
                d_smem = _read_sibling_ptx_dyn_smem(ptx_p)
                _register_occurrence("inductor", f"inductor:{ptx_p.stem}", txt, d_smem, str(ptx_p))

        if triton_cache_dir is not None:
            tri_cands = list(sorted(Path(triton_cache_dir).rglob("*.ptx")))
            if not tri_cands:
                raise RuntimeError(f"Requested triton_cache_dir contains 0 .ptx files: {triton_cache_dir}")
            for ptx_p in tri_cands:
                txt = ptx_p.read_text(encoding="utf-8")
                stem = ptx_p.stem
                d_smem = _read_sibling_ptx_dyn_smem(ptx_p)
                if stem.startswith("_g28b2_"):
                    _register_occurrence("native", stem, txt, d_smem, str(ptx_p))
                elif stem.startswith("triton_"):
                    _register_occurrence("inductor", f"inductor:{stem}", txt, d_smem, str(ptx_p))
                elif _is_bench_reference_ptx(stem, txt):
                    _register_occurrence("bench_ref", f"bench_ref:{stem}", txt, d_smem, str(ptx_p))
                else:
                    _register_occurrence("imported", f"imported:{stem}", txt, d_smem, str(ptx_p))

        if occurrences_by_sha:
            from concurrent.futures import ThreadPoolExecutor

            ordered_ents = [occurrences_by_sha[k] for k in sorted(occurrences_by_sha.keys())]
            with ThreadPoolExecutor(max_workers=min(16, max(1, len(ordered_ents)))) as ex:
                for bucket, rec in ex.map(lambda e: _assemble_unique_ptx(e, tmpd), ordered_ents):
                    if bucket == "native":
                        rows.append(rec)
                    elif bucket == "inductor":
                        ind_rows.append(rec)
                    elif bucket == "bench_ref":
                        bref_rows.append(rec)
                    else:
                        dep_rows.append(rec)

    def _row_spill(r: dict[str, Any]) -> int:
        return max(
            r["spill_stores_o3_B"],
            r["spill_loads_o3_B"],
            r["stack_o3_B"],
            r["spill_stores_ra2_B"],
            r["spill_loads_ra2_B"],
            r["stack_ra2_B"],
        )

    worst_spill = max((_row_spill(r) for r in rows), default=0)
    worst_ind_spill = max((_row_spill(r) for r in ind_rows), default=0)
    worst_dep_spill = max((_row_spill(r) for r in dep_rows), default=0)
    worst_bref_spill = max((_row_spill(r) for r in bref_rows), default=0)
    max_regs = max((max(r["regs_o3"], r["regs_ra2"]) for r in rows), default=0)
    max_ind_regs = max((max(r["regs_o3"], r["regs_ra2"]) for r in ind_rows), default=0)
    mf_rows = [r for r in rows if r["name"] == "_g28b2_mf_bank_stream_t1_fwd_kernel"]
    mf_max_regs = max((max(r["regs_o3"], r["regs_ra2"]) for r in mf_rows), default=0)
    max_native_smem = max((r["smem_B"] for r in rows), default=0)
    max_ind_smem = max((r["smem_B"] for r in ind_rows), default=0)
    max_smem = max(max_native_smem, max_ind_smem)
    tot_atom = sum(r["atomics"] for r in rows)
    tot_div64 = sum(r["div64"] for r in rows)
    tot_pbar = sum(r["predicated_barriers"] for r in rows)
    ind_atom = sum(r["atomics"] for r in ind_rows)
    ind_div64 = sum(r["div64"] for r in ind_rows)
    ind_pbar = sum(r["predicated_barriers"] for r in ind_rows)
    all_sm103a = bool(rows) and all(r["target_sm103a"] for r in rows) and all(r["target_sm103a"] for r in ind_rows)
    mf_under_cap = (len(mf_rows) > 0) and (mf_max_regs <= MF_BANK_REG_CAP)

    passed = bool(
        len(rows) > 0
        and all_sm103a
        and worst_spill == 0
        and worst_ind_spill == 0
        and max_smem <= SMEM_CAP_BYTES
        and tot_atom == 0
        and tot_div64 == 0
        and tot_pbar == 0
        and ind_pbar == 0
        and mf_under_cap
    )
    return {
        "audit_scope": "native_g28b2_and_inductor_strict_gate_plus_readonly_second_opt_and_bench_ref_inventory",
        "ptxas_version": ptxas_ver,
        "n_unique_ptx": len(rows),
        "n_unique_inductor_ptx": len(ind_rows),
        "n_unique_imported_dependency_ptx": len(dep_rows),
        "n_unique_bench_reference_ptx": len(bref_rows),
        "all_target_sm103a": all_sm103a,
        "worst_spill_or_stack_B": worst_spill,
        "worst_inductor_spill_or_stack_B": worst_ind_spill,
        "max_regs_overall": max_regs,
        "max_inductor_regs": max_ind_regs,
        "mf_bank_max_regs": mf_max_regs,
        "mf_bank_reg_cap": MF_BANK_REG_CAP,
        "mf_bank_under_128_regs": mf_under_cap,
        "max_native_smem_B": max_native_smem,
        "max_inductor_smem_B": max_ind_smem,
        "max_smem_B": max_smem,
        "smem_cap_B": SMEM_CAP_BYTES,
        "total_atomics": tot_atom,
        "total_div64": tot_div64,
        "total_divergent_barriers": tot_pbar,
        "inductor_total_atomics": ind_atom,
        "inductor_total_div64": ind_div64,
        "inductor_total_divergent_barriers": ind_pbar,
        "imported_dependency_summary": {
            "note": "Read-only upstream second_opt model kernels (b300_400m_scratch/src, outside G28-B2 edit scope)",
            "n_unique_ptx": len(dep_rows),
            "worst_spill_or_stack_B": worst_dep_spill,
            "max_regs": max((max(r["regs_o3"], r["regs_ra2"]) for r in dep_rows), default=0),
            "max_smem_B": max((r["smem_B"] for r in dep_rows), default=0),
            "total_atomics": sum(r["atomics"] for r in dep_rows),
            "total_div64": sum(r["div64"] for r in dep_rows),
            "total_divergent_barriers": sum(r["predicated_barriers"] for r in dep_rows),
        },
        "bench_reference_summary": {
            "note": "Read-only G17 benchmark baseline reference kernels (g17_phase9_128m_stream_gate.py, not executed by G28-B2)",
            "n_unique_ptx": len(bref_rows),
            "worst_spill_or_stack_B": worst_bref_spill,
            "max_regs": max((max(r["regs_o3"], r["regs_ra2"]) for r in bref_rows), default=0),
            "max_smem_B": max((r["smem_B"] for r in bref_rows), default=0),
            "total_atomics": sum(r["atomics"] for r in bref_rows),
            "total_div64": sum(r["div64"] for r in bref_rows),
            "total_divergent_barriers": sum(r["predicated_barriers"] for r in bref_rows),
        },
        "pass": passed,
        "kernels": rows,
        "inductor_kernels": ind_rows,
        "imported_dependency_kernels": dep_rows,
        "bench_reference_kernels": bref_rows,
    }


__all__ = [
    "G28B2FastPhase7Streamer",
    "G28B2SlimB128MStreamEngine",
    "G28B2StaticPropagatorGraphEngine",
    "G28B2StreamConfig",
    "G28B2_STATS",
    "MF_BANK_REG_CAP",
    "SMEM_CAP_BYTES",
    "TOUCHED",
    "apply_eval_mem_policy_inplace",
    "audit_g28b2_ptx_sm103a",
    "compute_eval_mem_evict_idx_static",
    "compute_fg_conf_quality_g28b2",
    "ensure_dummy_valid_sink",
    "files_sha256",
    "g28b2_frame_quality",
    "g28b2_hyena_t1_post_fft",
    "g28b2_hyena_t1_pre_fft",
    "g28b2_mf_bank_stream_t1",
    "g28b2_qm_absent_sink_blend",
    "g28b2_relu2",
    "g28b2_rmsnorm",
    "get_g28b2_stats",
    "get_runtime_compiled_manifest",
    "load_hyena128m_propagator_modules",
    "reset_g28b2_stats",
    "reset_runtime_compiled_manifest",
]
