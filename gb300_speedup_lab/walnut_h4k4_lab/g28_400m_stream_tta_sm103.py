"""Wave G28-B1: `400M H4-K4` (`Flagship v3` `2H:2G:4A`) `T=1` `O(1)` Streaming Eval @ `1024^2`/`1152^2` + Hellinger `q=0.50` TTA (`sm_103a`).

Implements a BF16-compute (with explicit `hyena_bf16_ring: bool = True` `2x`-compressed BF16 Hyena ring gate vs
`hyena_bf16_ring=False` lossless FP32 Hyena ring, plus optional `M >= 8192` static-weight `MXFP8` fastpath) per-tick
`CUDAGraph` `O(1)` streaming inference & multi-scale Hellinger (`q=0.50`) TTA engine on NVIDIA GB300 (`sm_103a`, 152 SMs):

  1. **Bridges All 6 `Flagship v3` Streaming Gaps (backward-compatible with `Flagship v2` / `128M` student):**
     - `O(1)` cached `PtrDistBank` pointer summaries (`[B, 4, 128]` FG + `[B, 4, 128]` 3x3-NMS hard negatives),
     - `scale_norm_dustbin` (`+log(N / 1024)` at `1024^2` `N=4096` & `1152^2` `N=5184`),
     - `use_v_rmsnorm` (per-head `V-RMSNorm` before `v0_resid` capture/blend) + pre-projection `2x2` `AsymKV` pooling,
     - `vis_pre_head -> vis_pre_into_mfbank` closed-loop visibility routing (`O(1)` cached `t=0` prototypes),
     - `S4OccIoUHead(scale_norm=True)` post-Pass-2 stride-4 mask-pooled occlusion residual,
     - `R = 8` (`4 anchor_tok + 4 registers`) causal `t=0` prefix seeding in `GDN2` (`L1, L5`) & `FA3D` (`L2, L3, L6, L7`).
  2. **Five Zero-Spill (`-O3` & `RA2`) `<= 99 KiB` SMEM Pure-Triton 3.9 `sm_103a` Kernel Families (`0` atomics / `div64` / pred-barriers):**
     - **K1 (`_g28_hyena_dw3x3_kt3_ring_kernel` + `_g28_hyena_qknorm_gate_nchw_kernel`):** Channel-general (`C` parametric,
       supporting both `128M` `C=768` and `400M` `C=2048`) `T=1` Hyena Pre-FFT fusion reading `F.linear` `BLC` `[B, H, W, 3*C]`
       directly (`0` `permute.contiguous()`), `3x3` depthwise conv (`0` ATen `conv_depthwise3d`), zero-shift 2-slot circular
       `kt=3` temporal FMA, `L2-norm(q) * silu(k)`, and channel-first `in_norm -> NCHW [B, C, 1, H, W]`.
     - **K2 (`_g28_nchw_to_blc_ring_write_kernel` + `_g28_hyena_t1_post_fft_kernel`):** Channel-general (`C` parametric)
       `T=1` Hyena Post-FFT fusion storing `h_ring` in coalesced BF16 `[W_t, B*H*W, C]` (`2x` smaller than FP32 storage, `12x`
       less HBM traffic than eager `1.36 GB` FP32 `h_ring * kt_w` + `reduce`) and fusing `W_t`-tap FP32-accumulated causal dot
       (explicitly a bounded `W_t`-tap causal window approximation for `t >= W_t`) + `shortcut_t` + `sigmoid(v)` +
       channel-first `out_norm -> BLC [B*H*W, C]`.
     - **K3 (`_g28_fa3d_q_prep_bhld_kernel` + `_g28_fa3d_kv_prep_stage_bhld_kernel` + `_g28_kv_bank_commit_slot_kernel`):**
       Fuses `QKNorm + V-RMSNorm + 2D/3D-RoPE + v0_resid` and stages `K, V` directly into contiguous `BHLD` KV-bank slots
       (`0` `transpose(1,2)` `.copy_()` launches, `0` `340 MB` `int64`-expanded `Tensor.scatter_` calls!).
     - **K4 (`_g28_mf_bank_stream_t1_fwd_kernel`):** Indirect 1-query Flash `MFBank` online base-2 `exp2` softmax + dustbin +
       FG/BG margin over `[t_prev, t_best]` (`0` `[B, N, 2N]` HBM materialization, `0` `gather`/`cat`).
     - **K5 (`_g28_hellinger_q05_2view_hflip_kernel` + `_g28_hellinger_q05_4view_ms_kernel`):** 1-kernel Hellinger (`q=0.50`
       Bhattacharyya barycenter) probability & log-odds TTA fusion with fused hflip unflip & `align_corners=False` bilinear
       multi-scale (`1152^2 -> 1024^2`) resampling (`~14.5x` faster than eager FP64 on GB300, `max_prob_err <= 1e-6`).
  3. **Inference-Fast `VideoGroupedMoE` Hook & Reversible Refcounted Lifecycle (`install_g28b1` / `uninstall_g28b1`):**
     - Eliminates dead `eval()` `compute_lse` / `router_z_loss`, fuses `SwiGLU` & `yg_softcap` in zero-spill Triton kernels,
       preserves exact BF16 `merge(yg) + shared(x)` rounding & submodule hooks, and cleanly restores byte-identical module state on `uninstall()`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import ctypes
import dataclasses
from dataclasses import dataclass
import hashlib
import inspect
import math
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import threading
import types
from typing import Any, Sequence
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

import second_opt.vos.corr_kernels as _ck_mod
from second_opt.vos import fp8_linear as _fp8_lin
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
import second_opt.vos.gmoe.layers as _gmoe_layers
from second_opt.vos.gmoe.layers import (
    SwiGLUMLP,
    VideoGroupedMoE,
    fused_grouped_topk_route,
    grouped_topk_route,
)

_INTERNAL_FRESH_ROUTE_TOKEN = getattr(_gmoe_layers, "_INTERNAL_FRESH_ROUTE_TOKEN", None)
_FUSED_ROUTER_PARAMS = inspect.signature(fused_grouped_topk_route).parameters
_ROUTER_ACCEPTS_SCORE = "score" in _FUSED_ROUTER_PARAMS
_ROUTER_ACCEPTS_COMPUTE_LSE = "compute_lse" in _FUSED_ROUTER_PARAMS


def _is_pristine_gmoe_method(fn: Any, expected_qualname: str) -> bool:
    """Verify `fn` is the unpatched upstream method from `second_opt/vos/gmoe/layers.py` (rejects pre-import patches & `@wraps`)."""
    raw_fn = getattr(fn, "__func__", fn)
    if not inspect.isfunction(raw_fn):
        return False
    fn_dict = getattr(raw_fn, "__dict__", None)
    if isinstance(fn_dict, dict) and "__wrapped__" in fn_dict:
        return False
    code = getattr(raw_fn, "__code__", None)
    if code is None or getattr(code, "co_name", None) != "forward":
        return False
    co_file = Path(str(getattr(code, "co_filename", ""))).as_posix()
    if not co_file.endswith("second_opt/vos/gmoe/layers.py"):
        return False
    return getattr(raw_fn, "__qualname__", "") == expected_qualname


def _is_pristine_gmoe_forward(fn: Any) -> bool:
    return _is_pristine_gmoe_method(fn, "VideoGroupedMoE.forward")


def _is_pristine_swiglu_forward(fn: Any) -> bool:
    return _is_pristine_gmoe_method(fn, "SwiGLUMLP.forward")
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

_clamp_with_inward_grad = getattr(
    _vos_models,
    "_clamp_with_inward_grad",
    lambda x, lo, hi: x.clamp(min=float(lo), max=float(hi)),
)

from gb300_speedup_lab.walnut_h4k4_lab.phase7_128m_online_distill import compute_kv_evict_idx
from gb300_speedup_lab.walnut_h4k4_lab.stateful_streaming_128m import (
    _DecoderState,
    _dual_path_s4_step,
    _s8_anchor_corr_step,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


_HERE = Path(__file__).resolve().parent
NS = "g28b1_sm103"
SMEM_CAP_BYTES = 99 * 1024  # 101,376 B strict cap

TOUCHED: tuple[str, ...] = (
    "g28_400m_stream_tta_sm103.py",
    "tests/test_g28_400m_stream_tta_sm103.py",
)

_LOCK = threading.RLock()
G28B1_STATS: dict[str, int] = {
    "hyena_pre_fft_triton": 0,
    "hyena_post_fft_triton": 0,
    "fa3d_q_prep_bhld": 0,
    "fa3d_kv_prep_stage_bhld": 0,
    "bank_slot_copy": 0,
    "mf_bank_stream_t1": 0,
    "hellinger_2view_tta": 0,
    "hellinger_4view_tta": 0,
    "gmoe_infer_fast": 0,
    "static_mxfp8_linear": 0,
    "cudagraph_captures": 0,
    "cudagraph_replays": 0,
}


def files_sha256() -> dict[str, str]:
    return {f: hashlib.sha256((_HERE / f).read_bytes()).hexdigest() for f in TOUCHED if (_HERE / f).exists()}


def reset_g28b1_stats() -> None:
    with _LOCK:
        for k in list(G28B1_STATS):
            G28B1_STATS[k] = 0


def get_g28b1_stats() -> dict[str, int]:
    with _LOCK:
        return dict(G28B1_STATS)


def _bump_stat(key: str, delta: int = 1) -> None:
    try:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return
    except Exception:
        pass
    G28B1_STATS[key] = G28B1_STATS.get(key, 0) + delta


_RUNTIME_COMPILED_KERNELS: dict[int, tuple[str, Any]] = {}


def reset_runtime_compiled_manifest() -> None:
    with _LOCK:
        _RUNTIME_COMPILED_KERNELS.clear()


def _launch_g28(kernel_fn: Any, kname: str, grid: tuple[int, ...], *args: Any, **kwargs: Any) -> Any:
    """Validate CUDA grid limits (`x <= 2^31-1`, `y/z <= 65535`), launch `kernel_fn[grid]`, and record `CompiledKernel`."""
    gx = int(grid[0])
    gy = int(grid[1]) if len(grid) > 1 else 1
    gz = int(grid[2]) if len(grid) > 2 else 1
    if gx <= 0 or gy <= 0 or gz <= 0:
        return None
    if gx > ((1 << 31) - 1) or gy > 65535 or gz > 65535:
        raise ValueError(f"{kname}: invalid CUDA grid {grid}")
    ck = kernel_fn[grid](*args, **kwargs)
    if ck is not None:
        _RUNTIME_COMPILED_KERNELS[id(ck)] = (kname, ck)
    return ck


def _safe_version(t: torch.Tensor) -> int:
    """Read `t._version` safely without crashing on `torch.inference_mode()` tensors (`is_inference() == True`)."""
    if t.is_inference():
        return -1
    try:
        return int(t._version)
    except RuntimeError:
        return -1


def _is_zero_tensor(t: torch.Tensor) -> bool:
    return bool(getattr(t, "_is_zerotensor", lambda: False)())


def _materialize_clean(x: torch.Tensor) -> torch.Tensor:
    """Materialize `ZeroTensor`, `_neg_view` (`is_neg`), `is_conj`, or negative-stride views before raw Triton kernels."""
    if _is_zero_tensor(x) or x.is_neg() or x.is_conj() or any(int(s) < 0 for s in x.stride()):
        return x.clone()
    return x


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
    shape: tuple[int, ...],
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
    if tuple(int(d) for d in t.shape) != shape:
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


def _clean_contig_param(
    t: Any,
    name: str,
    expected_shape: tuple[int, ...] | None,
    dev: torch.device,
) -> torch.Tensor:
    """Validate storage bounds, shape, & device on model parameters (e.g. expanded `stride=0` norm weights) and materialize contiguous."""
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t)!r}")
    if t.is_complex() or not t.is_floating_point():
        raise TypeError(f"{name} must be a real floating-point tensor, got {t.dtype}")
    if t.device != dev:
        raise ValueError(f"{name} expected device {dev}, got {t.device}")
    if expected_shape is not None and tuple(int(d) for d in t.shape) != expected_shape:
        raise ValueError(f"{name} expected shape {expected_shape}, got {tuple(t.shape)}")
    _check_tensor_storage_bounds(t, name)
    m = _materialize_clean(t)
    return m if m.is_contiguous() else m.contiguous()


def _apply_v_rmsnorm_eager(v: torch.Tensor, eps: float) -> torch.Tensor:
    orig_dtype = v.dtype
    vf = v.float()
    rstd = torch.rsqrt(vf.square().mean(dim=-1, keepdim=True) + float(eps))
    return (vf * rstd).to(orig_dtype)


# =============================================================================
# 1. Pure-Triton 3.9 `sm_103a` Kernels (0/0/0 B Spills, <=99 KiB SMEM, 0 Atomics/div64/PredBar)
# =============================================================================

if _HAS_TRITON:

    @triton.jit(do_not_specialize=["H", "W", "C", "C3", "C2", "HW", "BHW"])
    def _g28_hyena_dw3x3_kt3_ring_kernel(
        qkv_blc_ptr,    # [B, H, W, 3*C] bf16 (direct output of F.linear, contiguous!)
        hist_ring_ptr,  # [2, B, H, W, 3*C] bf16 circular 2-slot history
        w2d_ptr,        # [9, 3*C] bf16/fp32 spatial 3x3 depthwise weights
        b2d_ptr,        # [3*C] fp32 spatial bias (zeros if None)
        wt_ptr,         # [3, 3*C] fp32 temporal causal weights (lag2, lag1, lag0)
        bt_ptr,         # [3*C] fp32 temporal bias (zeros if None)
        step_ptr,       # [1] int32 device step counter
        qk_out_ptr,     # [B, H, W, 2*C] bf16/fp32 -> fp32 [q_st, k_st] contiguous per pixel
        v_out_ptr,      # [B, H, W, C] bf16 -> v_st BLC for post-FFT gate
        H,
        W,
        C,
        C3,
        C2,
        HW,
        BHW,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-shift circular `dw3x3 + kt=3` reading `BLC` QKV directly (`0` permute, `0` div64, `grid_y <= 24`)."""
        pid_hw = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_b = tl.program_id(2)

        # 32-bit spatial `(y, x)` decode (`HW <= 2^31-1`) + 64-bit widened `pix64` -> zero `div.s64` & zero `i32` overflow!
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

        # Unrolled 3x3 depthwise spatial neighborhood over contiguous `3*C` rows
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

        # Circular 2-slot temporal short_conv_t: before overwrite, slot_cur holds t-2 and slot_prev holds t-1!
        step_i = tl.load(step_ptr).to(tl.int32)
        slot_cur = (step_i & 1).to(tl.int64)
        slot_prev = (1 - (step_i & 1)).to(tl.int64)

        p_cur = hist_ring_ptr + (slot_cur * BHW_64 + pix64) * C3_64 + offs_c64
        p_prv = hist_ring_ptr + (slot_prev * BHW_64 + pix64) * C3_64 + offs_c64
        lag2 = tl.load(p_cur, mask=mask_c, other=0.0).to(tl.float32)
        lag1 = tl.load(p_prv, mask=mask_c, other=0.0).to(tl.float32)
        tl.store(p_cur, cur_bf, mask=mask_c)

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
    def _g28_hyena_qknorm_gate_nchw_kernel(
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
    def _g28_nchw_to_blc_ring_write_kernel(
        h_nchw_ptr,     # [B, C, 1, H, W] bf16
        h_ring_ptr,     # [W_T, B*H*W, C] bf16
        step_ptr,       # [1] int32
        C,
        HW,
        BHW,
        W_T: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Coalesced 2D-tiled `NCHW -> BLC` ring slot write (`h_ring[step % W_T]`, `0` scatter_, `0` div64)."""
        pid_hw = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_b = tl.program_id(2)

        step_i = tl.load(step_ptr).to(tl.int32)
        rem_w = step_i % W_T
        head_slot = ((rem_w + W_T) % W_T).to(tl.int64)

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
        tile = tl.load(in_ptrs, mask=mask, other=0.0)  # [BLOCK_C, BLOCK_HW]
        tile_t = tl.trans(tile).to(h_ring_ptr.dtype.element_ty)  # [BLOCK_HW, BLOCK_C] (bf16 or fp32!)

        pix64 = b64 * HW64 + offs_hw[:, None].to(tl.int64)
        out_ptrs = h_ring_ptr + (head_slot * BHW64 + pix64) * C64 + offs_c[None, :].to(tl.int64)
        tl.store(out_ptrs, tile_t, mask=mask_hw[:, None] & mask_c[None, :])

    @triton.jit(do_not_specialize=["C", "BHW"])
    def _g28_hyena_t1_post_fft_kernel(
        h_ring_ptr,     # [W_T, B*H*W, C] bf16
        kt_table_ptr,   # [W_T, W_T, C] fp32: kt_table[head_slot, s, c]
        sc_t_ptr,       # [C] fp32 temporal shortcut_t
        v_blc_ptr,      # [B*H*W, C] bf16
        out_norm_w_ptr, # [C] fp32/bf16
        step_ptr,       # [1] int32
        y_blc_ptr,      # [B*H*W, C] bf16 ready for mixer.wo!
        C,
        BHW,
        eps,
        W_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused 16-tap BF16 `h_ring` causal dot + `shortcut_t` + `sigmoid(v)` + `out_norm -> BLC` (`12x` less HBM!)."""
        pix = tl.program_id(0)
        pix64 = pix.to(tl.int64)
        C64 = tl.full((), C, tl.int64)
        BHW64 = tl.full((), BHW, tl.int64)

        step_i = tl.load(step_ptr).to(tl.int32)
        rem_w = step_i % W_T
        head_slot = ((rem_w + W_T) % W_T).to(tl.int64)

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
    def _g28_fa3d_q_prep_bhld_kernel(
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
    def _g28_fa3d_kv_prep_stage_bhld_kernel(
        k_blhd_ptr,     # [B, L, Hkv, D] bf16
        v_blhd_ptr,     # [B, L, Hkv, D] bf16
        k_norm_w_ptr,   # [D] fp32/bf16
        cos_ptr,        # [L - R_PRE, D//2] fp32
        sin_ptr,        # [L - R_PRE, D//2] fp32
        v0_bhld_ptr,    # [B, Hkv, L, D] bf16 (when HAS_V0)
        v_lam_ptr,      # [Hkv] or [1] parameter (when HAS_V0)
        buf_k_ptr,      # [B, Hkv, TOT_L, D] bf16 KV bank buffer!
        buf_v_ptr,      # [B, Hkv, TOT_L, D] bf16 KV bank buffer!
        v_save_ptr,     # [B, Hkv, L, D] bf16 (when SAVE_V_BHLD)
        L,
        Hkv,
        TOT_L,
        SLOT_OFF,
        R_PRE,
        eps,
        USE_K_NORM: tl.constexpr,
        USE_V_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        HAS_V0: tl.constexpr,
        LAM_PER_HEAD: tl.constexpr,
        SAVE_V_BHLD: tl.constexpr,
        HALF_D: tl.constexpr,
    ):
        """Fused `K-Norm + K-RoPE + V-RMSNorm + v0_resid + Direct BHLD KV-Bank Stage` (`0` transpose/copy!)."""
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
        D64 = tl.full((), 2 * HALF_D, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)
        d_f = tl.full((), 2 * HALF_D, tl.float32)

        offs_h = tl.arange(0, HALF_D).to(tl.int64)
        in_off = ((b64 * L64 + l64) * H64 + h64) * D64

        k0 = tl.load(k_blhd_ptr + in_off + offs_h).to(tl.float32)
        k1 = tl.load(k_blhd_ptr + in_off + HD64 + offs_h).to(tl.float32)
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

        v0 = tl.load(v_blhd_ptr + in_off + offs_h).to(tl.float32)
        v1 = tl.load(v_blhd_ptr + in_off + HD64 + offs_h).to(tl.float32)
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

    @triton.jit(do_not_specialize=["Hkv", "TOT_L", "L0", "L_SLOT", "M_CAP", "D_DIM"])
    def _g28_kv_bank_commit_slot_kernel(
        buf_k_ptr,      # [B, Hkv, TOT_L, D] bf16
        buf_v_ptr,      # [B, Hkv, TOT_L, D] bf16
        dst_slot_ptr,   # [B] int64/int32 evicted physical slot in [0, M-1]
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
        D64 = tl.full((), D_DIM, tl.int64)
        SLOT_LD64 = tl.full((), L_SLOT, tl.int64) * D64
        TOT_LD64 = tl.full((), TOT_L, tl.int64) * D64
        L0_D64 = tl.full((), L0, tl.int64) * D64
        SRC_OFF64 = L0_D64 + tl.full((), M_CAP, tl.int64) * SLOT_LD64

        offs_e64 = pid_e * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)
        mask_e = offs_e64 < SLOT_LD64
        bh64 = pid_b * tl.full((), Hkv, tl.int64) + pid_h

        src_base = bh64 * TOT_LD64 + SRC_OFF64 + offs_e64
        dst_base = bh64 * TOT_LD64 + L0_D64 + slot_idx * SLOT_LD64 + offs_e64

        vk = tl.load(buf_k_ptr + src_base, mask=mask_e, other=0.0)
        vv = tl.load(buf_v_ptr + src_base, mask=mask_e, other=0.0)
        tl.store(buf_k_ptr + dst_base, vk, mask=mask_e)
        tl.store(buf_v_ptr + dst_base, vv, mask=mask_e)

    @triton.jit(do_not_specialize=["E", "CAP", "DYN_CAP"])
    def _g28_mf_slot_write_kernel(
        dst_bank_ptr,   # [B, CAP, E] (any dtype: bf16/fp32/int32/bool)
        src_ptr,        # [B, E]
        step_ptr,       # [1] int32
        E,
        CAP,
        DYN_CAP,
        SLOT_BASE: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Zero-`scatter_` circular dynamic slot write into `dst_bank[:, SLOT_BASE + ((step - 1) % DYN_CAP), :]`."""
        pid_e = tl.program_id(0).to(tl.int64)
        b64 = tl.program_id(1).to(tl.int64)

        step_i = tl.load(step_ptr).to(tl.int32)
        dc32 = tl.full((), DYN_CAP, tl.int32)
        rem_d = (step_i - 1) % dc32
        slot = (SLOT_BASE + ((rem_d + dc32) % dc32)).to(tl.int64)

        E64 = tl.full((), E, tl.int64)
        CAP64 = tl.full((), CAP, tl.int64)
        offs_e64 = pid_e * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)
        mask = offs_e64 < E64

        val = tl.load(src_ptr + b64 * E64 + offs_e64, mask=mask)
        tl.store(dst_bank_ptr + (b64 * CAP64 + slot) * E64 + offs_e64, val, mask=mask)

    @triton.jit(do_not_specialize=["M_cap"])
    def _g28_mf_bank_stream_t1_fwd_kernel(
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
        """1-query Flash `MFBank` online base-2 `exp2` softmax + dustbin + FG/BG margin (`0` div64/atomics/pred-bar)."""
        pid_q = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        N64 = tl.full((), N, tl.int64)
        M64 = tl.full((), M_cap, tl.int64)
        C64 = tl.full((), C, tl.int64)

        offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
        mask_q = offs_q < N64
        offs_c = tl.arange(0, C)

        q_ptrs = q_ptr + b * N64 * C64 + offs_q[:, None].to(tl.int64) * C64 + offs_c[None, :].to(tl.int64)
        q = tl.load(q_ptrs, mask=mask_q[:, None], other=0.0)

        scale2 = tl.load(scale_ptr).to(tl.float32) * 1.4426950408889634
        zdust2 = tl.load(zdust_ptr).to(tl.float32) * 1.4426950408889634

        tp = tl.load(tp_ptr + b).to(tl.int64)
        tb = tl.load(tb_ptr + b).to(tl.int64)
        wp = tl.load(wp_ptr + b).to(tl.float32)
        wb = tl.load(wb_ptr + b).to(tl.float32)

        m_i = tl.full((BLOCK_Q,), zdust2, dtype=tl.float32)
        l_i = tl.full((BLOCK_Q,), 1.0, dtype=tl.float32)
        acc_p0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        acc_p1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        acc_f = tl.zeros((BLOCK_Q, C), dtype=tl.float32)

        s_fg_max = tl.full((BLOCK_Q,), -2.0, dtype=tl.float32)
        s_bg_max = tl.full((BLOCK_Q,), -2.0, dtype=tl.float32)
        any_fg = tl.full((), 0, dtype=tl.int32)
        any_bg = tl.full((), 0, dtype=tl.int32)

        for half in tl.static_range(0, 2):
            slot = tp if half == 0 else tb
            w_slot = wp if half == 0 else wb
            k_base = k_bank_ptr + (b * M64 + slot) * N64 * C64
            m_base = m_bank_ptr + (b * M64 + slot) * N64 * 2

            for start_k in range(0, N, BLOCK_K):
                offs_k = start_k + tl.arange(0, BLOCK_K)
                mask_k = offs_k < N64
                k_ptrs = k_base + offs_k[:, None].to(tl.int64) * C64 + offs_c[None, :].to(tl.int64)
                k_tile = tl.load(k_ptrs, mask=mask_k[:, None], other=0.0)

                m0 = tl.load(m_base + offs_k.to(tl.int64) * 2 + 0, mask=mask_k, other=0.0).to(tl.float32) * w_slot
                m1 = tl.load(m_base + offs_k.to(tl.int64) * 2 + 1, mask=mask_k, other=0.0).to(tl.float32) * w_slot

                cos_qk = tl.dot(q, tl.trans(k_tile))
                is_fg = (m1 > FG_THRESH) & mask_k
                is_bg = (~(m1 > FG_THRESH)) & mask_k

                any_fg = any_fg | tl.max(is_fg.to(tl.int32), axis=0)
                any_bg = any_bg | tl.max(is_bg.to(tl.int32), axis=0)

                fg_vals = tl.where(is_fg[None, :], cos_qk, -2.0)
                bg_vals = tl.where(is_bg[None, :], cos_qk, -2.0)
                s_fg_max = tl.maximum(s_fg_max, tl.max(fg_vals, axis=1))
                s_bg_max = tl.maximum(s_bg_max, tl.max(bg_vals, axis=1))

                scores2 = tl.where(mask_k[None, :], cos_qk * scale2, -1.0e20)
                tile_max = tl.max(scores2, axis=1)
                m_new = tl.maximum(m_i, tile_max)
                alpha = tl.math.exp2(m_i - m_new)
                p = tl.math.exp2(scores2 - m_new[:, None])

                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc_p0 = acc_p0 * alpha + tl.sum(p * m0[None, :], axis=1)
                acc_p1 = acc_p1 * alpha + tl.sum(p * m1[None, :], axis=1)
                acc_f = acc_f * alpha[:, None] + tl.dot(p.to(k_tile.dtype), k_tile)
                m_i = m_new

        inv_l = 1.0 / l_i
        pw0 = acc_p0 * inv_l
        pw1 = acc_p1 * inv_l
        fw = acc_f * inv_l[:, None]
        p_dust = tl.math.exp2(zdust2 - m_i) * inv_l

        has_fg_b = any_fg > 0
        has_bg_b = any_bg > 0
        s_fg_out = tl.where(has_fg_b, s_fg_max, 0.0)
        margin_out = tl.where(has_fg_b & has_bg_b, s_fg_max - s_bg_max, 0.0)
        pmid_v = tl.load(pmid_ptr + b * N64 + offs_q.to(tl.int64), mask=mask_q, other=0.0).to(tl.float32)

        out_stride = C64 + 6
        out_row = out_ptr + b * N64 * out_stride + offs_q.to(tl.int64) * out_stride
        tl.store(out_row + 0, pw0.to(tl.bfloat16), mask=mask_q)
        tl.store(out_row + 1, pw1.to(tl.bfloat16), mask=mask_q)
        tl.store(out_row[:, None] + 2 + offs_c[None, :].to(tl.int64), fw.to(tl.bfloat16), mask=mask_q[:, None])
        tl.store(out_row + (2 + C), margin_out.to(tl.bfloat16), mask=mask_q)
        tl.store(out_row + (3 + C), s_fg_out.to(tl.bfloat16), mask=mask_q)
        tl.store(out_row + (4 + C), p_dust.to(tl.bfloat16), mask=mask_q)
        tl.store(out_row + (5 + C), pmid_v.to(tl.bfloat16), mask=mask_q)

    @triton.jit(do_not_specialize=["M", "F_DIM"])
    def _g28_swiglu_fwd_kernel(
        gu_ptr,         # [M, 2*F] bf16
        out_ptr,        # [M, F] bf16
        M,
        F_DIM,
        BLOCK_F: tl.constexpr,
    ):
        """Fused 1-kernel `F.silu(g) * u` on `[M, 2*F]` (`grid=(M, cdiv(F_DIM, BLOCK_F))`, `grid_y <= 65535`)."""
        pid_m = tl.program_id(0)
        pid_f = tl.program_id(1)
        offs_f = pid_f * BLOCK_F + tl.arange(0, BLOCK_F)
        mask = offs_f < F_DIM
        m64 = pid_m.to(tl.int64)
        F64 = tl.full((), F_DIM, tl.int64)
        offs64 = offs_f.to(tl.int64)
        base_in = gu_ptr + m64 * (2 * F64)
        g = tl.load(base_in + offs64, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(base_in + F64 + offs64, mask=mask, other=0.0).to(tl.float32)
        y = ((g * tl.sigmoid(g)) * u).to(tl.bfloat16)
        tl.store(out_ptr + m64 * F64 + offs64, y, mask=mask)

    @triton.jit
    def _g28_yg_softcap_inplace_kernel(
        yg_ptr,         # [M * G, D_G] bf16
        inv_c2,
        BLOCK_D: tl.constexpr,
    ):
        """Fused 1-kernel per-group `yg * rsqrt(1 + mean(yg^2) * inv_c2)` (`D_G = 512`)."""
        row = tl.program_id(0).to(tl.int64)
        D64 = tl.full((), BLOCK_D, tl.int64)
        offs = tl.arange(0, BLOCK_D).to(tl.int64)
        x = tl.load(yg_ptr + row * D64 + offs)
        xf = x.to(tl.float32)
        d_f = tl.full((), BLOCK_D, tl.float32)
        msq = tl.sum(xf * xf, axis=0) / d_f
        scale = tl.rsqrt(1.0 + msq * inv_c2).to(x.dtype)
        tl.store(yg_ptr + row * D64 + offs, x * scale)

    @triton.jit(do_not_specialize=["H", "W"])
    def _g28_hellinger_q05_2view_hflip_kernel(
        z2_ptr,         # [2, H, W] fp32/bf16 (0=orig, 1=hflip)
        out_logit_ptr,  # [H, W] fp32
        out_prob_ptr,   # [H, W] fp32
        H,
        W,
        w0,
        w1,
        BLOCK_X: tl.constexpr,
    ):
        """1-kernel 2-view `[orig, hflip]` Hellinger (`q=0.50`) probability & log-odds TTA fusion."""
        row = tl.program_id(1).to(tl.int64)
        offs_x = tl.program_id(0).to(tl.int64) * BLOCK_X + tl.arange(0, BLOCK_X)
        W64 = tl.full((), W, tl.int64)
        H64 = tl.full((), H, tl.int64)
        mask = offs_x < W64

        z_orig = tl.load(z2_ptr + row * W64 + offs_x, mask=mask, other=0.0).to(tl.float32)
        flip_x = (W64 - 1) - offs_x
        z_flip = tl.load(z2_ptr + H64 * W64 + row * W64 + flip_x, mask=mask, other=0.0).to(tl.float32)
        has_nan = (z_orig != z_orig) | (z_flip != z_flip)

        p_o = tl.sigmoid(z_orig)
        p_f = tl.sigmoid(z_flip)
        q_o = tl.sigmoid(-z_orig)
        q_f = tl.sigmoid(-z_flip)
        a_raw = w0 * tl.sqrt(p_o) + w1 * tl.sqrt(p_f)
        b_raw = w0 * tl.sqrt(q_o) + w1 * tl.sqrt(q_f)
        has_nan = has_nan | (a_raw != a_raw) | (b_raw != b_raw)
        a = tl.maximum(a_raw, 1.0e-6)
        b = tl.maximum(b_raw, 1.0e-6)
        a2 = a * a
        b2 = b * b
        nan_f = float("nan")
        p_hel = tl.where(has_nan, nan_f, a2 / (a2 + b2))
        z_hel = tl.where(has_nan, nan_f, 2.0 * (tl.log(a) - tl.log(b)))

        tl.store(out_prob_ptr + row * W64 + offs_x, p_hel, mask=mask)
        tl.store(out_logit_ptr + row * W64 + offs_x, z_hel, mask=mask)

    @triton.jit(do_not_specialize=["H0", "W0", "H1", "W1"])
    def _g28_hellinger_q05_4view_ms_kernel(
        z0_ptr,         # [2, H0, W0] (scale 0 orig + hflip)
        z1_ptr,         # [2, H1, W1] (scale 1 orig + hflip)
        out_logit_ptr,  # [H0, W0] fp32
        out_prob_ptr,   # [H0, W0] fp32
        H0,
        W0,
        H1,
        W1,
        w_s0,
        w_s1,
        BLOCK_X: tl.constexpr,
    ):
        """1-kernel 4-view multi-scale (`1024^2 + 1152^2` x hflip) bilinear + Hellinger `q=0.50` TTA fusion."""
        row = tl.program_id(1).to(tl.int64)
        offs_x = tl.program_id(0).to(tl.int64) * BLOCK_X + tl.arange(0, BLOCK_X)
        W0_64 = tl.full((), W0, tl.int64)
        H0_64 = tl.full((), H0, tl.int64)
        W1_64 = tl.full((), W1, tl.int64)
        H1_64 = tl.full((), H1, tl.int64)
        mask = offs_x < W0_64

        z0_orig = tl.load(z0_ptr + row * W0_64 + offs_x, mask=mask, other=0.0).to(tl.float32)
        flip_x0 = (W0_64 - 1) - offs_x
        z0_flip = tl.load(z0_ptr + H0_64 * W0_64 + row * W0_64 + flip_x0, mask=mask, other=0.0).to(tl.float32)

        H0_d = tl.full((), H0, tl.float64)
        W0_d = tl.full((), W0, tl.float64)
        H1_d = tl.full((), H1, tl.float64)
        W1_d = tl.full((), W1, tl.float64)
        fy_pos = tl.maximum((row.to(tl.float64) + 0.5) * (H1_d / H0_d) - 0.5, 0.0)
        fx_pos = tl.maximum((offs_x.to(tl.float64) + 0.5) * (W1_d / W0_d) - 0.5, 0.0)

        y0 = tl.minimum(fy_pos.to(tl.int64), H1_64 - 1)
        y1 = tl.where(H1_64 == H0_64, y0, tl.minimum(y0 + 1, H1_64 - 1))
        wy = tl.minimum(tl.maximum(fy_pos - y0.to(tl.float64), 0.0), 1.0).to(tl.float32)

        x0 = tl.minimum(fx_pos.to(tl.int64), W1_64 - 1)
        x1 = tl.where(W1_64 == W0_64, x0, tl.minimum(x0 + 1, W1_64 - 1))
        wx = tl.minimum(tl.maximum(fx_pos - x0.to(tl.float64), 0.0), 1.0).to(tl.float32)

        v00 = tl.load(z1_ptr + y0 * W1_64 + x0, mask=mask, other=0.0).to(tl.float32)
        v01 = tl.load(z1_ptr + y0 * W1_64 + x1, mask=mask, other=0.0).to(tl.float32)
        v10 = tl.load(z1_ptr + y1 * W1_64 + x0, mask=mask, other=0.0).to(tl.float32)
        v11 = tl.load(z1_ptr + y1 * W1_64 + x1, mask=mask, other=0.0).to(tl.float32)
        h0 = (1.0 - wx) * v00 + wx * v01
        h1 = (1.0 - wx) * v10 + wx * v11
        z1_orig = (1.0 - wy) * h0 + wy * h1

        # Reflect the two integer neighbors `(W1 - 1) - x0` and `(W1 - 1) - x1` and reuse `wx`
        # (`<= 1e-5` finite error vs FP64 `F.interpolate(flip(z1), align_corners=False)` on all even & odd ratios,
        # and exact IEEE-754 `0 * inf = NaN` / equal-axis 1-tap `NaN` isolation).
        xf0 = (W1_64 - 1) - x0
        xf1 = (W1_64 - 1) - x1
        base_f = z1_ptr + H1_64 * W1_64
        u00 = tl.load(base_f + y0 * W1_64 + xf0, mask=mask, other=0.0).to(tl.float32)
        u01 = tl.load(base_f + y0 * W1_64 + xf1, mask=mask, other=0.0).to(tl.float32)
        u10 = tl.load(base_f + y1 * W1_64 + xf0, mask=mask, other=0.0).to(tl.float32)
        u11 = tl.load(base_f + y1 * W1_64 + xf1, mask=mask, other=0.0).to(tl.float32)
        uh0 = (1.0 - wx) * u00 + wx * u01
        uh1 = (1.0 - wx) * u10 + wx * u11
        z1_flip = (1.0 - wy) * uh0 + wy * uh1

        has_nan = (z0_orig != z0_orig) | (z0_flip != z0_flip) | (z1_orig != z1_orig) | (z1_flip != z1_flip)

        p0o = tl.sigmoid(z0_orig)
        p0f = tl.sigmoid(z0_flip)
        p1o = tl.sigmoid(z1_orig)
        p1f = tl.sigmoid(z1_flip)
        q0o = tl.sigmoid(-z0_orig)
        q0f = tl.sigmoid(-z0_flip)
        q1o = tl.sigmoid(-z1_orig)
        q1f = tl.sigmoid(-z1_flip)

        a_raw = w_s0 * (tl.sqrt(p0o) + tl.sqrt(p0f)) + w_s1 * (tl.sqrt(p1o) + tl.sqrt(p1f))
        b_raw = w_s0 * (tl.sqrt(q0o) + tl.sqrt(q0f)) + w_s1 * (tl.sqrt(q1o) + tl.sqrt(q1f))
        has_nan = has_nan | (a_raw != a_raw) | (b_raw != b_raw)
        a = tl.maximum(a_raw, 1.0e-6)
        b = tl.maximum(b_raw, 1.0e-6)
        a2 = a * a
        b2 = b * b
        nan_f = float("nan")
        p_hel = tl.where(has_nan, nan_f, a2 / (a2 + b2))
        z_hel = tl.where(has_nan, nan_f, 2.0 * (tl.log(a) - tl.log(b)))

        tl.store(out_prob_ptr + row * W0_64 + offs_x, p_hel, mask=mask)
        tl.store(out_logit_ptr + row * W0_64 + offs_x, z_hel, mask=mask)


# =============================================================================
# 2. Public Python Launchers & CPU/Eager Reference Fallbacks
# =============================================================================


_REAL_FLOAT_DTYPES: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float16, torch.float32, torch.float64)


def _validate_hellinger_weights(ws: Sequence[float]) -> tuple[float, ...]:
    vals: list[float] = []
    for w in ws:
        wf = float(w)
        if (not math.isfinite(wf)) or wf < 0.0:
            raise ValueError(f"Hellinger TTA weights must be finite and >= 0, got {ws!r}")
        vals.append(wf)
    w_max = max(vals, default=0.0)
    if not (w_max > 0.0) or not math.isfinite(w_max):
        raise ValueError(f"Hellinger TTA weights must have finite positive sum, got {ws!r}")
    scaled = [v / w_max for v in vals]
    tot = math.fsum(scaled)
    if not (tot > 0.0) or not math.isfinite(tot):
        raise ValueError(f"Hellinger TTA weights must have finite positive sum, got {ws!r}")
    return tuple(v / tot for v in scaled)


def _validate_hellinger_out_pair(
    out_logit: torch.Tensor | None,
    out_prob: torch.Tensor | None,
    shape: tuple[int, int],
    dev: torch.device,
) -> None:
    for name, buf in (("out_logit", out_logit), ("out_prob", out_prob)):
        if buf is not None:
            if isinstance(buf, torch.Tensor) and buf.is_inference():
                raise ValueError(f"{name} must be a normal writable tensor, not an inference-mode tensor")
            _validate_dense_tensor(buf, name, shape, dev, (torch.float32,), writable=True)
    if out_logit is not None and out_prob is not None:
        if _spans_overlap(_storage_byte_span(out_logit), _storage_byte_span(out_prob)):
            raise ValueError("out_logit and out_prob storage byte intervals must not overlap")


def _bilinear_align_false_fp64(z_2hw: torch.Tensor, H0: int, W0: int) -> torch.Tensor:
    """Device-consistent FP64 `align_corners=False` bilinear resample matching ATen CPU `F.interpolate` on finite, `Inf`, & `NaN`."""
    _, H1, W1 = (int(d) for d in z_2hw.shape)
    dev = z_2hw.device
    rows = torch.arange(H0, device=dev, dtype=torch.float64).view(H0, 1)
    cols = torch.arange(W0, device=dev, dtype=torch.float64).view(1, W0)
    fy_pos = ((rows + 0.5) * (float(H1) / float(H0)) - 0.5).clamp_min(0.0)
    fx_pos = ((cols + 0.5) * (float(W1) / float(W0)) - 0.5).clamp_min(0.0)
    y0 = fy_pos.to(torch.int64).clamp_max(H1 - 1)
    x0 = fx_pos.to(torch.int64).clamp_max(W1 - 1)
    y1 = y0 if H1 == H0 else (y0 + 1).clamp_max(H1 - 1)
    x1 = x0 if W1 == W0 else (x0 + 1).clamp_max(W1 - 1)
    wy = (fy_pos - y0.to(torch.float64)).clamp(0.0, 1.0).unsqueeze(0)
    wx = (fx_pos - x0.to(torch.float64)).clamp(0.0, 1.0).unsqueeze(0)
    v00 = z_2hw[:, y0, x0]
    v01 = z_2hw[:, y0, x1]
    v10 = z_2hw[:, y1, x0]
    v11 = z_2hw[:, y1, x1]
    h0 = (1.0 - wx) * v00 + wx * v01
    h1 = (1.0 - wx) * v10 + wx * v11
    return (1.0 - wy) * h0 + wy * h1


def eager_hellinger_q05_2view_hflip(
    z2: torch.Tensor,
    w0: float = 0.5,
    w1: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP64 reference 2-view `[orig, hflip]` Hellinger (`q=0.50`) probability & log-odds TTA."""
    if not isinstance(z2, torch.Tensor) or z2.is_complex() or z2.dtype not in _REAL_FLOAT_DTYPES:
        raise TypeError(f"Expected real floating tensor for 2-view Hellinger TTA, got {getattr(z2, 'dtype', type(z2))!r}")
    if z2.ndim < 3:
        raise ValueError(f"Expected >=3D [2, H, W] tensor for 2-view Hellinger TTA, got shape {tuple(z2.shape)}")
    _check_tensor_storage_bounds(z2, "z2")
    nw0, nw1 = _validate_hellinger_weights((w0, w1))
    H, W = int(z2.shape[-2]), int(z2.shape[-1])
    v = _materialize_clean(z2).reshape(2, H, W)
    if H == 0 or W == 0:
        return (
            torch.empty((H, W), device=z2.device, dtype=torch.float32),
            torch.empty((H, W), device=z2.device, dtype=torch.float32),
        )
    z_o = v[0].double()
    z_f = torch.flip(v[1], dims=[-1]).double()
    has_nan = torch.isnan(z_o) | torch.isnan(z_f)
    p_o, p_f = torch.sigmoid(z_o), torch.sigmoid(z_f)
    q_o, q_f = torch.sigmoid(-z_o), torch.sigmoid(-z_f)
    a_raw = nw0 * torch.sqrt(p_o) + nw1 * torch.sqrt(p_f)
    b_raw = nw0 * torch.sqrt(q_o) + nw1 * torch.sqrt(q_f)
    has_nan = has_nan | torch.isnan(a_raw) | torch.isnan(b_raw)
    a = a_raw.clamp_min(1e-6)
    b = b_raw.clamp_min(1e-6)
    p_hel = torch.where(has_nan, torch.full_like(a, float("nan")), (a * a) / (a * a + b * b)).float()
    z_hel = torch.where(has_nan, torch.full_like(a, float("nan")), 2.0 * (torch.log(a) - torch.log(b))).float()
    return z_hel, p_hel


def fused_hellinger_q05_2view_hflip(
    z2: torch.Tensor,
    *,
    w0: float = 0.5,
    w1: float = 0.5,
    out_logit: torch.Tensor | None = None,
    out_prob: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 1-kernel 2-view `[orig, hflip]` Hellinger (`q=0.50`) TTA (falls back to FP64 reference on CPU)."""
    if not isinstance(z2, torch.Tensor) or z2.is_complex() or z2.dtype not in _REAL_FLOAT_DTYPES:
        raise TypeError(f"Expected real floating tensor for 2-view Hellinger TTA, got {getattr(z2, 'dtype', type(z2))!r}")
    if z2.ndim < 3:
        raise ValueError(f"Expected >=3D [2, H, W] tensor for 2-view Hellinger TTA, got shape {tuple(z2.shape)}")
    _check_tensor_storage_bounds(z2, "z2")
    nw0, nw1 = _validate_hellinger_weights((w0, w1))
    H, W = int(z2.shape[-2]), int(z2.shape[-1])
    _validate_hellinger_out_pair(out_logit, out_prob, (H, W), z2.device)
    BLOCK_X = 256
    if (
        (not _HAS_TRITON)
        or (not z2.is_cuda)
        or z2.dtype not in (torch.bfloat16, torch.float32)
        or H <= 0
        or W <= 0
        or H > 65535
        or ((W + BLOCK_X - 1) // BLOCK_X) > ((1 << 31) - 1)
    ):
        zl, zp = eager_hellinger_q05_2view_hflip(z2, w0=nw0, w1=nw1)
        if out_logit is not None:
            out_logit.copy_(zl)
            zl = out_logit
        if out_prob is not None:
            out_prob.copy_(zp)
            zp = out_prob
        return zl, zp
    z_c = _materialize_clean(z2).reshape(2, H, W).contiguous()
    sp_z = _storage_byte_span(z_c)
    if (out_logit is not None and _spans_overlap(sp_z, _storage_byte_span(out_logit))) or (
        out_prob is not None and _spans_overlap(sp_z, _storage_byte_span(out_prob))
    ):
        z_c = z_c.clone()
    if out_logit is None:
        out_logit = torch.empty((H, W), device=z2.device, dtype=torch.float32)
    if out_prob is None:
        out_prob = torch.empty((H, W), device=z2.device, dtype=torch.float32)
    with torch.cuda.device(z2.device):
        _launch_g28(
            _g28_hellinger_q05_2view_hflip_kernel,
            "_g28_hellinger_q05_2view_hflip_kernel",
            (triton.cdiv(W, BLOCK_X), H),
            z_c,
            out_logit,
            out_prob,
            H,
            W,
            float(nw0),
            float(nw1),
            BLOCK_X=BLOCK_X,
            num_warps=4,
        )
    _bump_stat("hellinger_2view_tta")
    return out_logit, out_prob


def eager_hellinger_q05_4view_tta(
    z_s0: torch.Tensor,
    z_s1: torch.Tensor,
    w_s0: float = 0.25,
    w_s1: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP64 reference 4-view multi-scale (`s0` orig+hflip + `s1` orig+hflip -> `(H0, W0)`) Hellinger `q=0.50` TTA."""
    for nm, zt in (("z_s0", z_s0), ("z_s1", z_s1)):
        if not isinstance(zt, torch.Tensor) or zt.is_complex() or zt.dtype not in _REAL_FLOAT_DTYPES:
            raise TypeError(f"{nm} must be a real floating tensor, got {getattr(zt, 'dtype', type(zt))!r}")
        _check_tensor_storage_bounds(zt, nm)
    if z_s0.ndim < 3 or z_s1.ndim < 3:
        raise ValueError(
            f"Expected >=3D [2, H, W] tensors for 4-view Hellinger TTA, got {tuple(z_s0.shape)} and {tuple(z_s1.shape)}"
        )
    if z_s0.device != z_s1.device:
        raise ValueError(f"z_s0 and z_s1 must reside on the same device, got {z_s0.device} vs {z_s1.device}")
    nw_s0, _, nw_s1, _ = _validate_hellinger_weights((w_s0, w_s0, w_s1, w_s1))
    H0, W0 = int(z_s0.shape[-2]), int(z_s0.shape[-1])
    H1, W1 = int(z_s1.shape[-2]), int(z_s1.shape[-1])
    v0 = _materialize_clean(z_s0).reshape(2, H0, W0)
    v1 = _materialize_clean(z_s1).reshape(2, H1, W1)
    if H0 == 0 or W0 == 0:
        return (
            torch.empty((H0, W0), device=z_s0.device, dtype=torch.float32),
            torch.empty((H0, W0), device=z_s0.device, dtype=torch.float32),
        )
    if H1 == 0 or W1 == 0:
        raise ValueError(f"z_s1 spatial dims must be > 0 when output (H0, W0)=({H0}, {W0}) is non-empty, got ({H1}, {W1})")
    z0_o = v0[0].double()
    z0_f = torch.flip(v0[1], dims=[-1]).double()
    z1_2hw = torch.stack([v1[0].double(), torch.flip(v1[1], dims=[-1]).double()], dim=0)
    z1_rs = _bilinear_align_false_fp64(z1_2hw, H0, W0)
    has_nan = torch.isnan(z0_o) | torch.isnan(z0_f) | torch.isnan(z1_rs[0]) | torch.isnan(z1_rs[1])
    p0_o, p0_f = torch.sigmoid(z0_o), torch.sigmoid(z0_f)
    p1_o, p1_f = torch.sigmoid(z1_rs[0]), torch.sigmoid(z1_rs[1])
    q0_o, q0_f = torch.sigmoid(-z0_o), torch.sigmoid(-z0_f)
    q1_o, q1_f = torch.sigmoid(-z1_rs[0]), torch.sigmoid(-z1_rs[1])
    a_raw = nw_s0 * (torch.sqrt(p0_o) + torch.sqrt(p0_f)) + nw_s1 * (torch.sqrt(p1_o) + torch.sqrt(p1_f))
    b_raw = nw_s0 * (torch.sqrt(q0_o) + torch.sqrt(q0_f)) + nw_s1 * (torch.sqrt(q1_o) + torch.sqrt(q1_f))
    has_nan = has_nan | torch.isnan(a_raw) | torch.isnan(b_raw)
    a = a_raw.clamp_min(1e-6)
    b = b_raw.clamp_min(1e-6)
    p_hel = torch.where(has_nan, torch.full_like(a, float("nan")), (a * a) / (a * a + b * b)).float()
    z_hel = torch.where(has_nan, torch.full_like(a, float("nan")), 2.0 * (torch.log(a) - torch.log(b))).float()
    return z_hel, p_hel


def fused_hellinger_q05_4view_tta(
    z_s0: torch.Tensor,
    z_s1: torch.Tensor,
    *,
    w_s0: float = 0.25,
    w_s1: float = 0.25,
    out_logit: torch.Tensor | None = None,
    out_prob: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 1-kernel 4-view multi-scale Hellinger (`q=0.50`) TTA (falls back to FP64 reference on CPU)."""
    for nm, zt in (("z_s0", z_s0), ("z_s1", z_s1)):
        if not isinstance(zt, torch.Tensor) or zt.is_complex() or zt.dtype not in _REAL_FLOAT_DTYPES:
            raise TypeError(f"{nm} must be a real floating tensor, got {getattr(zt, 'dtype', type(zt))!r}")
        _check_tensor_storage_bounds(zt, nm)
    if z_s0.ndim < 3 or z_s1.ndim < 3:
        raise ValueError(
            f"Expected >=3D [2, H, W] tensors for 4-view Hellinger TTA, got {tuple(z_s0.shape)} and {tuple(z_s1.shape)}"
        )
    if z_s0.device != z_s1.device:
        raise ValueError(f"z_s0 and z_s1 must reside on the same device, got {z_s0.device} vs {z_s1.device}")
    nw_s0, _, nw_s1, _ = _validate_hellinger_weights((w_s0, w_s0, w_s1, w_s1))
    H0, W0 = int(z_s0.shape[-2]), int(z_s0.shape[-1])
    H1, W1 = int(z_s1.shape[-2]), int(z_s1.shape[-1])
    _validate_hellinger_out_pair(out_logit, out_prob, (H0, W0), z_s0.device)
    BLOCK_X = 256
    if (
        (not _HAS_TRITON)
        or (not z_s0.is_cuda)
        or (not z_s1.is_cuda)
        or z_s0.dtype not in (torch.bfloat16, torch.float32)
        or z_s1.dtype not in (torch.bfloat16, torch.float32)
        or H0 <= 0
        or W0 <= 0
        or H1 <= 0
        or W1 <= 0
        or H0 > 65535
        or ((W0 + BLOCK_X - 1) // BLOCK_X) > ((1 << 31) - 1)
    ):
        zl, zp = eager_hellinger_q05_4view_tta(z_s0, z_s1, w_s0=nw_s0, w_s1=nw_s1)
        if out_logit is not None:
            out_logit.copy_(zl)
            zl = out_logit
        if out_prob is not None:
            out_prob.copy_(zp)
            zp = out_prob
        return zl, zp
    z0_c = _materialize_clean(z_s0).reshape(2, H0, W0).contiguous()
    z1_c = _materialize_clean(z_s1).reshape(2, H1, W1).contiguous()
    sp0, sp1 = _storage_byte_span(z0_c), _storage_byte_span(z1_c)
    for out_buf in (out_logit, out_prob):
        if out_buf is not None:
            spo = _storage_byte_span(out_buf)
            if _spans_overlap(sp0, spo):
                z0_c = z0_c.clone()
                sp0 = _storage_byte_span(z0_c)
            if _spans_overlap(sp1, spo):
                z1_c = z1_c.clone()
                sp1 = _storage_byte_span(z1_c)
    if out_logit is None:
        out_logit = torch.empty((H0, W0), device=z_s0.device, dtype=torch.float32)
    if out_prob is None:
        out_prob = torch.empty((H0, W0), device=z_s0.device, dtype=torch.float32)
    with torch.cuda.device(z_s0.device):
        _launch_g28(
            _g28_hellinger_q05_4view_ms_kernel,
            "_g28_hellinger_q05_4view_ms_kernel",
            (triton.cdiv(W0, BLOCK_X), H0),
            z0_c,
            z1_c,
            out_logit,
            out_prob,
            H0,
            W0,
            H1,
            W1,
            float(nw_s0),
            float(nw_s1),
            BLOCK_X=BLOCK_X,
            num_warps=4,
        )
    _bump_stat("hellinger_4view_tta")
    return out_logit, out_prob


def _validate_step_scalar(step_t: Any, dev: torch.device, mod_period: int) -> torch.Tensor:
    if not isinstance(step_t, torch.Tensor):
        raise TypeError(f"step_t must be a torch.Tensor, got {type(step_t)!r}")
    if step_t.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"step_t must have int32 or int64 dtype, got {step_t.dtype}")
    if step_t.device != dev:
        raise ValueError(f"step_t expected device {dev}, got {step_t.device}")
    if int(step_t.numel()) != 1:
        raise ValueError(f"step_t must have exactly 1 element, got shape {tuple(step_t.shape)}")
    _check_tensor_storage_bounds(step_t, "step_t")
    p = max(1, int(mod_period))
    s64 = _materialize_clean(step_t).to(dtype=torch.int64).reshape(1)
    return (((s64 % p) + p) % p).to(dtype=torch.int32).contiguous()


def _check_writable_disjoint(
    writables: Sequence[tuple[str, torch.Tensor | None]],
    readonlys: Sequence[tuple[str, torch.Tensor]],
) -> None:
    live_w: list[tuple[str, tuple[str, int, int, int] | None]] = [
        (nm, _storage_byte_span(buf)) for nm, buf in writables if buf is not None
    ]
    for i in range(len(live_w)):
        for j in range(i + 1, len(live_w)):
            if _spans_overlap(live_w[i][1], live_w[j][1]):
                raise ValueError(f"{live_w[i][0]} and {live_w[j][0]} storage byte intervals must not overlap")
    for w_nm, w_sp in live_w:
        for r_nm, r_buf in readonlys:
            if _spans_overlap(w_sp, _storage_byte_span(r_buf)):
                raise ValueError(f"Writable buffer {w_nm} must not overlap input {r_nm}")


def g28_hyena_t1_pre_fft(
    qkv_blc: torch.Tensor,          # [B, H, W, 3*C] bf16
    hist_ring: torch.Tensor,        # [2, B, H, W, 3*C] bf16 (mutated in-place at step % 2!)
    w2d_9c: torch.Tensor,           # [9, 3*C] bf16/fp32
    b2d: torch.Tensor,              # [3*C] fp32
    wt_3c: torch.Tensor,            # [3, 3*C] fp32
    bt: torch.Tensor,               # [3*C] fp32
    in_norm_w: torch.Tensor,        # [C] fp32/bf16
    step_t: torch.Tensor,           # [1] int32
    eps: float,
    *,
    qk_scratch: torch.Tensor | None = None,
    v_out: torch.Tensor | None = None,
    z_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Channel-general (`C <= 2048`) fused `T=1` Hyena Pre-FFT returning `(z_nchw [B,C,1,H,W], v_blc [B*H*W,C])`."""
    if not isinstance(qkv_blc, torch.Tensor) or qkv_blc.is_complex() or qkv_blc.dtype not in _REAL_FLOAT_DTYPES:
        raise TypeError(f"qkv_blc must be a real floating tensor, got {getattr(qkv_blc, 'dtype', type(qkv_blc))!r}")
    if qkv_blc.ndim != 4 or (int(qkv_blc.shape[-1]) % 3 != 0):
        raise ValueError(f"Expected 4D [B, H, W, 3*C] tensor for g28_hyena_t1_pre_fft, got {tuple(qkv_blc.shape)}")
    _check_tensor_storage_bounds(qkv_blc, "qkv_blc")
    dev = qkv_blc.device
    B, H, W, C3 = (int(d) for d in qkv_blc.shape)
    C = C3 // 3
    C2 = 2 * C
    HW = H * W
    BHW = B * HW
    _validate_dense_tensor(hist_ring, "hist_ring", (2, B, H, W, C3), dev, (qkv_blc.dtype,), writable=True)
    _validate_dense_tensor(w2d_9c, "w2d_9c", (9, C3), dev, _REAL_FLOAT_DTYPES)
    _validate_dense_tensor(b2d, "b2d", (C3,), dev, _REAL_FLOAT_DTYPES)
    _validate_dense_tensor(wt_3c, "wt_3c", (3, C3), dev, _REAL_FLOAT_DTYPES)
    _validate_dense_tensor(bt, "bt", (C3,), dev, _REAL_FLOAT_DTYPES)
    _validate_dense_tensor(in_norm_w, "in_norm_w", (C,), dev, _REAL_FLOAT_DTYPES)
    step_c = _validate_step_scalar(step_t, dev, mod_period=2)
    if qk_scratch is not None:
        _validate_dense_tensor(qk_scratch, "qk_scratch", (BHW, C2), dev, (qkv_blc.dtype,), writable=True)
    if v_out is not None:
        _validate_dense_tensor(v_out, "v_out", (BHW, C), dev, (qkv_blc.dtype,), writable=True)
    if z_out is not None:
        _validate_dense_tensor(z_out, "z_out", (B, C, 1, H, W), dev, (qkv_blc.dtype,), writable=True)
    _check_writable_disjoint(
        (("hist_ring", hist_ring), ("qk_scratch", qk_scratch), ("v_out", v_out), ("z_out", z_out)),
        (
            ("qkv_blc", qkv_blc),
            ("w2d_9c", w2d_9c),
            ("b2d", b2d),
            ("wt_3c", wt_3c),
            ("bt", bt),
            ("in_norm_w", in_norm_w),
            ("step_t", step_t),
        ),
    )
    if B == 0 or HW == 0 or C == 0:
        z_e = z_out if z_out is not None else torch.empty((B, C, 1, H, W), device=dev, dtype=qkv_blc.dtype)
        v_e = v_out if v_out is not None else torch.empty((BHW, C), device=dev, dtype=qkv_blc.dtype)
        return z_e, v_e
    if (
        (not _HAS_TRITON)
        or (not qkv_blc.is_cuda)
        or qkv_blc.dtype != torch.bfloat16
        or hist_ring.dtype != torch.bfloat16
        or w2d_9c.dtype != torch.float32
        or b2d.dtype != torch.float32
        or wt_3c.dtype != torch.float32
        or bt.dtype != torch.float32
        or in_norm_w.dtype not in (torch.bfloat16, torch.float32)
        or step_c.dtype != torch.int32
        or (qk_scratch is not None and qk_scratch.dtype != torch.bfloat16)
        or (v_out is not None and v_out.dtype != torch.bfloat16)
        or (z_out is not None and z_out.dtype != torch.bfloat16)
        or C > 2048
        or B > 65535
        or BHW > ((1 << 31) - 1)
    ):
        # Exact device-side (`0` `.item()` host sync!) fallback (FP32 accum for <=FP32, FP64 accum for FP64)
        work_dt = torch.float64 if qkv_blc.dtype == torch.float64 else torch.float32
        qkv_nchw = _materialize_clean(qkv_blc).permute(0, 3, 1, 2).contiguous()
        w2 = _materialize_clean(w2d_9c).transpose(0, 1).contiguous().view(C3, 1, 3, 3).to(dtype=work_dt)
        b2 = _materialize_clean(b2d).to(dtype=work_dt)
        wt_m = _materialize_clean(wt_3c).to(dtype=work_dt)
        bt_m = _materialize_clean(bt).to(dtype=work_dt)
        inw_m = _materialize_clean(in_norm_w).to(dtype=work_dt)
        cur_2d = (
            F.conv2d(qkv_nchw.to(dtype=work_dt), w2, b2, padding=1, groups=C3)
            .to(dtype=qkv_blc.dtype)
            .permute(0, 2, 3, 1)
            .contiguous()
        )
        slot_cur_t = (step_c.to(torch.int64) & 1).reshape(1)
        slot_prv_t = (1 - slot_cur_t).reshape(1)
        lag2 = hist_ring.index_select(0, slot_cur_t).squeeze(0).to(dtype=work_dt)
        lag1 = hist_ring.index_select(0, slot_prv_t).squeeze(0).to(dtype=work_dt)
        st_f = (
            lag2 * wt_m[0].view(1, 1, 1, C3)
            + lag1 * wt_m[1].view(1, 1, 1, C3)
            + cur_2d.to(dtype=work_dt) * wt_m[2].view(1, 1, 1, C3)
            + bt_m.view(1, 1, 1, C3)
        ).to(dtype=qkv_blc.dtype)
        is_s0 = (slot_cur_t == 0).view(1, 1, 1, 1)
        hist_ring[0].copy_(torch.where(is_s0, cur_2d, hist_ring[0]))
        hist_ring[1].copy_(torch.where(is_s0, hist_ring[1], cur_2d))
        q, k, v = st_f.chunk(3, dim=-1)
        qf, kf = q.to(dtype=work_dt), k.to(dtype=work_dt)
        q_hat = qf * torch.rsqrt(qf.square().sum(dim=-1, keepdim=True).clamp_min(1e-24))
        g = q_hat * F.silu(kf)
        rstd = torch.rsqrt(g.square().mean(dim=-1, keepdim=True) + float(eps))
        z_blc = (g * rstd * inw_m.view(1, 1, 1, C)).to(dtype=qkv_blc.dtype)
        z_nchw = z_blc.permute(0, 3, 1, 2).contiguous().unsqueeze(2)
        v_flat = v.reshape(BHW, C).contiguous()
        if z_out is not None:
            z_out.copy_(z_nchw)
            z_nchw = z_out
        if v_out is not None:
            v_out.copy_(v_flat)
            v_flat = v_out
        return z_nchw, v_flat

    qkv_m = _materialize_clean(qkv_blc)
    qkv_c = qkv_m if qkv_m.is_contiguous() else qkv_m.contiguous()
    w2d_c = _materialize_clean(w2d_9c).contiguous()
    b2d_c = _materialize_clean(b2d).contiguous()
    wt_c = _materialize_clean(wt_3c).contiguous()
    bt_c = _materialize_clean(bt).contiguous()
    inw_c = _materialize_clean(in_norm_w).contiguous()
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
        _launch_g28(
            _g28_hyena_dw3x3_kt3_ring_kernel,
            "_g28_hyena_dw3x3_kt3_ring_kernel",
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
        _launch_g28(
            _g28_hyena_qknorm_gate_nchw_kernel,
            "_g28_hyena_qknorm_gate_nchw_kernel",
            (HW, B),
            qk_scratch,
            inw_c,
            z_out,
            C,
            HW,
            float(eps),
            BLOCK_C=blk_c2,
            num_warps=nw2,
        )
    _bump_stat("hyena_pre_fft_triton")
    return z_out, v_out


def g28_hyena_t1_post_fft(
    h_nchw: torch.Tensor,           # [B, C, 1, H, W] bf16
    h_ring_blc: torch.Tensor,       # [W_t, B*H*W, C] bf16 (mutated in-place at step % W_t!)
    kt_table: torch.Tensor,         # [W_t, W_t, C] fp32
    shortcut_t: torch.Tensor,       # [C] fp32
    v_blc: torch.Tensor,            # [B*H*W, C] bf16
    out_norm_w: torch.Tensor,       # [C] fp32/bf16
    step_t: torch.Tensor,           # [1] int32
    eps: float,
    *,
    y_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Channel-general (`C <= 2048`) fused `T=1` Hyena Post-FFT (`h_ring_blc` BF16 or FP32) returning `y_blc [B*H*W, C]`."""
    if not isinstance(h_nchw, torch.Tensor) or h_nchw.is_complex() or h_nchw.dtype not in _REAL_FLOAT_DTYPES:
        raise TypeError(f"h_nchw must be a real floating tensor, got {getattr(h_nchw, 'dtype', type(h_nchw))!r}")
    if h_nchw.ndim != 5 or int(h_nchw.shape[2]) != 1:
        raise ValueError(f"Expected 5D [B, C, 1, H, W] tensor for g28_hyena_t1_post_fft, got {tuple(h_nchw.shape)}")
    _check_tensor_storage_bounds(h_nchw, "h_nchw")
    if not isinstance(h_ring_blc, torch.Tensor) or h_ring_blc.ndim != 3 or int(h_ring_blc.shape[0]) < 1:
        raise ValueError("h_ring_blc must be a 3D [W_t, B*H*W, C] tensor with W_t >= 1")
    dev = h_nchw.device
    B, C, _one, H, W = (int(d) for d in h_nchw.shape)
    HW = H * W
    BHW = B * HW
    W_t = int(h_ring_blc.shape[0])
    _validate_dense_tensor(h_ring_blc, "h_ring_blc", (W_t, BHW, C), dev, _REAL_FLOAT_DTYPES, writable=True)
    _validate_dense_tensor(kt_table, "kt_table", (W_t, W_t, C), dev, _REAL_FLOAT_DTYPES)
    _validate_dense_tensor(shortcut_t, "shortcut_t", (C,), dev, _REAL_FLOAT_DTYPES)
    _validate_dense_tensor(v_blc, "v_blc", (BHW, C), dev, (h_nchw.dtype,))
    _validate_dense_tensor(out_norm_w, "out_norm_w", (C,), dev, _REAL_FLOAT_DTYPES)
    step_c = _validate_step_scalar(step_t, dev, mod_period=W_t)
    if y_out is not None:
        _validate_dense_tensor(y_out, "y_out", (BHW, C), dev, (h_nchw.dtype,), writable=True)
    _check_writable_disjoint(
        (("h_ring_blc", h_ring_blc), ("y_out", y_out)),
        (
            ("h_nchw", h_nchw),
            ("kt_table", kt_table),
            ("shortcut_t", shortcut_t),
            ("v_blc", v_blc),
            ("out_norm_w", out_norm_w),
            ("step_t", step_t),
        ),
    )
    if B == 0 or HW == 0 or C == 0:
        return y_out if y_out is not None else torch.empty((BHW, C), device=dev, dtype=h_nchw.dtype)
    if (
        (not _HAS_TRITON)
        or (not h_nchw.is_cuda)
        or h_nchw.dtype != torch.bfloat16
        or h_ring_blc.dtype not in (torch.bfloat16, torch.float32)
        or kt_table.dtype != torch.float32
        or shortcut_t.dtype != torch.float32
        or v_blc.dtype != torch.bfloat16
        or out_norm_w.dtype not in (torch.bfloat16, torch.float32)
        or step_c.dtype != torch.int32
        or (y_out is not None and y_out.dtype != torch.bfloat16)
        or W_t not in (2, 4, 8, 16)
        or C > 2048
        or B > 65535
        or BHW > ((1 << 31) - 1)
    ):
        # Exact device-side (`0` `.item()` host sync!) fallback preserving FP64 precision when requested
        work_dt = (
            torch.float64
            if (h_nchw.dtype == torch.float64 or h_ring_blc.dtype == torch.float64)
            else torch.float32
        )
        head_slot_t = (step_c.to(torch.int64) % W_t).reshape(1)
        h_blc = _materialize_clean(h_nchw).squeeze(2).permute(0, 2, 3, 1).reshape(BHW, C).contiguous()
        slot_ids = torch.arange(W_t, device=dev, dtype=torch.int64).view(W_t, 1, 1)
        h_ring_blc.copy_(torch.where(slot_ids == head_slot_t.view(1, 1, 1), h_blc.to(dtype=h_ring_blc.dtype).unsqueeze(0), h_ring_blc))
        kt_w = _materialize_clean(kt_table).index_select(0, head_slot_t).squeeze(0).to(dtype=work_dt).unsqueeze(1)  # [W_t, 1, C]
        h_conv = (h_ring_blc.to(dtype=work_dt) * kt_w).sum(dim=0)  # [BHW, C]
        h_cur_f = h_ring_blc.index_select(0, head_slot_t).squeeze(0).to(dtype=work_dt)
        sc_m = _materialize_clean(shortcut_t).to(dtype=work_dt).view(1, C)
        outw_m = _materialize_clean(out_norm_w).to(dtype=work_dt).view(1, C)
        gated = torch.sigmoid(_materialize_clean(v_blc).to(dtype=work_dt)) * (h_conv + sc_m * h_cur_f)
        rstd = torch.rsqrt(gated.square().mean(dim=-1, keepdim=True) + float(eps))
        y_res = (gated * rstd * outw_m).to(dtype=h_nchw.dtype)
        if y_out is not None:
            y_out.copy_(y_res)
            return y_out
        return y_res

    h_m = _materialize_clean(h_nchw)
    h_c = h_m if h_m.is_contiguous() else h_m.contiguous()
    v_m = _materialize_clean(v_blc)
    v_c = v_m if v_m.is_contiguous() else v_m.contiguous()
    kt_c = _materialize_clean(kt_table).contiguous()
    sc_c = _materialize_clean(shortcut_t).contiguous()
    outw_c = _materialize_clean(out_norm_w).contiguous()
    if y_out is None:
        y_out = torch.empty((BHW, C), device=dev, dtype=torch.bfloat16)

    BLOCK_HW = 32
    BLOCK_CT = 32
    blk_c = max(64, triton.next_power_of_2(C))
    nw = 8 if blk_c >= 1024 else 4
    with torch.cuda.device(dev):
        _launch_g28(
            _g28_nchw_to_blc_ring_write_kernel,
            "_g28_nchw_to_blc_ring_write_kernel",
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
        _launch_g28(
            _g28_hyena_t1_post_fft_kernel,
            "_g28_hyena_t1_post_fft_kernel",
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
            float(eps),
            W_T=W_t,
            BLOCK_C=blk_c,
            num_warps=nw,
        )
    _bump_stat("hyena_post_fft_triton")
    return y_out


# =============================================================================
# 3. Static-Weight Pre-Quantized MXFP8 Helper (Optional Opt-In for M >= 8192)
# =============================================================================


class _StaticMXFP8WeightBank:
    """Pre-quantizes static `eval()` linear weights ONCE to `SWIZZLE_32_4_4` MXFP8 (`0` weight-quant per tick).

    Keyed on `(w.data_ptr(), w._version, w.shape, w.device, w.dtype)` (never `id(w)`) so `load_state_dict`,
    EMA copy-in, `.to()`, and `_apply` invalidate cached FP8 weights automatically.
    Restricted to wide GEMMs (`max(K, N) >= min_dim`) where unfused activation quant + MXFP8 GEMM beats BF16.
    """

    def __init__(self, min_m: int = 8192, min_dim: int = 4096) -> None:
        self.min_m = int(min_m)
        self.min_dim = int(min_dim)
        self._cache: dict[
            tuple[int, int, tuple[int, ...], tuple[int, ...], torch.device, torch.dtype, bool],
            tuple[weakref.ReferenceType[torch.Tensor], int, torch.Tensor, torch.Tensor],
        ] = {}

    def clear(self) -> None:
        self._cache.clear()

    def linear(
        self,
        x2d: torch.Tensor,
        w: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        module: nn.Module | None = None,
    ) -> torch.Tensor:
        if module is not None and _has_module_hooks(module):
            return module(x2d)
        if bool(
            getattr(nn.modules.module, "_global_forward_hooks", None)
            or getattr(nn.modules.module, "_global_forward_pre_hooks", None)
        ):
            return module(x2d) if module is not None else F.linear(x2d, w, bias)
        M, K = x2d.shape
        N = int(w.shape[0])
        if (
            bias is not None
            or (not x2d.is_cuda)
            or (w.device != x2d.device)
            or x2d.is_complex()
            or w.is_complex()
            or _is_zero_tensor(w)
            or x2d.dtype != torch.bfloat16
            or M < self.min_m
            or max(K, N) < self.min_dim
            or (K % 128 != 0)
            or (N % 128 != 0)
        ):
            return F.linear(x2d, w, bias)

        w_is_inf = bool(w.is_inference())
        if w_is_inf:
            # Inference tensors prohibit `._version`; bypass persistent cache if mutated/unversioned unless same object
            ver = -1
        else:
            ver = _safe_version(w)
        w_key = (id(w), int(w.data_ptr()), tuple(w.shape), tuple(w.stride()), w.device, w.dtype, bool(w.is_neg()))
        ent = self._cache.get(w_key)
        hit = (
            ent is not None
            and ent[0]() is w
            and (not w_is_inf)
            and ent[1] == ver
        )
        with torch.cuda.device(x2d.device):
            if not hit:
                if torch.cuda.is_current_stream_capturing():
                    return F.linear(x2d, w, bias)
                with torch.inference_mode(False), torch.no_grad():
                    w_bf = _materialize_clean(w.detach()).clone().to(dtype=torch.bfloat16).contiguous()
                    wq, ws, _, _ = _fp8_lin._exec_mxfp8_quant_swizzled(w_bf, False, True, False)
                if not w_is_inf:
                    self._cache[w_key] = (weakref.ref(w), ver, wq, ws)
            else:
                assert ent is not None
                _, _, wq, ws = ent

            M_pad = ((M + 127) // 128) * 128
            x_m = _materialize_clean(x2d)
            x_in = x_m if x_m.is_contiguous() else x_m.contiguous()
            if M_pad != M:
                x_in = F.pad(x_in, (0, 0, 0, M_pad - M))
            xq, xs, _, _ = _fp8_lin._exec_mxfp8_quant_swizzled(x_in, False, True, False)
            out = _fp8_lin._mxfp8_scaled_mm_fast(xq, wq.t(), xs, ws, output_dtype=torch.bfloat16)
        _bump_stat("static_mxfp8_linear")
        return out[:M] if M_pad != M else out


# =============================================================================
# 4. Zero-`scatter_` Stateful KV Bank, Hyena Ring, MFBank+PtrDistBank, & Stream Engine
# =============================================================================


@dataclass
class G28B1StreamConfig:
    k_mem: int = 16
    use_cudagraph: bool = True
    hyena_bf16_ring: bool = True
    enable_static_mxfp8: bool = False
    mxfp8_min_m: int = 8192
    kv_min_gap: int = 2
    kv_num_key: int = 4
    clone_outputs: bool = True
    kv_quality_policy: str = "eval_pred_iou"  # "eval_pred_iou" | "eval_fg_conf" | "occ_prob"
    transactional_step: bool = False  # Opt-in per-step full 69-tensor rollback (default False avoids ~1.4 ms/engine hot-path clone)

    def __post_init__(self) -> None:
        if int(self.k_mem) < 2:
            raise ValueError(f"k_mem must be >= 2 (1 pinned prompt + >=0 retained + 1 current), got {self.k_mem!r}")
        if self.kv_quality_policy not in ("eval_pred_iou", "eval_fg_conf", "occ_prob"):
            raise ValueError(
                f"kv_quality_policy must be one of ('eval_pred_iou', 'eval_fg_conf', 'occ_prob'), got {self.kv_quality_policy!r}"
            )


@dataclass
class _G28KVBankBHLD:
    cap_dyn: int
    buf_k: torch.Tensor | None = None  # [B, Hkv, L0 + (M+1)*L, D]
    buf_v: torch.Tensor | None = None
    v_scratch: torch.Tensor | None = None
    L0: int = 0
    L: int = 0
    n_valid: int = 0
    cur_slot: int = 0
    has_t0: bool = False
    pending: bool = False
    t0_k: torch.Tensor | None = None
    t0_v: torch.Tensor | None = None
    phys: torch.Tensor | None = None
    step: torch.Tensor | None = None
    valid: torch.Tensor | None = None
    qual: torch.Tensor | None = None
    prompt_step: torch.Tensor | None = None

    def stage_t0(self, k0_bhld: torch.Tensor, v0_bhld: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.t0_k = k0_bhld.detach()
        self.t0_v = v0_bhld.detach()
        self.L0 = int(k0_bhld.shape[2])
        self.has_t0 = True
        self.pending = False
        return k0_bhld, v0_bhld

    def ensure_allocated(self, B: int, Hkv: int, L: int, D: int, dev: torch.device, dt: torch.dtype) -> None:
        if self.buf_k is not None:
            return
        assert self.t0_k is not None and self.t0_v is not None
        M = int(self.cap_dyn)
        tot = self.L0 + (M + 1) * L
        self.buf_k = torch.zeros((B, Hkv, tot, D), device=dev, dtype=dt)
        self.buf_v = torch.zeros((B, Hkv, tot, D), device=dev, dtype=dt)
        self.buf_k[:, :, : self.L0].copy_(self.t0_k)
        self.buf_v[:, :, : self.L0].copy_(self.t0_v)
        self.t0_k = None
        self.t0_v = None
        self.L = L
        self.phys = torch.arange(M, device=dev, dtype=torch.long).view(1, M).expand(B, M).contiguous()
        self.step = torch.full((B, M), -1, device=dev, dtype=torch.int32)
        self.valid = torch.zeros((B, M), device=dev, dtype=torch.bool)
        self.qual = torch.full((B, M), -1.0, device=dev, dtype=torch.float32)
        self.prompt_step = torch.zeros((B, 1), device=dev, dtype=torch.int32)
        self.n_valid = 0

    def next_stage_offset(self) -> tuple[int, int]:
        cur = min(self.n_valid, self.cap_dyn)
        off = self.L0 + cur * self.L
        self.cur_slot = cur
        self.pending = True
        return off, off + self.L

    def plan_commit(self, q_new: torch.Tensor, cur_step_t: torch.Tensor, min_gap: int = 2, num_key: int = 4) -> dict[str, Any]:
        assert self.phys is not None and self.step is not None and self.valid is not None and self.qual is not None
        assert self.prompt_step is not None
        M = int(self.cap_dyn)
        B = int(self.phys.shape[0])
        dev = self.phys.device
        if M == 0:
            return {"noop": True}
        if M > 1:
            evict = compute_kv_evict_idx(
                policy="two_timescale",
                cur_step=cur_step_t,
                prompt_step=self.prompt_step,
                fifo_step=self.step.unsqueeze(1),
                fifo_valid=self.valid.unsqueeze(1),
                fifo_qual=self.qual.unsqueeze(1),
                min_gap=min_gap,
                num_key=num_key,
            )[:, 0]
        else:
            evict = torch.zeros((B,), device=dev, dtype=torch.long)
        p = self.phys.gather(1, evict.unsqueeze(1))  # [B, 1]
        r = torch.arange(M - 1, device=dev, dtype=torch.long).view(1, M - 1)
        keep = r + (r >= evict.unsqueeze(1)).to(dtype=torch.long)
        cur_col = cur_step_t.reshape(1, 1).to(dtype=torch.int32).expand(B, 1)
        q_clean = torch.nan_to_num(q_new.detach().float().view(B, 1), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        return {
            "p": p.squeeze(1).contiguous(),  # [B] int64
            "phys": torch.cat([self.phys.gather(1, keep), p], dim=1),
            "step": torch.cat([self.step.gather(1, keep), cur_col], dim=1),
            "valid": torch.cat([self.valid.gather(1, keep), torch.ones((B, 1), device=dev, dtype=torch.bool)], dim=1),
            "qual": torch.cat([self.qual.gather(1, keep), q_clean], dim=1),
        }

    def apply_commit(self, plan: dict[str, Any]) -> None:
        if not self.pending:
            return
        self.pending = False
        assert self.buf_k is not None and self.buf_v is not None
        assert self.phys is not None and self.step is not None and self.valid is not None and self.qual is not None
        M = int(self.cap_dyn)
        if M == 0 or plan.get("noop", False):
            return
        B, Hkv, tot_l, D = self.buf_k.shape
        if self.cur_slot == M:
            p_slot = plan["p"]  # [B]
            slot_ld = self.L * D
            BLOCK_E = 256
            if (
                _HAS_TRITON
                and self.buf_k.is_cuda
                and self.buf_k.dtype == torch.bfloat16
                and self.buf_v.dtype == torch.bfloat16
                and p_slot.dtype == torch.int64
                and self.buf_k.is_contiguous()
                and self.buf_v.is_contiguous()
                and p_slot.is_contiguous()
                and Hkv <= 65535
                and B <= 65535
                and ((slot_ld + BLOCK_E - 1) // BLOCK_E) <= ((1 << 31) - 1)
            ):
                with torch.cuda.device(self.buf_k.device):
                    _launch_g28(
                        _g28_kv_bank_commit_slot_kernel,
                        "_g28_kv_bank_commit_slot_kernel",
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
                        PER_SAMPLE_SLOT=True,
                        BLOCK_E=BLOCK_E,
                        num_warps=4,
                    )
                _bump_stat("bank_slot_copy")
            else:
                # Device-side `0`-`.item()` fallback (100% CUDAGraph-safe!)
                s0 = self.L0 + M * self.L
                dyn_end = self.L0 + M * self.L
                src_k = self.buf_k[:, :, s0 : s0 + self.L].unsqueeze(2)  # [B, Hkv, 1, L, D]
                src_v = self.buf_v[:, :, s0 : s0 + self.L].unsqueeze(2)
                dst_k = self.buf_k[:, :, self.L0 : dyn_end].view(B, Hkv, M, self.L, D)
                dst_v = self.buf_v[:, :, self.L0 : dyn_end].view(B, Hkv, M, self.L, D)
                sel = torch.arange(M, device=self.buf_k.device, dtype=p_slot.dtype).view(1, 1, M, 1, 1) == p_slot.view(
                    B, 1, 1, 1, 1
                )
                dst_k.copy_(torch.where(sel, src_k, dst_k))
                dst_v.copy_(torch.where(sel, src_v, dst_v))
        if self.n_valid < M:
            s = self.cur_slot
            self.step[:, s : s + 1].copy_(plan["step"][:, -1:])
            self.valid[:, s : s + 1].fill_(True)
            self.qual[:, s : s + 1].copy_(plan["qual"][:, -1:])
            self.n_valid += 1
        else:
            self.phys.copy_(plan["phys"])
            self.step.copy_(plan["step"])
            self.valid.copy_(plan["valid"])
            self.qual.copy_(plan["qual"])


@dataclass
class _G28HyenaState:
    hist_ring: torch.Tensor         # [2, B, Hp, Wp, 3*C] bf16/fp32
    h_ring_blc: torch.Tensor        # [W_t, B*Hp*Wp, C] bf16/fp32
    w_qkv_cat: torch.Tensor         # [3*C, C]
    w2d_9c: torch.Tensor            # [9, 3*C] fp32
    b2d: torch.Tensor               # [3*C] fp32
    wt_3c: torch.Tensor             # [3, 3*C] fp32
    bt: torch.Tensor                # [3*C] fp32
    kern_hw: torch.Tensor
    shortcut: torch.Tensor
    shortcut_t: torch.Tensor        # [C] fp32
    kt_table: torch.Tensor          # [W_t, W_t, C] fp32
    weight_sig: tuple[Any, ...] = ()
    kf_nvsubq: Any | None = None
    ks_ri_cufft: torch.Tensor | None = None
    cufft_hw: tuple[int, int] | None = None
    qk_scratch: torch.Tensor | None = None
    v_scratch: torch.Tensor | None = None
    z_scratch: torch.Tensor | None = None
    y_scratch: torch.Tensor | None = None


@dataclass
class _G28MotionGateState:
    has_t0: torch.Tensor            # [B] bool
    c_vis: torch.Tensor             # [B, 2] fp32
    c_vis_prev2: torch.Tensor       # [B, 2] fp32
    var_vis: torch.Tensor           # [B] fp32
    gap: torch.Tensor               # [B] fp32
    v_prev: torch.Tensor            # [B] fp32
    c_prev_step: torch.Tensor       # [B, 2] fp32
    var_prev_step: torch.Tensor     # [B] fp32


@dataclass
class _G28MFBankState:
    cap: int                        # 6 + rec_cap (0=t0, 1=causal t*_best, 2..5=4 mature lag>=6 top-band/first-NaN slots covering up to 4 near-tied mature champions within 3.5e-7, 6..=recent ring)
    dyn_cap: int                    # rec_cap >= 8 (retains all lag < 6 frames + circular horizon)
    k_bank: torch.Tensor            # [B, cap, N, c_mf]
    m_bank: torch.Tensor            # [B, cap, N, 2] fp32
    conf_bank: torch.Tensor         # [B, cap] fp32
    step_bank: torch.Tensor         # [B, cap] int32
    valid_bank: torch.Tensor        # [B, cap] bool
    best_score: torch.Tensor        # [B] fp32 (conf - 0.05 * 1[s==0], running causal max / first-NaN over 0 <= s < t)
    ones_slot_long: torch.Tensor    # [B] int64 filled with 1 (always points to running causal t*_best slot!)
    has_ptr: bool
    P_fg: torch.Tensor | None = None
    C_fg: torch.Tensor | None = None
    v_fg: torch.Tensor | None = None
    P_neg: torch.Tensor | None = None
    C_neg: torch.Tensor | None = None
    v_neg: torch.Tensor | None = None
    vis_pre_protos: torch.Tensor | None = None
    vis_pre_area_feat: torch.Tensor | None = None
    vis_pre_ok0: torch.Tensor | None = None


def _write_mf_dynamic_slot(
    bank_t: torch.Tensor,
    src_t: torch.Tensor,
    step_t: torch.Tensor,
    dyn_cap: int,
    slot_base: int = 6,
) -> None:
    """Write `src_t [B, ...]` into `bank_t[:, slot_base + ((step - 1) % dyn_cap), ...]` with `0` `.item()` sync!"""
    B = int(bank_t.shape[0])
    cap = int(bank_t.shape[1])
    if B == 0 or cap == 0 or dyn_cap < 1:
        return
    E = int(bank_t[0, 0].numel())
    if E == 0:
        return
    _check_tensor_storage_bounds(src_t, "src_t")
    BLOCK_E = min(1024, max(32, triton.next_power_of_2(min(E, 1024)))) if _HAS_TRITON else 256
    if (
        _HAS_TRITON
        and bank_t.is_cuda
        and bank_t.is_contiguous()
        and step_t.is_contiguous()
        and bank_t.dtype in (torch.bfloat16, torch.float32, torch.int32, torch.bool)
        and src_t.dtype == bank_t.dtype
        and step_t.dtype == torch.int32
        and slot_base == 6
        and B <= 65535
        and ((E + BLOCK_E - 1) // BLOCK_E) <= ((1 << 31) - 1)
    ):
        with torch.cuda.device(bank_t.device):
            _launch_g28(
                _g28_mf_slot_write_kernel,
                "_g28_mf_slot_write_kernel",
                (triton.cdiv(E, BLOCK_E), B),
                bank_t.view(B, cap, E),
                _materialize_clean(src_t).contiguous().view(B, E),
                step_t,
                E,
                cap,
                dyn_cap,
                SLOT_BASE=slot_base,
                BLOCK_E=BLOCK_E,
                num_warps=4,
            )
    else:
        rem = ((step_t.reshape(1).to(torch.int64) - 1) % int(dyn_cap) + int(dyn_cap)) % int(dyn_cap)
        target_slot = int(slot_base) + rem
        sel = torch.arange(cap, device=bank_t.device, dtype=torch.int64).view(1, cap, 1) == target_slot.view(1, 1, 1)
        bv = bank_t.view(B, cap, E)
        bv.copy_(torch.where(sel, _materialize_clean(src_t).reshape(B, 1, E), bv))


def _validate_supported_streaming_model(model: nn.Module) -> None:
    """Reject unsupported optional model variants upfront rather than silently omitting optional subpaths."""
    cfg_m = getattr(model, "config", None)
    if not bool(getattr(cfg_m, "causal_temporal", False)):
        raise ValueError("FlagshipV3StreamEngine requires causal_temporal=True on the VOS model")
    for idx, blk in enumerate(getattr(model, "blocks", ())):
        mx = getattr(blk, "mixer", None)
        kind = getattr(blk, "kind", "")
        if kind == "H":
            if getattr(mx, "short_conv", None) is None or getattr(mx, "short_conv_t", None) is None:
                raise ValueError(f"Block {idx} Hyena mixer lacks separable short_conv + short_conv_t required by G28-B1")
        elif kind == "G":
            if bool(getattr(mx, "use_m3", False)):
                raise ValueError(f"Block {idx} GDN2 use_m3=True is not supported by FlagshipV3StreamEngine")
            if bool(getattr(mx, "use_occ_freeze", False)):
                raise ValueError(f"Block {idx} GDN2 use_occ_freeze=True is not supported by FlagshipV3StreamEngine")
        elif kind == "A":
            if int(getattr(mx, "asym_kv_topk_k", 0) or 0) > 0:
                raise ValueError(f"Block {idx} FA3D asym_kv_topk_k > 0 is not supported by FlagshipV3StreamEngine")
    dec = getattr(model, "decoder", None)
    if dec is not None and bool(getattr(dec, "use_occ_head_v2", False)):
        raise ValueError("Decoder use_occ_head_v2=True is not supported by FlagshipV3StreamEngine")


def _tensor_meta_sig(t: torch.Tensor) -> tuple[Any, ...]:
    return (
        int(t.data_ptr()),
        _safe_version(t),
        t.device,
        t.dtype,
        tuple(int(d) for d in t.shape),
        tuple(int(s) for s in t.stride()),
        bool(t.is_neg()),
        bool(t.is_conj()),
    )


def _module_has_inference_tensors(mod: nn.Module) -> bool:
    for p in mod.parameters():
        if p.is_inference():
            return True
    for b in mod.buffers():
        if b.is_inference():
            return True
    return False


def _compute_model_signature(model: nn.Module) -> tuple[Any, ...]:
    """Build complete `(data_ptr, _version, device, dtype, shape, stride, neg/conj)` + norm `.eps` + block/RoPE config signature."""
    sig: list[Any] = []
    for p in model.parameters():
        sig.append(_tensor_meta_sig(p))
    for b in model.buffers():
        sig.append(_tensor_meta_sig(b))
    for mod in model.modules():
        eps_v = getattr(mod, "eps", None)
        rms_eps_v = getattr(mod, "rms_norm_eps", None)
        if isinstance(eps_v, (int, float)) or isinstance(rms_eps_v, (int, float)):
            sig.append(
                (
                    float(eps_v) if isinstance(eps_v, (int, float)) else None,
                    float(rms_eps_v) if isinstance(rms_eps_v, (int, float)) else None,
                )
            )
    for idx, blk in enumerate(getattr(model, "blocks", ())):
        mx = getattr(blk, "mixer", None)
        r_dims = getattr(mx, "rope_dims", None)
        r_ref = getattr(mx, "_rope_ref_hw", None)
        sig.append(
            (
                idx,
                getattr(blk, "kind", None),
                bool(getattr(blk, "use_value_resid", False)),
                getattr(mx, "rope_theta", None),
                getattr(mx, "temporal_theta", None),
                getattr(mx, "rope_mode", None),
                tuple(r_dims) if isinstance(r_dims, (list, tuple)) else r_dims,
                bool(getattr(mx, "temporal_rope", False)),
                bool(getattr(mx, "_fov_norm_rope", False)),
                tuple(r_ref) if isinstance(r_ref, (list, tuple)) else r_ref,
                bool(getattr(mx, "asym_kv_pool", False)),
                int(getattr(mx, "asym_kv_stride", 1) or 1),
                int(getattr(mx, "asym_kv_min_hw", 0) or 0),
                float(getattr(mx, "rms_norm_eps", 0.0) or 0.0),
                bool(getattr(mx, "use_qk_norm", False)),
                bool(getattr(mx, "use_v_rmsnorm", False)),
                bool(getattr(mx, "use_3d_rope", False)),
                bool(getattr(mx, "use_2d_rope", False)),
                bool(getattr(mx, "allow_reduced_precision", False)),
            )
        )
    return tuple(sig)


class FlagshipV3StreamEngine:
    """Production `O(1)` `T=1` streaming & per-tick `CUDAGraph` engine for `400M Flagship v3` (`2H:2G:4A`).

    Temporal contract:
      - `FA3D` KV memory bank attends up to `K_mem` frames (`1` pinned `t=0` prompt + `max(0, K_mem - 2)` retained past
        frames + `1` current frame `t`).
      - `HyenaND3D` evaluates an exact causal `short_conv_t` (`kt=3`) + bounded `K_mem`-tap causal `TemporalKernel1D`
        ring (`exact` for `t < K_mem`, bounded `O(1)` `K_mem`-tap causal window for `t >= K_mem`).
      - `DecoderIterCorr2Pass` (`FastIC2`) accumulates causal prefix foreground/background prototypes `0..t`.
      - `SelfBootstrappedMultiFrameBank` (`MFBank`) retains pinned `t=0`, exact running causal `t*_best`, 4 mature
        (`lag >= 6`) `t_prev` slots (`Slots 2..5`: strict `argmax psi` / first-`NaN` + 3 earliest within `[psi_max - 3.5e-7, psi_max]`,
        covering up to 4 near-tied mature champions within the `3.5e-7` ~6-ULP band; an artificially crafted >4-way sub-`3.5e-7`
        tie exceeds fixed 4-slot `O(1)` capacity), and `>=8`-slot recent ring for `O(1)` `t_prev` & `t_best` selection.
    """

    def __init__(self, model: nn.Module, cfg: G28B1StreamConfig | None = None) -> None:
        self.model = _unwrap_model(model)
        self.cfg = copy.deepcopy(cfg) if cfg is not None else G28B1StreamConfig()
        _validate_supported_streaming_model(self.model)
        self._mxfp8 = _StaticMXFP8WeightBank(min_m=self.cfg.mxfp8_min_m) if self.cfg.enable_static_mxfp8 else None
        self._step_lock = threading.RLock()
        self._last_done_event: torch.cuda.Event | None = None
        self._last_event_device: torch.device | None = None
        self._last_stream_id: int | None = None
        self._poisoned: bool = False
        self.reset()

    def _sync_stream_before_access(self, dev: torch.device) -> torch.cuda.Stream | None:
        """Establish happens-after ordering on `current_stream(dev)` BEFORE reading, snapshotting, or mutating any state tensor."""
        if dev.type == "cuda":
            cur_stream = torch.cuda.current_stream(dev)
            if self._last_done_event is not None and self._last_stream_id != cur_stream.cuda_stream:
                cur_stream.wait_event(self._last_done_event)
            return cur_stream
        if self._last_done_event is not None and torch.cuda.is_available():
            try:
                self._last_done_event.synchronize()
            except Exception:
                pass
        return None

    def _record_stream_after_access(self, cur_stream: torch.cuda.Stream | None, dev: torch.device) -> None:
        if cur_stream is not None:
            if self._last_done_event is None:
                self._last_done_event = torch.cuda.Event()
            self._last_done_event.record(cur_stream)
            self._last_event_device = dev
            self._last_stream_id = cur_stream.cuda_stream

    def reset(self) -> None:
        with self._step_lock:
            if getattr(self, "_last_done_event", None) is not None and torch.cuda.is_available():
                try:
                    ev_dev = getattr(self, "_last_event_device", None)
                    if ev_dev is not None and ev_dev.type == "cuda":
                        torch.cuda.current_stream(ev_dev).wait_event(self._last_done_event)  # type: ignore[arg-type]
                    self._last_done_event.synchronize()  # type: ignore[union-attr]
                except Exception:
                    pass
            self._poisoned = False
            self.step_idx = 0
            self.step_t: torch.Tensor | None = None
            self._session_input_sig: tuple[Any, ...] | None = None
            self._last_model_sig: tuple[Any, ...] | None = None
            self._prompt_area_in: torch.Tensor | None = None
            self.phi0_in: torch.Tensor | None = None
            self.m0_2ch_in: torch.Tensor | None = None
            self.phi_prev_in: torch.Tensor | None = None
            self.phi0_mid: torch.Tensor | None = None
            self.m0_2ch_mid: torch.Tensor | None = None
            self.phi_prev_mid: torch.Tensor | None = None
            self.m0_area: torch.Tensor | None = None
            self.m0_max: torch.Tensor | None = None
            self.hyena_states: dict[int, _G28HyenaState] = {}
            self.gdn2_states: dict[int, torch.Tensor] = {}
            self._gdn2_w_qkv: dict[int, tuple[tuple[Any, ...], torch.Tensor]] = {}
            self._fa3d_w_kv: dict[int, tuple[tuple[Any, ...], torch.Tensor]] = {}
            self.kv_banks: dict[int, _G28KVBankBHLD] = {}
            self.q_bhld_bufs: dict[int, torch.Tensor] = {}
            self.mf_state: _G28MFBankState | None = None
            self.motion_state: _G28MotionGateState | None = None
            self.dec_state = _DecoderState()
            self.rope_q_table: dict[Any, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int]] = {}
            self.rope_k_table: dict[Any, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int]] = {}
            if self._mxfp8 is not None:
                self._mxfp8.clear()
            self._cg_key: tuple[Any, ...] | None = None
            self._cg: torch.cuda.CUDAGraph | None = None
            self._cg_frame_in: torch.Tensor | None = None
            self._cg_out: dict[str, torch.Tensor] | None = None
            self._last_done_event = None
            self._last_event_device = None
            self._last_stream_id = None
            self.last_capture_ms: float = 0.0
            self.last_first_use_capture_total_ms: float = 0.0

    def _invalidate_weight_caches(self) -> None:
        """Drop derived weight/spectrum caches & captured CUDAGraph when model weights/buffers mutate in-place."""
        self._cg = None
        self._cg_key = None
        self._cg_frame_in = None
        self._cg_out = None
        self._gdn2_w_qkv.clear()
        self._fa3d_w_kv.clear()
        self.rope_q_table.clear()
        self.rope_k_table.clear()
        if self._mxfp8 is not None:
            self._mxfp8.clear()

    def _lin(self, x2d: torch.Tensor, lin_mod: nn.Linear) -> torch.Tensor:
        if self._mxfp8 is not None and lin_mod.bias is None and (not _has_module_hooks(lin_mod)):
            return self._mxfp8.linear(x2d, lin_mod.weight, None, module=lin_mod)
        return lin_mod(x2d)

    def _lin_w(self, x2d: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if self._mxfp8 is not None:
            return self._mxfp8.linear(x2d, w, None)
        return F.linear(x2d, w)

    def _anchor_cv_step(self, mod: Any, phi_t: torch.Tensor, phi0: torch.Tensor, m0_2ch: torch.Tensor) -> dict[str, torch.Tensor]:
        B, _one, Hp, Wp, C = phi_t.shape
        N = Hp * Wp
        dtype = _autocast_compute_dtype(phi_t)
        if getattr(mod, "inward_logit_scale", False):
            scale = _clamp_with_inward_grad(mod.logit_scale.float(), 0.0, math.log(50.0)).exp()
            z_dust = (
                _clamp_with_inward_grad(mod.dustbin_cos.float(), -0.5, 0.95) * scale
                if mod.dustbin_cos is not None
                else None
            )
        else:
            scale = mod.logit_scale.float().exp().clamp(max=50.0)
            z_dust = mod.dustbin_cos.float().clamp(-0.5, 0.95) * scale if mod.dustbin_cos is not None else None
        if getattr(mod, "scale_norm_dustbin", False) and z_dust is not None and N != 1024:
            z_dust = z_dust + math.log(float(N) / 1024.0)

        if _HAS_TRITON and phi_t.is_cuda and hasattr(_ck_mod, "triton_anchor_cv_q2"):
            coords = mod._get_coords(Hp, Wp, phi_t.device).to(dtype=dtype).squeeze(0).squeeze(0)
            tr_out = _ck_mod.triton_anchor_cv_q2(
                phi_t.to(dtype=dtype).view(B, 1, N, C),
                phi0.to(dtype=dtype).squeeze(1),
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
                "occ_stats": tr_out["occ_stats"].to(dtype=dtype),
            }

        # Exact CPU / eager reference (matching AllPairsAnchorCostVolumeV2.forward bit-for-bit!)
        q = phi_t.to(dtype=dtype).reshape(B, 1, N, C)
        coords = mod._get_coords(Hp, Wp, phi_t.device).to(dtype=dtype)
        with torch.amp.autocast(device_type=phi_t.device.type, enabled=False):
            cos_raw = torch.matmul(q, phi0.transpose(-1, -2)).float()
            sim = cos_raw * scale
            if z_dust is not None:
                dust_col = z_dust.view(1, 1, 1, 1).expand(B, 1, N, 1)
                a_ext = torch.softmax(torch.cat([sim, dust_col], dim=-1), dim=-1)
                a_f = a_ext[..., :N]
                p_dust = a_ext[..., N:].to(dtype=dtype)
            else:
                a_f = torch.softmax(sim, dim=-1)
                p_dust = q.new_zeros((B, 1, N, 1))
            a_fwd = a_f.to(dtype=dtype)
            p_warp = torch.matmul(a_fwd, m0_2ch.unsqueeze(1))
            f_warp = torch.matmul(a_fwd, phi0)
            inv_non_dust = 1.0 / (1.0 - p_dust.float()).clamp_min(1e-4)
            u_flow = ((torch.matmul(a_fwd, coords).float() * inv_non_dust) - coords.float()).to(dtype=dtype)
            fg_m = (m0_2ch[..., 1].float() > 0.05).view(B, 1, 1, N)
            bg_m = ~fg_m
            has_fg = fg_m.any(dim=-1, keepdim=True)
            has_bg = bg_m.any(dim=-1, keepdim=True)
            neg_two = cos_raw.new_full((), -2.0)
            z_s = cos_raw.new_zeros((B, 1, N, 1))
            s_fg = torch.where(has_fg, cos_raw.masked_fill(~fg_m, neg_two).amax(dim=-1, keepdim=True), z_s)
            s_bg = torch.where(has_bg, cos_raw.masked_fill(~bg_m, neg_two).amax(dim=-1, keepdim=True), z_s)
            mrg = torch.where(has_fg & has_bg, (s_fg - s_bg).to(dtype=dtype), q.new_zeros((B, 1, N, 1)))
            s_fg_d, s_bg_d = s_fg.to(dtype=dtype), s_bg.to(dtype=dtype)
            attn_fg = torch.softmax(sim.masked_fill(~fg_m, -1e4), dim=-1).to(dtype=dtype)
            u_fg_raw = torch.matmul(attn_fg, coords) - coords
            u_fg = torch.where(has_fg, u_fg_raw, torch.zeros_like(u_fg_raw))
            if mod.use_dual_softmax_cycle:
                a_rev = torch.softmax(sim, dim=-2)
                p_cyc = (a_f * a_rev).sum(dim=-1, keepdim=True).to(dtype=dtype)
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
            ).to(dtype=dtype)
        dense = torch.cat([p_warp, f_warp, u_flow, u_fg, mrg, s_fg_d, s_bg_d, p_dust, p_cyc], dim=-1).view(B, 1, Hp, Wp, -1)
        return {"dense": dense, "p_warp": p_warp.view(B, 1, Hp, Wp, 2), "u_flow": u_flow.view(B, 1, Hp, Wp, 2), "occ_stats": occ_stats}

    def _g28_adj_corr_step(
        self,
        adj_mod: Any,
        phi_prev_n: torch.Tensor,
        phi_cur_n: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact single-frame causal `AdjacentFrameCostVolume` (`t-1 -> t`) using Triton 4D corr + `inward_logit_scale`."""
        B, _one, Hp, Wp, _C = phi_cur_n.shape
        dtype = _autocast_compute_dtype(phi_cur_n)
        pa = phi_prev_n.to(dtype=dtype)
        pb = phi_cur_n.to(dtype=dtype)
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
            adj_aux = _ck_mod.triton_adj_c2d_stats_flow(c2d, scale_adj, radius=adj_mod.radius).to(dtype=dtype)
        else:
            with torch.amp.autocast(device_type=phi_cur_n.device.type, enabled=False):
                c2d_f = c2d.float()
                attn_adj = torch.softmax(c2d_f * scale_adj, dim=-1)
                grid = adj_mod._offset_grid.to(device=phi_cur_n.device, dtype=torch.float32)
                u_adj = torch.matmul(attn_adj, grid)
                top2 = c2d_f.topk(k=min(2, c2d_f.shape[-1]), dim=-1).values
                s_adj_max = top2[..., 0:1]
                s_adj_mrg = top2[..., 0:1] - top2[..., 1:2] if top2.shape[-1] == 2 else torch.zeros_like(s_adj_max)
                adj_aux = torch.cat([u_adj, s_adj_max, s_adj_mrg], dim=-1).to(dtype=dtype)
        e_motion = adj_mod.mlp(c4d)
        return e_motion, adj_aux

    def _g28_motion_gate_step(
        self,
        mg: Any,
        p_mid_t: torch.Tensor,          # [B, 1, Hp, Wp]
        vis_prob_t: torch.Tensor,       # [B, 1]
        is_step0: bool,
    ) -> torch.Tensor:
        """In-place `CUDAGraph`-safe `O(1)` Kalman trajectory recurrence matching `SAMURAIMotionGate.forward`!"""
        B, _one, Hp, Wp = p_mid_t.shape
        out_dtype = _autocast_compute_dtype(p_mid_t)
        yy, xx = mg._get_yx(Hp, Wp, p_mid_t.device)
        yy_b = yy.view(1, 1, Hp, Wp)
        xx_b = xx.view(1, 1, Hp, Wp)

        with torch.amp.autocast(device_type=p_mid_t.device.type, enabled=False):
            p_f = p_mid_t.float().clamp(0.0, 1.0)
            mass = p_f.sum(dim=(-2, -1))  # [B, 1]
            has_mass = mass > 1e-3
            mass_safe = mass.clamp_min(1e-4)
            cy = torch.where(has_mass, (p_f * yy_b).sum(dim=(-2, -1)) / mass_safe, torch.zeros_like(mass))
            cx = torch.where(has_mass, (p_f * xx_b).sum(dim=(-2, -1)) / mass_safe, torch.zeros_like(mass))
            c_cur = torch.stack([cy[:, 0], cx[:, 0]], dim=-1)  # [B, 2]
            dist2 = (yy_b - cy.view(B, 1, 1, 1)).square() + (xx_b - cx.view(B, 1, 1, 1)).square()
            var_raw = (p_f * dist2).sum(dim=(-2, -1)) / mass_safe
            var_cur = torch.where(has_mass, var_raw.clamp(0.01, 0.35), torch.full_like(var_raw, 0.15))[:, 0]  # [B]

            if getattr(mg, "inward_logit_scale", False):
                sb2 = _clamp_with_inward_grad(mg.log_sigma_base.float(), math.log(0.05), 0.0).exp().square()
                sr2 = _clamp_with_inward_grad(mg.log_sigma_reappear.float(), math.log(0.10), math.log(2.5)).exp().square()
            else:
                sb2 = mg.log_sigma_base.float().exp().clamp(0.05, 1.0).square()
                sr2 = mg.log_sigma_reappear.float().exp().clamp(0.10, 2.5).square()
            vel_damp = torch.sigmoid(mg.vel_damp_logit.float())
            v_cur = (vis_prob_t.float().clamp(0.0, 1.0) * has_mass.float())[:, 0]

            if is_step0 or self.motion_state is None:
                c_hat = c_cur
                se2 = (var_cur + sb2).clamp_min(1e-4)
                self.motion_state = _G28MotionGateState(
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
                mst = self.motion_state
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
                # Strictly in-place updates so CUDAGraph replay mutates persistent buffers (`0` pointer rebinding!)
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
            return torch.stack([torch.exp(log_g), ny, nx], dim=-1).to(dtype=out_dtype)

    def _hyena_weight_sig(self, mixer: Any, Hp: int, Wp: int, device: torch.device, dtype: torch.dtype) -> tuple[Any, ...]:
        sig: list[Any] = [
            int(Hp),
            int(Wp),
            device,
            dtype,
            bool(getattr(mixer, "allow_reduced_precision", False)),
            int(getattr(mixer, "kernel_group_size", 1) or 1),
            float(getattr(mixer, "rms_norm_eps", 0.0) or 0.0),
        ]
        for p in mixer.parameters():
            sig.append(_tensor_meta_sig(p))
        for b in mixer.buffers():
            sig.append(_tensor_meta_sig(b))
        return tuple(sig)

    def _populate_hyena_derived(
        self, mixer: Any, B: int, Hp: int, Wp: int, device: torch.device, dtype: torch.dtype
    ) -> dict[str, Any]:
        C = int(mixer.d_model)
        C3 = 3 * C
        W_t = int(self.cfg.k_mem)
        use_tri = device.type == "cuda"
        with torch.inference_mode(False), torch.no_grad():
            wq_c = _clean_contig_param(mixer.wq.weight.detach(), "hyena.wq.weight", (C, C), device)
            wk_c = _clean_contig_param(mixer.wk.weight.detach(), "hyena.wk.weight", (C, C), device)
            wv_c = _clean_contig_param(mixer.wv.weight.detach(), "hyena.wv.weight", (C, C), device)
            w_qkv_cat = torch.cat([wq_c, wk_c, wv_c], dim=0).to(dtype=dtype).contiguous()
            sc2d_w = _clean_contig_param(mixer.short_conv.weight.detach(), "hyena.short_conv.weight", None, device)
            w2d_9c = sc2d_w.float().reshape(C3, 9).transpose(0, 1).contiguous()
            b2d = (
                _clean_contig_param(mixer.short_conv.bias.detach(), "hyena.short_conv.bias", (C3,), device).float().contiguous()
                if mixer.short_conv.bias is not None
                else torch.zeros((C3,), device=device, dtype=torch.float32)
            )
            sct_w = _clean_contig_param(mixer.short_conv_t.weight.detach(), "hyena.short_conv_t.weight", None, device)
            wt_3c = sct_w.float().reshape(C3, 3).transpose(0, 1).contiguous()
            bt = (
                _clean_contig_param(mixer.short_conv_t.bias.detach(), "hyena.short_conv_t.bias", (C3,), device).float().contiguous()
                if mixer.short_conv_t.bias is not None
                else torch.zeros((C3,), device=device, dtype=torch.float32)
            )
            if use_tri and mixer._can_use_fused_siren3_mask(None, True):
                kern_hw = mixer._run_fused_siren3_mask_bhl((1, Hp, Wp), out_is_bf16=False).squeeze(2).contiguous()
            else:
                kern_blh, coords = mixer.kernel_gen((1, Hp, Wp), conditioning=None, use_triton=use_tri)
                kern_hw = mixer.mask.apply_and_to_bhl(kern_blh, coords, use_triton=use_tri).squeeze(2).contiguous()
            kern_t = mixer.temporal_kernel(W_t, conditioning=None, causal=True, out_dtype=torch.float32).contiguous()
            kt_exp = (
                kern_t.float()
                if mixer.kernel_group_size == 1
                else kern_t.float().repeat_interleave(mixer.kernel_group_size, dim=1)
            ).squeeze(0)
            kt_table = torch.empty((W_t, W_t, C), device=device, dtype=torch.float32)
            slots = torch.arange(W_t, device=device)
            for h in range(W_t):
                lags = (h - slots) % W_t
                kt_table[h] = kt_exp[:, lags].transpose(0, 1).contiguous()

            tile = nvsubq_fft2d_eligible(
                Hp, Wp, int(kern_hw.shape[-2]), int(kern_hw.shape[-1]),
                Hp - 1, Wp - 1, B, 1, dtype, device,
                channels=C, bk=int(kern_hw.shape[0]),
                allow_reduced_precision=bool(mixer.allow_reduced_precision),
                is_eval_cached=True,
            )
            kf_nv = None
            ks_ri = None
            cufft_hw = None
            if tile is not None:
                kf_nv = nvsubq_build_eval_kf(kern_hw, mixer.shortcut, Hp - 1, Wp - 1, tile, dtype)
            elif use_tri:
                KH, KW = int(kern_hw.shape[-2]), int(kern_hw.shape[-1])
                FH = _w10_min_alias_free_fft_len(Hp, KH, Hp - 1)
                FW = _w10_min_alias_free_fft_len(Wp, KW, Wp - 1)
                ks_ri = torch.view_as_real(torch.fft.rfft2(kern_hw.float(), s=(FH, FW), dim=(2, 3))).contiguous()
                cufft_hw = (FH, FW)
        return {
            "w_qkv_cat": w_qkv_cat,
            "w2d_9c": w2d_9c,
            "b2d": b2d,
            "wt_3c": wt_3c,
            "bt": bt,
            "kern_hw": kern_hw,
            "shortcut": _clean_contig_param(mixer.shortcut.detach(), "hyena.shortcut", None, device),
            "shortcut_t": _clean_contig_param(
                mixer.temporal_kernel.shortcut_t.detach(), "hyena.shortcut_t", None, device
            ).float().reshape(C).contiguous(),
            "kt_table": kt_table,
            "kf_nvsubq": kf_nv,
            "ks_ri_cufft": ks_ri,
            "cufft_hw": cufft_hw,
            "weight_sig": self._hyena_weight_sig(mixer, Hp, Wp, device, dtype),
        }

    def _init_hyena_state(self, idx: int, mixer: Any, B: int, Hp: int, Wp: int, device: torch.device, dtype: torch.dtype) -> _G28HyenaState:
        C = int(mixer.d_model)
        C3 = 3 * C
        W_t = int(self.cfg.k_mem)
        BHW = B * Hp * Wp
        use_tri = device.type == "cuda"
        d = self._populate_hyena_derived(mixer, B, Hp, Wp, device, dtype)
        use_bf16_scratch = use_tri and dtype == torch.bfloat16 and C <= 2048
        ring_dt = dtype if (bool(self.cfg.hyena_bf16_ring) and dtype == torch.bfloat16) else torch.float32
        with torch.inference_mode(False):
            st = _G28HyenaState(
                hist_ring=torch.zeros((2, B, Hp, Wp, C3), device=device, dtype=dtype),
                h_ring_blc=torch.zeros((W_t, BHW, C), device=device, dtype=ring_dt),
                qk_scratch=torch.empty((BHW, 2 * C), device=device, dtype=torch.bfloat16) if use_bf16_scratch else None,
                v_scratch=torch.empty((BHW, C), device=device, dtype=torch.bfloat16) if use_bf16_scratch else None,
                z_scratch=torch.empty((B, C, 1, Hp, Wp), device=device, dtype=torch.bfloat16) if use_bf16_scratch else None,
                y_scratch=torch.empty((BHW, C), device=device, dtype=torch.bfloat16) if use_bf16_scratch else None,
                **d,
            )
        self.hyena_states[idx] = st
        return st

    def _hyena_step(self, idx: int, mixer: Any, h_in: torch.Tensor, step_t: torch.Tensor) -> torch.Tensor:
        B, _one, Hp, Wp, C = h_in.shape
        dt = _autocast_compute_dtype(h_in)
        st = self.hyena_states.get(idx)
        cur_wsig = self._hyena_weight_sig(mixer, Hp, Wp, h_in.device, dt)
        has_inf_w = _module_has_inference_tensors(mixer)
        if st is None:
            st = self._init_hyena_state(idx, mixer, B, Hp, Wp, h_in.device, dt)
        elif (has_inf_w or st.weight_sig != cur_wsig) and not (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        ):
            d = self._populate_hyena_derived(mixer, B, Hp, Wp, h_in.device, dt)
            for k_attr, v_attr in d.items():
                setattr(st, k_attr, v_attr)

        x_flat = h_in.reshape(B * Hp * Wp, C).to(dtype=dt)
        if (
            _has_module_hooks(mixer.wq)
            or _has_module_hooks(mixer.wk)
            or _has_module_hooks(mixer.wv)
            or mixer.wq.bias is not None
            or mixer.wk.bias is not None
            or mixer.wv.bias is not None
        ):
            qkv_blc = torch.cat(
                [self._lin(x_flat, mixer.wq), self._lin(x_flat, mixer.wk), self._lin(x_flat, mixer.wv)], dim=-1
            ).view(B, Hp, Wp, 3 * C)
        else:
            qkv_blc = self._lin_w(x_flat, st.w_qkv_cat).view(B, Hp, Wp, 3 * C)

        z_nchw, v_blc = g28_hyena_t1_pre_fft(
            qkv_blc,
            st.hist_ring,
            st.w2d_9c,
            st.b2d,
            st.wt_3c,
            st.bt,
            mixer.in_norm_w,
            step_t,
            mixer.rms_norm_eps,
            qk_scratch=st.qk_scratch,
            v_out=st.v_scratch,
            z_out=st.z_scratch,
        )

        if st.kf_nvsubq is not None:
            # At T=1, `[B, C, 1, Hp, Wp].view(B, 1, C, Hp, Wp)` is ZERO-COPY identical to `.permute(0, 2, 1, 3, 4)`!
            h_hw = nvsubq_eval_fftconv2d_btchw(z_nchw.view(B, 1, C, Hp, Wp), st.kf_nvsubq).view(B, C, 1, Hp, Wp)
        elif z_nchw.is_cuda and st.ks_ri_cufft is not None and st.cufft_hw is not None:
            FH, FW = st.cufft_hw
            FW_half = FW // 2 + 1
            M_f = FH * FW_half
            C_k = int(st.kern_hw.shape[1])
            group_size = C // C_k
            xs_ri = torch.view_as_real(torch.fft.rfft2(z_nchw.float(), s=(FH, FW), dim=(3, 4))).contiguous()
            ys_ri = torch.empty_like(xs_ri)
            BLOCK_M = 256
            key_cm = ("cufft_cmul_fwd_g28b1", z_nchw.device.index, group_size, False, False, True, True, False, M_f % 16 == 0)
            _w10_fast_triton_launch(
                _w10_cufft_cmul_2d_fwd_safe_kernel,
                "cufft_cmul_fwd",
                key_cm,
                ((M_f + BLOCK_M - 1) // BLOCK_M, C_k),
                (xs_ri, st.ks_ri_cufft, ys_ri, B, C, C_k, 1, M_f),
                {"GROUP_SIZE": group_size, "FILM_BATCHED": False, "BLOCK_M": BLOCK_M, "num_warps": 4},
                z_nchw.device,
                allow_fast=False,
            )
            y_full = torch.fft.irfft2(torch.view_as_complex(ys_ri), s=(FH, FW), dim=(3, 4))
            h_hw = _hyena640_crop_cast_add_shortcut_safe_op(
                y_full, z_nchw, st.shortcut, Hp - 1, Wp - 1, Hp, Wp, _w10_dtype_to_code(dt)
            )
        else:
            h_hw = _hyena640_fftconv2d_fwd_op(z_nchw, st.kern_hw, st.shortcut, Hp - 1, Wp - 1)

        y_blc = g28_hyena_t1_post_fft(
            h_hw,
            st.h_ring_blc,
            st.kt_table,
            st.shortcut_t,
            v_blc,
            mixer.out_norm_w,
            step_t,
            mixer.rms_norm_eps,
            y_out=st.y_scratch,
        )
        return self._lin(y_blc, mixer.wo).view(B, 1, Hp, Wp, C)

    def _gdn2_step(
        self,
        idx: int,
        blk: Any,
        x_in: torch.Tensor,
        regs_t0: torch.Tensor | None,
        is_step0: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        mixer = blk.mixer
        B, _one, Hp, Wp, C = x_in.shape
        N = Hp * Wp
        H = int(mixer.n_heads)
        D = int(mixer.head_dim)
        dt = _autocast_compute_dtype(x_in)
        R = int(regs_t0.shape[1]) if (is_step0 and regs_t0 is not None) else 0
        L = R + N

        x_cat = torch.cat([regs_t0, x_in.reshape(B, N, C)], dim=1) if R > 0 else x_in.reshape(B, N, C)
        h_cat = blk.norm1(x_cat).to(dtype=dt)
        h_2d = h_cat.reshape(B * L, C)
        if (
            _has_module_hooks(mixer.wq)
            or _has_module_hooks(mixer.wk)
            or _has_module_hooks(mixer.wv)
            or mixer.wq.bias is not None
            or mixer.wk.bias is not None
            or mixer.wv.bias is not None
        ):
            q_all = _clean_contig_param(self._lin(h_2d, mixer.wq).reshape(B, L, H, D), "gdn2.q", (B, L, H, D), x_in.device)
            k_all = _clean_contig_param(self._lin(h_2d, mixer.wk).reshape(B, L, H, D), "gdn2.k", (B, L, H, D), x_in.device)
            v_all = _clean_contig_param(self._lin(h_2d, mixer.wv).reshape(B, L, H, D), "gdn2.v", (B, L, H, D), x_in.device)
        else:
            g_has_inf = any(w.is_inference() for w in (mixer.wq.weight, mixer.wk.weight, mixer.wv.weight))
            w_meta = (
                _tensor_meta_sig(mixer.wq.weight),
                _tensor_meta_sig(mixer.wk.weight),
                _tensor_meta_sig(mixer.wv.weight),
            )
            cached_g = None if g_has_inf else self._gdn2_w_qkv.get(idx)
            if cached_g is None or cached_g[0] != w_meta or cached_g[1].dtype != dt or cached_g[1].device != x_in.device:
                with torch.inference_mode(False), torch.no_grad():
                    w_cat = torch.cat(
                        [
                            _clean_contig_param(mixer.wq.weight.detach(), "gdn2.wq.weight", (H * D, C), x_in.device),
                            _clean_contig_param(mixer.wk.weight.detach(), "gdn2.wk.weight", (H * D, C), x_in.device),
                            _clean_contig_param(mixer.wv.weight.detach(), "gdn2.wv.weight", (H * D, C), x_in.device),
                        ],
                        dim=0,
                    ).to(device=x_in.device, dtype=dt).contiguous()
                if not g_has_inf:
                    self._gdn2_w_qkv[idx] = (w_meta, w_cat)
            else:
                w_cat = cached_g[1]
            qkv_cat = self._lin_w(h_2d, w_cat).view(B, L, 3, H, D)
            q_all = qkv_cat[:, :, 0].contiguous()
            k_all = qkv_cat[:, :, 1].contiguous()
            v_all = qkv_cat[:, :, 2].contiguous()

        x_pool = h_cat[:, R:].view(B, 1, N, C).mean(dim=2)
        raw_g = mixer.gate_up(F.silu(mixer.gate_down(x_pool)))
        pin_here = bool(is_step0 and mixer.pin_t0_vis)
        o_nw_c = _clean_contig_param(mixer.o_norm_w, "gdn2.o_norm_w", (D,), x_in.device)
        d_sk_c = _clean_contig_param(mixer.d_skip, "gdn2.d_skip", (H,), x_in.device)

        if idx not in self.gdn2_states:
            self.gdn2_states[idx] = torch.zeros((B, H, D, D), device=x_in.device, dtype=torch.float32)
        S_buf = self.gdn2_states[idx]

        if x_in.is_cuda and (not mixer.use_m3) and (D == 128):
            if pin_here:
                vis_in = torch.ones((B, 1), device=x_in.device, dtype=torch.float32)
                vis_is_logit = False
            else:
                vis_in = mixer.vis_proj(x_pool).reshape(B, 1)
                vis_is_logit = True
            a_t, sb_t, w_t = _GDN2GateVisFn.apply(raw_g, vis_in, H, D, pin_here, vis_is_logit)
            sal_all = mixer.salience_proj(h_cat)
            sqrt_pi = _GDN2SalSqrtPiFn.apply(sal_all, R, 1, N)
            cos, sin = (
                mixer._get_rope((1, Hp, Wp), x_in.device, t_offset=0)
                if mixer.use_2d_rope
                else (torch.empty((1,), device=x_in.device, dtype=torch.float32),) * 2
            )
            gluon_mod = _get_gdn2_gluon_sm103() if bool(getattr(mixer, "use_gluon_gdn2", True)) else None
            init_opt = S_buf if (not is_step0) else None
            if gluon_mod is not None and gluon_mod._can_use_gluon_gdn2_core(q_all, N, D):
                out_4d, S_next = gluon_mod.gdn2_gluon_core(
                    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_nw_c, d_sk_c,
                    cos, sin, init_opt,
                    R=R, T=1, N=N, n_fwd_heads=H,
                    use_rope=bool(mixer.use_2d_rope), rms_norm_eps=float(mixer.rms_norm_eps),
                    cache_fwd_intermediates=False,
                )
            else:
                init_arg = S_buf if (not is_step0) else torch.empty((1,), device=x_in.device, dtype=torch.float32)
                out_4d, S_next = _GDN2CoreWave6Fn.apply(
                    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_nw_c, d_sk_c,
                    cos, sin, init_arg, (not is_step0), R, 1, N, H, bool(mixer.use_2d_rope), float(mixer.rms_norm_eps),
                    False,
                )
            S_buf.copy_(S_next)
            o_flat = out_4d.reshape(B * L, mixer.d_attn)
        else:
            rg_f = raw_g.view(B, 1, H, 3, D).float()
            a_t = torch.sigmoid(rg_f[:, :, :, 0, :])
            sb_base = torch.sqrt(2.0 * torch.sigmoid(rg_f[:, :, :, 1, :]))
            w_base = torch.sigmoid(rg_f[:, :, :, 2, :])
            vis_f = (
                torch.ones((B, 1), device=x_in.device, dtype=torch.float32)
                if pin_here
                else torch.sigmoid(mixer.vis_proj(x_pool).reshape(B, 1).float())
            )
            vis_4d = vis_f.view(B, 1, 1, 1)
            sb_t = vis_4d * sb_base
            w_t = vis_4d * w_base
            sal_all = mixer.salience_proj(h_cat)
            sal_logits = (sal_all[:, R:] if R > 0 else sal_all).view(B, 1, N, H).float()
            sqrt_pi = torch.sqrt(torch.softmax(sal_logits, dim=2).clamp_min(1e-12))
            q_sp_raw, k_sp_raw, v_sp = q_all[:, R:], k_all[:, R:], v_all[:, R:]
            q_sp = F.normalize(F.silu(q_sp_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_sp.dtype)
            k_sp = F.normalize(F.silu(k_sp_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_sp.dtype)
            if mixer.use_2d_rope:
                cos, sin = mixer._get_rope((1, Hp, Wp), x_in.device, t_offset=0)
                q_sp = apply_3d_rope_pytorch(q_sp, cos, sin)
                k_sp = apply_3d_rope_pytorch(k_sp, cos, sin)
            q_f = q_sp.view(B, 1, N, H, D).permute(0, 1, 3, 2, 4).contiguous()
            k_f = k_sp.view(B, 1, N, H, D).permute(0, 1, 3, 2, 4).contiguous()
            v_f = v_sp.view(B, 1, N, H, D).permute(0, 1, 3, 2, 4).contiguous()
            spi_bth = sqrt_pi.permute(0, 1, 3, 2).unsqueeze(-1).to(dtype=k_f.dtype)
            k_w = k_f * spi_bth
            v_w = v_f * spi_bth
            G_t = torch.matmul(k_w.transpose(-1, -2), k_w)
            U_scan = torch.matmul(k_w.transpose(-1, -2), v_w)
            eff_init = None if is_step0 else S_buf
            if R > 0:
                q_pre = F.normalize(F.silu(q_all[:, :R].float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_all.dtype)
                k_pre = F.normalize(F.silu(k_all[:, :R].float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_all.dtype)
                v_pre = v_all[:, :R]
                s_pre = torch.matmul(k_pre.permute(0, 2, 1, 3).float().transpose(-1, -2), v_pre.permute(0, 2, 1, 3).float()) / float(R)
                eff_init = s_pre if eff_init is None else (eff_init + s_pre)
            else:
                q_pre = v_pre = None
            S_all, S_next = gdn2_state_scan_pytorch(G_t, U_scan, a_t, sb_t, w_t, init_state=eff_init)
            S_buf.copy_(S_next)
            o_mem = torch.matmul(q_f, S_all.to(dtype=q_f.dtype))
            o_sp = (
                mixer._head_rms_norm(o_mem.float() + mixer.d_skip.float().view(1, 1, H, 1, 1) * v_f.float())
                .to(dtype=dt)
                .permute(0, 1, 3, 2, 4)
                .reshape(B, N, mixer.d_attn)
            )
            if R > 0:
                assert q_pre is not None and v_pre is not None
                qp = q_pre.permute(0, 2, 1, 3)
                vp = v_pre.permute(0, 2, 1, 3)
                o_pre_mem = torch.matmul(qp, S_all[:, 0].to(dtype=qp.dtype))
                o_pre = (
                    mixer._head_rms_norm(o_pre_mem.float() + mixer.d_skip.float().view(1, H, 1, 1) * vp.float())
                    .to(dtype=dt)
                    .permute(0, 2, 1, 3)
                    .reshape(B, R, mixer.d_attn)
                )
                o_flat = torch.cat([o_pre, o_sp], dim=1).reshape(B * L, mixer.d_attn)
            else:
                o_flat = o_sp.reshape(B * L, mixer.d_attn)

        mix_out = self._lin(o_flat, mixer.wo).view(B, L, C) if mixer.wo is not None else o_flat.view(B, L, C)
        x_mid = x_cat + mix_out
        mlp_out = self._run_block_mlp(blk, x_mid)
        out_cat = x_mid + mlp_out
        if R > 0:
            return out_cat[:, R:].view(B, 1, Hp, Wp, C), out_cat[:, :R]
        return out_cat.view(B, 1, Hp, Wp, C), None

    def _run_block_mlp(self, blk: Any, x_3d: torch.Tensor) -> torch.Tensor:
        B, L, C = x_3d.shape
        h_n = blk.norm2(x_3d)
        mlp = blk.mlp
        if (
            self._mxfp8 is not None
            and hasattr(mlp, "w1")
            and hasattr(mlp, "w2")
            and getattr(mlp, "mlp_type", "") == "relu2"
            and (not _has_module_hooks(mlp))
            and (not _has_module_hooks(mlp.w1))
            and (not _has_module_hooks(mlp.w2))
        ):
            h2 = h_n.reshape(B * L, C)
            mid = F.relu(self._mxfp8.linear(h2, mlp.w1.weight, mlp.w1.bias, module=mlp.w1)).square()
            return self._mxfp8.linear(mid, mlp.w2.weight, mlp.w2.bias, module=mlp.w2).view(B, L, C)
        return mlp(h_n)

    def _get_step_rope(
        self,
        mixer: Any,
        Hp: int,
        Wp: int,
        step_t: torch.Tensor,
        pool_kv: bool,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact 2D/3D-RoPE generator with unbounded analytical device-step Temporal-RoPE (`0` freeze at `t >= 256`!)."""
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
            eff_ref_hw = getattr(mixer, "_rope_ref_hw", None) if getattr(mixer, "_fov_norm_rope", False) else None
            eff_mode = (
                "2d_spatial"
                if (mixer.rope_mode == "2d_spatial" or (not mixer.temporal_rope and mixer.rope_dims is None))
                else mixer.rope_mode
            )
            d_t, _, _ = resolve_3d_rope_dims(mixer.head_dim, mixer.rope_dims, rope_mode=eff_mode)
            ht = (d_t // 2) if (bool(mixer.temporal_rope) and eff_mode != "2d_spatial" and d_t > 0) else 0
            inv_freq_t: torch.Tensor | None = None
            if ht > 0:
                t_base = float(mixer.rope_theta if mixer.temporal_theta is None else mixer.temporal_theta)
                inv_freq_t = (1.0 / (t_base ** (torch.arange(0, ht, device=device, dtype=torch.float32) / float(ht)))).view(1, ht)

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
            self.rope_q_table[key] = (qc0[:, ht:].contiguous() if ht > 0 else qc0, qs0[:, ht:].contiguous() if ht > 0 else qs0, inv_freq_t, ht)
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
                self.rope_k_table[key] = (kc0[:, ht:].contiguous() if ht > 0 else kc0, ks0[:, ht:].contiguous() if ht > 0 else ks0, inv_freq_t, ht)
            else:
                self.rope_k_table[key] = self.rope_q_table[key]

        qc_sp, qs_sp, inv_f, ht = self.rope_q_table[key]
        kc_sp, ks_sp, _, _ = self.rope_k_table[key]
        if ht == 0 or inv_f is None:
            return qc_sp, qs_sp, kc_sp, ks_sp

        ang_t = step_t.reshape(1, 1).to(dtype=torch.float32) * inv_f  # [1, ht]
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

    def _align_v0_bhld(
        self,
        idx: int,
        mixer: Any,
        v0_info: tuple[torch.Tensor, tuple[int, int], int],
        B: int,
        Hkv: int,
        L_target: int,
        D: int,
        Hp: int,
        Wp: int,
        R_cur: int,
        pool_kv: bool,
    ) -> torch.Tensor:
        """Validate `(B, Hkv, L, D)` and auto-pool dense->AsymKV `v0_resid` per upstream `attention_3d.py:7487`."""
        v0_raw, (hp0, wp0), r0 = v0_info
        if (
            int(v0_raw.shape[0]) != B
            or int(v0_raw.shape[1]) != Hkv
            or int(v0_raw.shape[3]) != D
            or (hp0, wp0) != (Hp, Wp)
            or r0 != R_cur
        ):
            raise ValueError(
                f"Block {idx} incompatible v0_resid shape {tuple(v0_raw.shape)} (meta={(hp0, wp0, r0)}) "
                f"vs expected (B={B}, Hkv={Hkv}, L={L_target}, D={D}, Hp={Hp}, Wp={Wp}, R={R_cur})"
            )
        L_v0 = int(v0_raw.shape[2])
        if L_v0 == L_target:
            return v0_raw if v0_raw.is_contiguous() else v0_raw.contiguous()
        if pool_kv and R_cur == 0 and L_v0 == Hp * Wp:
            s = max(1, int(getattr(mixer, "asym_kv_stride", 2)))
            if s == 2 and (Hp % 2 == 0) and (Wp % 2 == 0):
                v0_p = (
                    v0_raw.view(B, Hkv, Hp // 2, 2, Wp // 2, 2, D)
                    .mean(dim=(3, 5), dtype=torch.float32)
                    .to(dtype=v0_raw.dtype)
                    .reshape(B, Hkv, (Hp // 2) * (Wp // 2), D)
                )
            else:
                v0_4d = v0_raw.permute(0, 1, 3, 2).reshape(B * Hkv * D, 1, Hp, Wp)
                v0_p4 = F.avg_pool2d(v0_4d, kernel_size=s, stride=s, ceil_mode=True, count_include_pad=False)
                v0_p = v0_p4.reshape(B, Hkv, D, -1).permute(0, 1, 3, 2).contiguous()
            if int(v0_p.shape[2]) == L_target:
                return v0_p if v0_p.is_contiguous() else v0_p.contiguous()
        raise ValueError(
            f"Block {idx} heterogeneous v0_resid token length mismatch: source L_v0={L_v0} cannot align to target L_kv={L_target}"
        )

    def _fa3d_step(
        self,
        idx: int,
        blk: Any,
        x_in: torch.Tensor,
        regs_t0: torch.Tensor | None,
        v0_info: tuple[torch.Tensor, tuple[int, int], int] | None,
        need_v0: bool,
        step_t: torch.Tensor,
        is_step0: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, tuple[int, int], int] | None]:
        mixer = blk.mixer
        B, _one, Hp, Wp, C = x_in.shape
        HW = Hp * Wp
        Hq = int(mixer.n_heads)
        Hkv = int(mixer.n_kv_heads)
        D = int(mixer.head_dim)
        dt = _autocast_compute_dtype(x_in)
        use_v_norm = bool(getattr(mixer, "use_v_rmsnorm", False))
        bank = self.kv_banks.get(idx)
        if bank is None:
            # Exact K_mem contract: 1 pinned prompt + max(0, K_mem - 2) retained dynamic + 1 current = K_mem attended!
            bank = _G28KVBankBHLD(cap_dyn=max(0, int(self.cfg.k_mem) - 2))
            self.kv_banks[idx] = bank

        q_nw_c: torch.Tensor | None = None
        k_nw_c: torch.Tensor | None = None
        if bool(mixer.use_qk_norm):
            q_nw_c = _clean_contig_param(mixer.q_norm_w, "fa3d.q_norm_w", (D,), x_in.device)
            k_nw_c = _clean_contig_param(mixer.k_norm_w, "fa3d.k_norm_w", (D,), x_in.device)
        v_nw_raw = getattr(mixer, "v_norm_w", None) if use_v_norm else None
        v_nw_c = _clean_contig_param(v_nw_raw, "fa3d.v_norm_w", (D,), x_in.device) if v_nw_raw is not None else None

        can_tri_fa = bool(
            _HAS_TRITON
            and x_in.is_cuda
            and dt == torch.bfloat16
            and D in (32, 64, 128, 256)
            and max(Hq, Hkv) <= 65535
            and B <= 65535
            and (v_nw_c is None)
            and (
                (not mixer.use_qk_norm)
                or (
                    q_nw_c is not None
                    and k_nw_c is not None
                    and q_nw_c.dtype in (torch.bfloat16, torch.float32)
                    and k_nw_c.dtype in (torch.bfloat16, torch.float32)
                )
            )
        )

        if is_step0:
            R = int(regs_t0.shape[1]) if regs_t0 is not None else 0
            x_cat = torch.cat([regs_t0, x_in.reshape(B, HW, C)], dim=1) if R > 0 else x_in.reshape(B, HW, C)
            h_cat = blk.norm1(x_cat).to(dtype=dt)
            L_q = R + HW
            h_2d = h_cat.reshape(B * L_q, C)
            q_blhd = _clean_contig_param(self._lin(h_2d, mixer.wq).reshape(B, L_q, Hq, D), "fa3d.q_t0", (B, L_q, Hq, D), x_in.device)
            k_blhd = _clean_contig_param(self._lin(h_2d, mixer.wk).reshape(B, L_q, Hkv, D), "fa3d.k_t0", (B, L_q, Hkv, D), x_in.device)
            v_blhd = _clean_contig_param(self._lin(h_2d, mixer.wv).reshape(B, L_q, Hkv, D), "fa3d.v_t0", (B, L_q, Hkv, D), x_in.device)
            q_cos, q_sin, _, _ = self._get_step_rope(mixer, Hp, Wp, step_t, False, x_in.device)
            has_v0 = bool(v0_info is not None and blk.use_value_resid and blk.v_resid_logit is not None)
            v0_aligned = (
                _clean_contig_param(
                    self._align_v0_bhld(idx, mixer, v0_info, B, Hkv, L_q, D, Hp, Wp, R, False),
                    "fa3d.v0_aligned_t0",
                    (B, Hkv, L_q, D),
                    x_in.device,
                )
                if (has_v0 and v0_info is not None)
                else None
            )
            lam_c = _clean_contig_param(blk.v_resid_logit, "fa3d.v_resid_logit", None, x_in.device) if has_v0 else None

            if (
                can_tri_fa
                and L_q <= ((1 << 31) - 1)
                and q_blhd.dtype == torch.bfloat16
                and k_blhd.dtype == torch.bfloat16
                and v_blhd.dtype == torch.bfloat16
                and q_cos.dtype == torch.float32
                and q_sin.dtype == torch.float32
                and (
                    (not has_v0)
                    or (
                        v0_aligned is not None
                        and lam_c is not None
                        and int(lam_c.numel()) in (1, Hkv)
                        and v0_aligned.dtype == torch.bfloat16
                        and lam_c.dtype in (torch.bfloat16, torch.float32)
                    )
                )
            ):
                q_bhld = torch.empty((B, Hq, L_q, D), device=x_in.device, dtype=dt)
                k0_bhld = torch.empty((B, Hkv, L_q, D), device=x_in.device, dtype=dt)
                v0_cur = torch.empty((B, Hkv, L_q, D), device=x_in.device, dtype=dt)
                hd = D // 2
                nw = 2 if hd <= 64 else 4
                dummy_w = q_blhd
                lam_per_head = bool(has_v0 and lam_c is not None and int(lam_c.numel()) == Hkv and Hkv > 1)
                dummy_v0 = v0_aligned if (has_v0 and v0_aligned is not None) else q_bhld
                dummy_lam = lam_c if (has_v0 and lam_c is not None) else q_cos
                with torch.cuda.device(x_in.device):
                    _launch_g28(
                        _g28_fa3d_q_prep_bhld_kernel,
                        "_g28_fa3d_q_prep_bhld_kernel",
                        (L_q, Hq, B),
                        q_blhd,
                        q_nw_c if (mixer.use_qk_norm and q_nw_c is not None) else dummy_w,
                        q_cos,
                        q_sin,
                        q_bhld,
                        L_q,
                        Hq,
                        R,
                        float(mixer.rms_norm_eps),
                        USE_NORM=bool(mixer.use_qk_norm),
                        USE_ROPE=bool(mixer.use_3d_rope),
                        HALF_D=hd,
                        num_warps=nw,
                    )
                    _launch_g28(
                        _g28_fa3d_kv_prep_stage_bhld_kernel,
                        "_g28_fa3d_kv_prep_stage_bhld_kernel",
                        (L_q, Hkv, B),
                        k_blhd,
                        v_blhd,
                        k_nw_c if (mixer.use_qk_norm and k_nw_c is not None) else dummy_w,
                        q_cos,
                        q_sin,
                        dummy_v0,
                        dummy_lam,
                        k0_bhld,
                        v0_cur,
                        v0_cur,
                        L_q,
                        Hkv,
                        L_q,
                        0,
                        R,
                        float(mixer.rms_norm_eps),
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
                v_tmp = _apply_v_rmsnorm_eager(v_blhd, mixer.rms_norm_eps) if use_v_norm else v_blhd
                if v_nw_c is not None:
                    v_tmp = (v_tmp.float() * v_nw_c.float()).to(dtype=v_tmp.dtype)
                q_p = _apply_norm_and_3d_rope(q_blhd, q_nw_c if mixer.use_qk_norm else None, q_cos if mixer.use_3d_rope else None, q_sin if mixer.use_3d_rope else None, mixer.rms_norm_eps, False, R)
                k_p = _apply_norm_and_3d_rope(k_blhd, k_nw_c if mixer.use_qk_norm else None, q_cos if mixer.use_3d_rope else None, q_sin if mixer.use_3d_rope else None, mixer.rms_norm_eps, False, R)
                q_bhld = q_p.transpose(1, 2).contiguous()
                k0_bhld = k_p.transpose(1, 2).contiguous()
                v0_cur = v_tmp.transpose(1, 2).contiguous()
                if has_v0 and v0_aligned is not None and lam_c is not None:
                    lam_f = torch.sigmoid(lam_c.float())
                    lam_v = lam_f.view(1, Hkv, 1, 1) if lam_f.numel() == Hkv else lam_f.reshape(1, 1, 1, 1)
                    v0_cur = ((1.0 - lam_v) * v0_cur.float() + lam_v * v0_aligned.float()).to(dtype=v0_cur.dtype)

            v_ret = (v0_cur, (Hp, Wp), R) if need_v0 else None
            k_all, v_all = bank.stage_t0(k0_bhld, v0_cur)
            attn_out = F.scaled_dot_product_attention(q_bhld, k_all, v_all, is_causal=False, enable_gqa=mixer.enable_gqa)
            o_flat = attn_out.transpose(1, 2).reshape(B * L_q, mixer.d_attn)
            mix_out = self._lin(o_flat, mixer.wo).view(B, L_q, C) if mixer.wo is not None else o_flat.view(B, L_q, C)
            x_mid = x_cat + mix_out
            out_cat = x_mid + self._run_block_mlp(blk, x_mid)
            regs_out = out_cat[:, :R] if R > 0 else None
            return out_cat[:, R:].view(B, 1, Hp, Wp, C), regs_out, v_ret

        # Steady-state `t >= 1`: R = 0 queries, direct BHLD KV-bank staging (`0` transpose_copy!)
        h_q = blk.norm1(x_in).reshape(B, HW, C).to(dtype=dt)
        pool_kv = bool(mixer.asym_kv_pool and mixer.asym_kv_stride > 1 and min(Hp, Wp) >= mixer.asym_kv_min_hw)
        q_cos, q_sin, k_cos, k_sin = self._get_step_rope(mixer, Hp, Wp, step_t, pool_kv, x_in.device)

        q_blhd = _clean_contig_param(self._lin(h_q.reshape(B * HW, C), mixer.wq).reshape(B, HW, Hq, D), "fa3d.q", (B, HW, Hq, D), x_in.device)
        if pool_kv:
            s = int(mixer.asym_kv_stride)
            if s == 2 and (Hp % 2 == 0) and (Wp % 2 == 0):
                h_kv = h_q.view(B, Hp // 2, 2, Wp // 2, 2, C).mean(dim=(2, 4), dtype=torch.float32).to(dtype=dt).reshape(B, (Hp // 2) * (Wp // 2), C)
            else:
                h_4d = h_q.view(B, Hp, Wp, C).permute(0, 3, 1, 2).contiguous()
                h_kv = F.avg_pool2d(h_4d, kernel_size=s, stride=s, ceil_mode=True, count_include_pad=False).permute(0, 2, 3, 1).reshape(B, -1, C)
        else:
            h_kv = h_q
        L_kv_t = int(h_kv.shape[1])
        h_kv_2d = h_kv.reshape(B * L_kv_t, C)
        if (
            _has_module_hooks(mixer.wk)
            or _has_module_hooks(mixer.wv)
            or mixer.wk.bias is not None
            or mixer.wv.bias is not None
        ):
            k_blhd = _clean_contig_param(self._lin(h_kv_2d, mixer.wk).reshape(B, L_kv_t, Hkv, D), "fa3d.k", (B, L_kv_t, Hkv, D), x_in.device)
            v_blhd = _clean_contig_param(self._lin(h_kv_2d, mixer.wv).reshape(B, L_kv_t, Hkv, D), "fa3d.v", (B, L_kv_t, Hkv, D), x_in.device)
        else:
            kv_has_inf = any(w.is_inference() for w in (mixer.wk.weight, mixer.wv.weight))
            kv_meta = (
                _tensor_meta_sig(mixer.wk.weight),
                _tensor_meta_sig(mixer.wv.weight),
            )
            cached_kv = None if kv_has_inf else self._fa3d_w_kv.get(idx)
            if cached_kv is None or cached_kv[0] != kv_meta or cached_kv[1].dtype != dt or cached_kv[1].device != x_in.device:
                with torch.inference_mode(False), torch.no_grad():
                    w_kv = torch.cat(
                        [
                            _clean_contig_param(mixer.wk.weight.detach(), "fa3d.wk.weight", (Hkv * D, C), x_in.device),
                            _clean_contig_param(mixer.wv.weight.detach(), "fa3d.wv.weight", (Hkv * D, C), x_in.device),
                        ],
                        dim=0,
                    ).to(device=x_in.device, dtype=dt).contiguous()
                if not kv_has_inf:
                    self._fa3d_w_kv[idx] = (kv_meta, w_kv)
            else:
                w_kv = cached_kv[1]
            kv_cat = self._lin_w(h_kv_2d, w_kv).view(B, L_kv_t, 2, Hkv, D)
            k_blhd = kv_cat[:, :, 0].contiguous()
            v_blhd = kv_cat[:, :, 1].contiguous()

        bank.ensure_allocated(B, Hkv, L_kv_t, D, x_in.device, dt)
        assert bank.buf_k is not None and bank.buf_v is not None
        if (
            int(bank.L) != L_kv_t
            or int(bank.buf_k.shape[0]) != B
            or int(bank.buf_k.shape[1]) != Hkv
            or int(bank.buf_k.shape[3]) != D
        ):
            raise ValueError(
                f"Block {idx} KV bank token shape changed mid-session from (B={int(bank.buf_k.shape[0])}, Hkv={int(bank.buf_k.shape[1])}, "
                f"L={int(bank.L)}, D={int(bank.buf_k.shape[3])}) to (B={B}, Hkv={Hkv}, L={L_kv_t}, D={D}) "
                f"(e.g. mid-clip asym_kv_pool/asym_kv_stride flip); call engine.reset() before changing KV pooling."
            )
        slot_off, end_off = bank.next_stage_offset()
        tot_l = int(bank.buf_k.shape[2])
        if not (0 <= slot_off and slot_off + L_kv_t == end_off and end_off <= tot_l):
            bank.pending = False
            raise ValueError(
                f"Block {idx} invalid KV bank staging range [{slot_off}, {end_off}) for L_kv={L_kv_t}, tot_l={tot_l}"
            )

        has_v0 = bool(v0_info is not None and blk.use_value_resid and blk.v_resid_logit is not None)
        v0_aligned = (
            _clean_contig_param(
                self._align_v0_bhld(idx, mixer, v0_info, B, Hkv, L_kv_t, D, Hp, Wp, 0, pool_kv),
                "fa3d.v0_aligned",
                (B, Hkv, L_kv_t, D),
                x_in.device,
            )
            if (has_v0 and v0_info is not None)
            else None
        )
        lam_c = _clean_contig_param(blk.v_resid_logit, "fa3d.v_resid_logit", None, x_in.device) if has_v0 else None

        if (
            can_tri_fa
            and max(HW, L_kv_t) <= ((1 << 31) - 1)
            and q_blhd.dtype == torch.bfloat16
            and k_blhd.dtype == torch.bfloat16
            and v_blhd.dtype == torch.bfloat16
            and bank.buf_k.dtype == torch.bfloat16
            and bank.buf_v.dtype == torch.bfloat16
            and q_cos.dtype == torch.float32
            and q_sin.dtype == torch.float32
            and k_cos.dtype == torch.float32
            and k_sin.dtype == torch.float32
            and (
                (not has_v0)
                or (
                    v0_aligned is not None
                    and lam_c is not None
                    and int(lam_c.numel()) in (1, Hkv)
                    and v0_aligned.dtype == torch.bfloat16
                    and lam_c.dtype in (torch.bfloat16, torch.float32)
                )
            )
        ):
            q_bhld = self.q_bhld_bufs.get(idx)
            if q_bhld is None or q_bhld.shape != (B, Hq, HW, D):
                q_bhld = torch.empty((B, Hq, HW, D), device=x_in.device, dtype=dt)
                self.q_bhld_bufs[idx] = q_bhld
            if need_v0:
                if bank.v_scratch is None or bank.v_scratch.shape != (B, Hkv, L_kv_t, D):
                    bank.v_scratch = torch.empty((B, Hkv, L_kv_t, D), device=x_in.device, dtype=dt)
                v_save = bank.v_scratch
            else:
                v_save = q_bhld
            hd = D // 2
            nw = 2 if hd <= 64 else 4
            dummy_w = q_blhd
            lam_per_head = bool(has_v0 and lam_c is not None and int(lam_c.numel()) == Hkv and Hkv > 1)
            dummy_v0 = v0_aligned if (has_v0 and v0_aligned is not None) else q_bhld
            dummy_lam = lam_c if (has_v0 and lam_c is not None) else q_cos
            with torch.cuda.device(x_in.device):
                _launch_g28(
                    _g28_fa3d_q_prep_bhld_kernel,
                    "_g28_fa3d_q_prep_bhld_kernel",
                    (HW, Hq, B),
                    q_blhd,
                    q_nw_c if (mixer.use_qk_norm and q_nw_c is not None) else dummy_w,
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
                _launch_g28(
                    _g28_fa3d_kv_prep_stage_bhld_kernel,
                    "_g28_fa3d_kv_prep_stage_bhld_kernel",
                    (L_kv_t, Hkv, B),
                    k_blhd,
                    v_blhd,
                    k_nw_c if (mixer.use_qk_norm and k_nw_c is not None) else dummy_w,
                    k_cos,
                    k_sin,
                    dummy_v0,
                    dummy_lam,
                    bank.buf_k,
                    bank.buf_v,
                    v_save,
                    L_kv_t,
                    Hkv,
                    tot_l,
                    slot_off,
                    0,
                    float(mixer.rms_norm_eps),
                    USE_K_NORM=bool(mixer.use_qk_norm),
                    USE_V_NORM=use_v_norm,
                    USE_ROPE=bool(mixer.use_3d_rope),
                    HAS_V0=has_v0,
                    LAM_PER_HEAD=lam_per_head,
                    SAVE_V_BHLD=bool(need_v0),
                    HALF_D=hd,
                    num_warps=nw,
                )
            _bump_stat("fa3d_q_prep_bhld")
            _bump_stat("fa3d_kv_prep_stage_bhld")
            v_ret = (v_save, (Hp, Wp), 0) if need_v0 else None
        else:
            v_tmp = _apply_v_rmsnorm_eager(v_blhd, mixer.rms_norm_eps) if use_v_norm else v_blhd
            if v_nw_c is not None:
                v_tmp = (v_tmp.float() * v_nw_c.float()).to(dtype=v_tmp.dtype)
            q_p = _apply_norm_and_3d_rope(q_blhd, q_nw_c if mixer.use_qk_norm else None, q_cos if mixer.use_3d_rope else None, q_sin if mixer.use_3d_rope else None, mixer.rms_norm_eps, False, 0)
            k_p = _apply_norm_and_3d_rope(k_blhd, k_nw_c if mixer.use_qk_norm else None, k_cos if mixer.use_3d_rope else None, k_sin if mixer.use_3d_rope else None, mixer.rms_norm_eps, False, 0)
            q_bhld = q_p.transpose(1, 2).contiguous()
            k_cur = k_p.transpose(1, 2).contiguous()
            v_cur = v_tmp.transpose(1, 2).contiguous()
            if has_v0 and v0_aligned is not None and lam_c is not None:
                lam_f = torch.sigmoid(lam_c.float())
                lam_v = lam_f.view(1, Hkv, 1, 1) if lam_f.numel() == Hkv else lam_f.reshape(1, 1, 1, 1)
                v_cur = ((1.0 - lam_v) * v_cur.float() + lam_v * v0_aligned.float()).to(dtype=v_cur.dtype)
            bank.buf_k[:, :, slot_off:end_off].copy_(k_cur)
            bank.buf_v[:, :, slot_off:end_off].copy_(v_cur)
            v_ret = (v_cur, (Hp, Wp), 0) if need_v0 else None

        k_all = bank.buf_k[:, :, :end_off]
        v_all = bank.buf_v[:, :, :end_off]
        attn_out = F.scaled_dot_product_attention(q_bhld, k_all, v_all, is_causal=False, enable_gqa=mixer.enable_gqa)
        o_flat = attn_out.transpose(1, 2).reshape(B * HW, mixer.d_attn)
        mix_out = self._lin(o_flat, mixer.wo).view(B, 1, Hp, Wp, C) if mixer.wo is not None else o_flat.view(B, 1, Hp, Wp, C)
        x_mid = x_in + mix_out
        x_out = x_mid + self._run_block_mlp(blk, x_mid.view(B, HW, C)).view(B, 1, Hp, Wp, C)
        return x_out, None, v_ret

    def _extract_ptr_frame(
        self,
        mf: Any,
        phi_mf_f: torch.Tensor,
        phi_mf_d: torch.Tensor,
        p_area_t: torch.Tensor,
        p_max_t: torch.Tensor,
        conf_t: torch.Tensor,
        Hp: int,
        Wp: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, c_mf = phi_mf_f.shape
        K_fg, K_neg = int(mf.ptr_k_fg), int(mf.ptr_k_neg)
        grid_yx = mf._get_ptr_grid_yx(Hp, Wp, phi_mf_f.device)
        k_ptr = mf.ptr_k_proj(phi_mf_d).float()
        with torch.amp.autocast(device_type=phi_mf_f.device.type, enabled=False):
            w_fg = torch.maximum(p_area_t, 0.1 * p_max_t) * conf_t.square().view(B, 1)
            fg_bin = p_max_t > 0.05
            has_fg_frame = fg_bin.any(dim=-1)
            a_logits = torch.einsum("kc,bnc->bkn", mf.q_fg.float(), k_ptr) * (float(c_mf) ** -0.5)
            a_logits = a_logits + torch.log(w_fg.clamp_min(1e-4)).unsqueeze(1)
            alpha_fg = torch.softmax(a_logits, dim=-1)
            P_fg_t = F.normalize(torch.bmm(alpha_fg, phi_mf_f), p=2.0, dim=-1, eps=1e-6)
            C_fg_t = torch.matmul(alpha_fg, grid_yx)
            v_fg_t = has_fg_frame.view(B, 1).expand(B, K_fg).contiguous()

            strict_bg = (F.max_pool2d(fg_bin.view(B, 1, Hp, Wp).float(), kernel_size=3, stride=1, padding=1) < 0.5).view(B, N)
            sim_to_fg = torch.bmm(phi_mf_f, P_fg_t.transpose(1, 2)).amax(dim=-1)
            d_score = torch.where(strict_bg, sim_to_fg, sim_to_fg.new_full((), -2.0))
            local_max = F.max_pool2d(d_score.view(B, 1, Hp, Wp), kernel_size=3, stride=1, padding=1).view(B, N)
            is_peak = (d_score >= (local_max - 1e-5)) & (d_score > -1.5)
            nms_score = d_score - 0.5 * (~is_peak).float()
            k_pick = min(K_neg, N)
            _, top_idx = torch.topk(nms_score, k=k_pick, dim=-1)
            if k_pick < K_neg:
                top_idx = torch.cat([top_idx, top_idx[..., :1].expand(B, K_neg - k_pick)], dim=-1)
            raw_vals = torch.gather(d_score, 1, top_idx)
            v_neg_t = ((raw_vals > 0.15) & torch.gather(strict_bg, 1, top_idx) & has_fg_frame.unsqueeze(-1)).contiguous()
            P_neg_t = torch.gather(phi_mf_f, 1, top_idx.unsqueeze(-1).expand(B, K_neg, c_mf)).contiguous()
            C_neg_t = torch.gather(grid_yx.unsqueeze(0).expand(B, N, 2), 1, top_idx.unsqueeze(-1).expand(B, K_neg, 2)).contiguous()
        return P_fg_t.contiguous(), C_fg_t.contiguous(), v_fg_t, P_neg_t, C_neg_t, v_neg_t

    def _query_ptr_dist(
        self,
        mf: Any,
        phi_mf_f: torch.Tensor,
        tp_slot: torch.Tensor,
        Hp: int,
        Wp: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        assert self.mf_state is not None
        st = self.mf_state
        assert st.P_fg is not None and st.C_fg is not None and st.v_fg is not None
        assert st.P_neg is not None and st.C_neg is not None and st.v_neg is not None
        B, N, c_mf = phi_mf_f.shape
        K_fg, K_neg = int(mf.ptr_k_fg), int(mf.ptr_k_neg)
        grid_yx = mf._get_ptr_grid_yx(Hp, Wp, phi_mf_f.device)
        with torch.amp.autocast(device_type=phi_mf_f.device.type, enabled=False):
            P_fg_0, C_fg_0, v_fg_0 = st.P_fg[:, 0], st.C_fg[:, 0], st.v_fg[:, 0]
            P_fg_p = st.P_fg.gather(1, tp_slot.view(B, 1, 1, 1).expand(B, 1, K_fg, c_mf)).squeeze(1)
            C_fg_p = st.C_fg.gather(1, tp_slot.view(B, 1, 1, 1).expand(B, 1, K_fg, 2)).squeeze(1)
            v_fg_p = st.v_fg.gather(1, tp_slot.view(B, 1, 1).expand(B, 1, K_fg)).squeeze(1)
            P_fg = torch.cat([P_fg_0, P_fg_p], dim=1)
            C_fg = torch.cat([C_fg_0, C_fg_p], dim=1)
            v_fg = torch.cat([v_fg_0, v_fg_p], dim=1)

            P_neg_0, C_neg_0, v_neg_0 = st.P_neg[:, 0], st.C_neg[:, 0], st.v_neg[:, 0]
            P_neg_p = st.P_neg.gather(1, tp_slot.view(B, 1, 1, 1).expand(B, 1, K_neg, c_mf)).squeeze(1)
            C_neg_p = st.C_neg.gather(1, tp_slot.view(B, 1, 1, 1).expand(B, 1, K_neg, 2)).squeeze(1)
            v_neg_p = st.v_neg.gather(1, tp_slot.view(B, 1, 1).expand(B, 1, K_neg)).squeeze(1)
            P_neg = torch.cat([P_neg_0, P_neg_p], dim=1)
            C_neg = torch.cat([C_neg_0, C_neg_p], dim=1)
            v_neg = torch.cat([v_neg_0, v_neg_p], dim=1)

            S_fg = torch.bmm(phi_mf_f, P_fg.transpose(1, 2))
            S_neg = torch.bmm(phi_mf_f, P_neg.transpose(1, 2))
            if getattr(mf, "inward_logit_scale", False):
                tau = _clamp_with_inward_grad(mf.ptr_logit_scale.float(), 0.0, math.log(50.0)).exp()
                z_dust = _clamp_with_inward_grad(mf.ptr_dust_cos.float(), -0.5, 0.95) * tau
            else:
                tau = mf.ptr_logit_scale.float().exp().clamp(max=50.0)
                z_dust = mf.ptr_dust_cos.float().clamp(-0.5, 0.95) * tau
            v_fg_n = v_fg.unsqueeze(1)
            v_neg_n = v_neg.unsqueeze(1)
            fg_logits = torch.where(v_fg_n, S_fg * tau, -1e4)
            neg_logits = torch.where(v_neg_n, S_neg * tau, -1e4)
            dust_logit = z_dust.view(1, 1, 1).expand(B, N, 1)
            joint_attn = torch.softmax(torch.cat([fg_logits, neg_logits, dust_logit], dim=-1), dim=-1)
            p_ptr_fg = joint_attn[..., : 2 * K_fg].sum(dim=-1, keepdim=True)

            z1 = S_fg.new_zeros((B, N, 1))
            has_fg_0 = v_fg_0.any(dim=-1).view(B, 1, 1)
            has_fg_p = v_fg_p.any(dim=-1).view(B, 1, 1)
            has_neg_0 = v_neg_0.any(dim=-1).view(B, 1, 1)
            has_neg_p = v_neg_p.any(dim=-1).view(B, 1, 1)
            has_any_fg = has_fg_0 | has_fg_p
            has_any_neg = has_neg_0 | has_neg_p

            s_fg_t0 = torch.where(has_fg_0, S_fg[..., :K_fg].amax(dim=-1, keepdim=True), z1)
            s_fg_pr = torch.where(has_fg_p, S_fg[..., K_fg:].amax(dim=-1, keepdim=True), z1)
            s_neg_t0 = torch.where(has_neg_0, torch.where(v_neg_0.unsqueeze(1), S_neg[..., :K_neg], -2.0).amax(dim=-1, keepdim=True), z1)
            s_neg_pr = torch.where(has_neg_p, torch.where(v_neg_p.unsqueeze(1), S_neg[..., K_neg:], -2.0).amax(dim=-1, keepdim=True), z1)
            s_fg_m = torch.where(has_any_fg, torch.where(v_fg_n, S_fg, -2.0).amax(dim=-1, keepdim=True), z1)
            s_neg_m = torch.where(has_any_neg, torch.where(v_neg_n, S_neg, -2.0).amax(dim=-1, keepdim=True), z1)
            margin_ptr = torch.where(has_any_fg & has_any_neg, s_fg_m - s_neg_m, z1)

            w_fg_only = torch.where(has_any_fg, torch.softmax(fg_logits, dim=-1), torch.zeros_like(fg_logits))
            w_neg_only = torch.where(has_any_neg, torch.softmax(neg_logits, dim=-1), torch.zeros_like(neg_logits))
            c_fg_hat = torch.bmm(w_fg_only, C_fg)
            c_neg_hat = torch.bmm(w_neg_only, C_neg)
            g_b = grid_yx.unsqueeze(0)
            delta_fg = torch.where(has_any_fg, g_b - c_fg_hat, torch.zeros_like(c_fg_hat))
            delta_neg = torch.where(has_any_neg, g_b - c_neg_hat, torch.zeros_like(c_neg_hat))
            f_diff = (torch.bmm(w_fg_only, P_fg) - torch.bmm(w_neg_only, P_neg)).to(dtype=dtype)
        ptr_delta = mf.ptr_out_proj(f_diff)
        scalars = torch.cat([p_ptr_fg, s_fg_t0, s_fg_pr, s_neg_t0, s_neg_pr, margin_ptr, delta_fg, delta_neg], dim=-1).to(dtype=dtype)
        return torch.cat([scalars, ptr_delta], dim=-1).view(B, 1, Hp, Wp, 10 + mf.ptr_feat_dim)

    def _vis_pre_step(self, vph: Any, x_t: torch.Tensor, prompt_mask: torch.Tensor | None, is_step0: bool) -> torch.Tensor:
        """Exact single-frame `PreMemVisHead.forward` (`pre_mem_vis.py:72-135`):
        finite sanitization, spatial `mean` pooling, FP32 split `fc1`+`fc2`, and exact NaN propagation."""
        B, _one, Hp, Wp, _ = x_t.shape
        N = Hp * Wp
        compute_dt = (
            torch.get_autocast_dtype(x_t.device.type)
            if torch.is_autocast_enabled(x_t.device.type)
            else vph.proj.weight.dtype
        )
        x_in = x_t if x_t.dtype == compute_dt else x_t.to(dtype=compute_dt)
        frame_fin = torch.isfinite(x_t).flatten(2).all(dim=-1) & torch.isfinite(x_in).flatten(2).all(dim=-1)  # [B, 1]
        x_safe = torch.where(frame_fin[:, :, None, None, None], x_in, torch.zeros_like(x_in))
        phi = vph.proj(x_safe).float()
        with torch.amp.autocast(device_type=x_t.device.type, enabled=False):
            phi = phi.reshape(B, 1, N, vph.proj_dim)
            phi_fin = torch.isfinite(phi).flatten(2).all(dim=-1)  # [B, 1]
            phi_safe = torch.where(phi_fin[:, :, None, None], phi, torch.zeros_like(phi))
            phi_sq = phi_safe.square().sum(dim=-1, keepdim=True)
            sq_fin = torch.isfinite(phi_sq).flatten(2).all(dim=-1)  # [B, 1]
            phi_ok = frame_fin & phi_fin & sq_fin  # [B, 1]
            phi_clean = torch.where(phi_ok[:, :, None, None], phi_safe, torch.zeros_like(phi_safe))

            phi_nsq = phi_clean.square().sum(dim=-1, keepdim=True)
            phi_has = phi_nsq > 1e-8
            phi_denom = torch.where(phi_has, phi_nsq.clamp_min(1e-4), torch.ones_like(phi_nsq))
            phi_n = torch.where(phi_has, phi_clean * torch.rsqrt(phi_denom), torch.zeros_like(phi_clean)).squeeze(1)  # [B, N, c]

            assert self.mf_state is not None
            if is_step0:
                assert prompt_mask is not None
                pm_clean = (
                    torch.nan_to_num(prompt_mask.float(), nan=0.0, posinf=1.0, neginf=0.0)
                    .clamp(0.0, 1.0)
                    .reshape(B, 1, prompt_mask.shape[-2], prompt_mask.shape[-1])
                )
                m = F.adaptive_avg_pool2d(pm_clean, (Hp, Wp)).reshape(B, 1, N)
                mm = torch.cat([m, 1.0 - m], dim=1)  # [B, 2, N]
                protos = torch.bmm(mm, phi_n) / mm.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                pr_nsq = protos.square().sum(dim=-1, keepdim=True)
                pr_has = pr_nsq > 1e-8
                pr_denom = torch.where(pr_has, pr_nsq.clamp_min(1e-4), torch.ones_like(pr_nsq))
                protos = torch.where(pr_has, protos * torch.rsqrt(pr_denom), torch.zeros_like(protos))
                self.mf_state.vis_pre_protos = protos.detach()
                self.mf_state.vis_pre_area_feat = (torch.log1p(m.sum(dim=-1)) / math.log1p(float(N))).detach()  # [B, 1]
                self.mf_state.vis_pre_ok0 = phi_ok.detach().clone()  # [B, 1]
            protos = self.mf_state.vis_pre_protos
            area_f = self.mf_state.vis_pre_area_feat
            ok0 = self.mf_state.vis_pre_ok0
            assert protos is not None and area_f is not None and ok0 is not None

            s = torch.bmm(protos, phi_n.transpose(1, 2))  # [B, 2, N]
            s_fg, s_bg = s[:, 0], s[:, 1]
            marg = s_fg - s_bg
            cues = torch.stack(
                [
                    s_fg.amax(dim=-1),
                    0.05 * torch.logsumexp(s_fg * 20.0, dim=-1) - 0.05 * math.log(float(N)),
                    s_fg.mean(dim=-1),
                    marg.amax(dim=-1),
                    torch.sigmoid(10.0 * marg).mean(dim=-1),
                    marg.mean(dim=-1),
                    area_f.squeeze(-1),
                    s_bg.amax(dim=-1),
                ],
                dim=-1,
            )  # [B, 8]
            pooled = phi_n.mean(dim=1)  # [B, c] — exact spatial mean per `pre_mem_vis.py:124`!
            if _has_module_hooks(vph.fc1):
                h = vph.fc1(torch.cat([cues, pooled], dim=-1).to(dtype=vph.fc1.weight.dtype)).float()
            else:
                w1 = _clean_contig_param(vph.fc1.weight, "vis_pre.fc1.weight", None, x_t.device).float()
                b1 = _clean_contig_param(vph.fc1.bias, "vis_pre.fc1.bias", None, x_t.device).float() if vph.fc1.bias is not None else None
                h = F.linear(cues, w1[:, :8], b1) + F.linear(pooled, w1[:, 8:])  # [B, hid]
            h_fin = torch.isfinite(h).all(dim=-1)  # [B]
            h_safe = torch.where(h_fin.unsqueeze(-1), h, torch.zeros_like(h))
            if _has_module_hooks(vph.fc2):
                logit = vph.fc2(F.gelu(h_safe).to(dtype=vph.fc2.weight.dtype)).float()
            else:
                w2 = _clean_contig_param(vph.fc2.weight, "vis_pre.fc2.weight", None, x_t.device).float()
                b2 = _clean_contig_param(vph.fc2.bias, "vis_pre.fc2.bias", None, x_t.device).float() if vph.fc2.bias is not None else None
                logit = F.linear(F.gelu(h_safe), w2, b2)  # [B, 1]
            out_ok = (phi_ok.squeeze(-1) & ok0.squeeze(-1)) & h_fin & torch.isfinite(logit).squeeze(-1)
            logit = torch.where(out_ok.unsqueeze(-1), logit, torch.full_like(logit, float("nan")))
            return logit.view(B, 1, 1)

    def _mid_trunk_step(
        self,
        x_t: torch.Tensor,
        prompt_mask: torch.Tensor | None,
        occ_stats_in: torch.Tensor,
        step_t: torch.Tensor,
        is_step0: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        mid = self.model.mid_corr_block
        mf = mid.mf_bank
        B, _one, Hp, Wp, _ = x_t.shape
        N = Hp * Wp
        dt = _autocast_compute_dtype(x_t)
        has_ptr = bool(getattr(mf, "use_ptr_dist_bank", False))

        if self.mf_state is None:
            dyn_cap = max(8, int(self.cfg.k_mem) - 1)
            # 0 = pinned t=0, 1 = causal t*_best, 2..5 = 4 mature (lag>=6) top-band/first-NaN slots, 6.. = recent ring
            cap = 6 + dyn_cap
            dev = x_t.device
            with torch.inference_mode(False):
                self.mf_state = _G28MFBankState(
                    cap=cap,
                    dyn_cap=dyn_cap,
                    k_bank=torch.zeros((B, cap, N, mf.c_mf), device=dev, dtype=dt),
                    m_bank=torch.zeros((B, cap, N, 2), device=dev, dtype=torch.float32),
                    conf_bank=torch.zeros((B, cap), device=dev, dtype=torch.float32),
                    step_bank=torch.full((B, cap), -10000, device=dev, dtype=torch.int32),
                    valid_bank=torch.zeros((B, cap), device=dev, dtype=torch.bool),
                    best_score=torch.full((B,), -1.0e4, device=dev, dtype=torch.float32),
                    ones_slot_long=torch.ones((B,), device=dev, dtype=torch.long),
                    has_ptr=has_ptr,
                    P_fg=torch.zeros((B, cap, mf.ptr_k_fg, mf.c_mf), device=dev, dtype=torch.float32) if has_ptr else None,
                    C_fg=torch.zeros((B, cap, mf.ptr_k_fg, 2), device=dev, dtype=torch.float32) if has_ptr else None,
                    v_fg=torch.zeros((B, cap, mf.ptr_k_fg), device=dev, dtype=torch.bool) if has_ptr else None,
                    P_neg=torch.zeros((B, cap, mf.ptr_k_neg, mf.c_mf), device=dev, dtype=torch.float32) if has_ptr else None,
                    C_neg=torch.zeros((B, cap, mf.ptr_k_neg, 2), device=dev, dtype=torch.float32) if has_ptr else None,
                    v_neg=torch.zeros((B, cap, mf.ptr_k_neg), device=dev, dtype=torch.bool) if has_ptr else None,
                )

        x_norm = mid.mid_q_norm(x_t)
        phi_mid = mid.mid_to_corr(x_norm)
        if x_t.is_cuda and hasattr(_ck_mod, "l2_normalize_last_fast"):
            phi_mid_n = _ck_mod.l2_normalize_last_fast(phi_mid, phi_mid.dtype)
        else:
            phi_mid_n = F.normalize(phi_mid.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=phi_mid.dtype)

        if is_step0:
            assert prompt_mask is not None
            self.phi0_mid = phi_mid_n.to(dtype=dt).reshape(B, 1, N, phi_mid_n.shape[-1]).detach()
            m0_dual = _dual_area_max_prompt(prompt_mask, Hp, Wp)
            self.m0_area = m0_dual[:, 0].float().detach()
            self.m0_max = m0_dual[:, 1].float().detach()
            self.m0_2ch_mid = m0_dual.flatten(2).transpose(1, 2).to(dtype=dt).detach()
            self.phi_prev_mid = phi_mid_n.detach().clone()
            e_adj, adj_aux = self._g28_adj_corr_step(mid.adj_corr_mid, self.phi_prev_mid, phi_mid_n)
        else:
            assert self.phi_prev_mid is not None
            e_adj, adj_aux = self._g28_adj_corr_step(mid.adj_corr_mid, self.phi_prev_mid, phi_mid_n)
            # Strictly in-place update so CUDAGraph replay mutates persistent `phi_prev_mid` (`0` pointer rebinding!)
            self.phi_prev_mid.copy_(phi_mid_n)

        assert self.phi0_mid is not None and self.m0_2ch_mid is not None and self.m0_area is not None and self.m0_max is not None
        cv = self._anchor_cv_step(mid.anchor_cv_mid, phi_mid_n, self.phi0_mid, self.m0_2ch_mid)

        pre_occ: torch.Tensor | None = None
        if getattr(mid, "vis_pre_head", None) is not None:
            pre_occ = self._vis_pre_step(mid.vis_pre_head, x_t, prompt_mask, is_step0)

        c_mf = int(mf.c_mf)
        phi_slice = phi_mid_n[..., :c_mf]
        if has_ptr:
            phi_mf_f = F.normalize(phi_slice.float(), p=2.0, dim=-1, eps=1e-6).reshape(B, N, c_mf)
            phi_mf_d = phi_mf_f.to(dtype=dt)
            gap_phi = phi_mf_f.mean(dim=1)
        else:
            if x_t.is_cuda and hasattr(_ck_mod, "l2_normalize_last_fast"):
                phi_mf_d = _ck_mod.l2_normalize_last_fast(phi_slice, dt).reshape(B, N, c_mf)
            else:
                phi_mf_d = F.normalize(phi_slice.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=dt).reshape(B, N, c_mf)
            phi_mf_f = phi_mf_d.float()
            gap_phi = phi_mf_d.mean(dim=1, dtype=torch.float32)

        os_in = occ_stats_in.float().reshape(B, -1)[:, : mf.occ_stats_in_dim]
        conf_self = mf.mid_occ_head(torch.cat([gap_phi, os_in], dim=-1).to(dtype=x_norm.dtype)).squeeze(-1).float()
        if pre_occ is not None and bool(getattr(mid, "vis_pre_into_mfbank", False)):
            pre_l = pre_occ.float().reshape(B)
            conf_logit = torch.where(torch.isfinite(pre_l), pre_l, conf_self)
        else:
            conf_logit = conf_self
        conf_t = torch.ones((B,), device=x_t.device, dtype=torch.float32) if is_step0 else torch.sigmoid(conf_logit)

        mid_mask_logits = mf.mid_mask_head(x_norm).squeeze(-1)
        p_mid_raw = torch.sigmoid(mid_mask_logits.float()).reshape(B, N)
        p_area_t = self.m0_area.reshape(B, N) if is_step0 else p_mid_raw
        p_max_t = self.m0_max.reshape(B, N) if is_step0 else p_mid_raw
        m_cur = torch.stack([p_area_t, p_max_t], dim=-1)

        st = self.mf_state
        if is_step0:
            tp_slot = torch.zeros((B,), device=x_t.device, dtype=torch.long)
            tb_slot = torch.zeros((B,), device=x_t.device, dtype=torch.long)
            st.valid_bank.fill_(False)
            st.step_bank.fill_(-10000)
            st.conf_bank.zero_()
            for s0 in (0, 1):
                st.k_bank[:, s0].copy_(phi_mf_d)
                st.m_bank[:, s0].copy_(m_cur)
                st.conf_bank[:, s0].fill_(1.0)
                st.step_bank[:, s0].fill_(0)
                st.valid_bank[:, s0].fill_(True)
            st.best_score.fill_(0.95)  # conf_0 (1.0) - 0.05 penalty on t=0
            if has_ptr:
                assert st.P_fg is not None and st.C_fg is not None and st.v_fg is not None
                assert st.P_neg is not None and st.C_neg is not None and st.v_neg is not None
                P_fg_0, C_fg_0, v_fg_0, P_neg_0, C_neg_0, v_neg_0 = self._extract_ptr_frame(
                    mf, phi_mf_f, phi_mf_d, p_area_t, p_max_t, conf_t, Hp, Wp
                )
                for s0 in (0, 1):
                    st.P_fg[:, s0].copy_(P_fg_0)
                    st.C_fg[:, s0].copy_(C_fg_0)
                    st.v_fg[:, s0].copy_(v_fg_0)
                    st.P_neg[:, s0].copy_(P_neg_0)
                    st.C_neg[:, s0].copy_(C_neg_0)
                    st.v_neg[:, s0].copy_(v_neg_0)
        else:
            # Exact FP32 `prev_scores` (`models.py:20078-20086`) over `{slot 0 (t=0)} U {slot 1} U {slots 2..5 (mature lag>=6)} U {recent_ring 6..}`
            # with exact `torch.argmax` earliest-`NaN` and earliest-`step_bank` tie-breaking!
            lag = (step_t.view(1, 1).float() - 1.0 - st.step_bank.float()).clamp_min(0.0)
            prev_pen = 0.08 * lag.clamp_max(6.0) + 1e-4 * lag
            t0_pen = torch.where(st.step_bank == 0, 0.10, 0.0)
            raw_sc = st.conf_bank - prev_pen - t0_pen
            is_nan_sc = st.valid_bank & torch.isnan(raw_sc)
            has_any_nan = is_nan_sc.any(dim=-1, keepdim=True)
            sc = torch.where(st.valid_bank & (~is_nan_sc), raw_sc, st.conf_bank.new_full((), -1.0e9))
            max_sc = sc.amax(dim=-1, keepdim=True)
            win_mask = torch.where(has_any_nan, is_nan_sc, st.valid_bank & (sc == max_sc))
            tied_step = torch.where(win_mask, st.step_bank, torch.full_like(st.step_bank, 2147483647))
            tp_slot = tied_step.argmin(dim=-1)
            tb_slot = st.ones_slot_long  # slot 1 ALWAYS holds exact running causal `t*_best` over all `0 <= s < t`!

        wp = st.conf_bank.gather(1, tp_slot.unsqueeze(1)).squeeze(1).square()
        wb = st.conf_bank.gather(1, tb_slot.unsqueeze(1)).squeeze(1).square()
        ls_c = _clean_contig_param(mf.logit_scale, "mf.logit_scale", None, x_t.device)
        dc_c = _clean_contig_param(mf.dustbin_cos, "mf.dustbin_cos", None, x_t.device)
        if getattr(mf, "inward_logit_scale", False):
            scale_f = _clamp_with_inward_grad(ls_c.float(), 0.0, math.log(50.0)).exp()
            z_dust_f = _clamp_with_inward_grad(dc_c.float(), -0.5, 0.95) * scale_f
        else:
            scale_f = ls_c.float().exp().clamp(max=50.0)
            z_dust_f = dc_c.float().clamp(-0.5, 0.95) * scale_f
        if getattr(mf, "scale_norm_dustbin", False) and N != 1024:
            z_dust_f = z_dust_f + math.log(float(N) / 1024.0)

        BLOCK_Q = 64
        BLOCK_K = 64
        if (
            _HAS_TRITON
            and x_t.is_cuda
            and dt == torch.bfloat16
            and phi_mf_d.dtype == torch.bfloat16
            and st.k_bank.dtype == torch.bfloat16
            and st.m_bank.dtype == torch.float32
            and wp.dtype == torch.float32
            and wb.dtype == torch.float32
            and scale_f.dtype == torch.float32
            and z_dust_f.dtype == torch.float32
            and int(scale_f.numel()) == 1
            and int(z_dust_f.numel()) == 1
            and p_mid_raw.dtype == torch.float32
            and c_mf in (32, 64, 128)
            and N >= 16
            and (N % 16 == 0)
            and B <= 65535
            and triton.cdiv(N, BLOCK_Q) <= ((1 << 31) - 1)
        ):
            dense_mf = torch.empty((B, N, c_mf + 6), device=x_t.device, dtype=torch.bfloat16)
            with torch.cuda.device(x_t.device):
                _launch_g28(
                    _g28_mf_bank_stream_t1_fwd_kernel,
                    "_g28_mf_bank_stream_t1_fwd_kernel",
                    (triton.cdiv(N, BLOCK_Q), B),
                    phi_mf_d.contiguous(),
                    st.k_bank,
                    st.m_bank,
                    tp_slot.to(torch.int32).contiguous(),
                    tb_slot.to(torch.int32).contiguous(),
                    wp.contiguous(),
                    wb.contiguous(),
                    scale_f.reshape(1).contiguous(),
                    z_dust_f.reshape(1).contiguous(),
                    dense_mf,
                    p_mid_raw.contiguous(),
                    st.cap,
                    N,
                    FG_THRESH=0.05,
                    C=c_mf,
                    BLOCK_Q=BLOCK_Q,
                    BLOCK_K=BLOCK_K,
                    num_warps=4,
                    num_stages=2,
                )
            _bump_stat("mf_bank_stream_t1")
            dense_mf = dense_mf.view(B, 1, Hp, Wp, c_mf + 6)
        else:
            k_prev = st.k_bank.gather(1, tp_slot.view(B, 1, 1, 1).expand(B, 1, N, c_mf)).squeeze(1)
            k_best = st.k_bank.gather(1, tb_slot.view(B, 1, 1, 1).expand(B, 1, N, c_mf)).squeeze(1)
            m_prev = st.m_bank.gather(1, tp_slot.view(B, 1, 1, 1).expand(B, 1, N, 2)).squeeze(1) * wp.view(B, 1, 1)
            m_best = st.m_bank.gather(1, tb_slot.view(B, 1, 1, 1).expand(B, 1, N, 2)).squeeze(1) * wb.view(B, 1, 1)
            k_cat = torch.cat([k_prev, k_best], dim=1)
            m_cat = torch.cat([m_prev, m_best], dim=1)
            cos_sim = torch.bmm(phi_mf_d, k_cat.transpose(1, 2))
            dust_col = z_dust_f.to(dtype=dt).view(1, 1, 1).expand(B, N, 1)
            attn_ext = torch.softmax(torch.cat([cos_sim * scale_f.to(dtype=dt), dust_col], dim=-1), dim=-1)
            attn = attn_ext[..., : 2 * N]
            p_dust_mf = attn_ext[..., 2 * N :]
            p_warp_mf = torch.bmm(attn, m_cat.to(dtype=dt))
            f_warp_mf = torch.bmm(attn, k_cat)
            fg_b = (m_cat[..., 1] > 0.05).unsqueeze(1)
            has_fg = fg_b.any(dim=-1, keepdim=True)
            has_bg = (~fg_b).any(dim=-1, keepdim=True)
            z_one = cos_sim.new_zeros((B, N, 1))
            s_fg = torch.where(has_fg, torch.where(fg_b, cos_sim, -2.0).amax(dim=-1, keepdim=True), z_one)
            s_bg = torch.where(has_bg, torch.where(fg_b, -2.0, cos_sim).amax(dim=-1, keepdim=True), z_one)
            margin = torch.where(has_fg & has_bg, s_fg - s_bg, z_one)
            dense_mf = torch.cat(
                [p_warp_mf, f_warp_mf, margin, s_fg, p_dust_mf, p_mid_raw.unsqueeze(-1).to(dtype=dt)], dim=-1
            ).view(B, 1, Hp, Wp, c_mf + 6)

        if has_ptr:
            ptr_feats = self._query_ptr_dist(mf, phi_mf_f, tp_slot, Hp, Wp, dt)
            dense_mf_full = torch.cat([dense_mf, ptr_feats], dim=-1)
        else:
            dense_mf_full = dense_mf

        if not is_step0:
            ptr_t = None
            if has_ptr:
                assert st.P_fg is not None and st.C_fg is not None and st.v_fg is not None
                assert st.P_neg is not None and st.C_neg is not None and st.v_neg is not None
                ptr_t = self._extract_ptr_frame(mf, phi_mf_f, phi_mf_d, p_area_t, p_max_t, conf_t, Hp, Wp)

            # 1. Update running causal `t*_best` in slot 1 strictly IN-PLACE (`0` D2H syncs, NaN-exact, never evicted!)
            better = (~torch.isnan(st.best_score)) & (torch.isnan(conf_t) | (conf_t > st.best_score))
            b3 = better.view(B, 1, 1)
            st.k_bank[:, 1].copy_(torch.where(b3, phi_mf_d, st.k_bank[:, 1]))
            st.m_bank[:, 1].copy_(torch.where(b3, m_cur, st.m_bank[:, 1]))
            st.conf_bank[:, 1].copy_(torch.where(better, conf_t, st.conf_bank[:, 1]))
            st.step_bank[:, 1].copy_(torch.where(better, step_t.view(1).to(torch.int32).expand(B), st.step_bank[:, 1]))
            st.best_score.copy_(torch.where(better, conf_t, st.best_score))
            if has_ptr and ptr_t is not None:
                assert st.P_fg is not None and st.C_fg is not None and st.v_fg is not None
                assert st.P_neg is not None and st.C_neg is not None and st.v_neg is not None
                st.P_fg[:, 1].copy_(torch.where(b3, ptr_t[0], st.P_fg[:, 1]))
                st.C_fg[:, 1].copy_(torch.where(b3, ptr_t[1], st.C_fg[:, 1]))
                st.v_fg[:, 1].copy_(torch.where(better.view(B, 1), ptr_t[2], st.v_fg[:, 1]))
                st.P_neg[:, 1].copy_(torch.where(b3, ptr_t[3], st.P_neg[:, 1]))
                st.C_neg[:, 1].copy_(torch.where(b3, ptr_t[4], st.C_neg[:, 1]))
                st.v_neg[:, 1].copy_(torch.where(better.view(B, 1), ptr_t[5], st.v_neg[:, 1]))

            # 2. Before overwriting circular recent-ring slot `ev_slot = 6 + ((step - 1) % dyn_cap)`, fold any evicted
            #    mature (`lag >= dyn_cap >= 8 >= 6`) frame into the 4 mature slots `2..5`:
            #    Slot 2 retains earliest `NaN` (if any) or strict `argmax psi` (`conf + 1e-4 * s`, earliest step on tie);
            #    Slots 3..5 retain the 3 earliest valid finite frames within `[psi_max - 3.5e-7, psi_max]` (~6 FP32 ULPs),
            #    covering up to 4 near-tied mature champions (note: a crafted >4-way sub-`3.5e-7` tie exceeds fixed 4-slot O(1) capacity).
            dyn_cap = st.dyn_cap
            rem_ev = ((step_t.reshape(1).to(torch.int64) - 1) % dyn_cap + dyn_cap) % dyn_cap  # [1]
            ev_col = (6 + rem_ev).view(1, 1).expand(B, 1)  # [B, 1]
            mat_cols = torch.arange(2, 6, device=x_t.device, dtype=torch.int64).view(1, 4).expand(B, 4)
            cand_idx = torch.cat([mat_cols, ev_col], dim=1)  # [B, 5]

            c_v = st.valid_bank.gather(1, cand_idx)  # [B, 5]
            c_c = st.conf_bank.gather(1, cand_idx)   # [B, 5]
            c_s = st.step_bank.gather(1, cand_idx)   # [B, 5]
            c_nan = c_v & torch.isnan(c_c)
            any_nan = c_nan.any(dim=1, keepdim=True)
            c_psi = torch.where(
                c_v & (~c_nan),
                c_c.to(torch.float64) + 1.0e-4 * c_s.to(torch.float64),
                torch.full((B, 5), -1.0e18, device=x_t.device, dtype=torch.float64),
            )
            psi_max = c_psi.amax(dim=1, keepdim=True)
            prim_mask = torch.where(any_nan, c_nan, c_v & (c_psi == psi_max))
            prim_pos = torch.where(prim_mask, c_s, torch.full_like(c_s, 2147483647)).argmin(dim=1, keepdim=True)  # [B, 1]
            pos_ids = torch.arange(5, device=x_t.device, dtype=torch.int64).view(1, 5).expand(B, 5)
            band_mask = (~any_nan) & c_v & (~c_nan) & (pos_ids != prim_pos) & (c_psi >= (psi_max - 3.5e-7))
            band_steps = torch.where(band_mask, c_s, torch.full_like(c_s, 2147483647))
            _, top3_pos = torch.topk(band_steps, k=3, dim=1, largest=False)
            pick4_pos = torch.cat([prim_pos, top3_pos], dim=1)  # [B, 4] in 0..4
            keep4_valid = torch.cat([c_v.gather(1, prim_pos), band_mask.gather(1, top3_pos)], dim=1)  # [B, 4]
            pick4_slot = cand_idx.gather(1, pick4_pos)  # [B, 4] physical bank slots

            new_k4 = st.k_bank.gather(1, pick4_slot.view(B, 4, 1, 1).expand(B, 4, N, c_mf)).clone()
            new_m4 = st.m_bank.gather(1, pick4_slot.view(B, 4, 1, 1).expand(B, 4, N, 2)).clone()
            new_c4 = torch.where(keep4_valid, c_c.gather(1, pick4_pos), torch.zeros((B, 4), device=x_t.device, dtype=torch.float32))
            new_s4 = torch.where(
                keep4_valid,
                c_s.gather(1, pick4_pos),
                torch.full((B, 4), -10000, device=x_t.device, dtype=torch.int32),
            )
            kv4 = keep4_valid.view(B, 4, 1, 1)
            st.k_bank[:, 2:6].copy_(torch.where(kv4, new_k4, torch.zeros_like(new_k4)))
            st.m_bank[:, 2:6].copy_(torch.where(kv4, new_m4, torch.zeros_like(new_m4)))
            st.conf_bank[:, 2:6].copy_(new_c4)
            st.step_bank[:, 2:6].copy_(new_s4)
            st.valid_bank[:, 2:6].copy_(keep4_valid)
            if has_ptr:
                assert st.P_fg is not None and st.C_fg is not None and st.v_fg is not None
                assert st.P_neg is not None and st.C_neg is not None and st.v_neg is not None
                K_fg, K_neg = int(mf.ptr_k_fg), int(mf.ptr_k_neg)
                new_pfg = st.P_fg.gather(1, pick4_slot.view(B, 4, 1, 1).expand(B, 4, K_fg, c_mf)).clone()
                new_cfg = st.C_fg.gather(1, pick4_slot.view(B, 4, 1, 1).expand(B, 4, K_fg, 2)).clone()
                new_vfg = st.v_fg.gather(1, pick4_slot.view(B, 4, 1).expand(B, 4, K_fg)).clone()
                new_png = st.P_neg.gather(1, pick4_slot.view(B, 4, 1, 1).expand(B, 4, K_neg, c_mf)).clone()
                new_cng = st.C_neg.gather(1, pick4_slot.view(B, 4, 1, 1).expand(B, 4, K_neg, 2)).clone()
                new_vng = st.v_neg.gather(1, pick4_slot.view(B, 4, 1).expand(B, 4, K_neg)).clone()
                kv3 = keep4_valid.view(B, 4, 1)
                st.P_fg[:, 2:6].copy_(torch.where(kv4, new_pfg, torch.zeros_like(new_pfg)))
                st.C_fg[:, 2:6].copy_(torch.where(kv4, new_cfg, torch.zeros_like(new_cfg)))
                st.v_fg[:, 2:6].copy_(torch.where(kv3, new_vfg, torch.zeros_like(new_vfg)))
                st.P_neg[:, 2:6].copy_(torch.where(kv4, new_png, torch.zeros_like(new_png)))
                st.C_neg[:, 2:6].copy_(torch.where(kv4, new_cng, torch.zeros_like(new_cng)))
                st.v_neg[:, 2:6].copy_(torch.where(kv3, new_vng, torch.zeros_like(new_vng)))

            # 3. Write circular `recent_ring` slot `6 + ((step - 1) % dyn_cap)` with `0` `.item()`!
            _write_mf_dynamic_slot(st.k_bank, phi_mf_d, step_t, dyn_cap, slot_base=6)
            _write_mf_dynamic_slot(st.m_bank, m_cur, step_t, dyn_cap, slot_base=6)
            _write_mf_dynamic_slot(st.conf_bank, conf_t.unsqueeze(1), step_t, dyn_cap, slot_base=6)
            _write_mf_dynamic_slot(st.step_bank, step_t.view(1, 1).to(torch.int32).expand(B, 1), step_t, dyn_cap, slot_base=6)
            _write_mf_dynamic_slot(st.valid_bank, torch.ones((B, 1), device=x_t.device, dtype=torch.bool), step_t, dyn_cap, slot_base=6)
            if has_ptr and ptr_t is not None:
                assert st.P_fg is not None and st.C_fg is not None and st.v_fg is not None
                assert st.P_neg is not None and st.C_neg is not None and st.v_neg is not None
                _write_mf_dynamic_slot(st.P_fg, ptr_t[0], step_t, dyn_cap, slot_base=6)
                _write_mf_dynamic_slot(st.C_fg, ptr_t[1], step_t, dyn_cap, slot_base=6)
                _write_mf_dynamic_slot(st.v_fg, ptr_t[2], step_t, dyn_cap, slot_base=6)
                _write_mf_dynamic_slot(st.P_neg, ptr_t[3], step_t, dyn_cap, slot_base=6)
                _write_mf_dynamic_slot(st.C_neg, ptr_t[4], step_t, dyn_cap, slot_base=6)
                _write_mf_dynamic_slot(st.v_neg, ptr_t[5], step_t, dyn_cap, slot_base=6)

        p_mid_5d = p_area_t.view(B, 1, Hp, Wp)
        feats = [cv["dense"], e_adj, adj_aux, dense_mf_full]
        if mid.motion_gate is not None:
            mot_feats = self._g28_motion_gate_step(mid.motion_gate, p_mid_5d, conf_t.view(B, 1), is_step0)
            feats.append(mot_feats)
        tot_mid_ch = sum(int(t.shape[-1]) for t in feats)
        if (
            x_t.is_cuda
            and hasattr(_ck_mod, "triton_concat_rmsnorm")
            and tot_mid_ch <= 2048
            and (not _has_module_hooks(mid.mid_out_norm))
        ):
            mid_nw = _clean_contig_param(mid.mid_out_norm.weight, "mid_out_norm.weight", (tot_mid_ch,), x_t.device)
            mid_normed = _ck_mod.triton_concat_rmsnorm(feats, mid_nw, float(mid.mid_out_norm.eps))
        else:
            mid_normed = mid.mid_out_norm(torch.cat(feats, dim=-1))
        delta_x = torch.tanh(mid.gamma_mid.to(dtype=x_t.dtype)) * mid.mid_proj_back(mid_normed)
        return x_t + delta_x, cv["u_flow"], cv["occ_stats"], mid_mask_logits, pre_occ

    def _g28_iter_corr_2pass_step(
        self,
        ic: Any,
        f4_1_t: torch.Tensor,
        prompt_mask: torch.Tensor | None,
        occ_logits_t: torch.Tensor,
        is_step0: bool,
        ring_proto_fn: Any | None = None,
    ) -> torch.Tensor:
        """In-place `CUDAGraph`-safe `O(1)` causal `DecoderIterCorr2Pass` (`FastIC2`) using Triton 2D corr + stats warp!"""
        B, _d4, H4, W4 = f4_1_t.shape
        comp_dtype = _autocast_compute_dtype(f4_1_t)
        f4_1 = f4_1_t if f4_1_t.dtype == comp_dtype else f4_1_t.to(dtype=comp_dtype)
        ds = self.dec_state

        logits_s4_1 = ic.pass1_mask_head(f4_1)
        p1_raw = torch.sigmoid(logits_s4_1.detach().float())
        p1_ent = p1_raw * (1.0 - p1_raw)
        p1_grad = _spatial_grad_mag(p1_raw)
        if ic.fast_v2:
            p_cues_8 = f4_1.new_zeros((B, 8, H4, W4))
            p_cues_8[:, 0:1] = p1_raw.to(dtype=comp_dtype)
            p_cues_8[:, 1:2] = p1_ent.to(dtype=comp_dtype)
            p_cues_8[:, 2:3] = p1_grad.to(dtype=comp_dtype)
            unc_logits = _seq_forward_zero_cat(ic.unc_head, f4_1, p_cues_8)
        else:
            p_cues_3 = torch.cat([p1_raw, p1_ent, p1_grad], dim=1).to(dtype=comp_dtype)
            unc_logits = _seq_forward_zero_cat(ic.unc_head, f4_1, p_cues_3)
        u1_raw = torch.sigmoid(unc_logits.detach().float())

        if is_step0:
            occ_1 = torch.ones((B, 1, 1, 1, 1), device=f4_1.device, dtype=torch.float32)
            m0_s4 = _dual_area_max_prompt(prompt_mask, H4, W4).float()[:, 0:1] if prompt_mask is not None else p1_raw
            ds.ic2_m0_s4 = m0_s4.detach()
            p1_eff = m0_s4.unsqueeze(1)
            u1_eff = torch.zeros_like(p1_eff)
        else:
            occ_1 = torch.sigmoid(occ_logits_t.detach().float()).view(B, 1, 1, 1, 1)
            p1_eff = p1_raw.unsqueeze(1)
            u1_eff = u1_raw.unsqueeze(1)

        sem_s8 = ic.s8_sem_proj(f4_1)
        H8, W8 = int(sem_s8.shape[-2]), int(sem_s8.shape[-1])
        c_corr = int(ic.c_corr)
        p1_s8 = F.interpolate(p1_eff.reshape(B, 1, H4, W4), size=(H8, W8), mode="area").view(B, 1, 1, H8, W8)
        u1_s8 = F.interpolate(u1_eff.reshape(B, 1, H4, W4), size=(H8, W8), mode="area").view(B, 1, 1, H8, W8)

        use_bf16_rms = bool(sem_s8.is_cuda and comp_dtype in (torch.bfloat16, torch.float16))
        with torch.amp.autocast(device_type=sem_s8.device.type, enabled=False):
            if use_bf16_rms:
                sem_nhwc = sem_s8.permute(0, 2, 3, 1).to(dtype=comp_dtype).contiguous()
                phi_bhwc = (F.rms_norm(sem_nhwc, (c_corr,), eps=1e-12 / float(c_corr)) * (float(c_corr) ** -0.5)).view(B, 1, H8, W8, c_corr)
                phi_bhwc_f = phi_bhwc.float()
                phi_s8_f = phi_bhwc_f.permute(0, 1, 4, 2, 3)
            else:
                phi_s8_f = F.normalize(sem_s8.float(), p=2.0, dim=1, eps=1e-6).view(B, 1, c_corr, H8, W8)
                phi_bhwc_f = phi_s8_f.permute(0, 1, 3, 4, 2).contiguous()
                phi_bhwc = phi_bhwc_f.to(dtype=comp_dtype)
            z_aff = phi_bhwc_f.new_zeros((B, 1, 1, H8, W8))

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
                ds.ic2_e_fg0 = e_fg0.detach()
                ds.ic2_e_bg0 = e_bg0.detach()
                ds.ic2_has_fg0 = has_fg0.detach()
                ds.ic2_has_bg0 = has_bg0.detach()
                ds.ic2_fg_dyn_num = torch.zeros((B, c_corr), device=sem_s8.device, dtype=torch.float32)
                ds.ic2_fg_dyn_den = torch.zeros((B, 1), device=sem_s8.device, dtype=torch.float32)
                ds.ic2_bg_dyn_num = torch.zeros((B, c_corr), device=sem_s8.device, dtype=torch.float32)
                ds.ic2_bg_dyn_den = torch.zeros((B, 1), device=sem_s8.device, dtype=torch.float32)
                ds.ic2_phi_prev = phi_bhwc.detach().clone()
                ds.ic2_p1_prev_s8 = p1_s8.detach().clone()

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

                # Strictly IN-PLACE prototype accumulation (`0` pointer rebinding under CUDAGraph!)
                ds.ic2_fg_dyn_num.add_((phi_s8_f * w_fg).sum(dim=(1, 3, 4)))
                ds.ic2_fg_dyn_den.add_(w_fg.sum(dim=(1, 3, 4)))
                ds.ic2_bg_dyn_num.add_((phi_s8_f * w_bg).sum(dim=(1, 3, 4)))
                ds.ic2_bg_dyn_den.add_(w_bg.sum(dim=(1, 3, 4)))

                has_fg_dyn = ds.ic2_fg_dyn_den > 1e-3
                has_bg_dyn = ds.ic2_bg_dyn_den > 1e-3
                e_fg_dyn_raw = F.normalize(ds.ic2_fg_dyn_num / ds.ic2_fg_dyn_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
                e_bg_dyn_raw = F.normalize(ds.ic2_bg_dyn_num / ds.ic2_bg_dyn_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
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

            proto_aff_6 = torch.cat([sim_fg0, sim_bg0, sim_diff0, sim_fg_dyn, sim_bg_dyn, sim_diff_dyn], dim=2).reshape(B, 6, H8, W8).to(dtype=comp_dtype)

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
                    c2d_n = torch.einsum("nchw,ncuvhw->nuvhw", pa_n, pb_u).reshape(B, k2, H8, W8).to(dtype=comp_dtype)
                c2d = c2d_n.permute(0, 2, 3, 1).contiguous().reshape(B, 1, H8, W8, k2)
            c2d_nchw = c2d.reshape(B, H8, W8, k2).permute(0, 3, 1, 2)
            e_adj = ic.adj_s8_conv(c2d_nchw).to(dtype=comp_dtype)
        else:
            if _HAS_TRITON and phi_bhwc.is_cuda and hasattr(_ck_mod, "triton_local_4d_corr"):
                c4d, c2d = _ck_mod.triton_local_4d_corr(phi_bhwc, ds.ic2_phi_prev, radius=r, return_c2d=True)
            else:
                with torch.amp.autocast(device_type=phi_bhwc.device.type, enabled=False):
                    pa_n = phi_bhwc.reshape(B, H8, W8, c_corr).permute(0, 3, 1, 2).float()
                    pb_n = ds.ic2_phi_prev.reshape(B, H8, W8, c_corr).permute(0, 3, 1, 2).float()
                    pb_u = F.pad(pb_n, (r, r, r, r)).unfold(2, H8, 1).unfold(3, W8, 1)
                    c2d_n = torch.einsum("nchw,ncuvhw->nuvhw", pa_n, pb_u).reshape(B, k2, H8, W8).to(dtype=comp_dtype)
                c4d = F.unfold(c2d_n, kernel_size=3, padding=1).transpose(1, 2).reshape(B, 1, H8, W8, 9 * k2)
                c2d = c2d_n.permute(0, 2, 3, 1).contiguous().reshape(B, 1, H8, W8, k2)
            e_adj = ic.adj_s8_mlp(c4d).permute(0, 1, 4, 2, 3).reshape(B, 32, H8, W8).to(dtype=comp_dtype)

        if _HAS_TRITON and c2d.is_cuda and hasattr(_ck_mod, "triton_ic2_c2d_stats_warp"):
            stats_3 = _ck_mod.triton_ic2_c2d_stats_warp(c2d, ds.ic2_p1_prev_s8, radius=r, temp=10.0).to(dtype=comp_dtype)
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
                stats_3 = torch.cat([p1_warp_adj, c2d_max, c2d_margin], dim=1).to(dtype=comp_dtype)

        # Strictly IN-PLACE update of `t-1` buffers AFTER computing `t -> t-1` correlation!
        if not is_step0:
            ds.ic2_phi_prev.copy_(phi_bhwc)
            ds.ic2_p1_prev_s8.copy_(p1_s8)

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
        ).to(dtype=comp_dtype)

        delta_ring: torch.Tensor | None = None
        if ic.fast_v2:
            if ring_proto_fn is not None:
                ring_2, delta_ring = ring_proto_fn(f4_1, p1_eff_flat)
                ring_2 = ring_2.to(dtype=comp_dtype)
            else:
                ring_2 = f4_1.new_zeros((B, 2, H4, W4))
            delta_f4 = _seq_forward_zero_cat(ic.iter_fb_s4, e_adj_s4, torch.cat([aux_s4_9, s4_cues_5, ring_2], dim=1))
        else:
            delta_f4 = _seq_forward_zero_cat(ic.iter_fb_s4, e_adj_s4, torch.cat([aux_s4_9, s4_cues_5], dim=1))
            if ring_proto_fn is not None:
                _, delta_ring = ring_proto_fn(f4_1, p1_eff_flat)

        gate_map = (0.25 + 0.75 * u1_eff_flat) * ic._pass2_gate
        f4_2 = f4_1_t + (gate_map.to(dtype=delta_f4.dtype) * delta_f4).to(dtype=f4_1_t.dtype)
        if delta_ring is not None:
            f4_2 = f4_2 + delta_ring.to(dtype=f4_1_t.dtype)
        return f4_2

    def _decoder_step_v3(
        self,
        taps_t: list[torch.Tensor],
        f_s2_t: torch.Tensor,
        f_s4_t: torch.Tensor,
        out_hw: tuple[int, int],
        prompt_mask: torch.Tensor | None,
        frame_rgb_t: torch.Tensor,
        u_flow_s16_t: torch.Tensor,
        occ_stats_t: torch.Tensor,
        mid_mask_logits_t: torch.Tensor,
        step_idx_int: int,
    ) -> dict[str, torch.Tensor]:
        dec = self.model.decoder
        B, _one, Hp, Wp, _ = taps_t[-1].shape
        proj_maps = [proj(t).permute(0, 1, 4, 2, 3).reshape(B, dec.dec_dim, Hp, Wp) for proj, t in zip(dec.tap_projs, taps_t)]
        f16 = dec.tap_fuse(torch.cat(proj_maps, dim=1))
        f8 = dec.up16_8(f16)

        f16_occ = f16.detach() if dec.occ_detach_trunk else f16
        gap = f16_occ.mean(dim=(-2, -1))
        gmp = f16_occ.flatten(-2).max(dim=-1).values
        if dec.occ_stats_dim > 0:
            os_flat = occ_stats_t.reshape(B, dec.occ_stats_dim).to(dtype=gap.dtype)
            occ_base_in = torch.cat([gap, gmp, os_flat], dim=-1)
        else:
            occ_base_in = torch.cat([gap, gmp], dim=-1)
        if not dec.use_occ_head_v2:
            occ_logits = dec.occ_head(occ_base_in).view(B, 1, 1)
        else:
            raise ValueError("Decoder use_occ_head_v2=True is not supported by FlagshipV3StreamEngine")

        if dec.s8_anchor_corr is not None:
            f8 = _s8_anchor_corr_step(
                dec.s8_anchor_corr, f8, f_s4_t, prompt_mask, u_flow_s16_t, self.dec_state, step_idx=step_idx_int
            )

        f_s4_eff = f_s4_t
        if dec.s4_prompt_skip is not None:
            f_s4_eff = _dual_path_s4_step(dec.s4_prompt_skip, f_s4_eff, prompt_mask, self.dec_state, step_idx=step_idx_int)
        if dec.devos_skip is not None:
            f_s4_eff = dec.devos_skip(f8, None, f_s4_eff)
        f4 = dec.fuse_s4[1](dec.fuse_s4[0](f8, f_s4_eff))

        if dec.iter_corr is not None:
            f4 = self._g28_iter_corr_2pass_step(
                dec.iter_corr, f4, prompt_mask, occ_logits, is_step0=(step_idx_int == 0), ring_proto_fn=dec.ring_proto_s4
            )

        f2 = dec.fuse_s2[0](f4, f_s2_t)
        for i in range(1, len(dec.fuse_s2)):
            f2 = dec.fuse_s2[i](f2)
        if isinstance(dec.s2_convex_up, SobelBoundaryConvexUpsample2x):
            logits_full = dec.s2_convex_up(f2, out_hw, frames_rgb=frame_rgb_t)
        elif dec.s2_convex_up is not None:
            logits_full = dec.s2_convex_up(f2, out_hw)
        else:
            logits_full = F.interpolate(dec.mask_head(f2), size=out_hw, mode="bilinear", align_corners=False)

        out_d: dict[str, torch.Tensor] = {
            "mask_logits": logits_full.view(B, 1, 1, out_hw[0], out_hw[1]),
        }
        s4_head = getattr(dec, "s4_occ_iou_head", None)
        if s4_head is not None:
            delta_occ, pred_iou_s4 = s4_head(f4, logits_full, occ_logits, detach_f4=dec.occ_detach_trunk)
            occ_logits = occ_logits + delta_occ.view(B, 1, 1).to(dtype=occ_logits.dtype)
            out_d["pred_iou"] = pred_iou_s4.view(B, 1, 1)
        out_d["occ_logits"] = occ_logits.view(B, 1, 1)
        return out_d

    def _compute_eviction_quality(self, out: dict[str, torch.Tensor], B: int) -> torch.Tensor:
        """Device-side `0`-`.item()` frame eviction quality matching `eval_vos_streaming.py:compute_frame_quality`."""
        with torch.amp.autocast(device_type=out["occ_logits"].device.type, enabled=False):
            occ_raw = out["occ_logits"].float().reshape(B)
            # In Python `max(-40.0, min(40.0, nan))` returns `40.0` (`occ_prob = 1.0`), preserving visible frames on non-finite occ
            occ_l = torch.where(torch.isnan(occ_raw), torch.full_like(occ_raw, 40.0), occ_raw.clamp(-40.0, 40.0))
            occ_prob = torch.sigmoid(occ_l)
            policy = self.cfg.kv_quality_policy
            if policy == "occ_prob":
                return occ_prob
            prob = torch.sigmoid(out["mask_logits"].float().reshape(B, -1))
            fg = prob >= 0.5  # `False` on `NaN` mask pixels, matching `prob[fg].mean()`
            area = fg.sum(dim=-1).float()
            valid = area >= 4.0
            if self._prompt_area_in is not None:
                pa = self._prompt_area_in.to(device=area.device, dtype=torch.float32)
                valid = valid & ((pa <= 0.0) | ((area >= 0.25 * pa) & (area <= 4.0 * pa)))
            fg_conf = torch.where(fg, prob, torch.zeros_like(prob)).sum(dim=-1) / area.clamp_min(1.0)
            if policy == "eval_pred_iou" and "pred_iou" in out:
                pi = out["pred_iou"].float().reshape(B)
                conf = torch.where(torch.isfinite(pi), pi.clamp(0.0, 1.0), fg_conf)
            else:
                conf = fg_conf
            return torch.where(valid, occ_prob * conf, torch.zeros_like(occ_prob))

    def _run_tick_body(self, frame_5d: torch.Tensor, prompt_mask: torch.Tensor | None, is_step0: bool) -> dict[str, torch.Tensor]:
        m = self.model
        B, _one, C_rgb, H, W = frame_5d.shape
        x_rgb = frame_5d.reshape(B, C_rgb, H, W)
        assert self.step_t is not None

        if is_step0:
            assert prompt_mask is not None
            f_s2, f_s4 = m.stem(frame_5d, prompt_mask)
            x = m.patch_embed(frame_5d, prompt_mask)
        else:
            stem = m.stem
            x_in = x_rgb.to(memory_format=torch.channels_last) if getattr(stem, "_channels_last_input", False) else x_rgb
            f_s2 = stem.s2_blk(stem.s2_in(x_in))
            f_s4 = stem.s4_blk(stem.s4_in(f_s2))
            pe = m.patch_embed
            p = pe.patch_size
            Hp_e, Wp_e = H // p, W // p
            if pe._can_use_patch_linear(pe.rgb_proj, p, H, W) and (not _has_module_hooks(pe.rgb_proj)):
                x_raw = pe._patch_conv2d_linear(pe.rgb_proj, x_rgb, p).view(B, 1, Hp_e, Wp_e, pe.rgb_proj.out_channels)
            else:
                x_raw = pe.rgb_proj(x_rgb).view(B, 1, -1, Hp_e, Wp_e).permute(0, 1, 3, 4, 2).contiguous()
            x = x_raw + pe.prop_frame_emb.to(dtype=x_raw.dtype)

        Hp, Wp = int(x.shape[2]), int(x.shape[3])
        N = Hp * Wp
        regs: torch.Tensor | None = None
        if is_step0:
            assert prompt_mask is not None
            parts = []
            if m.anchor_tok is not None:
                parts.append(m.anchor_tok.encode(f_s4, prompt_mask).to(dtype=x.dtype))
            if m.registers is not None:
                parts.append(m.registers.expand(B, -1, -1).to(dtype=x.dtype))
            regs = torch.cat(parts, dim=1) if parts else None

        phi_map = m.corr_enc(f_s4)
        if phi_map.shape[-2:] != (Hp, Wp):
            phi_map = F.interpolate(phi_map, size=(Hp, Wp), mode="bilinear", align_corners=False)
        phi_in = phi_map.view(B, 1, -1, Hp, Wp).permute(0, 1, 3, 4, 2).contiguous()
        if frame_5d.is_cuda and hasattr(_ck_mod, "l2_normalize_last_fast"):
            phi_in_n = _ck_mod.l2_normalize_last_fast(phi_in, phi_in.dtype)
        else:
            phi_in_n = F.normalize(phi_in.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=phi_in.dtype)

        dt = _autocast_compute_dtype(phi_in_n)
        if is_step0:
            assert prompt_mask is not None
            self.phi0_in = phi_in_n.to(dtype=dt).reshape(B, 1, N, phi_in_n.shape[-1]).detach()
            self.m0_2ch_in = _dual_area_max_prompt(prompt_mask, Hp, Wp).flatten(2).transpose(1, 2).to(dtype=dt).detach()
            self.phi_prev_in = phi_in_n.detach().clone()
            e_adj_in, adj_aux_in = self._g28_adj_corr_step(m.adj_corr_in, self.phi_prev_in, phi_in_n)
        else:
            assert self.phi_prev_in is not None
            e_adj_in, adj_aux_in = self._g28_adj_corr_step(m.adj_corr_in, self.phi_prev_in, phi_in_n)
            # Strictly in-place update so CUDAGraph replay mutates persistent `phi_prev_in` (`0` pointer rebinding!)
            self.phi_prev_in.copy_(phi_in_n)
        assert self.phi0_in is not None and self.m0_2ch_in is not None
        cv_in = self._anchor_cv_step(m.anchor_cv_in, phi_in_n, self.phi0_in, self.m0_2ch_in)
        corr_in_feats = [cv_in["dense"], e_adj_in, adj_aux_in]
        tot_corr_ch = sum(int(t.shape[-1]) for t in corr_in_feats)
        if (
            frame_5d.is_cuda
            and hasattr(_ck_mod, "triton_concat_rmsnorm")
            and tot_corr_ch <= 2048
            and (not _has_module_hooks(m.corr_in_norm))
        ):
            cin_nw = _clean_contig_param(m.corr_in_norm.weight, "corr_in_norm.weight", (tot_corr_ch,), frame_5d.device)
            corr_normed = _ck_mod.triton_concat_rmsnorm(corr_in_feats, cin_nw, float(m.corr_in_norm.eps))
        else:
            corr_normed = m.corr_in_norm(torch.cat(corr_in_feats, dim=-1))
        x = x + torch.tanh(m.gamma_in.to(dtype=x.dtype)) * m.corr_to_trunk(corr_normed)

        occ_stats_in = cv_in["occ_stats"]
        occ_stats_mid: torch.Tensor | None = None
        u_flow_s16 = cv_in["u_flow"]
        mid_mask_logits: torch.Tensor | None = None
        pre_occ_logits: torch.Tensor | None = None
        taps: list[torch.Tensor] = []
        tap_set = set(m.tap_indices)
        v0: tuple[torch.Tensor, tuple[int, int], int] | None = None

        for idx, blk in enumerate(m.blocks):
            need_v0 = bool(m.use_value_resid and idx == m.first_a_idx)
            if blk.kind == "H":
                x_mid = x + self._hyena_step(idx, blk.mixer, blk.norm1(x), self.step_t)
                x = x_mid + self._run_block_mlp(blk, x_mid.view(B, N, -1)).view(B, 1, Hp, Wp, -1)
            elif blk.kind == "G":
                x, regs = self._gdn2_step(idx, blk, x, regs, is_step0)
            else:
                x, regs, v_cap = self._fa3d_step(idx, blk, x, regs, v0, need_v0, self.step_t, is_step0)
                if need_v0:
                    v0 = v_cap

            if idx == m.mid_requery_idx:
                x, u_flow_s16, occ_stats_mid, mid_mask_logits, pre_occ_logits = self._mid_trunk_step(
                    x, prompt_mask, occ_stats_in, self.step_t, is_step0
                )

            if idx in tap_set:
                taps.append(m.norm_f(x) if idx == len(m.blocks) - 1 else x)

        assert occ_stats_mid is not None and mid_mask_logits is not None
        occ_cat = torch.cat([occ_stats_in, occ_stats_mid], dim=-1)
        out = self._decoder_step_v3(
            taps, f_s2, f_s4, (H, W), prompt_mask, frame_5d, u_flow_s16, occ_cat, mid_mask_logits,
            step_idx_int=(0 if is_step0 else 1),
        )
        if pre_occ_logits is not None:
            out["pre_occ_logits"] = pre_occ_logits.view(B, 1, 1)
        if not is_step0 and self.kv_banks:
            q_new = self._compute_eviction_quality(out, B)
            first_bank = next(iter(self.kv_banks.values()))
            plan = first_bank.plan_commit(
                q_new, self.step_t, min_gap=self.cfg.kv_min_gap, num_key=self.cfg.kv_num_key
            )
            for bnk in self.kv_banks.values():
                bnk.apply_commit(plan)
        return out

    def _can_capture_steady_cudagraph(self, frame_5d: torch.Tensor) -> bool:
        return bool(
            self.step_idx > 0
            and self.cfg.use_cudagraph
            and frame_5d.is_cuda
            and (not torch.cuda.is_current_stream_capturing())
            and (not _module_has_inference_tensors(self.model))
            and (not _model_has_any_hooks(self.model))
            and self.kv_banks
            and all(b.buf_k is not None and b.n_valid == b.cap_dyn for b in self.kv_banks.values())
        )

    def _make_cg_key(self, frame_5d: torch.Tensor) -> tuple[Any, ...]:
        B, _one, C_rgb, H, W = (int(d) for d in frame_5d.shape)
        return (
            B,
            C_rgb,
            H,
            W,
            frame_5d.device,
            frame_5d.dtype,
            bool(self.cfg.enable_static_mxfp8),
            int(self.cfg.mxfp8_min_m),
            bool(self.cfg.hyena_bf16_ring),
            str(self.cfg.kv_quality_policy),
            int(self.cfg.kv_min_gap),
            int(self.cfg.kv_num_key),
            int(self.cfg.k_mem),
        )

    @staticmethod
    def _snap_t(t: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor] | None:
        return (t, t.clone()) if t is not None else None

    @staticmethod
    def _restore_t_attr(obj: Any, attr: str, saved: tuple[torch.Tensor, torch.Tensor] | None) -> None:
        if saved is None:
            setattr(obj, attr, None)
            return
        orig_t, clone_t = saved
        cur_t = getattr(obj, attr, None)
        if cur_t is orig_t:
            cur_t.copy_(clone_t)
        else:
            setattr(obj, attr, clone_t.clone())

    def _snapshot_engine_state(self) -> dict[str, Any]:
        """Snapshot 100% of mutable streaming engine state for transactional rollback on eager/CUDAGraph failure."""
        st_fn = self._snap_t
        top_attrs = (
            "step_t",
            "_prompt_area_in",
            "phi0_in",
            "m0_2ch_in",
            "phi_prev_in",
            "phi0_mid",
            "m0_2ch_mid",
            "phi_prev_mid",
            "m0_area",
            "m0_max",
        )
        hy_snap = {
            k: (v.hist_ring, v.hist_ring.clone(), v.h_ring_blc, v.h_ring_blc.clone())
            for k, v in self.hyena_states.items()
        }
        gdn_snap = {k: (v, v.clone()) for k, v in self.gdn2_states.items()}
        kv_snap: dict[int, tuple[Any, ...]] = {}
        for k, b in self.kv_banks.items():
            kv_snap[k] = (
                int(b.cap_dyn),
                int(b.L0),
                int(b.L),
                int(b.n_valid),
                int(b.cur_slot),
                bool(b.has_t0),
                bool(b.pending),
                st_fn(b.t0_k),
                st_fn(b.t0_v),
                st_fn(b.buf_k),
                st_fn(b.buf_v),
                st_fn(b.phys),
                st_fn(b.step),
                st_fn(b.valid),
                st_fn(b.qual),
                st_fn(b.prompt_step),
            )
        mf_snap: dict[str, Any] | None = None
        if self.mf_state is not None:
            ms = self.mf_state
            mf_attrs = (
                "k_bank",
                "m_bank",
                "conf_bank",
                "step_bank",
                "valid_bank",
                "best_score",
                "P_fg",
                "C_fg",
                "v_fg",
                "P_neg",
                "C_neg",
                "v_neg",
                "vis_pre_protos",
                "vis_pre_area_feat",
                "vis_pre_ok0",
            )
            mf_snap = {"obj": ms, "tensors": {a: st_fn(getattr(ms, a)) for a in mf_attrs}}
        mot_snap: dict[str, Any] | None = None
        if self.motion_state is not None:
            mt = self.motion_state
            mot_attrs = ("has_t0", "c_vis", "c_vis_prev2", "var_vis", "gap", "v_prev", "c_prev_step", "var_prev_step")
            mot_snap = {"obj": mt, "tensors": {a: st_fn(getattr(mt, a)) for a in mot_attrs}}
        dec_snap = {f.name: st_fn(getattr(self.dec_state, f.name)) for f in dataclasses.fields(self.dec_state)}
        return {
            "step_idx": int(self.step_idx),
            "_session_input_sig": self._session_input_sig,
            "_last_model_sig": self._last_model_sig,
            "top_tensors": {a: st_fn(getattr(self, a)) for a in top_attrs},
            "hyena_states": hy_snap,
            "gdn2_states": gdn_snap,
            "kv_banks": kv_snap,
            "q_bhld_keys": set(self.q_bhld_bufs.keys()),
            "mf_state": mf_snap,
            "motion_state": mot_snap,
            "dec_state": dec_snap,
        }

    def _restore_engine_state(self, snap: dict[str, Any]) -> None:
        """Restore exact pre-call engine state in-place (`0` pointer changes on existing CUDAGraph-bound buffers)."""
        rt_fn = self._restore_t_attr
        self.step_idx = int(snap["step_idx"])
        self._session_input_sig = snap["_session_input_sig"]
        self._last_model_sig = snap["_last_model_sig"]
        for a, sv in snap["top_tensors"].items():
            rt_fn(self, a, sv)

        hy_snap = snap["hyena_states"]
        for k in list(self.hyena_states.keys()):
            if k not in hy_snap:
                del self.hyena_states[k]
        for k, (hr_o, hr_c, hrb_o, hrb_c) in hy_snap.items():
            hst = self.hyena_states[k]
            if hst.hist_ring is hr_o:
                hst.hist_ring.copy_(hr_c)
            else:
                hst.hist_ring = hr_c.clone()
            if hst.h_ring_blc is hrb_o:
                hst.h_ring_blc.copy_(hrb_c)
            else:
                hst.h_ring_blc = hrb_c.clone()

        gdn_snap = snap["gdn2_states"]
        for k in list(self.gdn2_states.keys()):
            if k not in gdn_snap:
                del self.gdn2_states[k]
        for k, (gs_o, gs_c) in gdn_snap.items():
            if self.gdn2_states.get(k) is gs_o:
                gs_o.copy_(gs_c)
            else:
                self.gdn2_states[k] = gs_c.clone()

        kv_snap = snap["kv_banks"]
        for k in list(self.kv_banks.keys()):
            if k not in kv_snap:
                del self.kv_banks[k]
        kv_t_names = ("t0_k", "t0_v", "buf_k", "buf_v", "phys", "step", "valid", "qual", "prompt_step")
        for k, tup in kv_snap.items():
            bnk = self.kv_banks.get(k)
            if bnk is None:
                bnk = _G28KVBankBHLD(cap_dyn=tup[0])
                self.kv_banks[k] = bnk
            bnk.cap_dyn = tup[0]
            bnk.L0 = tup[1]
            bnk.L = tup[2]
            bnk.n_valid = tup[3]
            bnk.cur_slot = tup[4]
            bnk.has_t0 = tup[5]
            bnk.pending = tup[6]
            for nm, sv in zip(kv_t_names, tup[7:]):
                rt_fn(bnk, nm, sv)

        q_keys = snap["q_bhld_keys"]
        for k in list(self.q_bhld_bufs.keys()):
            if k not in q_keys:
                del self.q_bhld_bufs[k]

        mf_snap = snap["mf_state"]
        if mf_snap is None:
            self.mf_state = None
        else:
            if self.mf_state is not mf_snap["obj"]:
                self.mf_state = mf_snap["obj"]
            for a, sv in mf_snap["tensors"].items():
                rt_fn(self.mf_state, a, sv)

        mot_snap = snap["motion_state"]
        if mot_snap is None:
            self.motion_state = None
        else:
            if self.motion_state is not mot_snap["obj"]:
                self.motion_state = mot_snap["obj"]
            for a, sv in mot_snap["tensors"].items():
                rt_fn(self.motion_state, a, sv)

        for a, sv in snap["dec_state"].items():
            rt_fn(self.dec_state, a, sv)

    @torch.inference_mode()
    def step(self, frame: torch.Tensor, prompt_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Advance one causal `T=1` frame `[3,H,W]`, `[B,3,H,W]`, or `[B,1,3,H,W]` (`B=2` supports batched `[orig, hflip]`)."""
        with self._step_lock:
            if self._poisoned:
                raise RuntimeError(
                    "FlagshipV3StreamEngine state is poisoned after a failed non-transactional step; "
                    "call engine.reset() (or enable G28B1StreamConfig(transactional_step=True))."
                )
            if self.model.training:
                raise RuntimeError("FlagshipV3StreamEngine.step requires model.eval() (model.training is True)")
            _validate_supported_streaming_model(self.model)
            if not isinstance(frame, torch.Tensor):
                raise TypeError(f"Expected Tensor frame, got {type(frame)!r}")
            if frame.is_complex() or not frame.is_floating_point():
                raise TypeError(f"Expected real floating-point frame, got dtype={frame.dtype}")
            _check_tensor_storage_bounds(frame, "frame")

            frame = _materialize_clean(frame)
            if frame.ndim == 3:
                frame_5d = frame.unsqueeze(0).unsqueeze(0)
            elif frame.ndim == 4:
                frame_5d = frame.unsqueeze(1)
            elif frame.ndim == 5 and int(frame.shape[1]) == 1:
                frame_5d = frame
            else:
                raise ValueError(f"Expected frame [3,H,W], [B,3,H,W], or [B,1,3,H,W], got {tuple(frame.shape)}")

            B, _one, C_rgb, H, W = (int(d) for d in frame_5d.shape)
            if B < 1 or C_rgb != 3 or H < 16 or W < 16:
                raise ValueError(
                    f"Expected frame with B>=1, C==3, H>=16, W>=16; got (B={B}, C={C_rgb}, H={H}, W={W})"
                )

            is_step0 = self.step_idx == 0
            in_sig = (B, C_rgb, H, W, frame_5d.device, frame_5d.dtype)
            if not is_step0 and self._session_input_sig != in_sig:
                raise ValueError(
                    f"Streaming session input signature changed mid-clip from {self._session_input_sig} to {in_sig}; "
                    f"call engine.reset() before changing batch size, resolution, device, or dtype."
                )

            pm_4d: torch.Tensor | None = None
            if prompt_mask is not None:
                if not isinstance(prompt_mask, torch.Tensor):
                    raise TypeError(f"Expected Tensor prompt_mask, got {type(prompt_mask)!r}")
                if prompt_mask.is_complex():
                    raise TypeError("Complex prompt_mask is not supported")
                _check_tensor_storage_bounds(prompt_mask, "prompt_mask")
                prompt_mask = _materialize_clean(prompt_mask)
                if prompt_mask.device != frame_5d.device:
                    raise ValueError(
                        f"prompt_mask device {prompt_mask.device} != frame device {frame_5d.device}"
                    )
                if prompt_mask.ndim == 2:
                    pm_4d = prompt_mask.unsqueeze(0).unsqueeze(0).expand(B, 1, -1, -1).contiguous()
                elif prompt_mask.ndim == 3:
                    if int(prompt_mask.shape[0]) == B:
                        pm_4d = prompt_mask.unsqueeze(1)
                    elif int(prompt_mask.shape[0]) == 1:
                        pm_4d = prompt_mask.unsqueeze(0).expand(B, 1, -1, -1).contiguous()
                    else:
                        raise ValueError(
                            f"3D prompt_mask leading dim {int(prompt_mask.shape[0])} must match B={B} or K=1 (multi-object K>1 is unsupported)"
                        )
                elif prompt_mask.ndim == 4:
                    if int(prompt_mask.shape[1]) != 1:
                        raise ValueError(
                            f"Multi-object prompt_mask with K={int(prompt_mask.shape[1])} != 1 is unsupported by single-object FlagshipV3StreamEngine"
                        )
                    if int(prompt_mask.shape[0]) == B:
                        pm_4d = prompt_mask
                    elif int(prompt_mask.shape[0]) == 1 and B > 1:
                        pm_4d = prompt_mask.expand(B, 1, -1, -1).contiguous()
                    else:
                        raise ValueError(
                            f"4D prompt_mask batch dim {int(prompt_mask.shape[0])} != frame batch B={B}"
                        )
                else:
                    raise ValueError(f"Expected 2D/3D/4D single-object prompt_mask, got {tuple(prompt_mask.shape)}")
                if int(pm_4d.shape[-2]) != H or int(pm_4d.shape[-1]) != W:
                    raise ValueError(
                        f"prompt_mask spatial shape {(int(pm_4d.shape[-2]), int(pm_4d.shape[-1]))} != frame {(H, W)}"
                    )
            elif is_step0:
                raise ValueError("prompt_mask is required on step 0 (t=0 prompt frame)")

            # Wait on `_last_done_event` from any prior stream BEFORE reading, snapshotting, or mutating any state tensor!
            cur_stream = self._sync_stream_before_access(frame_5d.device)
            snap_step = self._snapshot_engine_state() if bool(self.cfg.transactional_step) else None
            cg_cap_rolled_back = False
            try:
                prev_last_model_sig = self._last_model_sig
                cur_model_sig = _compute_model_signature(self.model)
                if self._last_model_sig is not None and self._last_model_sig != cur_model_sig:
                    self._invalidate_weight_caches()
                self._last_model_sig = cur_model_sig

                if self.step_t is None or self.step_t.device != frame_5d.device:
                    with torch.inference_mode(False):
                        self.step_t = torch.tensor([self.step_idx], device=frame_5d.device, dtype=torch.int32)

                cg_key = self._make_cg_key(frame_5d)
                if self._can_capture_steady_cudagraph(frame_5d):
                    with torch.cuda.device(frame_5d.device):
                        if self._cg is None or self._cg_key != cg_key:
                            try:
                                # `_capture_steady_cudagraph` ALWAYS performs its own full transactional snapshot/restore!
                                self._capture_steady_cudagraph(frame_5d)
                            except BaseException:
                                self._last_model_sig = prev_last_model_sig
                                cg_cap_rolled_back = True
                                raise
                        assert self._cg is not None and self._cg_frame_in is not None and self._cg_out is not None
                        self.step_t.fill_(self.step_idx)
                        self._cg_frame_in.copy_(frame_5d)
                        self._cg.replay()
                        out_ret = (
                            {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in self._cg_out.items()}
                            if self.cfg.clone_outputs
                            else dict(self._cg_out)
                        )
                    self.step_idx += 1
                    _bump_stat("cudagraph_replays")
                    self._record_stream_after_access(cur_stream, frame_5d.device)
                    return out_ret

                if is_step0:
                    self._session_input_sig = in_sig
                if is_step0 and pm_4d is not None:
                    pm_clean = torch.nan_to_num(pm_4d.float(), nan=0.0, posinf=1.0, neginf=0.0)
                    self._prompt_area_in = (pm_clean >= 0.5).flatten(1).sum(dim=-1).float().detach()

                self.step_t.fill_(self.step_idx)
                if frame_5d.is_cuda:
                    with torch.cuda.device(frame_5d.device):
                        if frame_5d.dtype == torch.bfloat16:
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                out = self._run_tick_body(frame_5d, pm_4d, is_step0)
                        else:
                            out = self._run_tick_body(frame_5d, pm_4d, is_step0)
                else:
                    out = self._run_tick_body(frame_5d, pm_4d, is_step0)
                self.step_idx += 1
                self._record_stream_after_access(cur_stream, frame_5d.device)
                return out
            except BaseException:
                if snap_step is not None:
                    self._restore_engine_state(snap_step)
                elif not cg_cap_rolled_back:
                    self._poisoned = True
                self._record_stream_after_access(cur_stream, frame_5d.device)
                raise

    def _capture_steady_cudagraph(self, sample_frame_5d: torch.Tensor) -> None:
        """Capture steady-state (`n_valid == cap_dyn`) tick without polluting live bank state during warmup/capture!"""
        import time as _time

        t_first0 = _time.perf_counter()
        dev = sample_frame_5d.device
        assert self.step_t is not None

        # Snapshot ALL mutable persistent buffers BEFORE touching `step_t`, `CUDAGraph()`, or streams!
        snap_cap = self._snapshot_engine_state()
        cur_s = torch.cuda.current_stream(dev)
        s_cap: torch.cuda.Stream | None = None
        g: torch.cuda.CUDAGraph | None = None
        static_in: torch.Tensor | None = None
        cg_out: dict[str, torch.Tensor] | None = None
        cap_ok = False
        try:
            static_in = sample_frame_5d.clone()
            self.step_t.fill_(self.step_idx)
            g = torch.cuda.CUDAGraph()
            s_cap = torch.cuda.Stream(device=dev)
            s_cap.wait_stream(cur_s)
            use_ac = static_in.dtype == torch.bfloat16
            with torch.cuda.stream(s_cap):
                for _ in range(2):
                    if use_ac:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            _ = self._run_tick_body(static_in, None, False)
                    else:
                        _ = self._run_tick_body(static_in, None, False)
            torch.cuda.synchronize(dev)

            t0 = _time.perf_counter()
            with torch.cuda.graph(g, stream=s_cap):
                if use_ac:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        cg_out = self._run_tick_body(static_in, None, False)
                else:
                    cg_out = self._run_tick_body(static_in, None, False)
            torch.cuda.synchronize(dev)
            self.last_capture_ms = (_time.perf_counter() - t0) * 1000.0
            cap_ok = True
        finally:
            if s_cap is not None:
                cur_s.wait_stream(s_cap)
            self._restore_engine_state(snap_cap)

        assert cap_ok and g is not None and static_in is not None and cg_out is not None
        self.last_first_use_capture_total_ms = (_time.perf_counter() - t_first0) * 1000.0
        self._cg_key = self._make_cg_key(sample_frame_5d)
        self._cg = g
        self._cg_frame_in = static_in
        self._cg_out = cg_out
        _bump_stat("cudagraph_captures")

    @torch.inference_mode()
    def step_hflip_hellinger_tta(
        self,
        frame_3d_or_4d: torch.Tensor,       # [3, H, W] or [1, 3, H, W]
        prompt_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Batched `B=2` `[orig, hflip]` streaming tick + 1-kernel Hellinger (`q=0.50`) TTA fusion."""
        with self._step_lock:
            if self._poisoned:
                raise RuntimeError(
                    "FlagshipV3StreamEngine state is poisoned after a failed non-transactional step; "
                    "call engine.reset() (or enable G28B1StreamConfig(transactional_step=True))."
                )
            if not isinstance(frame_3d_or_4d, torch.Tensor):
                raise TypeError(f"Expected Tensor frame, got {type(frame_3d_or_4d)!r}")
            if frame_3d_or_4d.is_complex() or not frame_3d_or_4d.is_floating_point():
                raise TypeError(f"Expected real floating-point frame, got dtype={frame_3d_or_4d.dtype}")
            _check_tensor_storage_bounds(frame_3d_or_4d, "frame")
            if frame_3d_or_4d.ndim == 4:
                if int(frame_3d_or_4d.shape[0]) != 1:
                    raise ValueError(f"step_hflip_hellinger_tta expects single-sample [3,H,W] or [1,3,H,W], got {tuple(frame_3d_or_4d.shape)}")
                f = _materialize_clean(frame_3d_or_4d).squeeze(0)
            elif frame_3d_or_4d.ndim == 3:
                f = _materialize_clean(frame_3d_or_4d)
            else:
                raise ValueError(f"step_hflip_hellinger_tta expects [3,H,W] or [1,3,H,W], got {tuple(frame_3d_or_4d.shape)}")
            if int(f.shape[0]) != 3:
                raise ValueError(f"Expected C=3 RGB frame, got {tuple(f.shape)}")
            H_f, W_f = int(f.shape[-2]), int(f.shape[-1])
            if H_f < 16 or W_f < 16:
                raise ValueError(f"Expected frame spatial H>=16, W>=16, got {(H_f, W_f)}")
            pm_pair = None
            if prompt_mask is not None:
                if not isinstance(prompt_mask, torch.Tensor):
                    raise TypeError(f"Expected Tensor prompt_mask, got {type(prompt_mask)!r}")
                if prompt_mask.is_complex():
                    raise TypeError("Complex prompt_mask is not supported")
                _check_tensor_storage_bounds(prompt_mask, "prompt_mask")
                if prompt_mask.device != f.device:
                    raise ValueError(f"prompt_mask device {prompt_mask.device} != frame device {f.device}")
                p_raw = _materialize_clean(prompt_mask)
                if p_raw.ndim == 4:
                    if int(p_raw.shape[0]) != 1 or int(p_raw.shape[1]) != 1:
                        raise ValueError(f"Expected single-object prompt_mask [H,W]/[1,H,W]/[1,1,H,W], got {tuple(p_raw.shape)}")
                    p = p_raw[0, 0]
                elif p_raw.ndim == 3:
                    if int(p_raw.shape[0]) != 1:
                        raise ValueError(f"Expected single-object prompt_mask [H,W]/[1,H,W], got {tuple(p_raw.shape)}")
                    p = p_raw[0]
                elif p_raw.ndim == 2:
                    p = p_raw
                else:
                    raise ValueError(f"Expected 2D/3D/4D single-object prompt_mask, got {tuple(p_raw.shape)}")
                if tuple(p.shape) != (H_f, W_f):
                    raise ValueError(f"prompt_mask spatial shape {tuple(p.shape)} != frame {(H_f, W_f)}")
                pm_pair = torch.stack([p, torch.flip(p, dims=[-1])], dim=0).unsqueeze(1)  # [2, 1, H, W]
            elif self.step_idx == 0:
                raise ValueError("prompt_mask is required on step 0 (t=0 prompt frame)")
            f_pair = torch.stack([f, torch.flip(f, dims=[-1])], dim=0).unsqueeze(1)  # [2, 1, 3, H, W]

            if bool(self.cfg.transactional_step):
                cur_s = self._sync_stream_before_access(f.device)
                snap_2v = self._snapshot_engine_state()
            else:
                cur_s = None
                snap_2v = None
            step_before = self.step_idx
            try:
                out = self.step(f_pair, pm_pair)
                z_hel, p_hel = fused_hellinger_q05_2view_hflip(out["mask_logits"])
                occ_hel = _fuse_occ_hellinger_q05(out["occ_logits"].view(2), (0.5, 0.5))
                res: dict[str, torch.Tensor] = {
                    "mask_logits": z_hel.view(1, 1, 1, H_f, W_f),
                    "mask_probs": p_hel.view(1, 1, 1, H_f, W_f),
                    "occ_logits": occ_hel,
                }
                if "pred_iou" in out:
                    res["pred_iou"] = out["pred_iou"].float().mean().view(1, 1, 1)
                if "pre_occ_logits" in out:
                    res["pre_occ_logits"] = _fuse_occ_hellinger_q05(out["pre_occ_logits"].view(2), (0.5, 0.5))
                return res
            except BaseException:
                if snap_2v is not None:
                    self._restore_engine_state(snap_2v)
                    self._poisoned = False
                    self._record_stream_after_access(cur_s, f.device)
                elif self.step_idx != step_before:
                    self._poisoned = True
                raise


def _fuse_occ_hellinger_q05(occ_logits_1d: torch.Tensor, weights: Sequence[float]) -> torch.Tensor:
    """Cancellation-free (`sigmoid(z)` / `sigmoid(-z)`) Hellinger `q=0.50` fusion for scalar occlusion logits (`NaN` & `1e38`-safe)."""
    nw = _validate_hellinger_weights(weights)
    z = occ_logits_1d.double().reshape(-1)
    w = torch.tensor(list(nw), device=z.device, dtype=torch.float64)
    p_pos = torch.sigmoid(z)
    p_neg = torch.sigmoid(-z)  # exact `1 - sigmoid(z)` without `1.0 - 1.0 == 0` cancellation at large positive logits!
    a = (w * torch.sqrt(p_pos)).sum().clamp_min(1e-6)
    b = (w * torch.sqrt(p_neg)).sum().clamp_min(1e-6)
    hel = (2.0 * (torch.log(a) - torch.log(b))).float()
    hel = torch.where(torch.isnan(z).any(), torch.full_like(hel, float("nan")), hel)
    return hel.view(1, 1, 1)


class MultiScaleHellingerStreamTTA:
    """4-view (`1024^2 x hflip + 1152^2 x hflip`) `O(1)` streaming Hellinger (`q=0.50`) TTA harness."""

    def __init__(
        self,
        model: nn.Module,
        *,
        res_primary: int = 1024,
        res_aux: int = 1152,
        cfg: G28B1StreamConfig | None = None,
        w_primary: float = 0.25,
        w_aux: float = 0.25,
        keep_input_hw: bool = False,
    ) -> None:
        if int(res_primary) < 16 or int(res_aux) < 16:
            raise ValueError(f"res_primary and res_aux must be >= 16, got ({res_primary}, {res_aux})")
        _validate_hellinger_weights((w_primary, w_primary, w_aux, w_aux))
        self._tta_lock = threading.RLock()
        self.res_primary = int(res_primary)
        self.res_aux = int(res_aux)
        self.w_primary = float(w_primary)
        self.w_aux = float(w_aux)
        self.keep_input_hw = bool(keep_input_hw)
        self._poisoned: bool = False
        self.stream_primary = FlagshipV3StreamEngine(model, cfg)
        self.stream_aux = FlagshipV3StreamEngine(model, cfg)

    def reset(self) -> None:
        with self._tta_lock:
            self.stream_primary.reset()
            self.stream_aux.reset()
            self._poisoned = False

    @torch.inference_mode()
    def step(self, frame: torch.Tensor, prompt_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Run `B=2` `[orig, hflip]` at `res_primary` + `B=2` at `res_aux` + 1-kernel Hellinger `q=0.50` TTA."""
        with self._tta_lock:
            if (
                self._poisoned
                or self.stream_primary._poisoned
                or self.stream_aux._poisoned
                or self.stream_primary.step_idx != self.stream_aux.step_idx
            ):
                self._poisoned = True
                raise RuntimeError(
                    "MultiScaleHellingerStreamTTA state is poisoned or desynchronized after a failed non-transactional step; "
                    "call tta.reset() (or enable G28B1StreamConfig(transactional_step=True))."
                )
            if self.stream_primary.model.training or self.stream_aux.model.training:
                raise RuntimeError("MultiScaleHellingerStreamTTA.step requires model.eval() (model.training is True)")
            _validate_supported_streaming_model(self.stream_primary.model)
            if not isinstance(frame, torch.Tensor):
                raise TypeError(f"Expected Tensor frame, got {type(frame)!r}")
            if frame.is_complex() or not frame.is_floating_point():
                raise TypeError(f"Expected real floating-point frame, got dtype={frame.dtype}")
            _check_tensor_storage_bounds(frame, "frame")
            if frame.ndim == 4:
                if int(frame.shape[0]) != 1:
                    raise ValueError(
                        f"MultiScaleHellingerStreamTTA.step expects single-sample [3,H,W] or [1,3,H,W], got {tuple(frame.shape)}"
                    )
                f = _materialize_clean(frame).squeeze(0)
            elif frame.ndim == 3:
                f = _materialize_clean(frame)
            else:
                raise ValueError(f"Expected [3,H,W] or [1,3,H,W] frame, got {tuple(frame.shape)}")
            if int(f.shape[0]) != 3:
                raise ValueError(f"Expected C=3 RGB frame, got {tuple(f.shape)}")
            H_in, W_in = int(f.shape[-2]), int(f.shape[-1])
            if H_in < 1 or W_in < 1:
                raise ValueError(f"Expected positive spatial dims (H>=1, W>=1), got {(H_in, W_in)}")
            is_step0 = self.stream_primary.step_idx == 0
            if not is_step0:
                sig0 = self.stream_primary._session_input_sig
                if sig0 is not None and (sig0[4] != f.device or sig0[5] != f.dtype):
                    raise ValueError(
                        f"MultiScaleHellingerStreamTTA frame (device, dtype) changed mid-clip from {(sig0[4], sig0[5])} "
                        f"to {(f.device, f.dtype)}; call tta.reset() first."
                    )

            r0, r1 = self.res_primary, self.res_aux
            pm0_pair = pm1_pair = None
            if prompt_mask is not None:
                if not isinstance(prompt_mask, torch.Tensor):
                    raise TypeError(f"Expected Tensor prompt_mask, got {type(prompt_mask)!r}")
                if prompt_mask.is_complex():
                    raise TypeError("Complex prompt_mask is not supported")
                _check_tensor_storage_bounds(prompt_mask, "prompt_mask")
                if prompt_mask.device != f.device:
                    raise ValueError(f"prompt_mask device {prompt_mask.device} != frame device {f.device}")
                p_raw = _materialize_clean(prompt_mask)
                if p_raw.ndim == 4:
                    if int(p_raw.shape[0]) != 1 or int(p_raw.shape[1]) != 1:
                        raise ValueError(
                            f"Expected single-object prompt_mask [H,W]/[1,H,W]/[1,1,H,W], got {tuple(p_raw.shape)}"
                        )
                    pm2 = p_raw[0, 0]
                elif p_raw.ndim == 3:
                    if int(p_raw.shape[0]) != 1:
                        raise ValueError(f"Expected single-object prompt_mask [H,W]/[1,H,W], got {tuple(p_raw.shape)}")
                    pm2 = p_raw[0]
                elif p_raw.ndim == 2:
                    pm2 = p_raw
                else:
                    raise ValueError(f"Expected 2D/3D/4D single-object prompt_mask, got {tuple(p_raw.shape)}")
                if int(pm2.shape[-2]) < 1 or int(pm2.shape[-1]) < 1:
                    raise ValueError(f"Expected non-empty prompt_mask, got {tuple(prompt_mask.shape)}")
                pm = pm2.view(1, 1, int(pm2.shape[-2]), int(pm2.shape[-1])).float()
                pm0 = (
                    pm.squeeze(0).squeeze(0)
                    if pm.shape[-2:] == (r0, r0)
                    else F.interpolate(pm, size=(r0, r0), mode="nearest").squeeze(0).squeeze(0)
                )
                pm1 = (
                    pm.squeeze(0).squeeze(0)
                    if pm.shape[-2:] == (r1, r1)
                    else F.interpolate(pm, size=(r1, r1), mode="nearest").squeeze(0).squeeze(0)
                )
                pm0_pair = torch.stack([pm0, torch.flip(pm0, dims=[-1])], dim=0).unsqueeze(1).to(dtype=f.dtype)
                pm1_pair = torch.stack([pm1, torch.flip(pm1, dims=[-1])], dim=0).unsqueeze(1).to(dtype=f.dtype)
            elif is_step0:
                raise ValueError("prompt_mask is required on step 0 (t=0 prompt frame)")

            nw4 = _validate_hellinger_weights((self.w_primary, self.w_primary, self.w_aux, self.w_aux))
            f0 = (
                f
                if (H_in == r0 and W_in == r0)
                else F.interpolate(f.unsqueeze(0), size=(r0, r0), mode="bilinear", align_corners=False).squeeze(0)
            )
            f1 = (
                f
                if (H_in == r1 and W_in == r1)
                else F.interpolate(f.unsqueeze(0), size=(r1, r1), mode="bilinear", align_corners=False).squeeze(0)
            )
            f0_pair = torch.stack([f0, torch.flip(f0, dims=[-1])], dim=0).unsqueeze(1)
            f1_pair = torch.stack([f1, torch.flip(f1, dims=[-1])], dim=0).unsqueeze(1)

            transactional = bool(self.stream_primary.cfg.transactional_step or self.stream_aux.cfg.transactional_step)
            if transactional:
                cur_s0 = self.stream_primary._sync_stream_before_access(f.device)
                cur_s1 = self.stream_aux._sync_stream_before_access(f.device)
                snap_primary = self.stream_primary._snapshot_engine_state()
                snap_aux = self.stream_aux._snapshot_engine_state()
            else:
                cur_s0 = cur_s1 = None
                snap_primary = snap_aux = None
            step_before = self.stream_primary.step_idx
            try:
                out0 = self.stream_primary.step(f0_pair, pm0_pair)
                out1 = self.stream_aux.step(f1_pair, pm1_pair)
                z_hel, p_hel = fused_hellinger_q05_4view_tta(
                    out0["mask_logits"], out1["mask_logits"], w_s0=self.w_primary, w_s1=self.w_aux
                )

                occ4 = torch.cat([out0["occ_logits"].float().view(2), out1["occ_logits"].float().view(2)], dim=0)
                occ_hel = _fuse_occ_hellinger_q05(occ4, nw4)

                out_h, out_w = r0, r0
                if self.keep_input_hw and (H_in != r0 or W_in != r0):
                    z_hel = F.interpolate(z_hel.view(1, 1, r0, r0), size=(H_in, W_in), mode="bilinear", align_corners=False)
                    p_hel = torch.sigmoid(z_hel)
                    out_h, out_w = H_in, W_in

                res_d: dict[str, torch.Tensor] = {
                    "mask_logits": z_hel.view(1, 1, 1, out_h, out_w),
                    "mask_probs": p_hel.view(1, 1, 1, out_h, out_w),
                    "occ_logits": occ_hel,
                }
                if "pred_iou" in out0 and "pred_iou" in out1:
                    w4 = torch.tensor(list(nw4), device=f.device, dtype=torch.float64)
                    pi4 = torch.cat([out0["pred_iou"].double().view(2), out1["pred_iou"].double().view(2)], dim=0)
                    res_d["pred_iou"] = (w4 * pi4).sum().float().view(1, 1, 1)
                if "pre_occ_logits" in out0 and "pre_occ_logits" in out1:
                    po4 = torch.cat([out0["pre_occ_logits"].float().view(2), out1["pre_occ_logits"].float().view(2)], dim=0)
                    res_d["pre_occ_logits"] = _fuse_occ_hellinger_q05(po4, nw4)
                return res_d
            except BaseException:
                if snap_primary is not None and snap_aux is not None:
                    self.stream_primary._restore_engine_state(snap_primary)
                    self.stream_aux._restore_engine_state(snap_aux)
                    self.stream_primary._poisoned = False
                    self.stream_aux._poisoned = False
                    self._poisoned = False
                    self.stream_primary._record_stream_after_access(cur_s0, f.device)
                    self.stream_aux._record_stream_after_access(cur_s1, f.device)
                elif (
                    self.stream_primary._poisoned
                    or self.stream_aux._poisoned
                    or self.stream_primary.step_idx != step_before
                    or self.stream_aux.step_idx != step_before
                ):
                    self._poisoned = True
                    self.stream_primary._poisoned = True
                    self.stream_aux._poisoned = True
                raise


# =============================================================================
# 5. Reversible Refcounted Lifecycle (`install_g28b1` / `uninstall_g28b1` / `G28B1Handle`)
# =============================================================================

_PREV_STASH_ATTR = f"__{NS}_prev_slots__"
_AUX_SLOT_KINDS = frozenset({"clean_getstate", "clean_replicate_dp", "create_streamer_helper"})


def _unwrap_model(m: nn.Module) -> nn.Module:
    cur: Any = m
    seen: set[int] = set()
    while id(cur) not in seen:
        seen.add(id(cur))
        nxt = getattr(cur, "_orig_mod", None)
        if isinstance(nxt, nn.Module):
            cur = nxt
            continue
        if isinstance(cur, (nn.parallel.DistributedDataParallel, nn.DataParallel)) and isinstance(cur.module, nn.Module):
            cur = cur.module
            continue
        break
    return cur


def _walk_unique_modules(root: nn.Module) -> list[nn.Module]:
    out: list[nn.Module] = []
    seen: set[int] = set()

    def _visit(mod: nn.Module) -> None:
        u = _unwrap_model(mod)
        uid = id(u)
        if uid in seen:
            return
        seen.add(uid)
        out.append(u)
        for ch in u.children():
            _visit(ch)

    _visit(root)
    return out


class _G28Bound:
    __slots__ = ("__func__", "__self__", "_g28_slot_key", "_g28_active")

    def __init__(self, fn: Any, obj: Any, slot_key: tuple[int, str], active_box: list[bool]) -> None:
        self.__func__ = fn
        self.__self__ = obj
        self._g28_slot_key = slot_key
        self._g28_active = active_box

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.__func__(self.__self__, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__func__, name)


@dataclass
class _MethodSlot:
    mod_ref: weakref.ReferenceType[nn.Module]
    slot_key: tuple[int, str]
    active_box: list[bool]
    wrapper_fn: Any
    kind: str


@dataclass
class _ModelPatchState:
    gen_id: int
    refs: int
    opts: tuple[Any, ...]
    slots: list[_MethodSlot]
    mxfp8_bank: _StaticMXFP8WeightBank | None
    finalizer: weakref.finalize | None
    report: dict[str, Any]


_MODEL_STATES: weakref.WeakKeyDictionary[nn.Module, _ModelPatchState] = weakref.WeakKeyDictionary()
_GEN_SEQ: list[int] = [0]
_INSTALLING_RAW_IDS: set[int] = set()


def _has_module_hooks(mod: nn.Module) -> bool:
    return bool(
        mod._forward_hooks
        or mod._forward_pre_hooks
        or getattr(nn.modules.module, "_global_forward_hooks", None)
        or getattr(nn.modules.module, "_global_forward_pre_hooks", None)
    )


_BUILTIN_ROOT_HOOK_NAMES = frozenset({"vis_pre_model_output_hook"})


def _model_has_any_hooks(model: nn.Module) -> bool:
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


def _resolve_prev(
    mod: nn.Module,
    slot_key: tuple[int, str],
    fallback_entry: tuple[bool, Any] | None = None,
) -> Any:
    st_map = mod.__dict__.get(_PREV_STASH_ATTR)
    if isinstance(st_map, dict) and slot_key in st_map:
        had_dict, raw_prev = st_map[slot_key]
        if had_dict:
            if isinstance(raw_prev, types.MethodType) and raw_prev.__self__ is not mod:
                return types.MethodType(raw_prev.__func__, mod)
            return raw_prev
    elif fallback_entry is not None and fallback_entry[0]:
        raw_prev = fallback_entry[1]
        if isinstance(raw_prev, types.MethodType) and raw_prev.__self__ is not mod:
            return types.MethodType(raw_prev.__func__, mod)
        return raw_prev
    method_name = slot_key[1]
    for cls in type(mod).__mro__:
        if method_name in cls.__dict__:
            return cls.__dict__[method_name].__get__(mod, type(mod))
    raise AttributeError(f"{type(mod).__name__} has no previous method {method_name!r}")


def _make_clean_getstate(
    mod_ref: weakref.ReferenceType[nn.Module],
    active_box: list[bool],
    slot_key: tuple[int, str],
    fallback_entry: tuple[bool, Any] | None = None,
) -> Any:
    def _clean_getstate(self: nn.Module) -> Any:
        if not active_box[0] or self is not mod_ref():
            return _resolve_prev(self, slot_key, fallback_entry)()
        st_map = self.__dict__.get(_PREV_STASH_ATTR)
        base_fn = None
        if isinstance(st_map, dict) and slot_key in st_map:
            had_d, raw_p = st_map[slot_key]
            if had_d and callable(raw_p):
                base_fn = raw_p
        if base_fn is None:
            for cls in type(self).__mro__:
                if "__getstate__" in cls.__dict__:
                    base_fn = cls.__dict__["__getstate__"].__get__(self, type(self))
                    break
        raw_state = base_fn() if base_fn is not None else dict(self.__dict__)
        target = dict(raw_state) if isinstance(raw_state, dict) else None
        if target is None or not isinstance(st_map, dict):
            return raw_state
        target.pop(_PREV_STASH_ATTR, None)
        by_method: dict[str, list[tuple[int, bool, Any]]] = {}
        for (gid, mname), (hd, rp) in st_map.items():
            by_method.setdefault(mname, []).append((gid, hd, rp))
        for mname, entries in by_method.items():
            # Only peel back `_G28Bound` slots; preserve any foreign post-install `mod.forward = foreign_fn`!
            if not isinstance(target.get(mname), _G28Bound):
                continue
            _, oldest_had, oldest_raw = min(entries, key=lambda t: t[0])
            if oldest_had:
                target[mname] = oldest_raw
            else:
                target.pop(mname, None)
        return target

    return _clean_getstate


def _make_clean_replicate_dp(
    mod_ref: weakref.ReferenceType[nn.Module],
    active_box: list[bool],
    slot_key: tuple[int, str],
    fallback_entry: tuple[bool, Any] | None = None,
) -> Any:
    def _clean_replicate(self: nn.Module, *args: Any, **kwargs: Any) -> nn.Module:
        prev = _resolve_prev(self, slot_key, fallback_entry)
        rep = prev(*args, **kwargs)
        if not active_box[0] or self is not mod_ref():
            return rep
        st_map = rep.__dict__.pop(_PREV_STASH_ATTR, None)
        if isinstance(st_map, dict):
            by_method: dict[str, list[tuple[int, bool, Any]]] = {}
            for (gid, mname), (hd, rp) in st_map.items():
                by_method.setdefault(mname, []).append((gid, hd, rp))
            for mname, entries in by_method.items():
                cur_rep_val = rep.__dict__.get(mname)
                if not isinstance(cur_rep_val, _G28Bound):
                    if isinstance(cur_rep_val, types.MethodType) and cur_rep_val.__self__ is self:
                        rep.__dict__[mname] = types.MethodType(cur_rep_val.__func__, rep)
                    continue
                _, oldest_had, oldest_raw = min(entries, key=lambda t: t[0])
                if oldest_had:
                    if isinstance(oldest_raw, types.MethodType) and oldest_raw.__self__ is self:
                        rep.__dict__[mname] = types.MethodType(oldest_raw.__func__, rep)
                    elif isinstance(oldest_raw, _G28Bound) and oldest_raw.__self__ is self:
                        rep.__dict__[mname] = _G28Bound(oldest_raw.__func__, rep, oldest_raw._g28_slot_key, oldest_raw._g28_active)
                    else:
                        rep.__dict__[mname] = oldest_raw
                else:
                    rep.__dict__.pop(mname, None)
        return rep

    return _clean_replicate


def _rollback_slots(slots: list[_MethodSlot]) -> tuple[int, int]:
    restored = 0
    buried = 0
    for sl in reversed(slots):
        sl.active_box[0] = False
        mod = sl.mod_ref()
        if mod is None:
            continue
        method_name = sl.slot_key[1]
        st_map = mod.__dict__.get(_PREV_STASH_ATTR)
        cur = mod.__dict__.get(method_name)
        is_top = (isinstance(cur, (types.MethodType, _G28Bound)) and getattr(cur, "__func__", None) is sl.wrapper_fn) or (cur is sl.wrapper_fn)
        if is_top:
            if isinstance(st_map, dict) and sl.slot_key in st_map:
                had_d, raw_p = st_map.pop(sl.slot_key)
                if had_d:
                    mod.__dict__[method_name] = raw_p
                else:
                    mod.__dict__.pop(method_name, None)
                if not st_map:
                    mod.__dict__.pop(_PREV_STASH_ATTR, None)
            else:
                mod.__dict__.pop(method_name, None)
            if sl.kind not in _AUX_SLOT_KINDS:
                restored += 1
        else:
            spliced = False
            if isinstance(st_map, dict) and sl.slot_key in st_map:
                my_entry = st_map[sl.slot_key]
                upper_key = None
                for k_cand, (_, rp_cand) in list(st_map.items()):
                    if k_cand == sl.slot_key or k_cand[1] != method_name:
                        continue
                    cand_fn = getattr(rp_cand, "__func__", rp_cand)
                    if cand_fn is sl.wrapper_fn:
                        upper_key = k_cand
                        break
                if upper_key is not None:
                    st_map[upper_key] = my_entry
                    st_map.pop(sl.slot_key, None)
                    spliced = True
                    if not st_map:
                        mod.__dict__.pop(_PREV_STASH_ATTR, None)
                    if sl.kind not in _AUX_SLOT_KINDS:
                        restored += 1
                else:
                    # A foreign wrapper or direct user assignment overwrote `mod.__dict__[method_name]`!
                    # Leave `mod.__dict__[method_name]` untouched, pop our dead stash entry (`fallback_entry`
                    # still serves any deactivated closure call), and clean `_PREV_STASH_ATTR` when empty!
                    st_map.pop(sl.slot_key, None)
                    if not st_map:
                        mod.__dict__.pop(_PREV_STASH_ATTR, None)
            if not spliced and sl.kind not in _AUX_SLOT_KINDS:
                buried += 1
    return restored, buried


def _finalize_model_on_gc(slots: list[_MethodSlot]) -> None:
    with _LOCK:
        _rollback_slots(slots)


def _install_slot(
    slots: list[_MethodSlot],
    gen_id: int,
    mod: nn.Module,
    method_name: str,
    make_fn: Any,
    kind: str,
) -> None:
    prev_len = len(slots)
    st_map = mod.__dict__.get(_PREV_STASH_ATTR)
    if not isinstance(st_map, dict):
        st_map = {}
        mod.__dict__[_PREV_STASH_ATTR] = st_map
    slot_key = (int(gen_id), method_name)
    added_key = False
    try:
        if kind not in _AUX_SLOT_KINDS or kind == "create_streamer_helper":
            if (gen_id, "__getstate__") not in st_map:
                _install_slot(slots, gen_id, mod, "__getstate__", _make_clean_getstate, "clean_getstate")
                st_map = mod.__dict__.get(_PREV_STASH_ATTR)
            if (gen_id, "_replicate_for_data_parallel") not in st_map:
                _install_slot(slots, gen_id, mod, "_replicate_for_data_parallel", _make_clean_replicate_dp, "clean_replicate_dp")
                st_map = mod.__dict__.get(_PREV_STASH_ATTR)
        assert isinstance(st_map, dict)
        mod_ref = weakref.ref(mod)
        had_d = method_name in mod.__dict__
        raw_p = mod.__dict__.get(method_name)
        fallback_entry = (had_d, raw_p)
        st_map[slot_key] = fallback_entry
        added_key = True
        active_box: list[bool] = [True]
        fn = make_fn(mod_ref, active_box, slot_key, fallback_entry)
        bound = _G28Bound(fn, mod, slot_key, active_box)
        setattr(mod, method_name, bound)
        slots.append(_MethodSlot(mod_ref, slot_key, active_box, fn, kind))
    except BaseException:
        cur_map = mod.__dict__.get(_PREV_STASH_ATTR)
        if added_key and isinstance(cur_map, dict):
            cur_map.pop(slot_key, None)
            if not cur_map:
                mod.__dict__.pop(_PREV_STASH_ATTR, None)
        if len(slots) > prev_len:
            aux_added = slots[prev_len:]
            del slots[prev_len:]
            _rollback_slots(aux_added)
        cur_map2 = mod.__dict__.get(_PREV_STASH_ATTR)
        if isinstance(cur_map2, dict) and not cur_map2:
            mod.__dict__.pop(_PREV_STASH_ATTR, None)
        raise


def _make_gmoe_infer_forward(
    mxfp8_bank: _StaticMXFP8WeightBank | None,
) -> Any:
    def _factory(
        mod_ref: weakref.ReferenceType[nn.Module],
        active_box: list[bool],
        slot_key: tuple[int, str],
        fallback_entry: tuple[bool, Any] | None = None,
    ) -> Any:
        def _g28_gmoe_forward(self: VideoGroupedMoE, x: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            if (
                (not active_box[0])
                or (self is not mod_ref())
                or self.training
                or torch.is_grad_enabled()
                or bool(args)
                or any(k not in ("return_aux", "aux_z_loss") for k in kwargs)
                or bool(kwargs.get("return_aux", False))
                or kwargs.get("aux_z_loss") is not None
                or (not isinstance(x, torch.Tensor))
                or x.ndim == 0
                or int(x.shape[-1]) != int(self.d_model)
                or (not x.is_cuda)
                or x.is_complex()
                or x.dtype != torch.bfloat16
                or getattr(self, "_nvfp4_enabled", False)
                or _has_module_hooks(self)
                or _has_module_hooks(self.proj)
                or _has_module_hooks(self.merge)
                or _has_module_hooks(self.shared)
                or _has_module_hooks(self.experts)
                or (not _is_pristine_gmoe_forward(type(self).forward))
            ):
                return _resolve_prev(self, slot_key, fallback_entry)(x, *args, **kwargs)

            _check_tensor_storage_bounds(x, "gmoe.x")
            orig_shape = x.shape
            x2 = _materialize_clean(x).reshape(-1, self.d_model)
            t = int(x2.shape[0])
            if t == 0:
                return _resolve_prev(self, slot_key, fallback_entry)(x, *args, **kwargs)

            z_pre = (
                mxfp8_bank.linear(x2, self.proj.weight, self.proj.bias, module=self.proj)
                if (mxfp8_bank is not None and self.proj.bias is None and (not _has_module_hooks(self.proj)))
                else self.proj(x2)
            )
            z, logits = self._router_logits(z_pre)

            # Skip dead `compute_lse` / `router_z_loss` in inference!
            if self._can_use_fused_router(logits):
                r_kw: dict[str, Any] = {
                    "bias": self.route_bias,
                    "norm_topk": self.norm_topk,
                    "aux_coef_base": 0.0,
                    "recalibrate_aux": self.recalibrate_aux,
                    "with_stats": False,
                    "compute_sort": True,
                }
                if _ROUTER_ACCEPTS_SCORE:
                    r_kw["score"] = self.score
                if _ROUTER_ACCEPTS_COMPUTE_LSE:
                    r_kw["compute_lse"] = False
                r_out = fused_grouped_topk_route(logits, self.top_k, **r_kw)
                flat_idx = r_out["flat_idx"]
                gate = r_out["gate"]
                route_meta: dict[str, Any] | None = dict(r_out)
                if _INTERNAL_FRESH_ROUTE_TOKEN is not None and not torch.compiler.is_compiling():
                    route_meta["_internal_fresh_route_token"] = (
                        _INTERNAL_FRESH_ROUTE_TOKEN,
                        flat_idx,
                        r_out["sorted_tok"],
                        r_out["sorted_slot"],
                        r_out["inv"],
                        r_out["offs"],
                        int(self.groups * self.experts_per_group),
                    )
            else:
                flat_idx, gate, _ = grouped_topk_route(
                    logits, self.top_k, bias=self.route_bias, score=self.score, norm_topk=self.norm_topk
                )
                route_meta = None

            stab_v2 = bool(getattr(self, "stabilize_v2", False))
            scale_g = float(getattr(self, "scale_g", 1.0))
            softcap_c = float(getattr(self, "yg_softcap_c", 0.0))
            gate_eff = gate * self.routed_scale if self.routed_scale != 1.0 else gate
            z_exp = z * (1.0 / scale_g) if (stab_v2 and scale_g != 1.0) else z
            yg = self.experts(z_exp.view(t * self.groups, self.d_g), flat_idx, gate_eff, route=route_meta)

            if stab_v2 and softcap_c > 0.0:
                inv_c2 = 1.0 / (softcap_c * softcap_c)
                _check_tensor_storage_bounds(yg, "gmoe.yg")
                if (
                    _HAS_TRITON
                    and yg.is_cuda
                    and yg.dtype == torch.bfloat16
                    and yg.is_contiguous()
                    and self.d_g in (64, 128, 256, 512, 1024)
                    and (t * self.groups) <= ((1 << 31) - 1)
                ):
                    nw = 4 if self.d_g <= 512 else 8
                    with torch.cuda.device(x2.device):
                        _launch_g28(
                            _g28_yg_softcap_inplace_kernel,
                            "_g28_yg_softcap_inplace_kernel",
                            (t * self.groups,),
                            yg,
                            float(inv_c2),
                            BLOCK_D=int(self.d_g),
                            num_warps=nw,
                        )
                    yg = yg.view(t, self.d_model)
                else:
                    yg_g = yg.view(t, self.groups, self.d_g)
                    yg = (yg_g * torch.rsqrt(1.0 + yg_g.float().pow(2).mean(dim=-1, keepdim=True) * inv_c2).to(yg.dtype)).view(t, self.d_model)
            else:
                yg = yg.view(t, self.d_model)

            # Shared SwiGLUMLP (`fc1` -> fused 1-kernel SwiGLU -> `fc2`) + exact BF16 `merge(yg) + sh_out`!
            sh = self.shared
            sh_nvfp4 = bool(getattr(sh, "_nvfp4_enabled", False) and getattr(sh, "_nvfp4_active", False))
            if (
                isinstance(sh, SwiGLUMLP)
                and _is_pristine_swiglu_forward(type(sh).forward)
                and ("forward" not in sh.__dict__)
                and (not sh_nvfp4)
                and (not _has_module_hooks(sh.fc1))
                and (not _has_module_hooks(sh.fc2))
                and sh.fc1.bias is None
                and sh.fc2.bias is None
                and _HAS_TRITON
                and x2.dtype == torch.bfloat16
            ):
                gu = mxfp8_bank.linear(x2, sh.fc1.weight, None, module=sh.fc1) if mxfp8_bank is not None else sh.fc1(x2)
                _check_tensor_storage_bounds(gu, "gmoe.shared.gu")
                f_dim = int(sh.fc2.in_features)
                BLOCK_F = 256
                grid_f = triton.cdiv(f_dim, BLOCK_F)
                if gu.is_cuda and gu.dtype == torch.bfloat16 and grid_f <= 65535 and t <= ((1 << 31) - 1):
                    gu_c = _materialize_clean(gu)
                    if not gu_c.is_contiguous():
                        gu_c = gu_c.contiguous()
                    h_sh = torch.empty((t, f_dim), device=x2.device, dtype=torch.bfloat16)
                    with torch.cuda.device(x2.device):
                        _launch_g28(
                            _g28_swiglu_fwd_kernel,
                            "_g28_swiglu_fwd_kernel",
                            (t, grid_f),
                            gu_c,
                            h_sh,
                            t,
                            f_dim,
                            BLOCK_F=BLOCK_F,
                            num_warps=4,
                        )
                else:
                    g_s, u_s = gu.chunk(2, dim=-1)
                    h_sh = (F.silu(g_s.float()) * u_s.float()).to(x2.dtype)
                sh_out = mxfp8_bank.linear(h_sh, sh.fc2.weight, None, module=sh.fc2) if mxfp8_bank is not None else sh.fc2(h_sh)
            else:
                sh_out = sh(x2)

            # Exact `merge(yg) + sh_out` rounding (`layers.py:1003-1004` — 0-ULP bitwise BF16 parity!)
            y_m = (
                mxfp8_bank.linear(yg, self.merge.weight, None, module=self.merge)
                if (mxfp8_bank is not None and self.merge.bias is None and (not _has_module_hooks(self.merge)))
                else self.merge(yg)
            )
            out = y_m + sh_out

            if "last_aux_loss" in self.__dict__:
                self.last_aux_loss = None
            if "last_z_loss" in self.__dict__:
                self.last_z_loss = None

            _bump_stat("gmoe_infer_fast")
            return out.view(orig_shape)

        return _g28_gmoe_forward

    return _factory


def _make_create_streamer_method(default_cfg: G28B1StreamConfig) -> Any:
    def _factory(
        mod_ref: weakref.ReferenceType[nn.Module],
        active_box: list[bool],
        slot_key: tuple[int, str],
        fallback_entry: tuple[bool, Any] | None = None,
    ) -> Any:
        def _create_streamer(self: nn.Module, cfg: G28B1StreamConfig | None = None) -> FlagshipV3StreamEngine:
            if not active_box[0] or self is not mod_ref():
                return _resolve_prev(self, slot_key, fallback_entry)(cfg)
            return FlagshipV3StreamEngine(self, copy.deepcopy(cfg) if cfg is not None else copy.deepcopy(default_cfg))

        return _create_streamer

    return _factory


class G28B1Handle:
    """Reversible, refcounted, generation-guarded, deepcopy-safe handle returned by `install_g28b1`."""

    def __init__(
        self,
        model: nn.Module,
        report: dict[str, Any],
        gen_id: int,
        default_cfg: G28B1StreamConfig | None = None,
    ) -> None:
        self._model_ref = weakref.ref(_unwrap_model(model))
        self.report = copy.deepcopy(report)
        self._gen_id = int(gen_id)
        self._default_cfg = copy.deepcopy(default_cfg) if default_cfg is not None else G28B1StreamConfig()
        self._released: list[bool] = [False]

    def __copy__(self) -> "G28B1Handle":
        out = G28B1Handle.__new__(G28B1Handle)
        out._model_ref = self._model_ref
        out.report = copy.deepcopy(self.report)
        out._gen_id = self._gen_id
        out._default_cfg = copy.deepcopy(self._default_cfg)
        out._released = [True]
        return out

    def __deepcopy__(self, memo: dict[int, Any]) -> "G28B1Handle":
        out = self.__copy__()
        memo[id(self)] = out
        return out

    def create_streamer(self, cfg: G28B1StreamConfig | None = None) -> FlagshipV3StreamEngine:
        m = self._model_ref()
        if m is None:
            raise RuntimeError("Target model was garbage-collected")
        eff_cfg = copy.deepcopy(cfg) if cfg is not None else copy.deepcopy(self._default_cfg)
        return FlagshipV3StreamEngine(m, eff_cfg)

    def create_multiscale_tta(
        self,
        *,
        res_primary: int = 1024,
        res_aux: int = 1152,
        cfg: G28B1StreamConfig | None = None,
        w_primary: float = 0.25,
        w_aux: float = 0.25,
        keep_input_hw: bool = False,
    ) -> MultiScaleHellingerStreamTTA:
        m = self._model_ref()
        if m is None:
            raise RuntimeError("Target model was garbage-collected")
        eff_cfg = copy.deepcopy(cfg) if cfg is not None else copy.deepcopy(self._default_cfg)
        return MultiScaleHellingerStreamTTA(
            m,
            res_primary=res_primary,
            res_aux=res_aux,
            cfg=eff_cfg,
            w_primary=w_primary,
            w_aux=w_aux,
            keep_input_hw=keep_input_hw,
        )

    def uninstall(self) -> dict[str, Any]:
        with _LOCK:
            if self._released[0]:
                return {"already_released": True, "refs": self._current_refs()}
            self._released[0] = True
            m = self._model_ref()
            if m is None:
                return {"model_collected": True, "refs": 0}
            st = _MODEL_STATES.get(m)
            if st is None or st.gen_id != self._gen_id:
                return {"stale_handle": True, "refs": int(st.refs) if st is not None else 0}
            return _release_one_locked(m)

    def _current_refs(self) -> int:
        m = self._model_ref()
        if m is None:
            return 0
        st = _MODEL_STATES.get(m)
        return int(st.refs) if (st is not None and st.gen_id == self._gen_id) else 0

    def __enter__(self) -> "G28B1Handle":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.uninstall()


def _release_one_locked(raw: nn.Module) -> dict[str, Any]:
    st = _MODEL_STATES.get(raw)
    if st is None:
        return {"uninstalled": 0, "refs": 0}
    st.refs -= 1
    if st.refs > 0:
        return {"uninstalled": 0, "refs": st.refs}
    try:
        if st.finalizer is not None:
            st.finalizer.detach()
        restored, buried = _rollback_slots(st.slots)
    finally:
        _MODEL_STATES.pop(raw, None)
    return {"uninstalled": restored, "buried": buried, "refs": 0}


def patch_surface_fingerprint(model: nn.Module) -> dict[str, dict[str, Any]]:
    """Capture instance `__dict__` surface of every unique submodule to prove zero leaked attrs after `uninstall`."""
    out: dict[str, dict[str, Any]] = {}
    raw = _unwrap_model(model)
    for name, mod in raw.named_modules():
        u = _unwrap_model(mod)
        non_std = {
            k: type(v).__name__
            for k, v in u.__dict__.items()
            if not k.startswith("_parameters")
            and not k.startswith("_buffers")
            and not k.startswith("_modules")
            and not k.startswith("_backward_hooks")
            and not k.startswith("_forward_hooks")
            and not k.startswith("_forward_pre_hooks")
            and not k.startswith("_state_dict_hooks")
            and not k.startswith("_load_state_dict")
        }
        out[name or "<root>"] = {
            "cls": type(u).__name__,
            "has_prev_stash": _PREV_STASH_ATTR in u.__dict__,
            "has_inst_forward": "forward" in u.__dict__,
            "has_create_streamer": "create_g28b1_streamer" in u.__dict__,
            "dict_keys": sorted(non_std.keys()),
        }
    return out


def install_g28b1(
    model: nn.Module,
    *,
    patch_gmoe_infer: bool = True,
    enable_static_mxfp8: bool = False,
    mxfp8_min_m: int = 8192,
    k_mem: int = 16,
    use_cudagraph: bool = True,
    hyena_bf16_ring: bool = True,
) -> G28B1Handle:
    """Install reversible Wave `G28-B1` inference fastpaths & `create_g28b1_streamer` helper onto `model`."""
    if not isinstance(model, nn.Module):
        raise TypeError(f"Expected nn.Module, got {type(model)!r}")
    def_cfg = G28B1StreamConfig(
        k_mem=k_mem,
        use_cudagraph=use_cudagraph,
        hyena_bf16_ring=hyena_bf16_ring,
        enable_static_mxfp8=enable_static_mxfp8,
        mxfp8_min_m=mxfp8_min_m,
    )
    raw = _unwrap_model(model)
    opts = (
        bool(patch_gmoe_infer),
        bool(enable_static_mxfp8),
        int(mxfp8_min_m),
        int(k_mem),
        bool(use_cudagraph),
        bool(hyena_bf16_ring),
    )

    with _LOCK:
        raw_id = id(raw)
        if raw_id in _INSTALLING_RAW_IDS:
            raise RuntimeError("Reentrant install_g28b1 on the same model is not allowed")
        existing = _MODEL_STATES.get(raw)
        if existing is not None:
            if existing.opts != opts:
                raise ValueError(f"install_g28b1 options mismatch on already-patched model: {opts} != {existing.opts}")
            for sl in existing.slots:
                if sl.kind in _AUX_SLOT_KINDS:
                    continue
                m_sl = sl.mod_ref()
                if m_sl is None:
                    continue
                cur_sl = m_sl.__dict__.get(sl.slot_key[1])
                if not isinstance(cur_sl, _G28Bound):
                    raise RuntimeError(
                        f"Cannot increment install_g28b1 refcount while {type(m_sl).__name__}.{sl.slot_key[1]} "
                        f"is overwritten by a foreign callable"
                    )
            existing.refs += 1
            rep_ex = {**existing.report, "refs": existing.refs}
            return G28B1Handle(raw, rep_ex, existing.gen_id, def_cfg)

        _GEN_SEQ[0] += 1
        gen_id = _GEN_SEQ[0]
        slots: list[_MethodSlot] = []
        mxfp8_bank = _StaticMXFP8WeightBank(min_m=mxfp8_min_m) if enable_static_mxfp8 else None
        gmoe_patched = 0
        skipped_foreign = 0
        fin: weakref.finalize | None = None
        _INSTALLING_RAW_IDS.add(raw_id)
        try:
            if patch_gmoe_infer:
                gmoe_factory = _make_gmoe_infer_forward(mxfp8_bank)
                for mod in _walk_unique_modules(raw):
                    if isinstance(mod, VideoGroupedMoE):
                        # Skip any foreign instance-level `forward` override or class/subclass `forward` replacement!
                        has_foreign_inst = "forward" in mod.__dict__ and not isinstance(mod.__dict__["forward"], _G28Bound)
                        has_foreign_cls = not _is_pristine_gmoe_forward(type(mod).forward)
                        if has_foreign_inst or has_foreign_cls:
                            skipped_foreign += 1
                            continue
                        _install_slot(slots, gen_id, mod, "forward", gmoe_factory, "gmoe_infer_forward")
                        gmoe_patched += 1
            has_cls_helper = any("create_g28b1_streamer" in c.__dict__ for c in type(raw).__mro__)
            can_install_helper = isinstance(raw.__dict__.get("create_g28b1_streamer"), _G28Bound) or (
                "create_g28b1_streamer" not in raw.__dict__ and not has_cls_helper
            )
            if can_install_helper:
                _install_slot(
                    slots,
                    gen_id,
                    raw,
                    "create_g28b1_streamer",
                    _make_create_streamer_method(def_cfg),
                    "create_streamer_helper",
                )
            fin = weakref.finalize(raw, _finalize_model_on_gc, slots) if slots else None
            if fin is not None:
                fin.atexit = False
            report: dict[str, Any] = {
                "gmoe_infer_patched": gmoe_patched,
                "skipped_foreign": skipped_foreign,
                "total_patched": gmoe_patched,
                "opts": {
                    "patch_gmoe_infer": opts[0],
                    "enable_static_mxfp8": opts[1],
                    "mxfp8_min_m": opts[2],
                    "k_mem": opts[3],
                    "use_cudagraph": opts[4],
                    "hyena_bf16_ring": opts[5],
                },
                "refs": 1,
            }
            _MODEL_STATES[raw] = _ModelPatchState(
                gen_id=gen_id,
                refs=1,
                opts=opts,
                slots=slots,
                mxfp8_bank=mxfp8_bank,
                finalizer=fin,
                report=report,
            )
            return G28B1Handle(raw, report, gen_id, def_cfg)
        except BaseException:
            if fin is not None:
                fin.detach()
            _MODEL_STATES.pop(raw, None)
            _rollback_slots(slots)
            raise
        finally:
            _INSTALLING_RAW_IDS.discard(raw_id)


def uninstall_g28b1(model_or_handle: nn.Module | G28B1Handle) -> dict[str, Any]:
    if isinstance(model_or_handle, G28B1Handle):
        return model_or_handle.uninstall()
    if not isinstance(model_or_handle, nn.Module):
        raise TypeError(f"Expected nn.Module or G28B1Handle, got {type(model_or_handle)!r}")
    with _LOCK:
        return _release_one_locked(_unwrap_model(model_or_handle))


def g28b1_status(model: nn.Module) -> dict[str, Any]:
    with _LOCK:
        raw = _unwrap_model(model)
        st = _MODEL_STATES.get(raw)
        if st is None:
            return {"installed": False, "refs": 0}
        return {"installed": True, "refs": st.refs, "report": copy.deepcopy(st.report)}


# =============================================================================
# 6. Exhaustive PTX Specialization Compiler & `sm_103a` Spill/Atomic/Barrier/div64/SMEM Gate
# =============================================================================

_ATOMIC_RE = re.compile(r"^\s*(?:@!?[%$a-zA-Z_][\w$]*\s+)?(?:atom|red)\.", re.MULTILINE)
_DIV64_RE = re.compile(r"\b(?:div|rem)\.[su]64\b")
_SMEM_DECL_RE = re.compile(r"\.shared\s+(?:\.align\s+\d+\s+)?\.(?:b8|u8|b16|u16|b32|u32|b64|u64|f32|f64)\s+\w+\[(\d+)\]")
_EXTERN_SMEM_RE = re.compile(r"\.extern\s+\.shared\b")
_SMEM_ELEM_BYTES = {
    "b8": 1,
    "u8": 1,
    "b16": 2,
    "u16": 2,
    "b32": 4,
    "u32": 4,
    "f32": 4,
    "b64": 8,
    "u64": 8,
    "f64": 8,
}
_SMEM_TYPED_RE = re.compile(r"\.shared\s+(?:\.align\s+\d+\s+)?\.(b8|u8|b16|u16|b32|u32|b64|u64|f32|f64)\s+\w+\[(\d+)\]")


def _extract_ptx_and_smem(ck: Any) -> tuple[str, int, bool]:
    asm = getattr(ck, "asm", {}) or {}
    ptx = asm.get("ptx", "")
    md = getattr(ck, "metadata", None)
    md_smem = int(getattr(md, "shared", 0) or 0)
    decl_smem = 0
    if ptx:
        for m in _SMEM_TYPED_RE.finditer(ptx):
            decl_smem += _SMEM_ELEM_BYTES.get(m.group(1), 1) * int(m.group(2))
    smem = max(md_smem, decl_smem)
    has_unsized_extern = bool(ptx and _EXTERN_SMEM_RE.search(ptx) and md_smem == 0)
    return ptx, smem, has_unsized_extern


def compile_all_specializations(save_ptx_dir: str | Path | None = None) -> dict[str, Any]:
    """Warmup-compile 100% of `G28-B1` Triton specializations (`128M` `C=768` & `400M` `C=2048`, `1024^2` & `1152^2`, `B=1,2`),
    cross-check against all runtime-launched `_RUNTIME_COMPILED_KERNELS`, deduplicate byte-identical PTX blobs,
    and audit every PTX under both `ptxas -O3` and `-O3 -lineinfo --regAllocOptLevel=2` (`RA2`)."""
    import hashlib
    import tempfile

    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    if not (_HAS_TRITON and torch.cuda.is_available()):
        raise RuntimeError("compile_all_specializations requires CUDA + Triton")
    dev = torch.device("cuda", 0)
    cap = torch.cuda.get_device_capability(dev)
    if tuple(cap) != (10, 3):
        raise RuntimeError(f"compile_all_specializations requires sm_103 (GB300), got sm_{cap[0]}{cap[1]}")

    compiled_warmup: list[tuple[str, str, Any]] = []
    with torch.cuda.device(dev):
        bf = torch.empty((16384,), device=dev, dtype=torch.bfloat16)
        f32 = torch.empty((16384,), device=dev, dtype=torch.float32)
        i32 = torch.zeros((64,), device=dev, dtype=torch.int32)
        i64 = torch.zeros((64,), device=dev, dtype=torch.int64)
        b_buf = torch.zeros((64,), device=dev, dtype=torch.bool)

        # 1. Hyena Pre-FFT & Post-FFT: cover 100% of admitted BLOCK_C in {64,128,256,512,1024,2048} & W_T in {2,4,8,16}
        ck_dw = _g28_hyena_dw3x3_kt3_ring_kernel.warmup(
            bf, bf, f32, f32, f32, f32, i32, bf, bf,
            64, 64, 2048, 6144, 4096, 4096, 8192,
            grid=(1, 1, 1), BLOCK_C=256, num_warps=4,
        )
        compiled_warmup.append(("_g28_hyena_dw3x3_kt3_ring_kernel", "BC256", ck_dw))

        for blk_c in (64, 128, 256, 512, 1024, 2048):
            nw = 8 if blk_c >= 1024 else 4
            for nw_buf, nw_tag in ((f32, "nfp32"), (bf, "nbf16")):
                ck_qk = _g28_hyena_qknorm_gate_nchw_kernel.warmup(
                    bf, nw_buf, bf, blk_c, 4096, 1e-6, grid=(1, 1), BLOCK_C=blk_c, num_warps=nw,
                )
                compiled_warmup.append(("_g28_hyena_qknorm_gate_nchw_kernel", f"BC{blk_c}_{nw_tag}", ck_qk))
                for wt in (2, 4, 8, 16):
                    for ring_buf, rtag in ((bf, "rbf16"), (f32, "rfp32")):
                        ck_pf = _g28_hyena_t1_post_fft_kernel.warmup(
                            ring_buf, f32, f32, bf, nw_buf, i32, bf,
                            blk_c, 4096, 1e-6, grid=(1,), W_T=wt, BLOCK_C=blk_c, num_warps=nw,
                        )
                        compiled_warmup.append(("_g28_hyena_t1_post_fft_kernel", f"BC{blk_c}_W{wt}_{rtag}_{nw_tag}", ck_pf))

        for wt in (2, 4, 8, 16):
            for ring_buf, rtag in ((bf, "rbf16"), (f32, "rfp32")):
                ck_rw = _g28_nchw_to_blc_ring_write_kernel.warmup(
                    bf, ring_buf, i32, 2048, 4096, 8192,
                    grid=(1, 1, 1), W_T=wt, BLOCK_HW=32, BLOCK_C=32, num_warps=4,
                )
                compiled_warmup.append(("_g28_nchw_to_blc_ring_write_kernel", f"W{wt}_{rtag}", ck_rw))

        # 2. FA3D Q-prep, KV-prep-stage, and KV-bank commit across 100% of admitted D in {32, 64, 128, 256} (`HALF_D` in {16, 32, 64, 128})
        #    and both FP32 & BF16 norm/lambda parameter dtypes!
        for hd in (16, 32, 64, 128):
            nw_fa = 2 if hd <= 64 else 4
            norm_rope_pairs = ((True, True), (True, False), (False, True), (False, False))
            for qw_buf, qw_tag in ((f32, "wfp32"), (bf, "wbf16")):
                for u_norm, u_rope in norm_rope_pairs:
                    ck_q = _g28_fa3d_q_prep_bhld_kernel.warmup(
                        bf, qw_buf, f32, f32, bf, 4104, 16, 8, 1e-6,
                        grid=(1, 1, 1), USE_NORM=u_norm, USE_ROPE=u_rope, HALF_D=hd, num_warps=nw_fa,
                    )
                    compiled_warmup.append(("_g28_fa3d_q_prep_bhld_kernel", f"hd{hd}_{qw_tag}_n{int(u_norm)}_r{int(u_rope)}", ck_q))

            k_nr_pairs = ((True, True), (True, False), (False, True), (False, False))
            for uk_norm, u_rope in k_nr_pairs:
                kw_opts = ((f32, "kfp32"), (bf, "kbf16")) if uk_norm else ((bf, "kbf16"), (f32, "kfp32"))
                for kw_buf, kw_tag in kw_opts:
                    for v_norm in (False, True):
                        for has_v0 in (False, True):
                            lam_opts = (False, True) if has_v0 else (False,)
                            lam_buf_opts = ((f32, "lfp32"), (bf, "lbf16")) if has_v0 else ((f32, "lfp32"),)
                            for lam_ph in lam_opts:
                                for lam_buf, lam_tag in lam_buf_opts:
                                    for save_v in (False, True):
                                        ck_kv = _g28_fa3d_kv_prep_stage_bhld_kernel.warmup(
                                            bf, bf, kw_buf, f32, f32, bf, lam_buf, bf, bf, bf,
                                            4104, 16, 26000, 4104, 8, 1e-6,
                                            grid=(1, 1, 1),
                                            USE_K_NORM=uk_norm, USE_V_NORM=v_norm, USE_ROPE=u_rope,
                                            HAS_V0=has_v0, LAM_PER_HEAD=lam_ph, SAVE_V_BHLD=save_v, HALF_D=hd, num_warps=nw_fa,
                                        )
                                        compiled_warmup.append((
                                            "_g28_fa3d_kv_prep_stage_bhld_kernel",
                                            f"hd{hd}_{kw_tag}_{lam_tag}_kn{int(uk_norm)}_vn{int(v_norm)}_r{int(u_rope)}_v0{int(has_v0)}_lp{int(lam_ph)}_sv{int(save_v)}",
                                            ck_kv,
                                        ))

        for per_samp in (True, False):
            ck_kc = _g28_kv_bank_commit_slot_kernel.warmup(
                bf, bf, i64, 16, 26000, 4104, 1024, 14, 128,
                grid=(1, 1, 1), PER_SAMPLE_SLOT=per_samp, BLOCK_E=256, num_warps=4,
            )
            compiled_warmup.append(("_g28_kv_bank_commit_slot_kernel", f"ps{int(per_samp)}", ck_kc))

        # 3. MFBank slot write (all power-of-two BLOCK_E in 32..1024 & dtypes) & T=1 Flash MFBank read
        for dt_t, dt_n in ((bf, "bf16"), (f32, "fp32"), (i32, "i32"), (b_buf, "bool")):
            for blk_e in (32, 64, 128, 256, 512, 1024):
                ck_ms = _g28_mf_slot_write_kernel.warmup(
                    dt_t, dt_t, i32, blk_e, 21, 15,
                    grid=(1, 1), SLOT_BASE=6, BLOCK_E=blk_e, num_warps=4,
                )
                compiled_warmup.append(("_g28_mf_slot_write_kernel", f"{dt_n}_be{blk_e}", ck_ms))

        for c_mf in (32, 64, 128):
            ck_mf = _g28_mf_bank_stream_t1_fwd_kernel.warmup(
                bf, bf, f32, i32, i32, f32, f32, f32, f32, bf, f32,
                18, 4096,
                grid=(1, 1), FG_THRESH=0.05, C=c_mf, BLOCK_Q=64, BLOCK_K=64, num_warps=4, num_stages=2,
            )
            compiled_warmup.append(("_g28_mf_bank_stream_t1_fwd_kernel", f"C{c_mf}", ck_mf))

        # 4. GMoE inference SwiGLU & yg_softcap (100% of admitted BLOCK_D in {64, 128, 256, 512, 1024}) + Hellinger TTA
        ck_sw = _g28_swiglu_fwd_kernel.warmup(bf, bf, 8192, 2176, grid=(1, 1), BLOCK_F=256, num_warps=4)
        compiled_warmup.append(("_g28_swiglu_fwd_kernel", "F2176", ck_sw))
        for dg in (64, 128, 256, 512, 1024):
            nw_dg = 4 if dg <= 512 else 8
            ck_sc = _g28_yg_softcap_inplace_kernel.warmup(bf, 1.0 / 256.0, grid=(1,), BLOCK_D=dg, num_warps=nw_dg)
            compiled_warmup.append(("_g28_yg_softcap_inplace_kernel", f"D{dg}", ck_sc))

        for dt_z, dt_n in ((f32, "fp32"), (bf, "bf16")):
            ck_h2 = _g28_hellinger_q05_2view_hflip_kernel.warmup(
                dt_z, f32, f32, 1024, 1024, 0.5, 0.5, grid=(1, 1), BLOCK_X=256, num_warps=4,
            )
            compiled_warmup.append(("_g28_hellinger_q05_2view_hflip_kernel", dt_n, ck_h2))

        for dt_z0, n0 in ((f32, "fp32"), (bf, "bf16")):
            for dt_z1, n1 in ((f32, "fp32"), (bf, "bf16")):
                ck_h4 = _g28_hellinger_q05_4view_ms_kernel.warmup(
                    dt_z0, dt_z1, f32, f32, 1024, 1024, 1152, 1152, 0.25, 0.25, grid=(1, 1), BLOCK_X=256, num_warps=4,
                )
                compiled_warmup.append(("_g28_hellinger_q05_4view_ms_kernel", f"{n0}_{n1}", ck_h4))

    # Deduplicate warmup kernels by `(kname, ptx_sha256)` and cross-check every runtime-launched kernel!
    unique_map: dict[tuple[str, str], tuple[str, str, Any, str]] = {}
    warmup_hashes: set[tuple[str, str]] = set()
    for kname, tag, ck in compiled_warmup:
        ptx, _, _ = _extract_ptx_and_smem(ck)
        if not ptx:
            raise RuntimeError(f"Missing PTX for {kname}:{tag}")
        h_hex = hashlib.sha256(ptx.encode("utf-8")).hexdigest()
        key = (kname, h_hex)
        warmup_hashes.add(key)
        if key not in unique_map:
            unique_map[key] = (kname, tag, ck, h_hex)

    with _LOCK:
        runtime_items = list(_RUNTIME_COMPILED_KERNELS.values())
    unverified_runtime_ptx: list[str] = []
    for rk_name, rk_ck in runtime_items:
        ptx_r, _, _ = _extract_ptx_and_smem(rk_ck)
        if not ptx_r:
            continue
        true_hash = hashlib.sha256(ptx_r.encode("utf-8")).hexdigest()
        rkey = (rk_name, true_hash)
        if rkey not in warmup_hashes:
            unverified_runtime_ptx.append(f"{rk_name}:{true_hash[:12]}")
            unique_map[rkey] = (rk_name, f"runtime_{true_hash[:10]}", rk_ck, true_hash)

    dedup_list = list(unique_map.values())

    def _audit_one(item: tuple[int, tuple[str, str, Any, str]]) -> dict[str, Any]:
        idx, (kname, tag, ck, h_hex) = item
        ptx, smem, has_unsized_ext = _extract_ptx_and_smem(ck)
        has_sm103a = ".target sm_103a" in ptx
        regs, stack, sp_st, sp_ld = ptxas_stats(ptx, arch="sm_103a")
        o3_regs, o3_stk, o3_st, o3_ld = ptxas_stats(ptx, flag_sets=(("-O3",),), arch="sm_103a")
        ra2_regs, ra2_stk, ra2_st, ra2_ld = ptxas_stats(
            ptx, flag_sets=(("-O3", "-lineinfo", "--regAllocOptLevel=2"),), arch="sm_103a"
        )
        bars = scan(ptx)
        atoms = _ATOMIC_RE.findall(ptx)
        div64s = _DIV64_RE.findall(ptx)
        worst_b = max(stack, sp_st, sp_ld, o3_stk, o3_st, o3_ld, ra2_stk, ra2_st, ra2_ld)
        fname = f"{idx:03d}_{kname}__{tag}.ptx"
        return {
            "file": fname,
            "ptx_sha256": h_hex,
            "kernel": kname,
            "tag": tag,
            "has_target_sm103a": has_sm103a,
            "unsized_extern_smem": has_unsized_ext,
            "regs_worst": max(regs, o3_regs, ra2_regs),
            "regs_O3": o3_regs,
            "regs_RA2": ra2_regs,
            "stack_B": max(stack, o3_stk, ra2_stk),
            "spill_st_B": max(sp_st, o3_st, ra2_st),
            "spill_ld_B": max(sp_ld, o3_ld, ra2_ld),
            "worst_bytes": worst_b,
            "smem_B": smem,
            "atomics": len(atoms),
            "div64": len(div64s),
            "heuristic_divergent_barriers": len(bars),
            "divergent_barriers": len(bars),
        }

    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = list(pool.map(_audit_one, enumerate(dedup_list)))

    per_kernel: dict[str, int] = {}
    max_regs = 0
    max_smem = 0
    worst_spill = 0
    n_atomics = 0
    n_div64 = 0
    n_divbar = 0
    bad_rows: list[dict[str, Any]] = []
    ptx_sha256_manifest: dict[str, str] = {}
    for r in rows:
        per_kernel[r["kernel"]] = per_kernel.get(r["kernel"], 0) + 1
        ptx_sha256_manifest[r["file"]] = r["ptx_sha256"]
        max_regs = max(max_regs, int(r["regs_worst"]))
        max_smem = max(max_smem, int(r["smem_B"]))
        worst_spill = max(worst_spill, int(r["worst_bytes"]))
        n_atomics += int(r["atomics"])
        n_div64 += int(r["div64"])
        n_divbar += int(r["heuristic_divergent_barriers"])
        if (
            (not bool(r["has_target_sm103a"]))
            or bool(r["unsized_extern_smem"])
            or int(r["worst_bytes"]) > 0
            or int(r["smem_B"]) > SMEM_CAP_BYTES
            or int(r["atomics"]) > 0
            or int(r["div64"]) > 0
            or int(r["heuristic_divergent_barriers"]) > 0
        ):
            bad_rows.append(r)

    summary: dict[str, Any] = {
        "n_warmup_calls": len(compiled_warmup),
        "n_compiled": len(rows),
        "n_unique_ptx": len(set(ptx_sha256_manifest.values())),
        "n_runtime_observed": len(runtime_items),
        "unverified_runtime_ptx": unverified_runtime_ptx,
        "barrier_check_kind": "cfg_text_heuristic_ptx_barrier_scan",
        "per_kernel": per_kernel,
        "max_regs": max_regs,
        "max_smem_B": max_smem,
        "smem_cap_B": SMEM_CAP_BYTES,
        "worst_spill_or_stack_B": worst_spill,
        "total_atomics": n_atomics,
        "total_div64": n_div64,
        "total_heuristic_divergent_barriers": n_divbar,
        "total_divergent_barriers": n_divbar,
        "all_target_sm103a": all(bool(r["has_target_sm103a"]) for r in rows),
        "all_zero_spill": worst_spill == 0,
        "all_smem_under_99k": max_smem <= SMEM_CAP_BYTES,
        "pass": len(bad_rows) == 0 and len(unverified_runtime_ptx) == 0,
        "bad_rows": bad_rows[:8],
        "ptx_sha256_manifest": ptx_sha256_manifest,
    }
    if not summary["pass"]:
        raise AssertionError(
            f"G28-B1 sm_103a PTX gate FAILED: bad_rows={summary['bad_rows']}, unverified_runtime={unverified_runtime_ptx}"
        )

    # Crash-consistent gapless atomic directory publish (`renameat2(RENAME_EXCHANGE)`, preserving permissions & non-`.ptx` files!)
    if save_ptx_dir is not None:
        save_dir = Path(save_ptx_dir)
        if save_dir.is_symlink() or (save_dir.exists() and not save_dir.is_dir()):
            raise ValueError(f"save_ptx_dir must be a regular non-symlink directory, got {save_dir}")
        save_dir.parent.mkdir(parents=True, exist_ok=True)
        target_mode = 0o755
        if save_dir.exists():
            target_mode = stat.S_IMODE(save_dir.lstat().st_mode)
        else:
            try:
                for ln in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
                    if ln.startswith("Umask:"):
                        target_mode = 0o777 & (~int(ln.split()[1], 8))
                        break
            except Exception:
                target_mode = 0o755
        stage_dir = Path(tempfile.mkdtemp(prefix=".g28b1_ptx_stage_", dir=str(save_dir.parent)))
        backup_dir: Path | None = None
        try:
            os.chmod(stage_dir, target_mode)
            if save_dir.exists():
                for entry in save_dir.iterdir():
                    if entry.name.endswith(".ptx"):
                        continue
                    dst_entry = stage_dir / entry.name
                    if entry.is_symlink():
                        os.symlink(os.readlink(entry), dst_entry)
                    elif entry.is_dir():
                        shutil.copytree(entry, dst_entry, symlinks=True)
                    else:
                        shutil.copy2(entry, dst_entry)
            for idx, (kname, tag, ck, _) in enumerate(dedup_list):
                ptx, _, _ = _extract_ptx_and_smem(ck)
                (stage_dir / f"{idx:03d}_{kname}__{tag}.ptx").write_text(ptx)
            exchanged = False
            if save_dir.exists():
                try:
                    libc = ctypes.CDLL(None, use_errno=True)
                    if hasattr(libc, "renameat2"):
                        r2 = libc.renameat2
                        r2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
                        r2.restype = ctypes.c_int
                        # AT_FDCWD == -100, RENAME_EXCHANGE == 2: single atomic kernel VFS dentry exchange (`0` absence window!)
                        rc = int(r2(-100, os.fsencode(str(stage_dir)), -100, os.fsencode(str(save_dir)), 2))
                        if rc == 0:
                            exchanged = True
                except Exception:
                    exchanged = False
            if not exchanged:
                if save_dir.exists():
                    backup_dir = Path(tempfile.mkdtemp(prefix=".g28b1_ptx_prev_", dir=str(save_dir.parent)))
                    backup_dir.rmdir()
                    os.replace(save_dir, backup_dir)
                try:
                    os.replace(stage_dir, save_dir)
                except BaseException:
                    if backup_dir is not None and backup_dir.exists() and not save_dir.exists():
                        os.replace(backup_dir, save_dir)
                    raise
                if backup_dir is not None and backup_dir.exists():
                    shutil.rmtree(backup_dir, ignore_errors=True)
        finally:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)

    return summary


# =============================================================================
# 7. Production GB300 Benchmark & Stamped JSON Artifact Generator
# =============================================================================


def build_flagship_v3_400m_eval_model(device: torch.device, dtype: torch.dtype = torch.bfloat16) -> nn.Module:
    """Build causal `400M H4-K4` (`Flagship v3` `2H:2G:4A`, `398.5M` active / `964.7M` total) with all v3 flags ON."""
    from second_opt.vos.attention_3d import set_fov_norm_rope
    from second_opt.vos.models import VOSModelConfig
    from gb300_speedup_lab.walnut_h4k4_lab.stack_435353a_on_h4k4 import build_walnut_h4k4_model

    cfg_fields = {f.name for f in dataclasses.fields(VOSModelConfig)}
    extra_kw: dict[str, Any] = {
        "causal_temporal": True,
        "fov_norm_rope": True,
        "gmoe_per_group_norm": True,
        "gmoe_router_logit_scale": 1.0,
        "gmoe_router_logit_softcap": 3.5,
        "gmoe_z_loss_centered": True,
        "gmoe_router_z_loss_coef": 5e-4,
        "gmoe_bias_rate": 1e-3,
        "gmoe_bias_mode": "sign",
        "gmoe_bias_clip": 0.25,
        "gmoe_w2_mult": 1.41421356,
        "gmoe_stabilize_v2": True,
        "gmoe_yg_softcap_c": 16.0,
        "use_ptr_dist_bank": True,
    }
    for opt_k, opt_v in (
        ("scale_norm_dustbin", True),
        ("use_s4_occ_iou_head", True),
        ("s4_occ_scale_norm", True),
        ("use_v_rmsnorm", True),
        ("vis_pre_head", True),
        ("vis_pre_into_mfbank", True),
        ("mfbank_causal_best", True),
        ("mfbank_inward_logit_scale", True),
    ):
        if opt_k in cfg_fields:
            extra_kw[opt_k] = opt_v

    filtered = {k: v for k, v in extra_kw.items() if k in cfg_fields}
    m = build_walnut_h4k4_model(device=device, extra_kwargs=filtered).to(device=device, dtype=dtype)
    set_fov_norm_rope(m, True, ref_hw=(32, 32))
    m.eval()
    return m


def _cuda_median_ms(fn: Any, *, warmup: int = 8, reps: int = 24) -> tuple[float, float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    evs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for s_ev, e_ev in evs:
        s_ev.record()
        fn()
        e_ev.record()
    torch.cuda.synchronize()
    times = sorted(float(s.elapsed_time(e)) for s, e in evs)
    n = len(times)
    med = 0.5 * (times[n // 2 - 1] + times[n // 2]) if (n % 2 == 0) else times[n // 2]
    p10 = times[max(0, int(0.10 * (n - 1)))]
    p90 = times[min(n - 1, int(0.90 * (n - 1)))]
    return med, p10, p90


def _bind_instance_asymkv_causal_mask(model: nn.Module) -> list[nn.Module]:
    """Bind instance-only `_get_block_causal_mask` on `model.blocks` (never mutating global `VOSHybridBlock` class!)."""

    def _safe_bcm(
        self_b: Any,
        T_m: int,
        hw_m: int,
        dev_m: torch.device,
        *,
        n_prefix_tokens: int = 0,
        kv_hw: int | None = None,
    ) -> torch.Tensor:
        R_m = int(n_prefix_tokens)
        mx_b = self_b.mixer
        hs = int(round(hw_m**0.5))
        if kv_hw is None and getattr(mx_b, "asym_kv_pool", False) and T_m > 1 and hs >= getattr(mx_b, "asym_kv_min_hw", 24):
            st_s = int(mx_b.asym_kv_stride)
            khw_m = ((hs + st_s - 1) // st_s) ** 2
        else:
            khw_m = hw_m if kv_hw is None else int(kv_hw)
        tq_m = torch.arange(T_m, device=dev_m).repeat_interleave(hw_m)
        tk_m = (
            torch.cat(
                [torch.zeros((hw_m,), device=dev_m, dtype=torch.long), torch.arange(1, T_m, device=dev_m).repeat_interleave(khw_m)]
            )
            if (khw_m != hw_m and T_m > 1)
            else torch.arange(T_m, device=dev_m).repeat_interleave(khw_m)
        )
        if R_m > 0:
            tq_m = torch.cat([torch.zeros((R_m,), device=dev_m, dtype=torch.long), tq_m])
            tk_m = torch.cat([torch.zeros((R_m,), device=dev_m, dtype=torch.long), tk_m])
        return (tk_m[None, :] <= tq_m[:, None]).unsqueeze(0).unsqueeze(0)

    touched: list[nn.Module] = []
    for blk in getattr(model, "blocks", ()):
        if getattr(blk, "kind", "") == "A" and "_get_block_causal_mask" not in blk.__dict__:
            blk.__dict__["_get_block_causal_mask"] = types.MethodType(_safe_bcm, blk)
            touched.append(blk)
    return touched


def _unbind_instance_asymkv_causal_mask(touched: list[nn.Module]) -> None:
    for blk in touched:
        blk.__dict__.pop("_get_block_causal_mask", None)


def run_gb300_benchmark(
    out_json: str | Path = "/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g28b1_400m_stream_tta_gb300_bench.json",
    ptx_dir: str | Path = "/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g28b1_ptx_sm103a",
) -> dict[str, Any]:
    """Run full Wave `G28-B1` GB300 rollout parity + live `W=16` vs `T=1` `1024^2`/`1152^2` Hellinger TTA benchmark + exhaustive PTX gate."""
    import hashlib
    import json
    import subprocess
    import time as _time

    t_wall0 = _time.perf_counter()
    dev = torch.device("cuda", 0)
    reset_g28b1_stats()
    with _LOCK:
        _RUNTIME_COMPILED_KERNELS.clear()
    torch.manual_seed(20261210)
    torch.cuda.manual_seed_all(20261210)

    # 1. Build causal `400M Flagship v3` (`H4-K4` `2H:2G:4A`) model
    model = build_flagship_v3_400m_eval_model(dev, dtype=torch.bfloat16)
    n_total_params = sum(p.numel() for p in model.parameters())

    # 2. Unmodified upstream `T=16` (`K_mem=16` exact 16-frame window `t=0..15`) full-clip reference at `256^2` (`Hp=16 < asym_kv_min_hw=24`, `0` shims!)
    frames_256 = torch.randn((2, 16, 3, 256, 256), device=dev, dtype=torch.bfloat16) * 0.5
    pm_256 = torch.zeros((2, 1, 256, 256), device=dev, dtype=torch.bfloat16)
    pm_256[0, 0, 48:144, 64:160] = 1.0
    pm_256[1, 0, 96:208, 32:128] = 1.0
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ref_unmod_256 = model(frames_256, pm_256)

    # 3. `T=22` multi-frame rollout parity crossing `K_mem=16` (`1+14+1=16` attended frames) wrap-around (`512^2`, `B=2`)
    with install_g28b1(model, patch_gmoe_infer=True, k_mem=16, use_cudagraph=True) as h:
        eng_unmod_256 = h.create_streamer(G28B1StreamConfig(k_mem=16, use_cudagraph=False, hyena_bf16_ring=False))
        st_256 = torch.cat(
            [eng_unmod_256.step(frames_256[:, t_i], pm_256 if t_i == 0 else None)["mask_logits"].float() for t_i in range(16)],
            dim=1,
        )
        ref_256_m = ref_unmod_256["mask_logits"].float()
        assert torch.isfinite(st_256).all() and torch.isfinite(ref_256_m).all()
        unmod_256_cos = float(F.cosine_similarity(st_256.flatten().unsqueeze(0), ref_256_m.flatten().unsqueeze(0)).item())
        unmod_256_max_abs = float((st_256 - ref_256_m).abs().max().item())
        assert unmod_256_cos >= 0.9999, f"Unmodified 256^2 16f cos too low: {unmod_256_cos}"
        del frames_256, pm_256, ref_unmod_256, eng_unmod_256, st_256, ref_256_m

        T_roll = 22
        H_p, W_p = 512, 512
        frames_b2 = torch.randn((2, T_roll, 3, H_p, W_p), device=dev, dtype=torch.bfloat16) * 0.5
        frames_b2_alt = frames_b2.clone()
        frames_b2_alt[1] = torch.randn((T_roll, 3, H_p, W_p), device=dev, dtype=torch.bfloat16) * 0.7
        pm_b2 = torch.zeros((2, 1, H_p, W_p), device=dev, dtype=torch.bfloat16)
        pm_b2[0, 0, 96:288, 128:320] = 1.0
        pm_b2[1, 0, 192:416, 64:256] = 1.0  # distinct mask & occ trajectory per batch sample!
        pm_b2_alt = pm_b2.clone()
        pm_b2_alt[1].zero_()
        pm_b2_alt[1, 0, 32:128, 320:480] = 1.0

        eng_cg_bf16 = h.create_streamer(G28B1StreamConfig(k_mem=16, use_cudagraph=True, hyena_bf16_ring=True))
        eng_cg_alt = h.create_streamer(G28B1StreamConfig(k_mem=16, use_cudagraph=True, hyena_bf16_ring=True))
        eng_eager_bf16 = h.create_streamer(G28B1StreamConfig(k_mem=16, use_cudagraph=False, hyena_bf16_ring=True))
        eng_cg_fp32 = h.create_streamer(G28B1StreamConfig(k_mem=16, use_cudagraph=True, hyena_bf16_ring=False))
        eng_b1_0 = h.create_streamer(G28B1StreamConfig(k_mem=16, use_cudagraph=True, hyena_bf16_ring=True))
        eng_b1_1 = h.create_streamer(G28B1StreamConfig(k_mem=16, use_cudagraph=True, hyena_bf16_ring=True))

        max_cg_vs_eager_mask = 0.0
        max_cg_vs_eager_occ = 0.0
        max_bf16_vs_fp32_ring_mask = 0.0
        min_bf16_vs_fp32_ring_cos = 1.0
        max_b2_vs_2xb1_diff = 0.0
        max_b2_companion_perturb_bleed = 0.0

        for t_i in range(T_roll):
            pm_t = pm_b2 if t_i == 0 else None
            o_cg = eng_cg_bf16.step(frames_b2[:, t_i], pm_t)
            o_alt = eng_cg_alt.step(frames_b2_alt[:, t_i], pm_b2_alt if t_i == 0 else None)
            o_eg = eng_eager_bf16.step(frames_b2[:, t_i], pm_t)
            o_f32 = eng_cg_fp32.step(frames_b2[:, t_i], pm_t)
            o_0 = eng_b1_0.step(frames_b2[0:1, t_i], pm_b2[0:1] if t_i == 0 else None)
            o_1 = eng_b1_1.step(frames_b2[1:2, t_i], pm_b2[1:2] if t_i == 0 else None)

            m_cg = o_cg["mask_logits"].float()
            m_alt0 = o_alt["mask_logits"][0:1].float()
            m_eg = o_eg["mask_logits"].float()
            m_f32 = o_f32["mask_logits"].float()
            m_cat = torch.cat([o_0["mask_logits"].float(), o_1["mask_logits"].float()], dim=0)
            assert torch.isfinite(m_cg).all() and torch.isfinite(o_cg["occ_logits"]).all()

            max_cg_vs_eager_mask = max(max_cg_vs_eager_mask, float((m_cg - m_eg).abs().max().item()))
            max_cg_vs_eager_occ = max(
                max_cg_vs_eager_occ, float((o_cg["occ_logits"].float() - o_eg["occ_logits"].float()).abs().max().item())
            )
            max_bf16_vs_fp32_ring_mask = max(max_bf16_vs_fp32_ring_mask, float((m_cg - m_f32).abs().max().item()))
            cos_r = float(F.cosine_similarity(m_cg.flatten().unsqueeze(0), m_f32.flatten().unsqueeze(0)).item())
            min_bf16_vs_fp32_ring_cos = min(min_bf16_vs_fp32_ring_cos, cos_r)
            max_b2_vs_2xb1_diff = max(max_b2_vs_2xb1_diff, float((m_cg - m_cat).abs().max().item()))
            max_b2_companion_perturb_bleed = max(
                max_b2_companion_perturb_bleed, float((m_cg[0:1] - m_alt0).abs().max().item())
            )

        assert max_cg_vs_eager_mask <= 1e-4, f"CUDAGraph vs eager drift: {max_cg_vs_eager_mask}"
        assert max_cg_vs_eager_occ <= 1e-4, f"CUDAGraph vs eager occ drift: {max_cg_vs_eager_occ}"
        assert min_bf16_vs_fp32_ring_cos >= 0.999, f"BF16 vs FP32 ring cos too low: {min_bf16_vs_fp32_ring_cos}"
        assert max_b2_companion_perturb_bleed <= 1e-3, f"Fixed-B=2 companion perturbation bleed: {max_b2_companion_perturb_bleed}"

        # Compare exact 16-frame causal window (`t=0..15`, `1` prompt + `14` dynamic + `1` current == `K_mem=16`) at `512^2` (`AsymKV` active).
        # First record unmodified upstream `model(frames_b2[:, :16], pm_b2)` status, then instance-scoped mask ref.
        unmod_512_status = "ok"
        try:
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = model(frames_b2[:, :16], pm_b2)
        except RuntimeError as exc_u:
            unmod_512_status = f"upstream_U-FV3-1_asymkv_mask_bug: {str(exc_u).splitlines()[0][:140]}"

        touched_blks = _bind_instance_asymkv_causal_mask(model)
        try:
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ref_16 = model(frames_b2[:, :16], pm_b2)
        finally:
            _unbind_instance_asymkv_causal_mask(touched_blks)

        eng_full_chk = h.create_streamer(G28B1StreamConfig(k_mem=16, use_cudagraph=False, hyena_bf16_ring=False))
        stream_16 = [
            eng_full_chk.step(frames_b2[:, t_i], pm_b2 if t_i == 0 else None)["mask_logits"].float()
            for t_i in range(16)
        ]
        stream_16_cat = torch.cat(stream_16, dim=1)  # [2, 16, 1, H, W]
        ref_16_m = ref_16["mask_logits"].float()
        full_clip_cos_16 = float(F.cosine_similarity(stream_16_cat.flatten().unsqueeze(0), ref_16_m.flatten().unsqueeze(0)).item())
        full_clip_t15_cos = float(F.cosine_similarity(stream_16_cat[:, -1].flatten().unsqueeze(0), ref_16_m[:, -1].flatten().unsqueeze(0)).item())
        full_clip_max_abs_16 = float((stream_16_cat - ref_16_m).abs().max().item())
        assert full_clip_cos_16 >= 0.9998 and full_clip_t15_cos >= 0.99995, f"Full-clip 16f cos too low: {full_clip_cos_16}, t15={full_clip_t15_cos}"
        del frames_b2, frames_b2_alt, pm_b2, pm_b2_alt, ref_16, stream_16, stream_16_cat, ref_16_m
        del eng_cg_bf16, eng_cg_alt, eng_eager_bf16, eng_cg_fp32, eng_b1_0, eng_b1_1, eng_full_chk
        torch.cuda.empty_cache()

        # 4. Production `1024^2` & `1152^2` `B=1` / `B=2` (`[orig, hflip]`) steady-state `CUDAGraph` latency
        timings: dict[str, Any] = {}
        for res in (1024, 1152):
            for B in (1, 2):
                f_step = torch.randn((B, 1, 3, res, res), device=dev, dtype=torch.bfloat16) * 0.5
                pm_step = torch.zeros((B, 1, res, res), device=dev, dtype=torch.bfloat16)
                pm_step[:, :, res // 4 : (3 * res) // 4, res // 4 : (3 * res) // 4] = 1.0

                # Eager ungraphed T=1 baseline (steady state after 16 frames)
                eng_eg = FlagshipV3StreamEngine(
                    model, G28B1StreamConfig(k_mem=16, use_cudagraph=False, hyena_bf16_ring=True, clone_outputs=False)
                )
                for t_i in range(16):
                    _ = eng_eg.step(f_step, pm_step if t_i == 0 else None)
                eg_med, eg_p10, eg_p90 = _cuda_median_ms(lambda: eng_eg.step(f_step), warmup=4, reps=12)
                del eng_eg
                torch.cuda.empty_cache()

                # Production G28-B1 CUDAGraph (BF16 ring; measure both safe default `clone_outputs=True` and borrowed `clone_outputs=False`)
                torch.cuda.reset_peak_memory_stats(dev)
                eng_cg = h.create_streamer(
                    G28B1StreamConfig(k_mem=16, use_cudagraph=True, hyena_bf16_ring=True, clone_outputs=True)
                )
                for t_i in range(16):  # triggers CUDAGraph capture on t=15 (`n_valid == cap_dyn == 14`)
                    _ = eng_cg.step(f_step, pm_step if t_i == 0 else None)
                cap_only_ms = float(eng_cg.last_capture_ms)
                first_use_total_ms = float(eng_cg.last_first_use_capture_total_ms)
                cap_peak_gib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**3)

                torch.cuda.reset_peak_memory_stats(dev)
                cg_med, cg_p10, cg_p90 = _cuda_median_ms(lambda: eng_cg.step(f_step), warmup=8, reps=24)
                steady_peak_gib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**3)
                reserved_gib = float(torch.cuda.max_memory_reserved(dev)) / (1024.0**3)
                out_bf16 = eng_cg.step(f_step)["mask_logits"].float().clone()
                eng_cg.cfg.clone_outputs = False
                cg_borrowed_med, _, _ = _cuda_median_ms(lambda: eng_cg.step(f_step), warmup=4, reps=16)
                del eng_cg
                torch.cuda.empty_cache()

                entry: dict[str, Any] = {
                    "eager_t1_ms": round(eg_med, 4),
                    "eager_t1_p10_p90_ms": [round(eg_p10, 4), round(eg_p90, 4)],
                    "g28b1_cudagraph_ms": round(cg_med, 4),
                    "g28b1_cudagraph_borrowed_ms": round(cg_borrowed_med, 4),
                    "g28b1_p10_p90_ms": [round(cg_p10, 4), round(cg_p90, 4)],
                    "g28b1_ms_per_view": round(cg_med / B, 4),
                    "g28b1_fps_frames": round(1000.0 / cg_med, 2),
                    "graph_capture_only_ms": round(cap_only_ms, 2),
                    "first_use_warmup_capture_restore_ms": round(first_use_total_ms, 2),
                    "capture_peak_alloc_gib": round(cap_peak_gib, 3),
                    "steady_replay_peak_alloc_gib": round(steady_peak_gib, 3),
                    "reserved_gib": round(reserved_gib, 3),
                    "speedup_vs_t1_eager_x": round(eg_med / cg_med, 3),
                }

                # At B=2 (`M = 8192` / `10368`), also benchmark opt-in `enable_static_mxfp8=True` + parity!
                if B == 2:
                    eng_fp8 = FlagshipV3StreamEngine(
                        model,
                        G28B1StreamConfig(
                            k_mem=16, use_cudagraph=True, hyena_bf16_ring=True, enable_static_mxfp8=True, mxfp8_min_m=8192
                        ),
                    )
                    for t_i in range(16):
                        _ = eng_fp8.step(f_step, pm_step if t_i == 0 else None)
                    fp8_med, _, _ = _cuda_median_ms(lambda: eng_fp8.step(f_step), warmup=8, reps=24)
                    out_fp8 = eng_fp8.step(f_step)["mask_logits"].float()
                    fp8_cos = float(F.cosine_similarity(out_bf16.flatten().unsqueeze(0), out_fp8.flatten().unsqueeze(0)).item())
                    fp8_iou = float(
                        (((out_bf16 > 0) & (out_fp8 > 0)).sum().float() / ((out_bf16 > 0) | (out_fp8 > 0)).sum().clamp_min(1).float()).item()
                    )
                    entry["static_mxfp8_cudagraph_ms"] = round(fp8_med, 4)
                    entry["static_mxfp8_mask_cos_vs_bf16"] = round(fp8_cos, 6)
                    entry["static_mxfp8_mask_iou_vs_bf16"] = round(fp8_iou, 6)
                    del eng_fp8, out_fp8
                    torch.cuda.empty_cache()

                timings[f"{res}_B{B}"] = entry
                del f_step, pm_step, out_bf16
                torch.cuda.empty_cache()

        # 5. End-to-End 2-view (`1024^2 x hflip`) & 4-view (`1024^2 x 2 + 1152^2 x 2`) Hellinger `q=0.50` TTA!
        f_tta = torch.randn((3, 1024, 1024), device=dev, dtype=torch.bfloat16) * 0.5
        pm_tta = torch.zeros((1024, 1024), device=dev, dtype=torch.bfloat16)
        pm_tta[256:768, 256:768] = 1.0

        eng_2v = h.create_streamer(G28B1StreamConfig(k_mem=16, use_cudagraph=True, hyena_bf16_ring=True))
        for t_i in range(16):
            _ = eng_2v.step_hflip_hellinger_tta(f_tta, pm_tta if t_i == 0 else None)
        tta_2v_med, tta_2v_p10, tta_2v_p90 = _cuda_median_ms(
            lambda: eng_2v.step_hflip_hellinger_tta(f_tta), warmup=8, reps=24
        )
        del eng_2v
        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats(dev)
        tta_4v = h.create_multiscale_tta(
            res_primary=1024, res_aux=1152, cfg=G28B1StreamConfig(k_mem=16, use_cudagraph=True, hyena_bf16_ring=True)
        )
        for t_i in range(16):
            _ = tta_4v.step(f_tta, pm_tta if t_i == 0 else None)
        tta_4v_cap_peak_gib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**3)
        torch.cuda.reset_peak_memory_stats(dev)
        tta_4v_med, tta_4v_p10, tta_4v_p90 = _cuda_median_ms(lambda: tta_4v.step(f_tta), warmup=8, reps=24)
        tta_4v_steady_peak_gib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**3)

        # Kernel-level Hellinger 4-view TTA microbench + FP64 exactness
        z0_t = torch.randn((2, 1024, 1024), device=dev, dtype=torch.float32) * 3.0
        z1_t = torch.randn((2, 1152, 1152), device=dev, dtype=torch.float32) * 3.0
        zh_ref, ph_ref = eager_hellinger_q05_4view_tta(z0_t, z1_t)
        zh_tri, ph_tri = fused_hellinger_q05_4view_tta(z0_t, z1_t)
        hel_prob_err = float((ph_tri - ph_ref).abs().max().item())
        hel_logit_err = float((zh_tri - zh_ref).abs().max().item())
        assert hel_prob_err <= 2e-6 and hel_logit_err <= 1e-5
        hel_eg_ms, _, _ = _cuda_median_ms(lambda: eager_hellinger_q05_4view_tta(z0_t, z1_t), warmup=8, reps=24)
        hel_tr_ms, _, _ = _cuda_median_ms(lambda: fused_hellinger_q05_4view_tta(z0_t, z1_t), warmup=8, reps=24)
        del tta_4v, f_tta, pm_tta, z0_t, z1_t
        torch.cuda.empty_cache()

    # 6. Live in-run `W=16` (`T=16` windowed chunked eval, `B=2` `[orig, hflip]`) timing on the SAME GB300 session
    #    (unpatched `model`, with instance-only `_get_block_causal_mask` cleaned up in `finally:`).
    live_w16: dict[str, Any] = {}
    touched_w16 = _bind_instance_asymkv_causal_mask(model)
    try:
        for res_w in (1024, 1152):
            fw = torch.randn((2, 16, 3, res_w, res_w), device=dev, dtype=torch.bfloat16) * 0.5
            pw = torch.zeros((2, 1, res_w, res_w), device=dev, dtype=torch.bfloat16)
            pw[:, :, res_w // 4 : (3 * res_w) // 4, res_w // 4 : (3 * res_w) // 4] = 1.0
            torch.cuda.reset_peak_memory_stats(dev)

            def _run_w16() -> None:
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = model(fw, pw)

            win_med, win_p10, win_p90 = _cuda_median_ms(_run_w16, warmup=2, reps=5)
            w16_peak_gib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**3)
            live_w16[f"{res_w}_B2_W16"] = {
                "window_16f_ms": round(win_med, 4),
                "window_16f_p10_p90_ms": [round(win_p10, 4), round(win_p90, 4)],
                "per_frame_stride16_ms": round(win_med / 16.0, 4),
                "per_frame_stride8_overlap_ms": round(win_med / 8.0, 4),
                "peak_alloc_gib": round(w16_peak_gib, 3),
            }
            del fw, pw
            torch.cuda.empty_cache()
    finally:
        _unbind_instance_asymkv_causal_mask(touched_w16)

    w16_4view_s16 = (
        float(live_w16["1024_B2_W16"]["per_frame_stride16_ms"])
        + float(live_w16["1152_B2_W16"]["per_frame_stride16_ms"])
        + hel_eg_ms
    )
    w16_4view_s8 = (
        float(live_w16["1024_B2_W16"]["per_frame_stride8_overlap_ms"])
        + float(live_w16["1152_B2_W16"]["per_frame_stride8_overlap_ms"])
        + hel_eg_ms
    )

    # 7. Exhaustive PTX gate AFTER all rollouts/timings so 100% of runtime-launched specializations are cross-checked!
    ptx_summary = compile_all_specializations(save_ptx_dir=ptx_dir)
    assert ptx_summary["pass"] is True and ptx_summary["unverified_runtime_ptx"] == []

    try:
        git_head = subprocess.check_output(
            ["git", "-C", str(_HERE.parents[1]), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        git_head = "unknown"

    try:
        ptxas_ver = subprocess.check_output(["ptxas", "--version"], text=True).strip().splitlines()[-1]
    except Exception:
        ptxas_ver = "unknown"

    dep_hashes: dict[str, str] = {}
    for dep_mod in (_ck_mod, _vos_models, _gmoe_layers):
        dep_f = getattr(dep_mod, "__file__", None)
        if dep_f and Path(dep_f).is_file():
            dep_hashes[Path(dep_f).name] = hashlib.sha256(Path(dep_f).read_bytes()).hexdigest()

    payload: dict[str, Any] = {
        "wave": "G28-B1",
        "version": "v4",
        "stale_sections": [],
        "title": "400M H4-K4 (Flagship v3 2H:2G:4A) T=1 O(1) Streaming Eval @ 1024^2/1152^2 + Hellinger q=0.50 TTA (sm_103a)",
        "git_head": git_head,
        "files_sha256": files_sha256(),
        "environment": {
            "gpu_name": torch.cuda.get_device_name(dev),
            "capability": list(torch.cuda.get_device_capability(dev)),
            "sm_count": int(torch.cuda.get_device_properties(dev).multi_processor_count),
            "torch_version": torch.__version__,
            "triton_version": getattr(triton, "__version__", "unknown"),
            "ptxas_version": ptxas_ver,
            "second_opt_origin": str(Path(_ck_mod.__file__).resolve()),
            "second_opt_file_sha256": dep_hashes,
        },
        "model": {
            "preset": "400m_flagship_v2_gmoe_h4k4_fastic2 (Flagship v3 causal_temporal=True)",
            "layer_pattern": [blk.kind for blk in model.blocks],
            "total_params": int(n_total_params),
            "k_mem": 16,
            "attended_kv_frames_cap": 16,
            "dynamic_kv_slots": 14,
            "temporal_contract": "FA3D KV bank <=16 frames (1 prompt + 14 retained + 1 current); Hyena bounded 16-tap causal ring; IC2 causal prefix prototypes; MFBank exact O(1) t0 + causal_best + 4-slot mature_prev (<=4 near-tied champions within 3.5e-7) + 15-slot recent ring",
        },
        "ptx_audit_sm103a": ptx_summary,
        "rollout_parity_T22_Kmem16_wrap": {
            "T_frames": 22,
            "resolution": "512x512",
            "batch_size": 2,
            "cudagraph_vs_eager_max_mask_abs": max_cg_vs_eager_mask,
            "cudagraph_vs_eager_max_occ_abs": max_cg_vs_eager_occ,
            "hyena_bf16_vs_fp32_ring_max_mask_abs": max_bf16_vs_fp32_ring_mask,
            "hyena_bf16_vs_fp32_ring_min_mask_cos": min_bf16_vs_fp32_ring_cos,
            "b2_vs_2xb1_tile_shape_max_diff": max_b2_vs_2xb1_diff,
            "b2_fixed_companion_perturbation_max_bleed": max_b2_companion_perturb_bleed,
            "unmodified_upstream_256sq_16f_vs_stream_mask_cos": unmod_256_cos,
            "unmodified_upstream_256sq_16f_vs_stream_max_abs": unmod_256_max_abs,
            "unmodified_upstream_512sq_16f_status": unmod_512_status,
            "instance_scoped_512sq_16f_vs_stream_fp32ring_mask_cos": full_clip_cos_16,
            "instance_scoped_512sq_16f_t15_exact_endpoint_cos": full_clip_t15_cos,
            "instance_scoped_512sq_16f_vs_stream_fp32ring_max_abs": full_clip_max_abs_16,
        },
        "live_w16_windowed_baseline_gb300": live_w16,
        "streaming_timings_gb300": timings,
        "hellinger_q05_tta_gb300": {
            "kernel_4view_eager_fp64_ms": round(hel_eg_ms, 5),
            "kernel_4view_triton_ms": round(hel_tr_ms, 5),
            "kernel_speedup_x": round(hel_eg_ms / hel_tr_ms, 2),
            "kernel_max_prob_err_vs_fp64": hel_prob_err,
            "kernel_max_logit_err_vs_fp64": hel_logit_err,
            "e2e_2view_1024_hflip_ms": round(tta_2v_med, 4),
            "e2e_2view_1024_hflip_p10_p90_ms": [round(tta_2v_p10, 4), round(tta_2v_p90, 4)],
            "e2e_2view_1024_hflip_fps": round(1000.0 / tta_2v_med, 2),
            "e2e_4view_1024_1152_hflip_ms": round(tta_4v_med, 4),
            "e2e_4view_1024_1152_hflip_p10_p90_ms": [round(tta_4v_p10, 4), round(tta_4v_p90, 4)],
            "e2e_4view_1024_1152_hflip_fps": round(1000.0 / tta_4v_med, 2),
            "e2e_4view_capture_peak_alloc_gib": round(tta_4v_cap_peak_gib, 3),
            "e2e_4view_steady_replay_peak_alloc_gib": round(tta_4v_steady_peak_gib, 3),
            "live_w16_stride16_4view_ms_per_frame": round(w16_4view_s16, 4),
            "live_w16_stride8_overlap_4view_ms_per_frame": round(w16_4view_s8, 4),
            "speedup_vs_live_w16_stride16_4view_x": round(w16_4view_s16 / tta_4v_med, 3),
            "speedup_vs_live_w16_stride8_overlap_4view_x": round(w16_4view_s8 / tta_4v_med, 3),
        },
        "stats_counters": get_g28b1_stats(),
        "wall_time_s": round(_time.perf_counter() - t_wall0, 2),
    }

    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main(argv: Sequence[str] | None = None) -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Wave G28-B1 400M Flagship v3 Streaming + Hellinger TTA (sm_103a)")
    parser.add_argument(
        "--out-json",
        type=str,
        default="/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g28b1_400m_stream_tta_gb300_bench.json",
    )
    parser.add_argument(
        "--ptx-dir",
        type=str,
        default="/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g28b1_ptx_sm103a",
    )
    parser.add_argument("--ptx-only", action="store_true", help="Run only compile_all_specializations PTX gate")
    args = parser.parse_args(argv)

    if args.ptx_only:
        res = compile_all_specializations(save_ptx_dir=args.ptx_dir)
        print(json.dumps(res, indent=2), flush=True)
        return
    res = run_gb300_benchmark(out_json=args.out_json, ptx_dir=args.ptx_dir)
    print(
        json.dumps(
            {
                "ptx_pass": res["ptx_audit_sm103a"]["pass"],
                "n_compiled": res["ptx_audit_sm103a"]["n_compiled"],
                "unverified_runtime_ptx": res["ptx_audit_sm103a"]["unverified_runtime_ptx"],
                "rollout_T22": res["rollout_parity_T22_Kmem16_wrap"],
                "live_w16": res["live_w16_windowed_baseline_gb300"],
                "timings": res["streaming_timings_gb300"],
                "hellinger_tta": res["hellinger_q05_tta_gb300"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
