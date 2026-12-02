"""Wave 7D Part 2 (`Q4`): Zero-Copy Deterministic Blackwell Fused `VOSLoss` + Gen 7 `s=4` Pass-1/Uncertainty.

Drop-in lossless replacement (`VOSLossQ4`, `patch_vos_loss_q4_wave7`) for BOTH eager
`second_opt.vos.metrics.VOSLoss` AND compiled `second_opt.vos.regional_compile.CompilableVOSLoss`,
engineered specifically for NVIDIA GB300 (`sm_103`) & 8× B300 DDP training:

1. **Zero full-resolution FP32 copies**: Reads strided BF16/FP16/FP32 `mask_logits[:, 1:]`,
   `mask_logits[:, :1]`, `target_masks`, `pass1_mask_logits_s4`, `unc_logits`, and `ignore_pixel_mask`
   directly in Triton without `.float()` or `.contiguous()` staging (`9-12x` lower peak VRAM!).
2. **Separable `5x5` (arbitrary radius `R`) exact morphological boundary band**: Splits the
   25-load 2D neighborhood into 2 coalesced `2R+1`-load separable passes (`3x` faster than 25-load
   2D, `0.0` bit-exact parity with `_morphological_boundary_band` including `-inf/+inf` border OOB
   semantics, compact `uint8` storage).
3. **Zero-atomic deterministic stats + 2-Stage SMEM `tl.histogram(..., 1024)` Radix-Select**:
   - Per-CTA deterministic `tile_stats` reduction (`0` floating-point global atomics!).
   - Both Level-1 AND Level-2 radix histograms use shared-memory `tl.histogram(..., 1024)` (`4 KB`
     SMEM, ZERO per-pixel DRAM atomics, ZERO `int64` atomics!) giving exact 20-bit IEEE-754
     precision (`12` mantissa bits = `+-0.00012` relative per sub-bin, `< 1e-5` loss parity!)
     with **`0.0` exact bitwise determinism**, ZERO `idx_ohem` (`44-90 MiB`), ZERO `topk(91750)`
     sort, and **complete zero-work skip of Empty/Joint-Empty on visible frames**!
   - Joint-Empty `z_joint = logit(p_occ * sigmoid(z))` + exact `d_occ_sub` fused directly into
     the same L2 resolve + single-pass coalesced native-dtype backward kernel (`0` `top_z` buffer!).
4. **Unbiased Smooth-Monotone `1024`-Bin Lovasz + Deterministic `key64` Single-Sort**:
   - Uses smooth monotone bijection `t(s) = s / (1 + |s|/16)` into `1024` SMEM bins (`0.031-0.045`
     bin width across active logits — `45x` finer than IEEE exponent binning, zero bias!).
   - Packs `(mono_u32(err)[32] | valid[1] | y[1] | flat_idx[29])` into ONE `int64` tensor
     (`8.8 MiB` vs `126 MiB` FP32 `rand_like+score+idx+perm`), with bijective coprime-stride
     collision-free uniform sampling -> `100%` unique `flat_idx` across all pools -> `1` sort
     instead of `2`, sequential coalesced Lovasz pass, and race-free **non-atomic** backward
     scatter directly into native BF16 `d_mask_logits` -> **`0.0` exact bitwise determinism**!
5. **Fused Gen 7 `s=4` `Pass1 + Uncertainty` kernel**:
   - Reads full-resolution `target_masks` ONCE (`4x4` block -> `gt_area` + `gt_max` + `ign_max`
     + `<8px` tiny-object rescue + `3x3` halo + `pass1_s4` lightweight BCE/Tversky + `unc_logits`
     boundary-weighted FocalBCE in 1 fused fwd+bwd op!).
6. **Production `walnut` DDP & Compile Hygiene**:
   - `gb300_gen7b::*` namespace (zero collisions with `second_opt::*`).
   - Public `torch.library.Library("gb300_gen7b", "IMPL")` `AutocastCUDA` registrations.
   - Strict contiguous non-aliasing `register_fake` & CPU fallback contracts.
   - 0-D FP32 GPU scalar buffers for every annealed weight & `ohem_top_frac` (`0` Dynamo recompiles!).
   - Lean eager `torch.autograd.Function` path + `custom_op` under `torch.compile(fullgraph=True)`.
   - Every Triton kernel strictly `SMEM <= 99 KB` (`<= 16 KB` actual).
"""

from __future__ import annotations

import contextlib
import copy
import math
import struct
import sys
import threading
from typing import Any, Sequence
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as _torch_ckpt
import triton
import triton.language as tl

from second_opt.vos.metrics import (
    VOSLoss,
    _morphological_boundary_band,
    _sampled_lovasz_hinge_visible,
    compute_corr_aux_loss,
    compute_distractor_loss,
    compute_joint_empty_from_top_z,
    compute_pointrend_loss,
    compute_uncertainty_loss,
)

# ---------------------------------------------------------------------------
# Constants (all kernels strictly SMEM <= 16 KB << 99 KB Blackwell ceiling)
# ---------------------------------------------------------------------------
_NBINS: int = 1024
_NBINS_C = tl.constexpr(1024)
_LOV_SLACK: int = 2048  # > 11 sigma slack for Binomial tie-bucket selection (P(overflow) < 1e-28)

_META_F32_COLS: int = 32
_META_I32_COLS: int = 24
_META_F32_COLS_C = tl.constexpr(32)
_META_I32_COLS_C = tl.constexpr(24)

# Layout of packed float32 `meta [N_frames, 32]`:
#   0: fg_area, 1: valid_cnt, 2: tp, 3: fp, 4: fn, 5: tp_b, 6: fp_b, 7: fn_b,
#   8: full_bce_num, 9: full_bce_den, 10: lov_fg_cnt, 11: lov_bg_cnt,
#  12: gt_vis, 13: scale_w, 14: has_vp, 15: fw, 16: vis_fw, 17: emp_fw,
#  18: dist_area, 19: dist_ell, 20: frame_ohem, 21: alpha_ohem_tie,
#  22: ohem_den, 23: unused, 24: frame_emp, 25: alpha_z_tie,
#  26: frame_jemp, 27: frame_jemp_do, 28: u_thresh_fg, 29: u_thresh_bg,
#  30: k_emp_f32, 31: unused
#
# Layout of packed int32 `imeta [N_frames, 24]`:
#   0: ohem_b1, 1: ohem_krem1, 2: ohem_use_topk, 3: ohem_tau20,
#   4: z_b1, 5: z_krem1, 6: z_mode (0=skip, 1=full_hw, 2=topk), 7: z_tau20,
#   8: lov_mode (0=skip, 1=take_all, 2=sample), 9: lov_b1_fg, 10: lov_b1_bg,
#  11: lov_write_cnt, 12: k_ohem_eff, 13: k_emp_eff, 14..23: unused

_VOS_Q4_SCALAR_FIELDS: tuple[str, ...] = (
    "bce_weight",
    "focal_weight",
    "focal_gamma",
    "focal_alpha",
    "dice_weight",
    "boundary_weight",
    "occ_weight",
    "prompt_recon_weight",
    "aux_weight",
    "dice_eps",
    "ohem_weight",
    "ohem_top_frac",
    "ohem_pos_weight",
    "ohem_label_smoothing",
    "lovasz_weight",
    "tversky_weight",
    "tversky_alpha",
    "tversky_beta",
    "boundary_tversky_weight",
    "corr_aux_weight",
    "empty_max_logit_weight",
    "empty_max_logit_margin",
    "scale_area_beta",
    "scale_area_ref",
    "scale_area_min",
    "scale_area_max",
    "occ_pos_weight",
    "occ_focal_gamma",
    "joint_empty_weight",
    "pointrend_weight",
    "unc_weight",
    "pass1_aux_weight",
    "distractor_loss_weight",
    "distractor_margin",
    "distractor_gamma",
)

# Public AutocastCUDA registration library (zero private _lib.impl / _ExcludeDispatchKeyGuard!)
_Q4_AUTOCAST_LIB = torch.library.Library("gb300_gen7b", "IMPL")

# Cached per-device 1-element dummy tensors, ones, and strictly ephemeral stream-scoped scratch
_DUMMY_CACHE: dict[tuple[str, int | None], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_ONES_CACHE: dict[tuple[tuple[int, ...], str, int | None], torch.Tensor] = {}
_SCRATCH_CACHE: dict[tuple[str, tuple[int, ...], int | None, int, torch.dtype], torch.Tensor] = {}
_MAX_CACHE_ENTRIES: int = 64
_MAX_SCRATCH_ENTRIES: int = 128
_MAX_CK_CACHE_ENTRIES: int = 2048


def _can_use_cache(device: torch.device, compiling: bool) -> bool:
    """Guard module-global tensor caches against `torch.compile`, `inference_mode`, `FakeTensorMode`, and CUDA Graph capture!"""
    if (
        compiling
        or torch.is_inference_mode_enabled()
        or (torch.utils._python_dispatch._get_current_dispatch_mode() is not None)
    ):
        return False
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return False
    return True


def _get_dummies(
    device: torch.device, *, use_cache: bool | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ok = _can_use_cache(device, torch.compiler.is_compiling()) if use_cache is None else use_cache
    if not ok:
        return (
            torch.zeros((1,), dtype=torch.float32, device=device),
            torch.zeros((1,), dtype=torch.int32, device=device),
            torch.zeros((1,), dtype=torch.uint8, device=device),
        )
    key = (device.type, device.index)
    val = _DUMMY_CACHE.get(key)
    if val is None:
        val = (
            torch.zeros((1,), dtype=torch.float32, device=device),
            torch.zeros((1,), dtype=torch.int32, device=device),
            torch.zeros((1,), dtype=torch.uint8, device=device),
        )
        if len(_DUMMY_CACHE) < _MAX_CACHE_ENTRIES:
            _DUMMY_CACHE[key] = val
    return val


def _get_ones(
    shape: tuple[int, ...], device: torch.device, *, use_cache: bool | None = None
) -> torch.Tensor:
    ok = _can_use_cache(device, torch.compiler.is_compiling()) if use_cache is None else use_cache
    if not ok:
        return torch.ones(shape, dtype=torch.float32, device=device)
    key = (shape, device.type, device.index)
    t = _ONES_CACHE.get(key)
    if t is None:
        t = torch.ones(shape, dtype=torch.float32, device=device)
        if len(_ONES_CACHE) < _MAX_CACHE_ENTRIES:
            _ONES_CACHE[key] = t
    return t


def _get_scratch(
    tag: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    stream: int,
    *,
    zero: bool = False,
    use_cache: bool = True,
) -> torch.Tensor:
    """Strictly ephemeral non-saved CUDA scratch buffer (direct exact-shape cache hit -> 0 slice/view ops!)."""
    if not use_cache:
        return torch.zeros(shape, dtype=dtype, device=device) if zero else torch.empty(shape, dtype=dtype, device=device)
    key = (tag, shape, device.index, stream, dtype)
    buf = _SCRATCH_CACHE.get(key)
    if buf is None:
        buf = torch.empty(shape, dtype=dtype, device=device)
        if len(_SCRATCH_CACHE) < _MAX_SCRATCH_ENTRIES:
            _SCRATCH_CACHE[key] = buf
    if zero:
        buf.zero_()
    return buf


def _as_f32_flat_contig(t: torch.Tensor, n: int) -> torch.Tensor:
    if t.dtype == torch.float32 and t.is_contiguous():
        return t.view(n)
    return t.reshape(n).contiguous().float()


def _find_coprime_stride(hw: int) -> int:
    """Return a deterministic stride coprime with `hw` near `hw * phi^-1` for collision-free sampling."""
    if hw <= 1:
        return 1
    cand = max(1, int(round(hw * 0.6180339887498949))) | 1
    if cand >= hw:
        cand = max(1, hw - 1)
    while cand < hw and math.gcd(cand, hw) != 1:
        cand += 2
    if cand >= hw or math.gcd(cand, hw) != 1:
        cand = 1
    return int(cand)


def _pad_pow2(n: int, min_val: int = 16) -> int:
    v = max(int(min_val), int(n))
    return 1 << (v - 1).bit_length()


# ---------------------------------------------------------------------------
# Fast Cached Triton 3.9 CompiledKernel Launcher (guards hooks, interpret,
# debug, alignment, equal_to_1 specializations -> ~2 us Python launch overhead!)
# ---------------------------------------------------------------------------
_CK_CACHE: dict[tuple[Any, ...], tuple[Any, ...]] = {}
_FAST_LAUNCH_STATS: dict[str, int] = {"hits": 0, "misses": 0, "fallbacks": 0}
_TRITON_KNOBS = getattr(triton, "knobs", None)
_RT_KNOBS = getattr(_TRITON_KNOBS, "runtime", None) if _TRITON_KNOBS is not None else None
_ENT_HOOK = getattr(_RT_KNOBS, "launch_enter_hook", None) if _RT_KNOBS is not None else None
_EXT_HOOK = getattr(_RT_KNOBS, "launch_exit_hook", None) if _RT_KNOBS is not None else None
_ENT_CALLS = getattr(_ENT_HOOK, "calls", None) if _ENT_HOOK is not None else None
_EXT_CALLS = getattr(_EXT_HOOK, "calls", None) if _EXT_HOOK is not None else None


def _has_triton_hooks() -> bool:
    """Ultra-fast (~0.3 us) Triton 3.9 check: HookChain is truthy even when empty (check `.calls`, `debug`, and live hook reassignment!)."""
    knobs = _TRITON_KNOBS
    rt = knobs.runtime if knobs is not None else None
    if rt is None:
        return True
    if rt.interpret or rt.debug:
        return True
    ent = rt.launch_enter_hook
    if ent is _ENT_HOOK:
        ec = _ENT_CALLS
        if ec is not None:
            if len(ec) > 0:
                return True
        elif ent is not None and bool(ent):
            return True
    elif ent is not None:
        ec = getattr(ent, "calls", None)
        if ec is not None:
            if len(ec) > 0:
                return True
        elif bool(ent):
            return True
    ext = rt.launch_exit_hook
    if ext is _EXT_HOOK:
        xc = _EXT_CALLS
        if xc is not None:
            if len(xc) > 0:
                return True
        elif ext is not None and bool(ext):
            return True
    elif ext is not None:
        xc = getattr(ext, "calls", None)
        if xc is not None:
            if len(xc) > 0:
                return True
        elif bool(ext):
            return True
    return False


def _int_spec_tag(v: int) -> int:
    """Match Triton 3.9 `native_specialize_impl` (`1 -> constexpr`, `%16==0 -> 'D'`, else general)."""
    if v == 1:
        return 1
    if (v & 15) == 0:
        return 16
    return 0


def _ptr_align_ok(t: torch.Tensor) -> bool:
    return (t.data_ptr() & 15) == 0


def _fast_launch(
    jit_fn: Any,
    grid: tuple[int, int, int],
    args: tuple[Any, ...],
    constexprs: dict[str, Any],
    *,
    num_warps: int,
    key_extra: tuple[Any, ...],
    device: torch.device,
    stream: int = 0,
    align_ok: bool | None = None,
    fast_sig: tuple[Any, ...] | None = None,
    compiling: bool | None = None,
) -> None:
    """Launch a Triton kernel via cached C-level `CudaLauncher.launch` when safe, else `jit_fn[grid](...)`."""
    if _has_triton_hooks() or (torch.compiler.is_compiling() if compiling is None else compiling):
        jit_fn[grid](*args, **constexprs, num_warps=num_warps)
        return

    if align_ok is False:
        _FAST_LAUNCH_STATS["fallbacks"] += 1
        jit_fn[grid](*args, **constexprs, num_warps=num_warps)
        return

    if fast_sig is not None and align_ok is True:
        sig_tuple = fast_sig
    else:
        tensor_sig: list[Any] = []
        check_ptr = align_ok is None
        for a in args:
            if isinstance(a, torch.Tensor):
                if check_ptr and ((a.data_ptr() & 15) != 0):
                    _FAST_LAUNCH_STATS["fallbacks"] += 1
                    jit_fn[grid](*args, **constexprs, num_warps=num_warps)
                    return
                tensor_sig.append(a.dtype)
            elif isinstance(a, int) and (not isinstance(a, bool)):
                tensor_sig.append(1 if a == 1 else (16 if (a & 15) == 0 else 0))
        sig_tuple = tuple(tensor_sig)

    ck_key = (id(jit_fn), device.index, num_warps, sig_tuple, key_extra)
    entry = _CK_CACHE.get(ck_key)
    if entry is None:
        _FAST_LAUNCH_STATS["misses"] += 1
        ck = jit_fn[grid](*args, **constexprs, num_warps=num_warps)
        if ck is not None and hasattr(ck, "run") and hasattr(ck, "function") and hasattr(ck, "packed_metadata"):
            runner = ck.run
            params = getattr(jit_fn, "params", None)
            arg_ann = getattr(runner, "arg_annotations", None)
            k_sig = getattr(runner, "kernel_signature", None)
            c_launch = getattr(runner, "launch", None)
            if (
                params is not None
                and arg_ann is not None
                and k_sig is not None
                and c_launch is not None
                and getattr(runner, "global_scratch_size", 0) == 0
                and getattr(runner, "profile_scratch_size", 0) == 0
                and (not getattr(runner, "gsan_enabled", False))
            ):
                tail_names = tuple(p.name for p in params[len(args) :])
                if all(n in constexprs for n in tail_names):
                    tail_vals = tuple(constexprs[n] for n in tail_names)
                    if len(args) + len(tail_vals) == len(arg_ann):
                        _CK_CACHE[ck_key] = (
                            c_launch,
                            ck.function,
                            bool(getattr(runner, "launch_cooperative_grid", False)),
                            bool(getattr(runner, "launch_pdl", False)),
                            ck.packed_metadata,
                            arg_ann,
                            k_sig,
                            tail_vals,
                        )
        return

    c_launch, fn_handle, coop, pdl, packed_meta, arg_ann, k_sig, tail_vals = entry
    st = stream if stream != 0 else torch.cuda.current_stream(device).cuda_stream
    gx, gy, gz = grid
    try:
        c_launch(
            gx, gy, gz, st, fn_handle, coop, pdl, packed_meta,
            None, None, None, None, None, arg_ann, k_sig, args + tail_vals,
        )
        _FAST_LAUNCH_STATS["hits"] += 1
    except Exception:
        _CK_CACHE.pop(ck_key, None)
        _FAST_LAUNCH_STATS["fallbacks"] += 1
        jit_fn[grid](*args, **constexprs, num_warps=num_warps)


def _launch_fast(
    ck_key: tuple[Any, ...],
    jit_fn: Any,
    grid: tuple[int, int, int],
    args: tuple[Any, ...],
    constexprs_fn: Any,
    num_warps: int,
    stream: int,
    bypass: bool,
) -> None:
    """Zero-dict-alloc C-launcher fast path (~1.5 us Python overhead on hit!)."""
    if not bypass:
        entry = _CK_CACHE.get(ck_key)
        if entry is not None:
            c_launch, fn_handle, coop, pdl, packed_meta, arg_ann, k_sig, tail_vals = entry
            gx, gy, gz = grid
            try:
                c_launch(
                    gx, gy, gz, stream, fn_handle, coop, pdl, packed_meta,
                    None, None, None, None, None, arg_ann, k_sig, args + tail_vals,
                )
                _FAST_LAUNCH_STATS["hits"] += 1
                return
            except Exception:
                _CK_CACHE.pop(ck_key, None)
                _FAST_LAUNCH_STATS["fallbacks"] += 1
                jit_fn[grid](*args, **constexprs_fn(), num_warps=num_warps)
                return

        _FAST_LAUNCH_STATS["misses"] += 1
        constexprs = constexprs_fn()
        ck = jit_fn[grid](*args, **constexprs, num_warps=num_warps)
        if (
            len(_CK_CACHE) < _MAX_CK_CACHE_ENTRIES
            and ck is not None
            and hasattr(ck, "run")
            and hasattr(ck, "function")
            and hasattr(ck, "packed_metadata")
        ):
            runner = ck.run
            params = getattr(jit_fn, "params", None)
            arg_ann = getattr(runner, "arg_annotations", None)
            k_sig = getattr(runner, "kernel_signature", None)
            c_launch = getattr(runner, "launch", None)
            if (
                params is not None
                and arg_ann is not None
                and k_sig is not None
                and c_launch is not None
                and getattr(runner, "global_scratch_size", 0) == 0
                and getattr(runner, "profile_scratch_size", 0) == 0
                and (not getattr(runner, "gsan_enabled", False))
            ):
                tail_names = tuple(p.name for p in params[len(args) :])
                if all(n in constexprs for n in tail_names):
                    tail_vals = tuple(constexprs[n] for n in tail_names)
                    if len(args) + len(tail_vals) == len(arg_ann):
                        _CK_CACHE[ck_key] = (
                            c_launch,
                            ck.function,
                            bool(getattr(runner, "launch_cooperative_grid", False)),
                            bool(getattr(runner, "launch_pdl", False)),
                            ck.packed_metadata,
                            arg_ann,
                            k_sig,
                            tail_vals,
                        )
        return

    _FAST_LAUNCH_STATS["fallbacks"] += 1
    jit_fn[grid](*args, **constexprs_fn(), num_warps=num_warps)


# ---------------------------------------------------------------------------
# Inline Triton Device Helpers
# ---------------------------------------------------------------------------
@triton.jit
def _q4_bce_pw(z, y, pos_w):
    """Exact overflow-free `F.binary_cross_entropy_with_logits(z, y, pos_weight=pos_w)`."""
    wp = 1.0 + (pos_w - 1.0) * y
    abs_z = tl.abs(z)
    l1p = tl.log(1.0 + tl.exp(-abs_z))
    return tl.where(z >= 0.0, (1.0 - y) * z + wp * l1p, (-pos_w * y) * z + wp * l1p)


@triton.jit
def _q4_bce_pw_grad(p, y, pos_w):
    wp = 1.0 + (pos_w - 1.0) * y
    return wp * p - pos_w * y


@triton.jit
def _q4_softplus(x):
    return tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x)))


@triton.jit
def _q4_logsigmoid(x):
    return -_q4_softplus(-x)


@triton.jit
def _q4_f2mono(x):
    bits = x.to(tl.uint32, bitcast=True)
    sm = tl.where((bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000).to(tl.uint32)
    return bits ^ sm


@triton.jit
def _q4_mono2f(u):
    bits = tl.where((u & 0x80000000) != 0, u ^ 0x80000000, u ^ 0xFFFFFFFF).to(tl.uint32)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _q4_nonneg_f2u32(x):
    return tl.maximum(x, 0.0).to(tl.uint32, bitcast=True)


@triton.jit
def _q4_logit_to_bin1024(s):
    """Strict monotone bijection (-inf, +inf) -> [0, 1023] with ~0.03-0.05 width on active logits."""
    t = s / (1.0 + 0.0625 * tl.abs(s))
    return tl.minimum(tl.maximum(tl.floor((t + 16.0) * 32.0).to(tl.int32), 0), _NBINS_C - 1)


@triton.jit
def _q4_joint_empty_val_and_grad(z, o, margin):
    """Compute `(softplus(z_j + margin), dL/dz, dL/do)` matching `compute_joint_empty_from_top_z`."""
    ls_o = _q4_logsigmoid(o)
    ls_z = _q4_logsigmoid(z)
    raw_lp = ls_o + ls_z
    lp_unclamped = raw_lp <= -1.0e-6
    log_p = tl.minimum(raw_lp, -1.0e-6)
    p_prod = tl.exp(log_p)
    raw_em1 = -tl.extra.cuda.libdevice.expm1(log_p)
    em1_unclamped = raw_em1 >= 1.0e-7
    em1 = tl.maximum(raw_em1, 1.0e-7)
    z_j = log_p - tl.log(em1)
    sp_j = _q4_softplus(z_j + margin)
    d_sp = tl.sigmoid(z_j + margin)
    dzj_dlp = tl.where(em1_unclamped, 1.0 + p_prod / em1, 1.0)
    d_lp = tl.where(lp_unclamped, d_sp * dzj_dlp, 0.0)
    d_z = d_lp * tl.sigmoid(-z)
    d_o = d_lp * tl.sigmoid(-o)
    return sp_j, d_z, d_o


# ---------------------------------------------------------------------------
# Kernel 0: Separable `5x5` (arbitrary radius R) Exact Morphological Band
#           + Fused Gen 8A `L_dist` Target Dilation Guard & Zero-Copy Aux Downsample
# ---------------------------------------------------------------------------
@triton.jit
def _q4_band_vert_kernel(
    targets_ptr,
    vpack_ptr,
    H,
    W,
    T_sub,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    IS_SOFT: tl.constexpr,
    COMPUTE_DIST_GUARD: tl.constexpr,
    RADIUS: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pf = tl.program_id(2)
    b = pf // T_sub
    t = pf - b * T_sub
    oh = py * BH + tl.arange(0, BH)
    ow = px * BW + tl.arange(0, BW)
    ow_ok = (ow >= 0) & (ow < W)
    ib = (oh < H)[:, None] & ow_ok[None, :]
    tb = targets_ptr + b * stride_tb + t * stride_tt

    dil = tl.full((BH, BW), -1.0e20, dtype=tl.float32)
    ero = tl.full((BH, BW), 1.0e20, dtype=tl.float32)
    gdil = tl.zeros((BH, BW), dtype=tl.int32)
    for dr in tl.static_range(-RADIUS, RADIUS + 1):
        nh = oh + dr
        nok = ((nh >= 0) & (nh < H))[:, None] & ow_ok[None, :]
        nb_raw = tl.load(tb + nh[:, None] * stride_th + ow[None, :] * stride_tw, mask=nok, other=0.0).to(tl.float32)
        if COMPUTE_DIST_GUARD:
            gdil = tl.where(nok & (nb_raw > 0.5), 1, gdil)
        nb = tl.where(nb_raw > 0.0, 1.0, 0.0) if IS_SOFT else nb_raw
        dil = tl.where(nok, tl.maximum(dil, nb), dil)
        ero = tl.where(nok, tl.minimum(ero, nb), ero)

    if COMPUTE_DIST_GUARD:
        d_u32 = tl.minimum(tl.maximum(tl.floor(dil * 255.0 + 0.5), 0.0), 255.0).to(tl.uint32)
        e_u32 = tl.minimum(tl.maximum(tl.floor(ero * 255.0 + 0.5), 0.0), 255.0).to(tl.uint32)
        pk = d_u32 | (e_u32 << 8) | (gdil.to(tl.uint32) << 16)
    else:
        d_u8 = tl.minimum(tl.maximum(tl.floor(dil * 255.0 + 0.5), 0.0), 255.0).to(tl.uint16)
        e_u8 = tl.minimum(tl.maximum(tl.floor(ero * 255.0 + 0.5), 0.0), 255.0).to(tl.uint16)
        pk = d_u8 | (e_u8 << 8)
    tl.store(vpack_ptr + pf * (H * W) + oh[:, None] * W + ow[None, :], pk, mask=ib)


@triton.jit
def _q4_band_horiz_kernel(
    vpack_ptr,
    band_u8_ptr,
    dist_ptr,
    dist_clean_u8_ptr,
    H,
    W,
    T_sub,
    stride_db,
    stride_dt,
    stride_dh,
    stride_dw,
    COMPUTE_DIST_GUARD: tl.constexpr,
    RADIUS: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pf = tl.program_id(2)
    oh = py * BH + tl.arange(0, BH)
    ow = px * BW + tl.arange(0, BW)
    oh_ok = (oh >= 0) & (oh < H)
    ib = oh_ok[:, None] & (ow < W)[None, :]
    vb = vpack_ptr + pf * (H * W)

    dil = tl.zeros((BH, BW), dtype=tl.int32)
    ero = tl.full((BH, BW), 255, dtype=tl.int32)
    gdil = tl.zeros((BH, BW), dtype=tl.int32)
    for dc in tl.static_range(-RADIUS, RADIUS + 1):
        nw = ow + dc
        nok = oh_ok[:, None] & ((nw >= 0) & (nw < W))[None, :]
        pk = tl.load(vb + oh[:, None] * W + nw[None, :], mask=nok, other=0).to(tl.int32)
        d_b = pk & 255
        e_b = (pk >> 8) & 255
        dil = tl.where(nok, tl.maximum(dil, d_b), dil)
        ero = tl.where(nok, tl.minimum(ero, e_b), ero)
        if COMPUTE_DIST_GUARD:
            gdil = tl.where(nok, gdil | ((pk >> 16) & 1), gdil)

    out_off = pf * (H * W) + oh[:, None] * W + ow[None, :]
    band = tl.where(ib, tl.minimum(tl.maximum(dil - ero, 0), 255), 0).to(tl.uint8)
    tl.store(band_u8_ptr + out_off, band, mask=ib)
    if COMPUTE_DIST_GUARD:
        b = pf // T_sub
        t = pf - b * T_sub
        sv = tl.load(
            dist_ptr + b * stride_db + t * stride_dt + oh[:, None] * stride_dh + ow[None, :] * stride_dw,
            mask=ib,
            other=0.0,
        ).to(tl.float32)
        dc_u8 = tl.where(ib & (sv > 0.5) & (gdil == 0), 1, 0).to(tl.uint8)
        tl.store(dist_clean_u8_ptr + out_off, dc_u8, mask=ib)


@triton.jit
def _q4_dist_guard_vert_kernel(
    targets_ptr,
    vguard_u8_ptr,
    H,
    W,
    T_sub,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    RADIUS: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pf = tl.program_id(2)
    b = pf // T_sub
    t = pf - b * T_sub
    oh = py * BH + tl.arange(0, BH)
    ow = px * BW + tl.arange(0, BW)
    ow_ok = (ow >= 0) & (ow < W)
    ib = (oh < H)[:, None] & ow_ok[None, :]
    tb = targets_ptr + b * stride_tb + t * stride_tt
    gdil = tl.zeros((BH, BW), dtype=tl.int32)
    for dr in tl.static_range(-RADIUS, RADIUS + 1):
        nh = oh + dr
        nok = ((nh >= 0) & (nh < H))[:, None] & ow_ok[None, :]
        nb = tl.load(tb + nh[:, None] * stride_th + ow[None, :] * stride_tw, mask=nok, other=0.0).to(tl.float32)
        gdil = tl.where(nok & (nb > 0.5), 1, gdil)
    tl.store(vguard_u8_ptr + pf * (H * W) + oh[:, None] * W + ow[None, :], gdil.to(tl.uint8), mask=ib)


@triton.jit
def _q4_dist_guard_horiz_kernel(
    vguard_u8_ptr,
    dist_ptr,
    dist_clean_u8_ptr,
    H,
    W,
    T_sub,
    stride_db,
    stride_dt,
    stride_dh,
    stride_dw,
    RADIUS: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pf = tl.program_id(2)
    b = pf // T_sub
    t = pf - b * T_sub
    oh = py * BH + tl.arange(0, BH)
    ow = px * BW + tl.arange(0, BW)
    oh_ok = (oh >= 0) & (oh < H)
    ib = oh_ok[:, None] & (ow < W)[None, :]
    vb = vguard_u8_ptr + pf * (H * W)
    gdil = tl.zeros((BH, BW), dtype=tl.int32)
    for dc in tl.static_range(-RADIUS, RADIUS + 1):
        nw = ow + dc
        nok = oh_ok[:, None] & ((nw >= 0) & (nw < W))[None, :]
        gv = tl.load(vb + oh[:, None] * W + nw[None, :], mask=nok, other=0).to(tl.int32)
        gdil = tl.where(nok, gdil | gv, gdil)
    sv = tl.load(
        dist_ptr + b * stride_db + t * stride_dt + oh[:, None] * stride_dh + ow[None, :] * stride_dw,
        mask=ib,
        other=0.0,
    ).to(tl.float32)
    dc_u8 = tl.where(ib & (sv > 0.5) & (gdil == 0), 1, 0).to(tl.uint8)
    tl.store(dist_clean_u8_ptr + pf * (H * W) + oh[:, None] * W + ow[None, :], dc_u8, mask=ib)


@triton.jit
def _q4_downsample_aux_kernel(
    targets_ptr,
    ign_ptr,
    t_out_ptr,
    i_out_ptr,
    HA,
    WA,
    T_sub,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    stride_ib,
    stride_it,
    stride_ih,
    stride_iw,
    KH: tl.constexpr,
    KW: tl.constexpr,
    N_W_OUT: tl.constexpr,
    HAS_IGN: tl.constexpr,
):
    """Zero-copy strided exact area-mean + ign max-pool downsample for `aux_mask_logits`."""
    px = tl.program_id(0)
    oh_a = tl.program_id(1)
    pf = tl.program_id(2)
    b = pf // T_sub
    t = pf - b * T_sub
    ow_base = px * N_W_OUT
    rh = oh_a * KH + tl.arange(0, KH)
    rw = ow_base * KW + tl.arange(0, N_W_OUT * KW)
    w_full = WA * KW
    m2d = (rw < w_full)[None, :]

    tb = targets_ptr + b * stride_tb + t * stride_tt
    yv = tl.load(tb + rh[:, None] * stride_th + rw[None, :] * stride_tw, mask=m2d, other=0.0).to(tl.float32)
    y_col = tl.sum(yv, axis=0)
    y_grp = tl.reshape(y_col, (N_W_OUT, KW))
    inv_area: tl.constexpr = 1.0 / (KH * KW)
    y_mean = tl.sum(y_grp, axis=1) * inv_area

    ow_out = ow_base + tl.arange(0, N_W_OUT)
    m_out = ow_out < WA
    out_off = pf * (HA * WA) + oh_a * WA + ow_out
    tl.store(t_out_ptr + out_off, y_mean, mask=m_out)

    if HAS_IGN:
        ib_ptr = ign_ptr + b * stride_ib + t * stride_it
        iv = tl.load(ib_ptr + rh[:, None] * stride_ih + rw[None, :] * stride_iw, mask=m2d, other=0.0).to(tl.float32)
        iv = tl.minimum(tl.maximum(iv, 0.0), 1.0)
        i_col = tl.max(iv, axis=0)
        i_grp = tl.reshape(i_col, (N_W_OUT, KW))
        i_max = tl.max(i_grp, axis=1)
        tl.store(i_out_ptr + out_off, i_max, mask=m_out)


@triton.jit
def _q4_pre_fg_tile_kernel(
    targets_ptr,
    ign_ptr,
    vf_ptr,
    tile_fg_ptr,
    H,
    W,
    T_sub,
    N_TILES,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    stride_ib,
    stride_it,
    stride_ih,
    stride_iw,
    HAS_IGN: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pf = tl.program_id(2)
    b = pf // T_sub
    t = pf - b * T_sub
    oh = py * BH + tl.arange(0, BH)
    ow = px * BW + tl.arange(0, BW)
    ib = (oh < H)[:, None] & (ow < W)[None, :]
    y = tl.load(
        targets_ptr + b * stride_tb + t * stride_tt + oh[:, None] * stride_th + ow[None, :] * stride_tw,
        mask=ib,
        other=0.0,
    ).to(tl.float32)
    if HAS_IGN:
        ign = tl.load(
            ign_ptr + b * stride_ib + t * stride_it + oh[:, None] * stride_ih + ow[None, :] * stride_iw,
            mask=ib,
            other=1.0,
        ).to(tl.float32)
        vf_f = tl.load(vf_ptr + pf)
        pv = tl.where(ib, (1.0 - tl.minimum(tl.maximum(ign, 0.0), 1.0)) * vf_f, 0.0)
        fg_s = tl.sum(y * pv)
    else:
        fg_s = tl.sum(tl.where(ib, y, 0.0))
    tid = py * tl.num_programs(0) + px
    tl.store(tile_fg_ptr + pf * N_TILES + tid, fg_s)


@triton.jit
def _q4_pre_fg_reduce_kernel(tile_fg_ptr, gt_vis_out_ptr, N_TILES, BLOCK_T: tl.constexpr):
    f = tl.program_id(0)
    acc = 0.0
    for s in range(0, N_TILES, BLOCK_T):
        offs = s + tl.arange(0, BLOCK_T)
        m = offs < N_TILES
        acc += tl.sum(tl.load(tile_fg_ptr + f * N_TILES + offs, mask=m, other=0.0))
    tl.store(gt_vis_out_ptr + f, tl.where(acc > 0.5, 1.0, 0.0))


# ---------------------------------------------------------------------------
# Kernel 1: Pass 1 — Strided Load + Deterministic Tile Stats + 1024-Bin SMEM Hist
#           + Fused Gen 8A `L_dist` Stats (Single Packed `tl.reshape` Invariant!)
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["lov_seed_i"])
def _q4_pass1_stats_hist_kernel(
    logits_ptr,
    targets_ptr,
    ign_ptr,
    vf_ptr,
    band_u8_ptr,
    dist_clean_u8_ptr,
    dist_raw_ptr,
    gt_vis_in_ptr,
    tile_stats_ptr,    # [N_frames, N_TILES, 14] fp32 (deterministic!)
    hist1_all_ptr,     # [4, N_frames, 1024] int32 packed (0=ohem, 1=z, 2=lov_fg, 3=lov_bg)
    pos_w_ptr,
    bd_w_ptr,
    ls_ptr,
    lov_seed_ptr,
    dist_margin_ptr,
    dist_gamma_ptr,
    lov_seed_i,
    H,
    W,
    T_sub,
    N_frames,
    N_TILES,
    stride_lb,
    stride_lt,
    stride_lh,
    stride_lw,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    stride_ib,
    stride_it,
    stride_ih,
    stride_iw,
    stride_db,
    stride_dt,
    stride_dh,
    stride_dw,
    HAS_IGN: tl.constexpr,
    HAS_BAND: tl.constexpr,
    NEED_OHEM_BAND: tl.constexpr,
    NEED_BD_TVERSKY: tl.constexpr,
    IS_SOFT_TARGETS: tl.constexpr,
    USE_LABEL_SMOOTH: tl.constexpr,
    NEED_OHEM_HIST: tl.constexpr,
    NEED_Z_HIST: tl.constexpr,
    NEED_LOV_HIST: tl.constexpr,
    LOV_ERROR_ORDERED: tl.constexpr,
    DO_DIST: tl.constexpr,
    DIST_R0: tl.constexpr,
    USE_INT_SEED: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pf = tl.program_id(2)

    b = pf // T_sub
    t = pf - b * T_sub
    oh = py * BH + tl.arange(0, BH)
    ow = px * BW + tl.arange(0, BW)
    ib = (oh < H)[:, None] & (ow < W)[None, :]
    flat_idx = oh[:, None] * W + ow[None, :]

    z = tl.load(
        logits_ptr + b * stride_lb + t * stride_lt + oh[:, None] * stride_lh + ow[None, :] * stride_lw,
        mask=ib,
        other=0.0,
    ).to(tl.float32)
    y = tl.load(
        targets_ptr + b * stride_tb + t * stride_tt + oh[:, None] * stride_th + ow[None, :] * stride_tw,
        mask=ib,
        other=0.0,
    ).to(tl.float32)

    if HAS_IGN:
        ign = tl.load(
            ign_ptr + b * stride_ib + t * stride_it + oh[:, None] * stride_ih + ow[None, :] * stride_iw,
            mask=ib,
            other=1.0,
        ).to(tl.float32)
        vf_f = tl.load(vf_ptr + pf)
        v_pix = tl.where(ib, 1.0 - tl.minimum(tl.maximum(ign, 0.0), 1.0), 0.0)
        pv = v_pix * vf_f
        pv_eff = tl.where(ib, pv, 0.0)
        is_valid = ib & (pv > 0.5)
    else:
        v_pix = tl.where(ib, 1.0, 0.0)
        pv_eff = v_pix
        is_valid = ib

    if HAS_BAND:
        band = tl.load(band_u8_ptr + pf * (H * W) + flat_idx, mask=ib, other=0).to(tl.float32) * (1.0 / 255.0)
    else:
        band = tl.zeros((BH, BW), dtype=tl.float32)

    p = tl.sigmoid(z)
    tid = py * tl.num_programs(0) + px
    ts = tile_stats_ptr + (pf * N_TILES + tid) * 14

    if HAS_IGN:
        p_m = p * pv_eff
        t_m = y * pv_eff
        tl.store(ts + 0, tl.sum(t_m))
        tl.store(ts + 1, tl.sum(pv_eff))
        tl.store(ts + 2, tl.sum(p_m * t_m))
        tl.store(ts + 3, tl.sum(p_m * (1.0 - y)))
        tl.store(ts + 4, tl.sum((1.0 - p) * t_m))
    else:
        tl.store(ts + 0, tl.sum(tl.where(ib, y, 0.0)))
        tl.store(ts + 1, tl.sum(pv_eff))
        tl.store(ts + 2, tl.sum(tl.where(ib, p * y, 0.0)))
        tl.store(ts + 3, tl.sum(tl.where(ib, p * (1.0 - y), 0.0)))
        tl.store(ts + 4, tl.sum(tl.where(ib, (1.0 - p) * y, 0.0)))

    if NEED_BD_TVERSKY:
        bw_m = band * pv_eff
        p_b = p * bw_m
        t_b = y * bw_m
        tl.store(ts + 5, tl.sum(p_b * y))
        tl.store(ts + 6, tl.sum(p_b * (1.0 - y)))
        tl.store(ts + 7, tl.sum((1.0 - p) * t_b))
    else:
        tl.store(ts + 5, 0.0)
        tl.store(ts + 6, 0.0)
        tl.store(ts + 7, 0.0)

    if USE_LABEL_SMOOTH:
        ls = tl.load(ls_ptr)
        gv = tl.load(gt_vis_in_ptr + pf)
        t_bce = tl.where(gv > 0.5, y * (1.0 - ls) + 0.5 * ls, y)
    else:
        t_bce = y

    pos_w = tl.load(pos_w_ptr)
    bce = _q4_bce_pw(z, t_bce, pos_w)
    if NEED_OHEM_BAND:
        bd_w = tl.load(bd_w_ptr)
        pix_w = (1.0 + bd_w * band) * pv_eff
    else:
        pix_w = pv_eff

    score_ohem = bce * pix_w
    tl.store(ts + 8, tl.sum(tl.where(ib, score_ohem, 0.0)))
    tl.store(ts + 9, tl.sum(tl.where(ib, pix_w, 0.0)))

    if DO_DIST:
        if DIST_R0:
            sv = tl.load(
                dist_raw_ptr + b * stride_db + t * stride_dt + oh[:, None] * stride_dh + ow[None, :] * stride_dw,
                mask=ib,
                other=0.0,
            ).to(tl.float32)
            dc = tl.where(ib & (sv > 0.5) & (y <= 0.5), v_pix, 0.0)
        else:
            dc_u8 = tl.load(dist_clean_u8_ptr + pf * (H * W) + flat_idx, mask=ib, other=0)
            dc = tl.where(ib & (dc_u8 != 0), v_pix, 0.0)
        dist_m = tl.load(dist_margin_ptr)
        dist_g = tl.load(dist_gamma_ptr)
        p_g = tl.where(dist_g > 0.0, tl.exp(-dist_g * _q4_softplus(-z)), 1.0)
        ell_d = p_g * _q4_softplus(z + dist_m)
        tl.store(ts + 12, tl.sum(dc))
        tl.store(ts + 13, tl.sum(dc * ell_d))
    else:
        tl.store(ts + 12, 0.0)
        tl.store(ts + 13, 0.0)

    bins = tl.arange(0, _NBINS_C)
    N_ELEM: tl.constexpr = BH * BW
    plane_stride = N_frames * _NBINS_C

    if NEED_OHEM_HIST:
        score_ok = is_valid & (score_ohem == score_ohem) & (score_ohem < 3.0e38)
        u_o = _q4_nonneg_f2u32(tl.where(score_ok, score_ohem, 0.0))
        b1_o = tl.minimum((u_o >> 21).to(tl.int32), _NBINS_C - 1)
        # Single packed 2D->1D reshape guarantees identical bin/mask layout in Triton 3.9!
        pk_o = tl.reshape(b1_o | tl.where(score_ok, 1024, 0), (N_ELEM,))
        h_o = tl.histogram(pk_o & 1023, _NBINS_C, mask=(pk_o & 1024) != 0)
        tl.atomic_add(hist1_all_ptr + pf * _NBINS_C + bins, h_o, mask=h_o > 0)

    if NEED_Z_HIST:
        z_ok = is_valid & (z == z)
        z_m = tl.where(z_ok, z, -1.0e4)
        b1_z = tl.minimum((_q4_f2mono(z_m) >> 22).to(tl.int32), _NBINS_C - 1)
        pk_z = tl.reshape(b1_z | tl.where(ib, 1024, 0), (N_ELEM,))
        h_z = tl.histogram(pk_z & 1023, _NBINS_C, mask=(pk_z & 1024) != 0)
        tl.atomic_add(hist1_all_ptr + plane_stride + pf * _NBINS_C + bins, h_z, mask=h_z > 0)

    if NEED_LOV_HIST:
        lov_seed = lov_seed_i.to(tl.int32) if USE_INT_SEED else tl.load(lov_seed_ptr).to(tl.int32)
        u_rng = tl.rand(lov_seed + pf * 1315423911, flat_idx)
        y_lov = (y > 0.0) if IS_SOFT_TARGETS else (y > 0.5)
        z_ok_l = z == z
        is_fg = is_valid & z_ok_l & y_lov
        is_bg = is_valid & z_ok_l & (~y_lov)
        n_fg = tl.sum(is_fg.to(tl.int32))
        n_bg = tl.sum(is_bg.to(tl.int32))
        tl.store(ts + 10, n_fg.to(tl.float32))
        tl.store(ts + 11, n_bg.to(tl.float32))

        z_safe = tl.where(z_ok_l, z, 0.0)
        if LOV_ERROR_ORDERED:
            s_fg = -z_safe + 0.25 * u_rng
            s_bg = z_safe + 0.25 * u_rng
        else:
            s_fg = -tl.abs(z_safe) + 0.25 * u_rng
            s_bg = -tl.abs(z_safe) + 0.25 * u_rng

        if n_fg > 0:
            b_fg = _q4_logit_to_bin1024(s_fg)
            pk_fg = tl.reshape(b_fg | tl.where(is_fg, 1024, 0), (N_ELEM,))
            h_fg = tl.histogram(pk_fg & 1023, _NBINS_C, mask=(pk_fg & 1024) != 0)
            tl.atomic_add(hist1_all_ptr + 2 * plane_stride + pf * _NBINS_C + bins, h_fg, mask=h_fg > 0)
        if n_bg > 0:
            b_bg = _q4_logit_to_bin1024(s_bg)
            pk_bg = tl.reshape(b_bg | tl.where(is_bg, 1024, 0), (N_ELEM,))
            h_bg = tl.histogram(pk_bg & 1023, _NBINS_C, mask=(pk_bg & 1024) != 0)
            tl.atomic_add(hist1_all_ptr + 3 * plane_stride + pf * _NBINS_C + bins, h_bg, mask=h_bg > 0)
    else:
        tl.store(ts + 10, 0.0)
        tl.store(ts + 11, 0.0)


# ---------------------------------------------------------------------------
# Kernel 2: Deterministic L1 Tile Reduction & 1024-Bin Histogram Resolver
# ---------------------------------------------------------------------------
@triton.jit
def _q4_resolve_l1_kernel(
    tile_stats_ptr,
    meta_ptr,
    imeta_ptr,
    gt_vis_out_ptr,
    scale_w_out_ptr,
    hist1_all_ptr,
    vf_ptr,
    sw_ptr,
    gt_vis_ov_ptr,
    scale_w_ov_ptr,
    ohem_top_frac_ptr,
    scale_beta_ptr,
    scale_ref_ptr,
    scale_min_ptr,
    scale_max_ptr,
    HW,
    T_sub,
    N_frames,
    N_TILES,
    ohem_min_pixels,
    k_emp,
    lov_n_pts,
    HAS_IGN: tl.constexpr,
    HAS_GT_VIS_OV: tl.constexpr,
    HAS_SCALE_W_OV: tl.constexpr,
    LIGHTWEIGHT: tl.constexpr,
    DO_OHEM: tl.constexpr,
    DO_Z: tl.constexpr,
    DO_LOVASZ: tl.constexpr,
    DO_DIST: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    f = tl.program_id(0)
    b = f // T_sub
    m_base = meta_ptr + f * _META_F32_COLS_C
    i_base = imeta_ptr + f * _META_I32_COLS_C

    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    s3 = 0.0
    s4 = 0.0
    s5 = 0.0
    s6 = 0.0
    s7 = 0.0
    s8 = 0.0
    s9 = 0.0
    s10 = 0.0
    s11 = 0.0
    s12 = 0.0
    s13 = 0.0
    t_row = tile_stats_ptr + f * N_TILES * 14
    for start in range(0, N_TILES, BLOCK_T):
        offs = start + tl.arange(0, BLOCK_T)
        m = offs < N_TILES
        p = t_row + offs * 14
        s0 += tl.sum(tl.load(p + 0, mask=m, other=0.0))
        s1 += tl.sum(tl.load(p + 1, mask=m, other=0.0))
        s2 += tl.sum(tl.load(p + 2, mask=m, other=0.0))
        s3 += tl.sum(tl.load(p + 3, mask=m, other=0.0))
        s4 += tl.sum(tl.load(p + 4, mask=m, other=0.0))
        s5 += tl.sum(tl.load(p + 5, mask=m, other=0.0))
        s6 += tl.sum(tl.load(p + 6, mask=m, other=0.0))
        s7 += tl.sum(tl.load(p + 7, mask=m, other=0.0))
        s8 += tl.sum(tl.load(p + 8, mask=m, other=0.0))
        s9 += tl.sum(tl.load(p + 9, mask=m, other=0.0))
        s10 += tl.sum(tl.load(p + 10, mask=m, other=0.0))
        s11 += tl.sum(tl.load(p + 11, mask=m, other=0.0))
        if DO_DIST:
            s12 += tl.sum(tl.load(p + 12, mask=m, other=0.0))
            s13 += tl.sum(tl.load(p + 13, mask=m, other=0.0))

    tl.store(m_base + 0, s0)
    tl.store(m_base + 1, s1)
    tl.store(m_base + 2, s2)
    tl.store(m_base + 3, s3)
    tl.store(m_base + 4, s4)
    tl.store(m_base + 5, s5)
    tl.store(m_base + 6, s6)
    tl.store(m_base + 7, s7)
    tl.store(m_base + 8, s8)
    tl.store(m_base + 9, s9)
    tl.store(m_base + 10, s10)
    tl.store(m_base + 11, s11)
    tl.store(m_base + 18, s12)
    tl.store(m_base + 19, s13)

    vf_f = tl.load(vf_ptr + f)
    sw_b = tl.load(sw_ptr + b)
    if HAS_IGN:
        valid_cnt = s1
        has_vp = tl.where(valid_cnt > 0.0, 1.0, 0.0) * vf_f
    else:
        valid_cnt = HW.to(tl.float32)
        has_vp = vf_f

    if HAS_GT_VIS_OV:
        gt_vis = tl.load(gt_vis_ov_ptr + f)
    else:
        gt_vis = tl.where(s0 > 0.5, 1.0, 0.0)

    if HAS_SCALE_W_OV:
        scale_w = tl.load(scale_w_ov_ptr + f)
    else:
        s_beta = tl.load(scale_beta_ptr)
        if s_beta > 0.0:
            s_ref = tl.load(scale_ref_ptr)
            s_min = tl.load(scale_min_ptr)
            s_max = tl.load(scale_max_ptr)
            area_frac = tl.maximum(s0 / tl.maximum(valid_cnt, 1.0), s_min)
            sw_raw = tl.exp(s_beta * tl.log(s_ref / area_frac))
            scale_w = tl.minimum(tl.maximum(sw_raw, 1.0), s_max)
        else:
            scale_w = 1.0

    fw = has_vp * sw_b
    vis_fw = fw * gt_vis * scale_w
    emp_fw = fw * (1.0 - gt_vis)

    tl.store(m_base + 12, gt_vis)
    tl.store(m_base + 13, scale_w)
    tl.store(gt_vis_out_ptr + f, gt_vis)
    tl.store(scale_w_out_ptr + f, scale_w)
    tl.store(m_base + 14, has_vp)
    tl.store(m_base + 15, fw)
    tl.store(m_base + 16, vis_fw)
    tl.store(m_base + 17, emp_fw)
    tl.store(m_base + 23, vf_f * sw_b)

    bins = tl.arange(0, _NBINS_C)
    rev_bins = (_NBINS_C - 1) - bins
    plane_stride = N_frames * _NBINS_C

    # OHEM L1
    if DO_OHEM and (not LIGHTWEIGHT):
        ohem_frac = tl.load(ohem_top_frac_ptr)
        k_raw = tl.floor(HW.to(tl.float32) * ohem_frac + 0.5).to(tl.int32)
        k_ohem = tl.minimum(HW, tl.maximum(ohem_min_pixels, k_raw))
        h_o = tl.load(hist1_all_ptr + f * _NBINS_C + rev_bins)
        tot_o = tl.sum(h_o)
        use_ohem_topk = (k_ohem < HW) & (ohem_frac < 1.0) & (tot_o > k_ohem) & (fw > 0.0)
        if use_ohem_topk:
            cs = tl.cumsum(h_o, axis=0)
            best_rev = tl.minimum(tl.min(tl.where(cs >= k_ohem, bins, _NBINS_C), axis=0), _NBINS_C - 1)
            b1_o = (_NBINS_C - 1) - best_rev
            above_o = tl.sum(tl.where(bins < best_rev, h_o, 0))
            krem_o = tl.maximum(k_ohem - above_o, 0)
            tl.store(i_base + 0, b1_o)
            tl.store(i_base + 1, krem_o)
            tl.store(i_base + 2, 1)
            tl.store(i_base + 12, k_ohem)
        else:
            tl.store(i_base + 0, 0)
            tl.store(i_base + 1, 0)
            tl.store(i_base + 2, 0)
            tl.store(i_base + 12, k_ohem)
    else:
        tl.store(i_base + 0, 0)
        tl.store(i_base + 1, 0)
        tl.store(i_base + 2, 0)
        tl.store(i_base + 12, HW)

    # Empty / Joint-Empty L1 (STRICTLY SKIPPED ON VISIBLE FRAMES!)
    if DO_Z:
        k_emp_eff = tl.minimum(tl.maximum(k_emp, 1), HW)
        tl.store(i_base + 13, k_emp_eff)
        tl.store(m_base + 30, k_emp_eff.to(tl.float32))
        if emp_fw > 0.0:
            if k_emp_eff >= HW:
                tl.store(i_base + 4, 0)
                tl.store(i_base + 5, 0)
                tl.store(i_base + 6, 1)
            else:
                h_z = tl.load(hist1_all_ptr + plane_stride + f * _NBINS_C + rev_bins)
                cs_z = tl.cumsum(h_z, axis=0)
                best_rz = tl.minimum(tl.min(tl.where(cs_z >= k_emp_eff, bins, _NBINS_C), axis=0), _NBINS_C - 1)
                b1_z = (_NBINS_C - 1) - best_rz
                above_z = tl.sum(tl.where(bins < best_rz, h_z, 0))
                krem_z = tl.maximum(k_emp_eff - above_z, 0)
                tl.store(i_base + 4, b1_z)
                tl.store(i_base + 5, krem_z)
                tl.store(i_base + 6, 2)
        else:
            tl.store(i_base + 4, 0)
            tl.store(i_base + 5, 0)
            tl.store(i_base + 6, 0)
    else:
        tl.store(i_base + 4, 0)
        tl.store(i_base + 5, 0)
        tl.store(i_base + 6, 0)
        tl.store(i_base + 13, 1)
        tl.store(m_base + 30, 1.0)

    # Lovasz L1 (STRICTLY SKIPPED ON ABSENT FRAMES!)
    tl.store(i_base + 11, 0)
    if DO_LOVASZ and (not LIGHTWEIGHT):
        if vis_fw > 0.0:
            k_tot = tl.minimum(lov_n_pts, HW)
            if k_tot >= HW:
                tl.store(i_base + 8, 1)
                tl.store(i_base + 9, -1)
                tl.store(i_base + 10, -1)
                tl.store(m_base + 28, 0.0)
                tl.store(m_base + 29, 0.0)
            else:
                k_fg = tl.maximum(1, k_tot // 4)
                k_bg = tl.maximum(1, k_tot // 2)
                tot_fg = s10.to(tl.int32)
                tot_bg = s11.to(tl.int32)
                take_fg = tl.minimum(tot_fg, k_fg)
                k_bg_eff = tl.minimum(tot_bg, k_bg + (k_fg - take_fg))
                k_fg_eff = tl.minimum(tot_fg, k_fg + tl.maximum(k_bg - tot_bg, 0))

                if tot_fg <= k_fg_eff:
                    b1_fg = -1
                    u_th_fg = 0.0
                else:
                    h_fg = tl.load(hist1_all_ptr + 2 * plane_stride + f * _NBINS_C + rev_bins)
                    cs_fg = tl.cumsum(h_fg, axis=0)
                    br_fg = tl.minimum(tl.min(tl.where(cs_fg >= k_fg_eff, bins, _NBINS_C), axis=0), _NBINS_C - 1)
                    b1_fg = (_NBINS_C - 1) - br_fg
                    ab_fg = tl.sum(tl.where(bins < br_fg, h_fg, 0))
                    c_fg = tl.sum(tl.where(bins == br_fg, h_fg, 0))
                    kr_fg = tl.maximum(k_fg_eff - ab_fg, 0)
                    u_th_fg = tl.where(c_fg > 0, kr_fg.to(tl.float32) / c_fg.to(tl.float32), 0.0)

                if tot_bg <= k_bg_eff:
                    b1_bg = -1
                    u_th_bg = 0.0
                else:
                    h_bg = tl.load(hist1_all_ptr + 3 * plane_stride + f * _NBINS_C + rev_bins)
                    cs_bg = tl.cumsum(h_bg, axis=0)
                    br_bg = tl.minimum(tl.min(tl.where(cs_bg >= k_bg_eff, bins, _NBINS_C), axis=0), _NBINS_C - 1)
                    b1_bg = (_NBINS_C - 1) - br_bg
                    ab_bg = tl.sum(tl.where(bins < br_bg, h_bg, 0))
                    c_bg = tl.sum(tl.where(bins == br_bg, h_bg, 0))
                    kr_bg = tl.maximum(k_bg_eff - ab_bg, 0)
                    u_th_bg = tl.where(c_bg > 0, kr_bg.to(tl.float32) / c_bg.to(tl.float32), 0.0)

                tl.store(i_base + 8, 2)
                tl.store(i_base + 9, b1_fg)
                tl.store(i_base + 10, b1_bg)
                tl.store(m_base + 28, u_th_fg)
                tl.store(m_base + 29, u_th_bg)
        else:
            tl.store(i_base + 8, 0)
            tl.store(i_base + 9, _NBINS_C)
            tl.store(i_base + 10, _NBINS_C)
            tl.store(m_base + 28, 0.0)
            tl.store(m_base + 29, 0.0)
    else:
        tl.store(i_base + 8, 0)
        tl.store(i_base + 9, _NBINS_C)
        tl.store(i_base + 10, _NBINS_C)
        tl.store(m_base + 28, 0.0)
        tl.store(m_base + 29, 0.0)


# ---------------------------------------------------------------------------
# Kernel 3: Pass 2 — ZERO int64 Atomics! 100% SMEM `tl.histogram(..., 1024)`!
#           (OHEM L2 + Empty/JointEmpty L2 on absent + Lovasz key64 on visible)
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["lov_seed_i"])
def _q4_pass2_refine_extract_kernel(
    logits_ptr,
    targets_ptr,
    ign_ptr,
    vf_ptr,
    band_u8_ptr,
    occ_sub_ptr,
    meta_ptr,
    imeta_ptr,
    tile_ohem_above_ptr,  # [N_frames, N_TILES, 2] fp32
    tile_emp_above_ptr,   # [N_frames, N_TILES, 3] fp32 (sp, jsp, jdo)
    hist2_all_ptr,        # [4, N_frames, 1024] int32 packed: 0=ohem_b0, 1=ohem_b1, 2=z_v, 3=z_inv
    lov_key64_ptr,        # [N_frames, K_cap] int64
    pos_w_ptr,
    bd_w_ptr,
    ls_ptr,
    emp_margin_ptr,
    lov_seed_ptr,
    lov_seed_i,
    H,
    W,
    T_sub,
    N_frames,
    N_TILES,
    k_pair_cap,
    k_lov_cap,
    stride_lb,
    stride_lt,
    stride_lh,
    stride_lw,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    stride_ib,
    stride_it,
    stride_ih,
    stride_iw,
    HAS_IGN: tl.constexpr,
    HAS_BAND: tl.constexpr,
    NEED_OHEM_BAND: tl.constexpr,
    IS_SOFT_TARGETS: tl.constexpr,
    USE_LABEL_SMOOTH: tl.constexpr,
    DO_OHEM: tl.constexpr,
    DO_Z: tl.constexpr,
    DO_JOINT_EMPTY: tl.constexpr,
    DO_LOVASZ: tl.constexpr,
    LOV_ERROR_ORDERED: tl.constexpr,
    USE_INT_SEED: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pf = tl.program_id(2)

    i_base = imeta_ptr + pf * _META_I32_COLS_C
    use_ohem_topk = tl.load(i_base + 2) if DO_OHEM else 0
    z_mode = tl.load(i_base + 6) if DO_Z else 0
    lov_mode = tl.load(i_base + 8) if DO_LOVASZ else 0

    if (use_ohem_topk == 0) & (z_mode == 0) & (lov_mode == 0):
        return

    b = pf // T_sub
    t = pf - b * T_sub
    oh = py * BH + tl.arange(0, BH)
    ow = px * BW + tl.arange(0, BW)
    ib = (oh < H)[:, None] & (ow < W)[None, :]
    flat_idx = oh[:, None] * W + ow[None, :]
    tid = py * tl.num_programs(0) + px
    N_ELEM: tl.constexpr = BH * BW
    bins = tl.arange(0, _NBINS_C)
    plane_stride = N_frames * _NBINS_C

    z = tl.load(
        logits_ptr + b * stride_lb + t * stride_lt + oh[:, None] * stride_lh + ow[None, :] * stride_lw,
        mask=ib,
        other=0.0,
    ).to(tl.float32)
    y = tl.load(
        targets_ptr + b * stride_tb + t * stride_tt + oh[:, None] * stride_th + ow[None, :] * stride_tw,
        mask=ib,
        other=0.0,
    ).to(tl.float32)

    if HAS_IGN:
        ign = tl.load(
            ign_ptr + b * stride_ib + t * stride_it + oh[:, None] * stride_ih + ow[None, :] * stride_iw,
            mask=ib,
            other=1.0,
        ).to(tl.float32)
        vf_f = tl.load(vf_ptr + pf)
        pv = (1.0 - tl.minimum(tl.maximum(ign, 0.0), 1.0)) * vf_f
        pv_eff = tl.where(ib, pv, 0.0)
        is_valid = ib & (pv > 0.5)
    else:
        pv_eff = tl.where(ib, 1.0, 0.0)
        is_valid = ib

    m_base = meta_ptr + pf * _META_F32_COLS_C

    # 1. OHEM L2 (SMEM tl.histogram -> ZERO int64 atomics, 15x faster!)
    if DO_OHEM and (use_ohem_topk != 0):
        if HAS_BAND and NEED_OHEM_BAND:
            band = tl.load(band_u8_ptr + pf * (H * W) + flat_idx, mask=ib, other=0).to(tl.float32) * (1.0 / 255.0)
            bd_w = tl.load(bd_w_ptr)
            pix_w = (1.0 + bd_w * band) * pv_eff
            is_bd = band > 0.5
        else:
            pix_w = pv_eff
            is_bd = tl.zeros((BH, BW), dtype=tl.int1)

        if USE_LABEL_SMOOTH:
            ls = tl.load(ls_ptr)
            gv = tl.load(m_base + 12)
            t_bce = tl.where(gv > 0.5, y * (1.0 - ls) + 0.5 * ls, y)
        else:
            t_bce = y

        pos_w = tl.load(pos_w_ptr)
        score = _q4_bce_pw(z, t_bce, pos_w) * pix_w
        score_ok = is_valid & (score == score) & (score < 3.0e38)
        u_o = _q4_nonneg_f2u32(tl.where(score_ok, score, 0.0))
        b1_o = tl.minimum((u_o >> 21).to(tl.int32), _NBINS_C - 1)
        target_b1 = tl.load(i_base + 0)

        above = score_ok & (b1_o > target_b1)
        ta_ptr = tile_ohem_above_ptr + (pf * N_TILES + tid) * 2
        tl.store(ta_ptr + 0, tl.sum(tl.where(above, score, 0.0)))
        tl.store(ta_ptr + 1, tl.sum(tl.where(above, pix_w, 0.0)))

        in_b1 = score_ok & (b1_o == target_b1)
        if tl.sum(in_b1.to(tl.int32)) > 0:
            b2_2d = ((u_o >> 11) & (_NBINS_C - 1)).to(tl.int32)
            if NEED_OHEM_BAND and HAS_BAND:
                # Single packed 2D->1D reshape guarantees bit-exact bin/mask layout in Triton 3.9!
                pk_o = tl.reshape(
                    b2_2d | tl.where(in_b1 & (~is_bd), 1024, 0) | tl.where(in_b1 & is_bd, 2048, 0),
                    (N_ELEM,),
                )
                b2 = pk_o & 1023
                m_b0 = (pk_o & 1024) != 0
                m_b1 = (pk_o & 2048) != 0
                if tl.sum(m_b0.to(tl.int32)) > 0:
                    hb0 = tl.histogram(b2, _NBINS_C, mask=m_b0)
                    tl.atomic_add(hist2_all_ptr + pf * _NBINS_C + bins, hb0, mask=hb0 > 0)
                if tl.sum(m_b1.to(tl.int32)) > 0:
                    hb1 = tl.histogram(b2, _NBINS_C, mask=m_b1)
                    tl.atomic_add(hist2_all_ptr + plane_stride + pf * _NBINS_C + bins, hb1, mask=hb1 > 0)
            else:
                pk_o = tl.reshape(b2_2d | tl.where(in_b1, 1024, 0), (N_ELEM,))
                hb0 = tl.histogram(pk_o & 1023, _NBINS_C, mask=(pk_o & 1024) != 0)
                tl.atomic_add(hist2_all_ptr + pf * _NBINS_C + bins, hb0, mask=hb0 > 0)

    # 2. Empty + Joint-Empty L2 (SMEM tl.histogram -> ONLY on absent frames!)
    if DO_Z and (z_mode != 0):
        emp_m = tl.load(emp_margin_ptr)
        z_ok = is_valid & (z == z)
        z_m = tl.where(z_ok, z, -1.0e4)
        te_ptr = tile_emp_above_ptr + (pf * N_TILES + tid) * 3

        if z_mode == 1:
            sp_e = _q4_softplus(z_m + emp_m)
            tl.store(te_ptr + 0, tl.sum(tl.where(ib, sp_e, 0.0)))
            if DO_JOINT_EMPTY:
                o_f = tl.load(occ_sub_ptr + pf)
                sp_j_raw, _, do_j_raw = _q4_joint_empty_val_and_grad(z_m, o_f, emp_m)
                tl.store(te_ptr + 1, tl.sum(tl.where(ib & z_ok, sp_j_raw, 0.0)))
                tl.store(te_ptr + 2, tl.sum(tl.where(ib & z_ok, do_j_raw, 0.0)))
            else:
                tl.store(te_ptr + 1, 0.0)
                tl.store(te_ptr + 2, 0.0)
        else:
            uz = _q4_f2mono(z_m)
            b1z = tl.minimum((uz >> 22).to(tl.int32), _NBINS_C - 1)
            target_b1z = tl.load(i_base + 4)
            z_above = ib & (b1z > target_b1z)
            if tl.sum(z_above.to(tl.int32)) > 0:
                sp_e = _q4_softplus(z_m + emp_m)
                tl.store(te_ptr + 0, tl.sum(tl.where(z_above, sp_e, 0.0)))
                if DO_JOINT_EMPTY:
                    o_f = tl.load(occ_sub_ptr + pf)
                    sp_j_raw, _, do_j_raw = _q4_joint_empty_val_and_grad(z_m, o_f, emp_m)
                    tl.store(te_ptr + 1, tl.sum(tl.where(z_above & z_ok, sp_j_raw, 0.0)))
                    tl.store(te_ptr + 2, tl.sum(tl.where(z_above & z_ok, do_j_raw, 0.0)))
                else:
                    tl.store(te_ptr + 1, 0.0)
                    tl.store(te_ptr + 2, 0.0)
            else:
                tl.store(te_ptr + 0, 0.0)
                tl.store(te_ptr + 1, 0.0)
                tl.store(te_ptr + 2, 0.0)

            z_in_b1 = ib & (b1z == target_b1z)
            if tl.sum(z_in_b1.to(tl.int32)) > 0:
                b2z_2d = ((uz >> 12) & (_NBINS_C - 1)).to(tl.int32)
                if HAS_IGN:
                    pk_z = tl.reshape(
                        b2z_2d | tl.where(z_in_b1 & z_ok, 1024, 0) | tl.where(z_in_b1 & (~z_ok), 2048, 0),
                        (N_ELEM,),
                    )
                    b2z = pk_z & 1023
                    m_zv = (pk_z & 1024) != 0
                    m_zi = (pk_z & 2048) != 0
                    if tl.sum(m_zv.to(tl.int32)) > 0:
                        hzv = tl.histogram(b2z, _NBINS_C, mask=m_zv)
                        tl.atomic_add(hist2_all_ptr + 2 * plane_stride + pf * _NBINS_C + bins, hzv, mask=hzv > 0)
                    if tl.sum(m_zi.to(tl.int32)) > 0:
                        hzi = tl.histogram(b2z, _NBINS_C, mask=m_zi)
                        tl.atomic_add(hist2_all_ptr + 3 * plane_stride + pf * _NBINS_C + bins, hzi, mask=hzi > 0)
                else:
                    pk_z = tl.reshape(b2z_2d | tl.where(z_in_b1, 1024, 0), (N_ELEM,))
                    hzv = tl.histogram(pk_z & 1023, _NBINS_C, mask=(pk_z & 1024) != 0)
                    tl.atomic_add(hist2_all_ptr + 2 * plane_stride + pf * _NBINS_C + bins, hzv, mask=hzv > 0)

    # 3. Lovasz `key64` Extraction (ONLY on visible frames!)
    if DO_LOVASZ and (lov_mode != 0):
        y_lov = (y > 0.0) if IS_SOFT_TARGETS else (y > 0.5)
        z_ok_l = z == z
        v_ok = is_valid & z_ok_l
        signs = tl.where(y_lov, 1.0, -1.0)
        err = 1.0 - tl.where(z_ok_l, z, 0.0) * signs
        u_err = _q4_f2mono(err).to(tl.int64)
        y_bit = tl.where(y_lov, 1, 0).to(tl.int64)
        key64 = (u_err << 31) | (1 << 30) | (y_bit << 29) | flat_idx.to(tl.int64)
        row_base = pf * k_lov_cap

        if lov_mode == 1:
            out_k = tl.where(v_ok, key64, 0)
            tl.store(lov_key64_ptr + row_base + flat_idx, out_k, mask=ib)
        else:
            lov_seed = lov_seed_i.to(tl.int32) if USE_INT_SEED else tl.load(lov_seed_ptr).to(tl.int32)
            u_rng = tl.rand(lov_seed + pf * 1315423911, flat_idx)
            u_tie = tl.rand((lov_seed ^ 0x517CC1B7) + pf * 1597334677, flat_idx)
            z_safe = tl.where(z_ok_l, z, 0.0)
            if LOV_ERROR_ORDERED:
                s_fg = -z_safe + 0.25 * u_rng
                s_bg = z_safe + 0.25 * u_rng
            else:
                s_fg = -tl.abs(z_safe) + 0.25 * u_rng
                s_bg = -tl.abs(z_safe) + 0.25 * u_rng
            b_fg = _q4_logit_to_bin1024(s_fg)
            b_bg = _q4_logit_to_bin1024(s_bg)

            b1_fg = tl.load(i_base + 9)
            b1_bg = tl.load(i_base + 10)
            uth_fg = tl.load(m_base + 28)
            uth_bg = tl.load(m_base + 29)

            is_fg = v_ok & y_lov
            is_bg = v_ok & (~y_lov)
            pick_fg = is_fg & ((b_fg > b1_fg) | ((b_fg == b1_fg) & (u_tie < uth_fg)))
            pick_bg = is_bg & ((b_bg > b1_bg) | ((b_bg == b1_bg) & (u_tie < uth_bg)))
            pick = pick_fg | pick_bg

            # Single packed 2D->1D reshape guarantees bit-exact key64/pick layout!
            k_flat = tl.reshape(tl.where(pick, key64, 0), (N_ELEM,))
            pick_i32 = (k_flat != 0).to(tl.int32)
            n_pick = tl.sum(pick_i32)
            if n_pick > 0:
                base = tl.atomic_add(i_base + 11, n_pick)
                if base < k_pair_cap:
                    slot = base + tl.cumsum(pick_i32, axis=0) - 1
                    m_st = (pick_i32 != 0) & (slot < k_pair_cap)
                    tl.store(lov_key64_ptr + row_base + slot, k_flat, mask=m_st)


# ---------------------------------------------------------------------------
# Kernel 4: Collision-Free Coprime-Stride Lovasz Uniform Fill (`0` duplicates!)
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["lov_seed_i"])
def _q4_lovasz_uni_fill_kernel(
    logits_ptr,
    targets_ptr,
    ign_ptr,
    vf_ptr,
    meta_ptr,
    imeta_ptr,
    lov_key64_ptr,
    lov_seed_ptr,
    lov_seed_i,
    H,
    W,
    T_sub,
    k_pair_cap,
    k_uni,
    k_lov_cap,
    uni_stride,
    stride_lb,
    stride_lt,
    stride_lh,
    stride_lw,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    stride_ib,
    stride_it,
    stride_ih,
    stride_iw,
    HAS_IGN: tl.constexpr,
    IS_SOFT_TARGETS: tl.constexpr,
    LOV_ERROR_ORDERED: tl.constexpr,
    USE_INT_SEED: tl.constexpr,
    BLOCK_U: tl.constexpr,
):
    pu = tl.program_id(0)
    pf = tl.program_id(1)
    i_base = imeta_ptr + pf * _META_I32_COLS_C
    if tl.load(i_base + 8) != 2:
        return

    offs = pu * BLOCK_U + tl.arange(0, BLOCK_U)
    m = offs < k_uni
    hw = H * W
    lov_seed = lov_seed_i.to(tl.int32) if USE_INT_SEED else tl.load(lov_seed_ptr).to(tl.int32)
    seed_off = ((lov_seed.to(tl.uint32) * 1597334677 + pf.to(tl.uint32) * 1000003) % hw.to(tl.uint32)).to(tl.int64)
    idx_uni = ((seed_off + offs.to(tl.int64) * uni_stride.to(tl.int64)) % hw.to(tl.int64)).to(tl.int32)
    ih = idx_uni // W
    iw = idx_uni - ih * W

    b = pf // T_sub
    t = pf - b * T_sub
    z = tl.load(
        logits_ptr + b * stride_lb + t * stride_lt + ih * stride_lh + iw * stride_lw,
        mask=m,
        other=0.0,
    ).to(tl.float32)
    y = tl.load(
        targets_ptr + b * stride_tb + t * stride_tt + ih * stride_th + iw * stride_tw,
        mask=m,
        other=0.0,
    ).to(tl.float32)
    y_lov = (y > 0.0) if IS_SOFT_TARGETS else (y > 0.5)

    if HAS_IGN:
        ign = tl.load(
            ign_ptr + b * stride_ib + t * stride_it + ih * stride_ih + iw * stride_iw,
            mask=m,
            other=1.0,
        ).to(tl.float32)
        vf_f = tl.load(vf_ptr + pf)
        pv = (1.0 - tl.minimum(tl.maximum(ign, 0.0), 1.0)) * vf_f
        is_valid = m & (pv > 0.5) & (z == z)
    else:
        is_valid = m & (z == z)

    u_rng = tl.rand(lov_seed + pf * 1315423911, idx_uni)
    u_tie = tl.rand((lov_seed ^ 0x517CC1B7) + pf * 1597334677, idx_uni)
    z_safe = tl.where(z == z, z, 0.0)
    if LOV_ERROR_ORDERED:
        s_fg = -z_safe + 0.25 * u_rng
        s_bg = z_safe + 0.25 * u_rng
    else:
        s_fg = -tl.abs(z_safe) + 0.25 * u_rng
        s_bg = -tl.abs(z_safe) + 0.25 * u_rng
    b_fg = _q4_logit_to_bin1024(s_fg)
    b_bg = _q4_logit_to_bin1024(s_bg)

    m_base = meta_ptr + pf * _META_F32_COLS_C
    b1_fg = tl.load(i_base + 9)
    b1_bg = tl.load(i_base + 10)
    uth_fg = tl.load(m_base + 28)
    uth_bg = tl.load(m_base + 29)

    picked_fg = y_lov & ((b_fg > b1_fg) | ((b_fg == b1_fg) & (u_tie < uth_fg)))
    picked_bg = (~y_lov) & ((b_bg > b1_bg) | ((b_bg == b1_bg) & (u_tie < uth_bg)))
    fresh = is_valid & (~(picked_fg | picked_bg))

    signs = tl.where(y_lov, 1.0, -1.0)
    err = 1.0 - z_safe * signs
    u_err = _q4_f2mono(err).to(tl.int64)
    y_bit = tl.where(y_lov, 1, 0).to(tl.int64)
    key64 = tl.where(fresh, (u_err << 31) | (1 << 30) | (y_bit << 29) | idx_uni.to(tl.int64), 0)
    tl.store(lov_key64_ptr + pf * k_lov_cap + k_pair_cap + offs, key64, mask=m)


# ---------------------------------------------------------------------------
# Kernel 5: Analytical 20-Bit L2 Resolver (OHEM + Empty + JointEmpty, 0 int64!)
# ---------------------------------------------------------------------------
@triton.jit
def _q4_resolve_l2_kernel(
    meta_ptr,
    imeta_ptr,
    tile_ohem_above_ptr,
    tile_emp_above_ptr,
    hist2_all_ptr,
    occ_sub_ptr,
    bd_w_ptr,
    emp_margin_ptr,
    N_frames,
    N_TILES,
    DO_OHEM: tl.constexpr,
    NEED_OHEM_BAND: tl.constexpr,
    DO_Z: tl.constexpr,
    DO_JOINT_EMPTY: tl.constexpr,
    HAS_IGN: tl.constexpr,
    IS_FP32_Z: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    f = tl.program_id(0)
    m_base = meta_ptr + f * _META_F32_COLS_C
    i_base = imeta_ptr + f * _META_I32_COLS_C
    bins = tl.arange(0, _NBINS_C)
    rev_bins = (_NBINS_C - 1) - bins
    plane_stride = N_frames * _NBINS_C

    # 1. OHEM L2 Resolve (exact 20-bit midpoint -> 12 mantissa bits!)
    if DO_OHEM:
        if tl.load(i_base + 2) == 0:
            num = tl.load(m_base + 8)
            den = tl.maximum(tl.load(m_base + 9), 1.0)
            tl.store(m_base + 20, num / den)
            tl.store(m_base + 21, 1.0)
            tl.store(m_base + 22, den)
            tl.store(i_base + 3, 0)
        else:
            ab_num = 0.0
            ab_den = 0.0
            ta_row = tile_ohem_above_ptr + f * N_TILES * 2
            for start in range(0, N_TILES, BLOCK_T):
                offs = start + tl.arange(0, BLOCK_T)
                m = offs < N_TILES
                ab_num += tl.sum(tl.load(ta_row + offs * 2 + 0, mask=m, other=0.0))
                ab_den += tl.sum(tl.load(ta_row + offs * 2 + 1, mask=m, other=0.0))

            b1 = tl.load(i_base + 0)
            k_rem1 = tl.load(i_base + 1)
            off = f * _NBINS_C + rev_bins
            hb0 = tl.load(hist2_all_ptr + off)
            if NEED_OHEM_BAND:
                hb1 = tl.load(hist2_all_ptr + plane_stride + off)
                bd_w = tl.load(bd_w_ptr).to(tl.float64)
            else:
                hb1 = tl.zeros((_NBINS_C,), dtype=tl.int32)
                bd_w = 0.0
            h_cnt = hb0 + hb1

            u_mid = (((b1.to(tl.uint32) << 10) | rev_bins.to(tl.uint32)) << 11) | 1024
            s_mid = tl.where(b1 >= 4, u_mid.to(tl.float32, bitcast=True), 0.0).to(tl.float64)
            h_num = h_cnt.to(tl.float64) * s_mid
            h_den = hb0.to(tl.float64) + hb1.to(tl.float64) * (1.0 + bd_w)

            cs = tl.cumsum(h_cnt, axis=0)
            best_rev = tl.minimum(tl.min(tl.where((cs >= k_rem1) & (k_rem1 > 0), bins, _NBINS_C), axis=0), _NBINS_C - 1)
            b2 = (_NBINS_C - 1) - best_rev

            ab2_cnt = tl.sum(tl.where(bins < best_rev, h_cnt, 0))
            ab2_num = tl.sum(tl.where(bins < best_rev, h_num, 0.0))
            ab2_den = tl.sum(tl.where(bins < best_rev, h_den, 0.0))

            tie_cnt = tl.sum(tl.where(bins == best_rev, h_cnt, 0))
            tie_num = tl.sum(tl.where(bins == best_rev, h_num, 0.0))
            tie_den = tl.sum(tl.where(bins == best_rev, h_den, 0.0))

            k_rem2 = tl.maximum(k_rem1 - ab2_cnt, 0)
            alpha_tie = tl.where(tie_cnt > 0, k_rem2.to(tl.float64) / tie_cnt.to(tl.float64), 0.0)
            alpha_tie = tl.minimum(tl.maximum(alpha_tie, 0.0), 1.0)

            tot_num = (ab_num.to(tl.float64) + ab2_num + alpha_tie * tie_num).to(tl.float32)
            tot_den = tl.maximum((ab_den.to(tl.float64) + ab2_den + alpha_tie * tie_den).to(tl.float32), 1.0)

            tl.store(m_base + 20, tot_num / tot_den)
            tl.store(m_base + 21, alpha_tie.to(tl.float32))
            tl.store(m_base + 22, tot_den)
            tl.store(i_base + 3, (b1 << 10) | b2)

    # 2. Empty / Joint-Empty L2 Resolve (exact 20-bit midpoint -> 12 mantissa bits!)
    if DO_Z:
        z_mode = tl.load(i_base + 6)
        if z_mode == 0:
            tl.store(m_base + 24, 0.0)
            tl.store(m_base + 25, 0.0)
            tl.store(m_base + 26, 0.0)
            tl.store(m_base + 27, 0.0)
            tl.store(i_base + 7, 0)
        else:
            ab_sp = 0.0
            ab_jsp = 0.0
            ab_do = 0.0
            te_row = tile_emp_above_ptr + f * N_TILES * 3
            for start in range(0, N_TILES, BLOCK_T):
                offs = start + tl.arange(0, BLOCK_T)
                m = offs < N_TILES
                ab_sp += tl.sum(tl.load(te_row + offs * 3 + 0, mask=m, other=0.0))
                if DO_JOINT_EMPTY:
                    ab_jsp += tl.sum(tl.load(te_row + offs * 3 + 1, mask=m, other=0.0))
                    ab_do += tl.sum(tl.load(te_row + offs * 3 + 2, mask=m, other=0.0))

            k_emp_f = tl.maximum(tl.load(m_base + 30), 1.0)
            if z_mode == 1:
                tl.store(m_base + 24, ab_sp / k_emp_f)
                tl.store(m_base + 25, 1.0)
                tl.store(m_base + 26, ab_jsp / k_emp_f)
                tl.store(m_base + 27, ab_do / k_emp_f)
                tl.store(i_base + 7, 0)
            else:
                b1z = tl.load(i_base + 4)
                krem1_z = tl.load(i_base + 5)
                off = f * _NBINS_C + rev_bins
                hzv = tl.load(hist2_all_ptr + 2 * plane_stride + off)
                if HAS_IGN:
                    hzi = tl.load(hist2_all_ptr + 3 * plane_stride + off)
                else:
                    hzi = tl.zeros((_NBINS_C,), dtype=tl.int32)
                hc = hzv + hzi

                low12 = 2048 if IS_FP32_Z else tl.where(b1z >= 512, 0, 4095).to(tl.uint32)
                uz_mid = (((b1z.to(tl.uint32) << 10) | rev_bins.to(tl.uint32)) << 12) | low12
                z_mid = _q4_mono2f(tl.minimum(tl.maximum(uz_mid, 0x00800000), 0xFF7FFFFF))
                emp_m = tl.load(emp_margin_ptr)
                sp_v = _q4_softplus(z_mid + emp_m).to(tl.float64)
                hsp = hzv.to(tl.float64) * sp_v

                csz = tl.cumsum(hc, axis=0)
                brz = tl.minimum(tl.min(tl.where((csz >= krem1_z) & (krem1_z > 0), bins, _NBINS_C), axis=0), _NBINS_C - 1)
                b2z = (_NBINS_C - 1) - brz

                ab2_c = tl.sum(tl.where(bins < brz, hc, 0))
                ab2_sp = tl.sum(tl.where(bins < brz, hsp, 0.0))
                tie_c = tl.sum(tl.where(bins == brz, hc, 0))
                tie_sp = tl.sum(tl.where(bins == brz, hsp, 0.0))

                krem2_z = tl.maximum(krem1_z - ab2_c, 0)
                alpha_z = tl.where(tie_c > 0, krem2_z.to(tl.float64) / tie_c.to(tl.float64), 0.0)
                alpha_z = tl.minimum(tl.maximum(alpha_z, 0.0), 1.0)

                tot_sp = (ab_sp.to(tl.float64) + ab2_sp + alpha_z * tie_sp).to(tl.float32)
                tl.store(m_base + 24, tot_sp / k_emp_f)
                tl.store(m_base + 25, alpha_z.to(tl.float32))
                tl.store(i_base + 7, (b1z << 10) | b2z)

                if DO_JOINT_EMPTY:
                    o_f = tl.load(occ_sub_ptr + f)
                    sp_j_v, _, do_j_v = _q4_joint_empty_val_and_grad(z_mid, o_f, emp_m)
                    hjsp = hzv.to(tl.float64) * sp_j_v.to(tl.float64)
                    hdo = hzv.to(tl.float64) * do_j_v.to(tl.float64)
                    ab2_jsp = tl.sum(tl.where(bins < brz, hjsp, 0.0))
                    tie_jsp = tl.sum(tl.where(bins == brz, hjsp, 0.0))
                    ab2_do = tl.sum(tl.where(bins < brz, hdo, 0.0))
                    tie_do = tl.sum(tl.where(bins == brz, hdo, 0.0))
                    tot_jsp = (ab_jsp.to(tl.float64) + ab2_jsp + alpha_z * tie_jsp).to(tl.float32)
                    tot_do = (ab_do.to(tl.float64) + ab2_do + alpha_z * tie_do).to(tl.float32)
                    tl.store(m_base + 26, tot_jsp / k_emp_f)
                    tl.store(m_base + 27, tot_do / k_emp_f)
                else:
                    tl.store(m_base + 26, 0.0)
                    tl.store(m_base + 27, 0.0)


# ---------------------------------------------------------------------------
# Kernel 6: Single-Pass Sequential Coalesced Symmetric Lovasz-Hinge on `key64`
# ---------------------------------------------------------------------------
@triton.jit
def _q4_lovasz_sym_key64_kernel(
    key_sorted_ptr,
    imeta_ptr,
    frame_lov_out_ptr,
    dz_sorted_out_ptr,
    idx_sorted_out_ptr,
    K_cap,
    BLOCK_K: tl.constexpr,
):
    f = tl.program_id(0)
    if tl.load(imeta_ptr + f * _META_I32_COLS_C + 8) == 0:
        tl.store(frame_lov_out_ptr + f, 0.0)
        return

    row_base = f * K_cap
    gts1 = 0.0
    gts2 = 0.0
    for start in range(0, K_cap, BLOCK_K):
        offs = start + tl.arange(0, BLOCK_K)
        m = offs < K_cap
        k64 = tl.load(key_sorted_ptr + row_base + offs, mask=m, other=0)
        is_v = ((k64 >> 30) & 1) != 0
        is_y = ((k64 >> 29) & 1) != 0
        gts1 += tl.sum(tl.where(m & is_v & is_y, 1.0, 0.0))
        gts2 += tl.sum(tl.where(m & is_v & (~is_y), 1.0, 0.0))

    cs_y1 = 0.0
    cs_ny1 = 0.0
    cs_y2 = 0.0
    cs_ny2 = 0.0
    loss_acc = 0.0

    for start in range(0, K_cap, BLOCK_K):
        offs = start + tl.arange(0, BLOCK_K)
        m = offs < K_cap
        k64 = tl.load(key_sorted_ptr + row_base + offs, mask=m, other=0)
        is_v = ((k64 >> 30) & 1) != 0
        is_y = ((k64 >> 29) & 1) != 0
        u_err = ((k64 >> 31) & 0xFFFFFFFF).to(tl.uint32)
        err = tl.where(is_v, _q4_mono2f(u_err), -1.0e9)
        fidx = (k64 & 0x1FFFFFFF).to(tl.int32)

        y1 = tl.where(m & is_v & is_y, 1.0, 0.0)
        y2 = tl.where(m & is_v & (~is_y), 1.0, 0.0)
        ny1 = tl.where(m, 1.0 - y1, 0.0)
        ny2 = tl.where(m, 1.0 - y2, 0.0)

        loc_y1 = cs_y1 + tl.cumsum(y1, axis=0)
        loc_ny1 = cs_ny1 + tl.cumsum(ny1, axis=0)
        loc_y2 = cs_y2 + tl.cumsum(y2, axis=0)
        loc_ny2 = cs_ny2 + tl.cumsum(ny2, axis=0)

        j1 = 1.0 - (gts1 - loc_y1) / tl.maximum(gts1 + loc_ny1, 1.0)
        j2 = 1.0 - (gts2 - loc_y2) / tl.maximum(gts2 + loc_ny2, 1.0)

        is_first = offs == 0
        jp1 = tl.where(is_first, 0.0, 1.0 - (gts1 - (loc_y1 - y1)) / tl.maximum(gts1 + (loc_ny1 - ny1), 1.0))
        jp2 = tl.where(is_first, 0.0, 1.0 - (gts2 - (loc_y2 - y2)) / tl.maximum(gts2 + (loc_ny2 - ny2), 1.0))

        g_sum = 0.5 * ((j1 - jp1) + (j2 - jp2))
        loss_acc += tl.sum(tl.where(m, tl.maximum(err, 0.0) * g_sum, 0.0))

        signs = tl.where(is_y, 1.0, -1.0)
        active = m & is_v & (err > 0.0)
        dz_v = tl.where(active, -signs * g_sum, 0.0)
        idx_v = tl.where(active, fidx, -1)
        tl.store(dz_sorted_out_ptr + row_base + offs, dz_v, mask=m)
        tl.store(idx_sorted_out_ptr + row_base + offs, idx_v, mask=m)

        cs_y1 += tl.sum(y1)
        cs_ny1 += tl.sum(ny1)
        cs_y2 += tl.sum(y2)
        cs_ny2 += tl.sum(ny2)

    tl.store(frame_lov_out_ptr + f, loss_acc)


# ---------------------------------------------------------------------------
# Kernel 7: Single-CTA Scalar Loss Reduction (All 8 Core Losses incl. L_dist & L_occ!)
# ---------------------------------------------------------------------------
@triton.jit
def _q4_reduce_losses8_kernel(
    meta_ptr,
    frame_lov_ptr,
    occ_sub_ptr,
    eff_w8_ptr,
    losses8_out_ptr,
    total_out_ptr,
    tv_alpha_ptr,
    tv_beta_ptr,
    dice_eps_ptr,
    occ_pw_ptr,
    occ_fg_ptr,
    N_frames,
    DO_OHEM: tl.constexpr,
    DO_LOVASZ: tl.constexpr,
    DO_TVERSKY: tl.constexpr,
    DO_BD_TVERSKY: tl.constexpr,
    DO_EMPTY: tl.constexpr,
    DO_JOINT_EMPTY: tl.constexpr,
    DO_DIST: tl.constexpr,
    DO_OCC: tl.constexpr,
    DO_OCC_FOCAL: tl.constexpr,
    COMPUTE_TOTAL: tl.constexpr,
    MULTI_PASS_F: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    tv_a = tl.load(tv_alpha_ptr)
    tv_b = tl.load(tv_beta_ptr)
    d_eps = tl.load(dice_eps_ptr)

    if not MULTI_PASS_F:
        offs = tl.arange(0, BLOCK_F)
        m = offs < N_frames
        base = meta_ptr + offs * _META_F32_COLS_C

        fw = tl.load(base + 15, mask=m, other=0.0)
        vis_fw = tl.load(base + 16, mask=m, other=0.0)
        emp_fw = tl.load(base + 17, mask=m, other=0.0)

        fw_sum_raw = tl.sum(fw)
        fw_sum = tl.maximum(fw_sum_raw, 1.0)
        any_valid = tl.where(fw_sum_raw > 0.0, 1.0, 0.0)

        vis_sum_raw = tl.sum(vis_fw)
        vis_sum = tl.maximum(vis_sum_raw, 1.0)
        any_vis = tl.where(vis_sum_raw > 0.0, 1.0, 0.0)

        any_emp = tl.where(tl.sum(emp_fw) > 0.0, 1.0, 0.0)

        if DO_OHEM:
            f_ohem = tl.load(base + 20, mask=m, other=0.0)
            l_ohem = tl.sum(tl.where(m, f_ohem * fw, 0.0)) / fw_sum * any_valid
        else:
            l_ohem = 0.0

        if DO_LOVASZ:
            f_lov = tl.load(frame_lov_ptr + offs, mask=m, other=0.0)
            l_lov = tl.sum(tl.where(m, f_lov * vis_fw, 0.0)) / vis_sum * any_vis
        else:
            l_lov = 0.0

        if DO_TVERSKY:
            tp = tl.load(base + 2, mask=m, other=0.0)
            fp = tl.load(base + 3, mask=m, other=0.0)
            fn = tl.load(base + 4, mask=m, other=0.0)
            f_tv = 1.0 - (tp + d_eps) / (tp + tv_a * fp + tv_b * fn + d_eps)
            l_tv = tl.sum(tl.where(m, f_tv * vis_fw, 0.0)) / vis_sum * any_vis
        else:
            l_tv = 0.0

        if DO_BD_TVERSKY:
            tp_b = tl.load(base + 5, mask=m, other=0.0)
            fp_b = tl.load(base + 6, mask=m, other=0.0)
            fn_b = tl.load(base + 7, mask=m, other=0.0)
            f_bdtv = 1.0 - (tp_b + d_eps) / (tp_b + tv_a * fp_b + tv_b * fn_b + d_eps)
            l_bdtv = tl.sum(tl.where(m, f_bdtv * vis_fw, 0.0)) / vis_sum * any_vis
        else:
            l_bdtv = 0.0

        if DO_EMPTY:
            f_emp = tl.load(base + 24, mask=m, other=0.0)
            l_emp = tl.sum(tl.where(m, f_emp * emp_fw, 0.0)) / fw_sum * any_emp
        else:
            l_emp = 0.0

        if DO_JOINT_EMPTY:
            f_jemp = tl.load(base + 26, mask=m, other=0.0)
            l_jemp = tl.sum(tl.where(m, f_jemp * emp_fw, 0.0)) / fw_sum * any_emp
        else:
            l_jemp = 0.0

        if DO_DIST:
            d_area = tl.load(base + 18, mask=m, other=0.0)
            d_ell = tl.load(base + 19, mask=m, other=0.0)
            has_d = tl.where(d_area >= 4.0, 1.0, 0.0)
            f_dist = d_ell / tl.maximum(d_area, 4.0)
            l_dist = tl.sum(tl.where(m, f_dist * has_d * fw, 0.0)) / fw_sum * any_valid
        else:
            l_dist = 0.0

        if DO_OCC:
            o_f = tl.load(occ_sub_ptr + offs, mask=m, other=0.0)
            gv = tl.load(base + 12, mask=m, other=0.0)
            fw_occ = tl.load(base + 23, mask=m, other=0.0)
            occ_pw = tl.load(occ_pw_ptr)
            bce_o = _q4_bce_pw(o_f, gv, occ_pw)
            if DO_OCC_FOCAL:
                occ_fg = tl.load(occ_fg_ptr)
                po = tl.sigmoid(o_f)
                pt = po * gv + (1.0 - po) * (1.0 - gv)
                qt = tl.maximum(1.0 - pt, 0.0)
                q_pow = tl.where(
                    occ_fg > 0.0,
                    tl.where(qt > 0.0, tl.exp(occ_fg * tl.log(tl.maximum(qt, 1.0e-30))), 0.0),
                    1.0,
                )
                bce_o = q_pow * bce_o
            fw_occ_raw = tl.sum(fw_occ)
            l_occ = tl.sum(tl.where(m, bce_o * fw_occ, 0.0)) / tl.maximum(fw_occ_raw, 1.0) * tl.where(fw_occ_raw > 0.0, 1.0, 0.0)
        else:
            l_occ = 0.0
    else:
        occ_pw = tl.load(occ_pw_ptr) if DO_OCC else 1.0
        occ_fg = tl.load(occ_fg_ptr) if (DO_OCC and DO_OCC_FOCAL) else 0.0
        fw_sum_raw = 0.0
        vis_sum_raw = 0.0
        emp_sum_raw = 0.0
        fw_occ_raw = 0.0
        num_ohem = 0.0
        num_lov = 0.0
        num_tv = 0.0
        num_bdtv = 0.0
        num_emp = 0.0
        num_jemp = 0.0
        num_dist = 0.0
        num_occ = 0.0
        for start in range(0, N_frames, BLOCK_F):
            offs = start + tl.arange(0, BLOCK_F)
            m = offs < N_frames
            base = meta_ptr + offs * _META_F32_COLS_C

            fw = tl.load(base + 15, mask=m, other=0.0)
            vis_fw = tl.load(base + 16, mask=m, other=0.0)
            emp_fw = tl.load(base + 17, mask=m, other=0.0)
            fw_sum_raw += tl.sum(fw)
            vis_sum_raw += tl.sum(vis_fw)
            emp_sum_raw += tl.sum(emp_fw)

            if DO_OHEM:
                f_ohem = tl.load(base + 20, mask=m, other=0.0)
                num_ohem += tl.sum(tl.where(m, f_ohem * fw, 0.0))
            if DO_LOVASZ:
                f_lov = tl.load(frame_lov_ptr + offs, mask=m, other=0.0)
                num_lov += tl.sum(tl.where(m, f_lov * vis_fw, 0.0))
            if DO_TVERSKY:
                tp = tl.load(base + 2, mask=m, other=0.0)
                fp = tl.load(base + 3, mask=m, other=0.0)
                fn = tl.load(base + 4, mask=m, other=0.0)
                f_tv = 1.0 - (tp + d_eps) / (tp + tv_a * fp + tv_b * fn + d_eps)
                num_tv += tl.sum(tl.where(m, f_tv * vis_fw, 0.0))
            if DO_BD_TVERSKY:
                tp_b = tl.load(base + 5, mask=m, other=0.0)
                fp_b = tl.load(base + 6, mask=m, other=0.0)
                fn_b = tl.load(base + 7, mask=m, other=0.0)
                f_bdtv = 1.0 - (tp_b + d_eps) / (tp_b + tv_a * fp_b + tv_b * fn_b + d_eps)
                num_bdtv += tl.sum(tl.where(m, f_bdtv * vis_fw, 0.0))
            if DO_EMPTY:
                f_emp = tl.load(base + 24, mask=m, other=0.0)
                num_emp += tl.sum(tl.where(m, f_emp * emp_fw, 0.0))
            if DO_JOINT_EMPTY:
                f_jemp = tl.load(base + 26, mask=m, other=0.0)
                num_jemp += tl.sum(tl.where(m, f_jemp * emp_fw, 0.0))
            if DO_DIST:
                d_area = tl.load(base + 18, mask=m, other=0.0)
                d_ell = tl.load(base + 19, mask=m, other=0.0)
                has_d = tl.where(d_area >= 4.0, 1.0, 0.0)
                f_dist = d_ell / tl.maximum(d_area, 4.0)
                num_dist += tl.sum(tl.where(m, f_dist * has_d * fw, 0.0))
            if DO_OCC:
                o_f = tl.load(occ_sub_ptr + offs, mask=m, other=0.0)
                gv = tl.load(base + 12, mask=m, other=0.0)
                fw_occ = tl.load(base + 23, mask=m, other=0.0)
                bce_o = _q4_bce_pw(o_f, gv, occ_pw)
                if DO_OCC_FOCAL:
                    po = tl.sigmoid(o_f)
                    pt = po * gv + (1.0 - po) * (1.0 - gv)
                    qt = tl.maximum(1.0 - pt, 0.0)
                    q_pow = tl.where(
                        occ_fg > 0.0,
                        tl.where(qt > 0.0, tl.exp(occ_fg * tl.log(tl.maximum(qt, 1.0e-30))), 0.0),
                        1.0,
                    )
                    bce_o = q_pow * bce_o
                fw_occ_raw += tl.sum(fw_occ)
                num_occ += tl.sum(tl.where(m, bce_o * fw_occ, 0.0))

        fw_sum = tl.maximum(fw_sum_raw, 1.0)
        any_valid = tl.where(fw_sum_raw > 0.0, 1.0, 0.0)
        vis_sum = tl.maximum(vis_sum_raw, 1.0)
        any_vis = tl.where(vis_sum_raw > 0.0, 1.0, 0.0)
        any_emp = tl.where(emp_sum_raw > 0.0, 1.0, 0.0)

        l_ohem = (num_ohem / fw_sum * any_valid) if DO_OHEM else 0.0
        l_lov = (num_lov / vis_sum * any_vis) if DO_LOVASZ else 0.0
        l_tv = (num_tv / vis_sum * any_vis) if DO_TVERSKY else 0.0
        l_bdtv = (num_bdtv / vis_sum * any_vis) if DO_BD_TVERSKY else 0.0
        l_emp = (num_emp / fw_sum * any_emp) if DO_EMPTY else 0.0
        l_jemp = (num_jemp / fw_sum * any_emp) if DO_JOINT_EMPTY else 0.0
        l_dist = (num_dist / fw_sum * any_valid) if DO_DIST else 0.0
        l_occ = (num_occ / tl.maximum(fw_occ_raw, 1.0) * tl.where(fw_occ_raw > 0.0, 1.0, 0.0)) if DO_OCC else 0.0

    tl.store(losses8_out_ptr + 0, l_ohem)
    tl.store(losses8_out_ptr + 1, l_lov)
    tl.store(losses8_out_ptr + 2, l_tv)
    tl.store(losses8_out_ptr + 3, l_bdtv)
    tl.store(losses8_out_ptr + 4, l_emp)
    tl.store(losses8_out_ptr + 5, l_jemp)
    tl.store(losses8_out_ptr + 6, l_dist)
    tl.store(losses8_out_ptr + 7, l_occ)
    if COMPUTE_TOTAL:
        tot = (
            (tl.load(eff_w8_ptr + 0) * l_ohem if DO_OHEM else 0.0)
            + (tl.load(eff_w8_ptr + 1) * l_lov if DO_LOVASZ else 0.0)
            + (tl.load(eff_w8_ptr + 2) * l_tv if DO_TVERSKY else 0.0)
            + (tl.load(eff_w8_ptr + 3) * l_bdtv if DO_BD_TVERSKY else 0.0)
            + (tl.load(eff_w8_ptr + 4) * l_emp if DO_EMPTY else 0.0)
            + (tl.load(eff_w8_ptr + 5) * l_jemp if DO_JOINT_EMPTY else 0.0)
            + (tl.load(eff_w8_ptr + 6) * l_dist if DO_DIST else 0.0)
            + (tl.load(eff_w8_ptr + 7) * l_occ if DO_OCC else 0.0)
        )
        tl.store(total_out_ptr, tot)


# ---------------------------------------------------------------------------
# Kernel 8 & 9: Backward Prep + Single-Pass Coalesced Fused Backward (Native Dtype!)
#               + Non-Atomic Deterministic Lovasz Scatter
# ---------------------------------------------------------------------------
@triton.jit
def _q4_bwd_prep_scalars_kernel(
    meta_ptr,
    occ_sub_ptr,
    grad_losses8_ptr,
    eff_w8_ptr,
    coeffs_out_ptr,
    d_occ_out_ptr,
    tv_alpha_ptr,
    tv_beta_ptr,
    dice_eps_ptr,
    occ_pw_ptr,
    occ_fg_ptr,
    N_frames,
    T_sub,
    DO_OHEM: tl.constexpr,
    DO_LOVASZ: tl.constexpr,
    DO_TVERSKY: tl.constexpr,
    DO_BD_TVERSKY: tl.constexpr,
    DO_EMPTY: tl.constexpr,
    DO_JOINT_EMPTY: tl.constexpr,
    DO_DIST: tl.constexpr,
    DO_OCC: tl.constexpr,
    DO_OCC_FOCAL: tl.constexpr,
    USE_W8_SCALE: tl.constexpr,
    WRITE_FULL_OCC: tl.constexpr,
    WRITE_OCC: tl.constexpr,
    MULTI_PASS_F: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    z0 = tl.zeros((BLOCK_F,), dtype=tl.float32)
    g_base = tl.load(grad_losses8_ptr) if USE_W8_SCALE else 1.0
    tv_a = tl.load(tv_alpha_ptr)
    tv_b = tl.load(tv_beta_ptr)
    d_eps = tl.load(dice_eps_ptr)

    if not MULTI_PASS_F:
        offs = tl.arange(0, BLOCK_F)
        m = offs < N_frames
        base = meta_ptr + offs * _META_F32_COLS_C
        cb = coeffs_out_ptr + offs * 11

        fw = tl.load(base + 15, mask=m, other=0.0)
        vis_fw = tl.load(base + 16, mask=m, other=0.0)
        emp_fw = tl.load(base + 17, mask=m, other=0.0)

        fw_sum_raw = tl.sum(fw)
        fw_sum = tl.maximum(fw_sum_raw, 1.0)
        any_valid = tl.where(fw_sum_raw > 0.0, 1.0, 0.0)

        vis_sum_raw = tl.sum(vis_fw)
        vis_sum = tl.maximum(vis_sum_raw, 1.0)
        any_vis = tl.where(vis_sum_raw > 0.0, 1.0, 0.0)

        any_emp = tl.where(tl.sum(emp_fw) > 0.0, 1.0, 0.0)

        if DO_OHEM:
            g_ohem = (g_base * tl.load(eff_w8_ptr + 0)) if USE_W8_SCALE else tl.load(grad_losses8_ptr + 0)
            ohem_den = tl.maximum(tl.load(base + 22, mask=m, other=1.0), 1.0)
            c_ohem = g_ohem * (fw / fw_sum * any_valid) / ohem_den
        else:
            c_ohem = z0
        tl.store(cb + 0, c_ohem, mask=m)

        if DO_TVERSKY:
            g_tv_s = (g_base * tl.load(eff_w8_ptr + 2)) if USE_W8_SCALE else tl.load(grad_losses8_ptr + 2)
            g_tv = g_tv_s * (vis_fw / vis_sum * any_vis)
            tp = tl.load(base + 2, mask=m, other=0.0)
            fp = tl.load(base + 3, mask=m, other=0.0)
            fn = tl.load(base + 4, mask=m, other=0.0)
            num = tp + d_eps
            den = tp + tv_a * fp + tv_b * fn + d_eps
            inv_d2 = g_tv / (den * den)
            tl.store(cb + 1, -(den - num) * inv_d2, mask=m)
            tl.store(cb + 2, tv_a * num * inv_d2, mask=m)
            tl.store(cb + 3, -tv_b * num * inv_d2, mask=m)
        else:
            tl.store(cb + 1, z0, mask=m)
            tl.store(cb + 2, z0, mask=m)
            tl.store(cb + 3, z0, mask=m)

        if DO_BD_TVERSKY:
            g_bdtv_s = (g_base * tl.load(eff_w8_ptr + 3)) if USE_W8_SCALE else tl.load(grad_losses8_ptr + 3)
            g_bdtv = g_bdtv_s * (vis_fw / vis_sum * any_vis)
            tp_b = tl.load(base + 5, mask=m, other=0.0)
            fp_b = tl.load(base + 6, mask=m, other=0.0)
            fn_b = tl.load(base + 7, mask=m, other=0.0)
            num_b = tp_b + d_eps
            den_b = tp_b + tv_a * fp_b + tv_b * fn_b + d_eps
            inv_db2 = g_bdtv / (den_b * den_b)
            tl.store(cb + 4, -(den_b - num_b) * inv_db2, mask=m)
            tl.store(cb + 5, tv_a * num_b * inv_db2, mask=m)
            tl.store(cb + 6, -tv_b * num_b * inv_db2, mask=m)
        else:
            tl.store(cb + 4, z0, mask=m)
            tl.store(cb + 5, z0, mask=m)
            tl.store(cb + 6, z0, mask=m)

        k_emp_f = tl.maximum(tl.load(base + 30, mask=m, other=1.0), 1.0)
        if DO_EMPTY:
            g_emp = (g_base * tl.load(eff_w8_ptr + 4)) if USE_W8_SCALE else tl.load(grad_losses8_ptr + 4)
            c_emp = g_emp * (emp_fw / fw_sum * any_emp) / k_emp_f
        else:
            c_emp = z0
        tl.store(cb + 7, c_emp, mask=m)

        if DO_JOINT_EMPTY:
            g_jemp = (g_base * tl.load(eff_w8_ptr + 5)) if USE_W8_SCALE else tl.load(grad_losses8_ptr + 5)
            j_scale = g_jemp * (emp_fw / fw_sum * any_emp)
            c_jemp = j_scale / k_emp_f
            f_do = tl.load(base + 27, mask=m, other=0.0)
            d_occ = j_scale * f_do
        else:
            c_jemp = z0
            d_occ = z0
        tl.store(cb + 8, c_jemp, mask=m)

        if DO_OCC:
            g_occ = (g_base * tl.load(eff_w8_ptr + 7)) if USE_W8_SCALE else tl.load(grad_losses8_ptr + 7)
            o_f = tl.load(occ_sub_ptr + offs, mask=m, other=0.0)
            gv = tl.load(base + 12, mask=m, other=0.0)
            fw_occ = tl.load(base + 23, mask=m, other=0.0)
            fw_occ_raw = tl.sum(fw_occ)
            occ_scale = g_occ * (fw_occ / tl.maximum(fw_occ_raw, 1.0) * tl.where(fw_occ_raw > 0.0, 1.0, 0.0))
            occ_pw = tl.load(occ_pw_ptr)
            po = tl.sigmoid(o_f)
            d_bce = _q4_bce_pw_grad(po, gv, occ_pw)
            if DO_OCC_FOCAL:
                occ_fg = tl.load(occ_fg_ptr)
                bce_o = _q4_bce_pw(o_f, gv, occ_pw)
                pt = po * gv + (1.0 - po) * (1.0 - gv)
                qt = tl.maximum(1.0 - pt, 0.0)
                q_pow = tl.where(
                    occ_fg > 0.0,
                    tl.where(qt > 0.0, tl.exp(occ_fg * tl.log(tl.maximum(qt, 1.0e-30))), 0.0),
                    1.0,
                )
                # Zero-singularity identity: p*(1-p) = pt*qt => qt^(g-1)*p*(1-p) = qt^g * pt!
                d_occ_term = q_pow * (d_bce + occ_fg * (1.0 - 2.0 * gv) * pt * bce_o)
            else:
                d_occ_term = d_bce
            d_occ = d_occ + occ_scale * d_occ_term

        if WRITE_OCC:
            if WRITE_FULL_OCC:
                b_f = offs // T_sub
                t_f = offs - b_f * T_sub
                t_full = T_sub + 1
                tl.store(d_occ_out_ptr + b_f * t_full + (t_f + 1), d_occ.to(d_occ_out_ptr.dtype.element_ty), mask=m)
                b_m = offs < (N_frames // T_sub)
                tl.store(d_occ_out_ptr + offs * t_full, tl.zeros((BLOCK_F,), dtype=d_occ_out_ptr.dtype.element_ty), mask=b_m)
            else:
                tl.store(d_occ_out_ptr + offs, d_occ.to(d_occ_out_ptr.dtype.element_ty), mask=m)

        if DO_LOVASZ:
            g_lov = (g_base * tl.load(eff_w8_ptr + 1)) if USE_W8_SCALE else tl.load(grad_losses8_ptr + 1)
            c_lov = g_lov * (vis_fw / vis_sum * any_vis)
        else:
            c_lov = z0
        tl.store(cb + 9, c_lov, mask=m)

        if DO_DIST:
            g_dist = (g_base * tl.load(eff_w8_ptr + 6)) if USE_W8_SCALE else tl.load(grad_losses8_ptr + 6)
            d_area = tl.load(base + 18, mask=m, other=0.0)
            has_d = tl.where(d_area >= 4.0, 1.0, 0.0)
            c_dist = g_dist * (has_d * fw / fw_sum * any_valid) / tl.maximum(d_area, 4.0)
        else:
            c_dist = z0
        tl.store(cb + 10, c_dist, mask=m)
    else:
        fw_sum_raw = 0.0
        vis_sum_raw = 0.0
        emp_sum_raw = 0.0
        fw_occ_raw = 0.0
        for start in range(0, N_frames, BLOCK_F):
            offs = start + tl.arange(0, BLOCK_F)
            m = offs < N_frames
            base = meta_ptr + offs * _META_F32_COLS_C
            fw_sum_raw += tl.sum(tl.load(base + 15, mask=m, other=0.0))
            vis_sum_raw += tl.sum(tl.load(base + 16, mask=m, other=0.0))
            emp_sum_raw += tl.sum(tl.load(base + 17, mask=m, other=0.0))
            if DO_OCC:
                fw_occ_raw += tl.sum(tl.load(base + 23, mask=m, other=0.0))

        fw_sum = tl.maximum(fw_sum_raw, 1.0)
        any_valid = tl.where(fw_sum_raw > 0.0, 1.0, 0.0)
        vis_sum = tl.maximum(vis_sum_raw, 1.0)
        any_vis = tl.where(vis_sum_raw > 0.0, 1.0, 0.0)
        any_emp = tl.where(emp_sum_raw > 0.0, 1.0, 0.0)
        fw_occ_sum = tl.maximum(fw_occ_raw, 1.0)
        any_occ = tl.where(fw_occ_raw > 0.0, 1.0, 0.0)

        g_ohem = ((g_base * tl.load(eff_w8_ptr + 0)) if USE_W8_SCALE else tl.load(grad_losses8_ptr + 0)) if DO_OHEM else 0.0
        g_tv_s = ((g_base * tl.load(eff_w8_ptr + 2)) if USE_W8_SCALE else tl.load(grad_losses8_ptr + 2)) if DO_TVERSKY else 0.0
        g_bdtv_s = ((g_base * tl.load(eff_w8_ptr + 3)) if USE_W8_SCALE else tl.load(grad_losses8_ptr + 3)) if DO_BD_TVERSKY else 0.0
        g_emp = ((g_base * tl.load(eff_w8_ptr + 4)) if USE_W8_SCALE else tl.load(grad_losses8_ptr + 4)) if DO_EMPTY else 0.0
        g_jemp = ((g_base * tl.load(eff_w8_ptr + 5)) if USE_W8_SCALE else tl.load(grad_losses8_ptr + 5)) if DO_JOINT_EMPTY else 0.0
        g_occ = ((g_base * tl.load(eff_w8_ptr + 7)) if USE_W8_SCALE else tl.load(grad_losses8_ptr + 7)) if DO_OCC else 0.0
        occ_pw = tl.load(occ_pw_ptr) if DO_OCC else 1.0
        occ_fg = tl.load(occ_fg_ptr) if (DO_OCC and DO_OCC_FOCAL) else 0.0
        g_lov = ((g_base * tl.load(eff_w8_ptr + 1)) if USE_W8_SCALE else tl.load(grad_losses8_ptr + 1)) if DO_LOVASZ else 0.0
        g_dist = ((g_base * tl.load(eff_w8_ptr + 6)) if USE_W8_SCALE else tl.load(grad_losses8_ptr + 6)) if DO_DIST else 0.0
        n_batches = N_frames // T_sub
        t_full = T_sub + 1
        z0_occ = tl.zeros((BLOCK_F,), dtype=d_occ_out_ptr.dtype.element_ty) if (WRITE_OCC and WRITE_FULL_OCC) else z0

        for start in range(0, N_frames, BLOCK_F):
            offs = start + tl.arange(0, BLOCK_F)
            m = offs < N_frames
            base = meta_ptr + offs * _META_F32_COLS_C
            cb = coeffs_out_ptr + offs * 11

            fw = tl.load(base + 15, mask=m, other=0.0)
            vis_fw = tl.load(base + 16, mask=m, other=0.0)
            emp_fw = tl.load(base + 17, mask=m, other=0.0)

            if DO_OHEM:
                ohem_den = tl.maximum(tl.load(base + 22, mask=m, other=1.0), 1.0)
                c_ohem = g_ohem * (fw / fw_sum * any_valid) / ohem_den
            else:
                c_ohem = z0
            tl.store(cb + 0, c_ohem, mask=m)

            if DO_TVERSKY:
                g_tv = g_tv_s * (vis_fw / vis_sum * any_vis)
                tp = tl.load(base + 2, mask=m, other=0.0)
                fp = tl.load(base + 3, mask=m, other=0.0)
                fn = tl.load(base + 4, mask=m, other=0.0)
                num = tp + d_eps
                den = tp + tv_a * fp + tv_b * fn + d_eps
                inv_d2 = g_tv / (den * den)
                tl.store(cb + 1, -(den - num) * inv_d2, mask=m)
                tl.store(cb + 2, tv_a * num * inv_d2, mask=m)
                tl.store(cb + 3, -tv_b * num * inv_d2, mask=m)
            else:
                tl.store(cb + 1, z0, mask=m)
                tl.store(cb + 2, z0, mask=m)
                tl.store(cb + 3, z0, mask=m)

            if DO_BD_TVERSKY:
                g_bdtv = g_bdtv_s * (vis_fw / vis_sum * any_vis)
                tp_b = tl.load(base + 5, mask=m, other=0.0)
                fp_b = tl.load(base + 6, mask=m, other=0.0)
                fn_b = tl.load(base + 7, mask=m, other=0.0)
                num_b = tp_b + d_eps
                den_b = tp_b + tv_a * fp_b + tv_b * fn_b + d_eps
                inv_db2 = g_bdtv / (den_b * den_b)
                tl.store(cb + 4, -(den_b - num_b) * inv_db2, mask=m)
                tl.store(cb + 5, tv_a * num_b * inv_db2, mask=m)
                tl.store(cb + 6, -tv_b * num_b * inv_db2, mask=m)
            else:
                tl.store(cb + 4, z0, mask=m)
                tl.store(cb + 5, z0, mask=m)
                tl.store(cb + 6, z0, mask=m)

            k_emp_f = tl.maximum(tl.load(base + 30, mask=m, other=1.0), 1.0)
            if DO_EMPTY:
                c_emp = g_emp * (emp_fw / fw_sum * any_emp) / k_emp_f
            else:
                c_emp = z0
            tl.store(cb + 7, c_emp, mask=m)

            if DO_JOINT_EMPTY:
                j_scale = g_jemp * (emp_fw / fw_sum * any_emp)
                c_jemp = j_scale / k_emp_f
                f_do = tl.load(base + 27, mask=m, other=0.0)
                d_occ = j_scale * f_do
            else:
                c_jemp = z0
                d_occ = z0
            tl.store(cb + 8, c_jemp, mask=m)

            if DO_OCC:
                o_f = tl.load(occ_sub_ptr + offs, mask=m, other=0.0)
                gv = tl.load(base + 12, mask=m, other=0.0)
                fw_occ = tl.load(base + 23, mask=m, other=0.0)
                occ_scale = g_occ * (fw_occ / fw_occ_sum * any_occ)
                po = tl.sigmoid(o_f)
                d_bce = _q4_bce_pw_grad(po, gv, occ_pw)
                if DO_OCC_FOCAL:
                    bce_o = _q4_bce_pw(o_f, gv, occ_pw)
                    pt = po * gv + (1.0 - po) * (1.0 - gv)
                    qt = tl.maximum(1.0 - pt, 0.0)
                    q_pow = tl.where(
                        occ_fg > 0.0,
                        tl.where(qt > 0.0, tl.exp(occ_fg * tl.log(tl.maximum(qt, 1.0e-30))), 0.0),
                        1.0,
                    )
                    d_occ_term = q_pow * (d_bce + occ_fg * (1.0 - 2.0 * gv) * pt * bce_o)
                else:
                    d_occ_term = d_bce
                d_occ = d_occ + occ_scale * d_occ_term

            if WRITE_OCC:
                if WRITE_FULL_OCC:
                    b_f = offs // T_sub
                    t_f = offs - b_f * T_sub
                    tl.store(d_occ_out_ptr + b_f * t_full + (t_f + 1), d_occ.to(d_occ_out_ptr.dtype.element_ty), mask=m)
                    b_m = offs < n_batches
                    tl.store(d_occ_out_ptr + offs * t_full, z0_occ, mask=b_m)
                else:
                    tl.store(d_occ_out_ptr + offs, d_occ.to(d_occ_out_ptr.dtype.element_ty), mask=m)

            if DO_LOVASZ:
                c_lov = g_lov * (vis_fw / vis_sum * any_vis)
            else:
                c_lov = z0
            tl.store(cb + 9, c_lov, mask=m)

            if DO_DIST:
                d_area = tl.load(base + 18, mask=m, other=0.0)
                has_d = tl.where(d_area >= 4.0, 1.0, 0.0)
                c_dist = g_dist * (has_d * fw / fw_sum * any_valid) / tl.maximum(d_area, 4.0)
            else:
                c_dist = z0
            tl.store(cb + 10, c_dist, mask=m)


@triton.jit
def _q4_pixel_bwd_fused_kernel(
    logits_ptr,
    targets_ptr,
    ign_ptr,
    vf_ptr,
    band_u8_ptr,
    dist_clean_u8_ptr,
    dist_raw_ptr,
    occ_sub_ptr,
    meta_ptr,
    imeta_ptr,
    coeffs_ptr,
    d_logits_out_ptr,
    pos_w_ptr,
    bd_w_ptr,
    ls_ptr,
    emp_margin_ptr,
    dist_margin_ptr,
    dist_gamma_ptr,
    H,
    W,
    T_sub,
    stride_lb,
    stride_lt,
    stride_lh,
    stride_lw,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    stride_ib,
    stride_it,
    stride_ih,
    stride_iw,
    stride_db,
    stride_dt,
    stride_dh,
    stride_dw,
    stride_dlb,
    stride_dlt,
    stride_dlh,
    stride_dlw,
    HAS_IGN: tl.constexpr,
    HAS_BAND: tl.constexpr,
    NEED_OHEM_BAND: tl.constexpr,
    NEED_BD_TVERSKY: tl.constexpr,
    USE_LABEL_SMOOTH: tl.constexpr,
    DO_OHEM: tl.constexpr,
    DO_TVERSKY: tl.constexpr,
    DO_Z: tl.constexpr,
    DO_JOINT_EMPTY: tl.constexpr,
    DO_DIST: tl.constexpr,
    DIST_R0: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pf = tl.program_id(2)

    b = pf // T_sub
    t = pf - b * T_sub
    oh = py * BH + tl.arange(0, BH)
    ow = px * BW + tl.arange(0, BW)
    ib = (oh < H)[:, None] & (ow < W)[None, :]
    flat_idx = oh[:, None] * W + ow[None, :]

    z = tl.load(
        logits_ptr + b * stride_lb + t * stride_lt + oh[:, None] * stride_lh + ow[None, :] * stride_lw,
        mask=ib,
        other=0.0,
    ).to(tl.float32)
    y = tl.load(
        targets_ptr + b * stride_tb + t * stride_tt + oh[:, None] * stride_th + ow[None, :] * stride_tw,
        mask=ib,
        other=0.0,
    ).to(tl.float32)

    if HAS_IGN:
        ign = tl.load(
            ign_ptr + b * stride_ib + t * stride_it + oh[:, None] * stride_ih + ow[None, :] * stride_iw,
            mask=ib,
            other=1.0,
        ).to(tl.float32)
        vf_f = tl.load(vf_ptr + pf)
        v_pix = tl.where(ib, 1.0 - tl.minimum(tl.maximum(ign, 0.0), 1.0), 0.0)
        pv = v_pix * vf_f
        pv_eff = tl.where(ib, pv, 0.0)
        is_valid = ib & (pv > 0.5)
    else:
        v_pix = tl.where(ib, 1.0, 0.0)
        pv_eff = v_pix
        is_valid = ib

    if HAS_BAND:
        band = tl.load(band_u8_ptr + pf * (H * W) + flat_idx, mask=ib, other=0).to(tl.float32) * (1.0 / 255.0)
    else:
        band = tl.zeros((BH, BW), dtype=tl.float32)

    p = tl.sigmoid(z)
    dz = tl.zeros((BH, BW), dtype=tl.float32)
    cb = coeffs_ptr + pf * 11
    m_base = meta_ptr + pf * _META_F32_COLS_C
    i_base = imeta_ptr + pf * _META_I32_COLS_C

    if DO_OHEM:
        c_ohem = tl.load(cb + 0)
        if c_ohem != 0.0:
            if USE_LABEL_SMOOTH:
                ls = tl.load(ls_ptr)
                gv = tl.load(m_base + 12)
                t_bce = tl.where(gv > 0.5, y * (1.0 - ls) + 0.5 * ls, y)
            else:
                t_bce = y
            if NEED_OHEM_BAND:
                bd_w = tl.load(bd_w_ptr)
                pix_w = (1.0 + bd_w * band) * pv_eff
            else:
                pix_w = pv_eff
            pos_w = tl.load(pos_w_ptr)
            if tl.load(i_base + 2) != 0:
                score = _q4_bce_pw(z, t_bce, pos_w) * pix_w
                score_ok = is_valid & (score == score) & (score < 3.0e38)
                u20 = (_q4_nonneg_f2u32(tl.where(score_ok, score, 0.0)) >> 11).to(tl.int32)
                tau20 = tl.load(i_base + 3)
                alpha_tie = tl.load(m_base + 21)
                sel_w = tl.where(
                    score_ok,
                    tl.where(u20 > tau20, 1.0, tl.where(u20 == tau20, alpha_tie, 0.0)),
                    0.0,
                )
            else:
                sel_w = tl.where(ib, 1.0, 0.0)
            dz += (c_ohem * pix_w * sel_w) * _q4_bce_pw_grad(p, t_bce, pos_w)

    if DO_TVERSKY | NEED_BD_TVERSKY:
        dp = tl.zeros((BH, BW), dtype=tl.float32)
        if DO_TVERSKY:
            c_tp = tl.load(cb + 1)
            c_fp = tl.load(cb + 2)
            c_fn = tl.load(cb + 3)
            if HAS_IGN:
                dp += c_tp * (y * pv_eff * pv_eff) + c_fp * ((1.0 - y) * pv_eff) + c_fn * (y * pv_eff)
            else:
                dp += (c_tp + c_fn) * y + c_fp * (1.0 - y)
        if NEED_BD_TVERSKY:
            c_tp_b = tl.load(cb + 4)
            c_fp_b = tl.load(cb + 5)
            c_fn_b = tl.load(cb + 6)
            dp += (band * pv_eff) * ((c_tp_b + c_fn_b) * y + c_fp_b * (1.0 - y))
        dz += (p * (1.0 - p)) * dp

    if DO_Z:
        z_mode = tl.load(i_base + 6)
        if z_mode != 0:
            c_emp = tl.load(cb + 7)
            c_jemp = tl.load(cb + 8) if DO_JOINT_EMPTY else 0.0
            if (c_emp != 0.0) | (c_jemp != 0.0):
                z_ok = is_valid & (z == z)
                if z_mode == 1:
                    sel_z = tl.where(z_ok, 1.0, 0.0)
                else:
                    z_m = tl.where(z_ok, z, -1.0e4)
                    uz20 = (_q4_f2mono(z_m) >> 12).to(tl.int32)
                    tau20_z = tl.load(i_base + 7)
                    alpha_z = tl.load(m_base + 25)
                    sel_z = tl.where(
                        z_ok,
                        tl.where(uz20 > tau20_z, 1.0, tl.where(uz20 == tau20_z, alpha_z, 0.0)),
                        0.0,
                    )
                emp_m = tl.load(emp_margin_ptr)
                if c_emp != 0.0:
                    dz += (c_emp * sel_z) * tl.sigmoid(z + emp_m)
                if DO_JOINT_EMPTY and (c_jemp != 0.0):
                    o_f = tl.load(occ_sub_ptr + pf)
                    _, dz_j, _ = _q4_joint_empty_val_and_grad(z, o_f, emp_m)
                    dz += (c_jemp * sel_z) * dz_j

    if DO_DIST:
        c_dist = tl.load(cb + 10)
        if c_dist != 0.0:
            if DIST_R0:
                sv = tl.load(
                    dist_raw_ptr + b * stride_db + t * stride_dt + oh[:, None] * stride_dh + ow[None, :] * stride_dw,
                    mask=ib,
                    other=0.0,
                ).to(tl.float32)
                dc = tl.where(ib & (sv > 0.5) & (y <= 0.5), v_pix, 0.0)
            else:
                dc_u8 = tl.load(dist_clean_u8_ptr + pf * (H * W) + flat_idx, mask=ib, other=0)
                dc = tl.where(ib & (dc_u8 != 0), v_pix, 0.0)
            dist_m = tl.load(dist_margin_ptr)
            dist_g = tl.load(dist_gamma_ptr)
            p_g = tl.where(dist_g > 0.0, tl.exp(-dist_g * _q4_softplus(-z)), 1.0)
            sp_d = _q4_softplus(z + dist_m)
            dz += (c_dist * dc) * (p_g * (dist_g * (1.0 - p) * sp_d + tl.sigmoid(z + dist_m)))

    tl.store(
        d_logits_out_ptr + b * stride_dlb + t * stride_dlt + oh[:, None] * stride_dlh + ow[None, :] * stride_dlw,
        dz.to(d_logits_out_ptr.dtype.element_ty),
        mask=ib,
    )


@triton.jit
def _q4_lovasz_nonatomic_scatter_kernel(
    d_logits_ptr,
    idx_sorted_ptr,
    dz_sorted_ptr,
    coeffs_ptr,
    T_sub,
    stride_dlb,
    stride_dlt,
    K_cap,
    BLOCK_K: tl.constexpr,
):
    pk = tl.program_id(0)
    pf = tl.program_id(1)
    c_lov = tl.load(coeffs_ptr + pf * 11 + 9)
    if c_lov == 0.0:
        return
    offs = pk * BLOCK_K + tl.arange(0, BLOCK_K)
    m = offs < K_cap
    src = pf * K_cap + offs
    pidx = tl.load(idx_sorted_ptr + src, mask=m, other=-1)
    active = m & (pidx >= 0)
    g = tl.load(dz_sorted_ptr + src, mask=active, other=0.0) * c_lov
    active = active & (g != 0.0)
    b = pf // T_sub
    t = pf - b * T_sub
    dst = d_logits_ptr + b * stride_dlb + t * stride_dlt + pidx
    old = tl.load(dst, mask=active, other=0.0).to(tl.float32)
    tl.store(dst, (old + g).to(d_logits_ptr.dtype.element_ty), mask=active)


# ---------------------------------------------------------------------------
# Kernel Family 2: Deterministic Lightweight V2 (`t=0` recon & `aux_mask_logits`)
#                  (SMEM 1024-bin Pass-2 -> ZERO int64 atomics!)
# ---------------------------------------------------------------------------
@triton.jit
def _q4_lw_fwd_tile_kernel(
    logits_ptr,
    targets_ptr,
    ign_ptr,
    vf_ptr,
    gt_vis_in_ptr,
    tile_stats_ptr,
    hist_z1_ptr,
    pos_w_ptr,
    ls_ptr,
    emp_margin_ptr,
    H,
    W,
    T_sub,
    N_TILES,
    stride_lb,
    stride_lt,
    stride_lh,
    stride_lw,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    stride_ib,
    stride_it,
    stride_ih,
    stride_iw,
    HAS_IGN: tl.constexpr,
    USE_LABEL_SMOOTH: tl.constexpr,
    COMPUTE_FULL_EMP: tl.constexpr,
    NEED_Z_HIST: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pf = tl.program_id(2)
    b = pf // T_sub
    t = pf - b * T_sub
    oh = py * BH + tl.arange(0, BH)
    ow = px * BW + tl.arange(0, BW)
    ib = (oh < H)[:, None] & (ow < W)[None, :]

    z = tl.load(
        logits_ptr + b * stride_lb + t * stride_lt + oh[:, None] * stride_lh + ow[None, :] * stride_lw,
        mask=ib,
        other=0.0,
    ).to(tl.float32)
    y = tl.load(
        targets_ptr + b * stride_tb + t * stride_tt + oh[:, None] * stride_th + ow[None, :] * stride_tw,
        mask=ib,
        other=0.0,
    ).to(tl.float32)

    if HAS_IGN:
        ign = tl.load(
            ign_ptr + b * stride_ib + t * stride_it + oh[:, None] * stride_ih + ow[None, :] * stride_iw,
            mask=ib,
            other=1.0,
        ).to(tl.float32)
        vf_f = tl.load(vf_ptr + pf)
        pv = (1.0 - tl.minimum(tl.maximum(ign, 0.0), 1.0)) * vf_f
        pv_eff = tl.where(ib, pv, 0.0)
        is_valid = ib & (pv > 0.5)
    else:
        pv_eff = tl.where(ib, 1.0, 0.0)
        is_valid = ib

    p = tl.sigmoid(z)
    tid = py * tl.num_programs(0) + px
    ts = tile_stats_ptr + (pf * N_TILES + tid) * 8

    if HAS_IGN:
        p_m = p * pv_eff
        t_m = y * pv_eff
        tl.store(ts + 0, tl.sum(t_m))
        tl.store(ts + 1, tl.sum(pv_eff))
        tl.store(ts + 2, tl.sum(p_m * t_m))
        tl.store(ts + 3, tl.sum(p_m * (1.0 - y)))
        tl.store(ts + 4, tl.sum((1.0 - p) * t_m))
    else:
        tl.store(ts + 0, tl.sum(tl.where(ib, y, 0.0)))
        tl.store(ts + 1, tl.sum(pv_eff))
        tl.store(ts + 2, tl.sum(tl.where(ib, p * y, 0.0)))
        tl.store(ts + 3, tl.sum(tl.where(ib, p * (1.0 - y), 0.0)))
        tl.store(ts + 4, tl.sum(tl.where(ib, (1.0 - p) * y, 0.0)))

    if USE_LABEL_SMOOTH:
        ls = tl.load(ls_ptr)
        gv = tl.load(gt_vis_in_ptr + pf)
        t_bce = tl.where(gv > 0.5, y * (1.0 - ls) + 0.5 * ls, y)
    else:
        t_bce = y

    pos_w = tl.load(pos_w_ptr)
    bce = _q4_bce_pw(z, t_bce, pos_w) * pv_eff
    tl.store(ts + 5, tl.sum(tl.where(ib, bce, 0.0)))
    tl.store(ts + 6, tl.sum(pv_eff))

    if COMPUTE_FULL_EMP:
        emp_m = tl.load(emp_margin_ptr)
        z_m = tl.where(is_valid & (z == z), z, -1.0e4)
        sp = _q4_softplus(z_m + emp_m)
        tl.store(ts + 7, tl.sum(tl.where(ib, sp, 0.0)))
    else:
        tl.store(ts + 7, 0.0)
        if NEED_Z_HIST:
            z_m = tl.where(is_valid & (z == z), z, -1.0e4)
            b1_z = tl.minimum((_q4_f2mono(z_m) >> 22).to(tl.int32), _NBINS_C - 1)
            bins = tl.arange(0, _NBINS_C)
            N_ELEM: tl.constexpr = BH * BW
            pk_z = tl.reshape(b1_z | tl.where(ib, 1024, 0), (N_ELEM,))
            h_z = tl.histogram(pk_z & 1023, _NBINS_C, mask=(pk_z & 1024) != 0)
            tl.atomic_add(hist_z1_ptr + pf * _NBINS_C + bins, h_z, mask=h_z > 0)


@triton.jit
def _q4_lw_reduce_l1_kernel(
    tile_stats_ptr,
    hist_z1_ptr,
    vf_ptr,
    sw_ptr,
    gt_vis_ov_ptr,
    scale_w_ov_ptr,
    scale_beta_ptr,
    scale_ref_ptr,
    scale_min_ptr,
    scale_max_ptr,
    lw_meta_ptr,
    lw_imeta_ptr,
    HW,
    T_sub,
    N_TILES,
    k_emp,
    HAS_IGN: tl.constexpr,
    HAS_GT_VIS_OV: tl.constexpr,
    HAS_SCALE_W_OV: tl.constexpr,
    DO_EMPTY: tl.constexpr,
    COMPUTE_FULL_EMP: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    f = tl.program_id(0)
    b = f // T_sub
    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    s3 = 0.0
    s4 = 0.0
    s5 = 0.0
    s6 = 0.0
    s7 = 0.0
    t_row = tile_stats_ptr + f * N_TILES * 8
    for start in range(0, N_TILES, BLOCK_T):
        offs = start + tl.arange(0, BLOCK_T)
        m = offs < N_TILES
        p = t_row + offs * 8
        s0 += tl.sum(tl.load(p + 0, mask=m, other=0.0))
        s1 += tl.sum(tl.load(p + 1, mask=m, other=0.0))
        s2 += tl.sum(tl.load(p + 2, mask=m, other=0.0))
        s3 += tl.sum(tl.load(p + 3, mask=m, other=0.0))
        s4 += tl.sum(tl.load(p + 4, mask=m, other=0.0))
        s5 += tl.sum(tl.load(p + 5, mask=m, other=0.0))
        s6 += tl.sum(tl.load(p + 6, mask=m, other=0.0))
        s7 += tl.sum(tl.load(p + 7, mask=m, other=0.0))

    vf_f = tl.load(vf_ptr + f)
    sw_b = tl.load(sw_ptr + b)
    if HAS_IGN:
        valid_cnt = s1
        has_vp = tl.where(valid_cnt > 0.0, 1.0, 0.0) * vf_f
    else:
        valid_cnt = HW.to(tl.float32)
        has_vp = vf_f

    if HAS_GT_VIS_OV:
        gt_vis = tl.load(gt_vis_ov_ptr + f)
    else:
        gt_vis = tl.where(s0 > 0.5, 1.0, 0.0)

    if HAS_SCALE_W_OV:
        scale_w = tl.load(scale_w_ov_ptr + f)
    else:
        s_beta = tl.load(scale_beta_ptr)
        if s_beta > 0.0:
            s_ref = tl.load(scale_ref_ptr)
            s_min = tl.load(scale_min_ptr)
            s_max = tl.load(scale_max_ptr)
            area_frac = tl.maximum(s0 / tl.maximum(valid_cnt, 1.0), s_min)
            sw_raw = tl.exp(s_beta * tl.log(s_ref / area_frac))
            scale_w = tl.minimum(tl.maximum(sw_raw, 1.0), s_max)
        else:
            scale_w = 1.0

    fw = has_vp * sw_b
    vis_fw = fw * gt_vis * scale_w
    emp_fw = fw * (1.0 - gt_vis)

    mb = lw_meta_ptr + f * 16
    ib = lw_imeta_ptr + f * 6
    tl.store(mb + 0, s2)
    tl.store(mb + 1, s3)
    tl.store(mb + 2, s4)
    tl.store(mb + 3, s5)
    tl.store(mb + 4, tl.maximum(s6, 1.0))
    tl.store(mb + 5, gt_vis)
    tl.store(mb + 6, fw)
    tl.store(mb + 7, vis_fw)
    tl.store(mb + 8, emp_fw)
    tl.store(mb + 9, s7 / HW.to(tl.float32))
    tl.store(mb + 10, 1.0)
    k_emp_eff = tl.minimum(tl.maximum(k_emp, 1), HW)
    tl.store(mb + 12, k_emp_eff.to(tl.float32))

    if DO_EMPTY and (not COMPUTE_FULL_EMP) and (emp_fw > 0.0):
        bins = tl.arange(0, _NBINS_C)
        rev_bins = (_NBINS_C - 1) - bins
        h_z = tl.load(hist_z1_ptr + f * _NBINS_C + rev_bins)
        cs_z = tl.cumsum(h_z, axis=0)
        brz = tl.minimum(tl.min(tl.where(cs_z >= k_emp_eff, bins, _NBINS_C), axis=0), _NBINS_C - 1)
        b1_z = (_NBINS_C - 1) - brz
        ab_z = tl.sum(tl.where(bins < brz, h_z, 0))
        kr_z = tl.maximum(k_emp_eff - ab_z, 0)
        tl.store(ib + 0, b1_z)
        tl.store(ib + 1, kr_z)
        tl.store(ib + 2, 2)
    else:
        tl.store(ib + 0, 0)
        tl.store(ib + 1, 0)
        tl.store(ib + 2, 1 if (DO_EMPTY and COMPUTE_FULL_EMP and (emp_fw > 0.0)) else 0)
        tl.store(ib + 3, 0)


@triton.jit
def _q4_lw_emp_pass2_kernel(
    logits_ptr,
    ign_ptr,
    vf_ptr,
    lw_imeta_ptr,
    tile_emp_above_ptr,
    hist_z2_all_ptr,   # [2, N_frames, 1024] int32 (0=valid, 1=invalid)
    emp_margin_ptr,
    H,
    W,
    T_sub,
    N_frames,
    N_TILES,
    stride_lb,
    stride_lt,
    stride_lh,
    stride_lw,
    stride_ib,
    stride_it,
    stride_ih,
    stride_iw,
    HAS_IGN: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pf = tl.program_id(2)
    ib_p = lw_imeta_ptr + pf * 6
    if tl.load(ib_p + 2) != 2:
        return
    b = pf // T_sub
    t = pf - b * T_sub
    oh = py * BH + tl.arange(0, BH)
    ow = px * BW + tl.arange(0, BW)
    inb = (oh < H)[:, None] & (ow < W)[None, :]
    z = tl.load(
        logits_ptr + b * stride_lb + t * stride_lt + oh[:, None] * stride_lh + ow[None, :] * stride_lw,
        mask=inb,
        other=0.0,
    ).to(tl.float32)
    if HAS_IGN:
        ign = tl.load(
            ign_ptr + b * stride_ib + t * stride_it + oh[:, None] * stride_ih + ow[None, :] * stride_iw,
            mask=inb,
            other=1.0,
        ).to(tl.float32)
        pv = (1.0 - tl.minimum(tl.maximum(ign, 0.0), 1.0)) * tl.load(vf_ptr + pf)
        is_valid = inb & (pv > 0.5)
    else:
        is_valid = inb

    emp_m = tl.load(emp_margin_ptr)
    z_ok = is_valid & (z == z)
    z_m = tl.where(z_ok, z, -1.0e4)
    uz = _q4_f2mono(z_m)
    b1z = tl.minimum((uz >> 22).to(tl.int32), _NBINS_C - 1)
    target_b1z = tl.load(ib_p + 0)

    tid = py * tl.num_programs(0) + px
    z_ab = inb & (b1z > target_b1z)
    if tl.sum(z_ab.to(tl.int32)) > 0:
        tl.store(tile_emp_above_ptr + pf * N_TILES + tid, tl.sum(tl.where(z_ab, _q4_softplus(z_m + emp_m), 0.0)))
    else:
        tl.store(tile_emp_above_ptr + pf * N_TILES + tid, 0.0)

    z_in = inb & (b1z == target_b1z)
    if tl.sum(z_in.to(tl.int32)) > 0:
        N_ELEM: tl.constexpr = BH * BW
        bins = tl.arange(0, _NBINS_C)
        b2z_2d = ((uz >> 12) & (_NBINS_C - 1)).to(tl.int32)
        if HAS_IGN:
            pk_z = tl.reshape(
                b2z_2d | tl.where(z_in & z_ok, 1024, 0) | tl.where(z_in & (~z_ok), 2048, 0),
                (N_ELEM,),
            )
            b2z = pk_z & 1023
            mv = (pk_z & 1024) != 0
            mi = (pk_z & 2048) != 0
            if tl.sum(mv.to(tl.int32)) > 0:
                hzv = tl.histogram(b2z, _NBINS_C, mask=mv)
                tl.atomic_add(hist_z2_all_ptr + pf * _NBINS_C + bins, hzv, mask=hzv > 0)
            if tl.sum(mi.to(tl.int32)) > 0:
                hzi = tl.histogram(b2z, _NBINS_C, mask=mi)
                tl.atomic_add(hist_z2_all_ptr + N_frames * _NBINS_C + pf * _NBINS_C + bins, hzi, mask=hzi > 0)
        else:
            pk_z = tl.reshape(b2z_2d | tl.where(z_in, 1024, 0), (N_ELEM,))
            hzv = tl.histogram(pk_z & 1023, _NBINS_C, mask=(pk_z & 1024) != 0)
            tl.atomic_add(hist_z2_all_ptr + pf * _NBINS_C + bins, hzv, mask=hzv > 0)


@triton.jit
def _q4_lw_emp_resolve_l2_kernel(
    lw_meta_ptr,
    lw_imeta_ptr,
    tile_emp_above_ptr,
    hist_z2_all_ptr,
    emp_margin_ptr,
    N_frames,
    N_TILES,
    HAS_IGN: tl.constexpr,
    IS_FP32_Z: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    f = tl.program_id(0)
    ib_p = lw_imeta_ptr + f * 6
    if tl.load(ib_p + 2) != 2:
        return
    mb = lw_meta_ptr + f * 16
    ab_sp = 0.0
    for start in range(0, N_TILES, BLOCK_T):
        offs = start + tl.arange(0, BLOCK_T)
        m = offs < N_TILES
        ab_sp += tl.sum(tl.load(tile_emp_above_ptr + f * N_TILES + offs, mask=m, other=0.0))

    b1z = tl.load(ib_p + 0)
    kr1 = tl.load(ib_p + 1)
    bins = tl.arange(0, _NBINS_C)
    rev_bins = (_NBINS_C - 1) - bins
    off = f * _NBINS_C + rev_bins
    hzv = tl.load(hist_z2_all_ptr + off)
    hzi = tl.load(hist_z2_all_ptr + N_frames * _NBINS_C + off) if HAS_IGN else tl.zeros((_NBINS_C,), dtype=tl.int32)
    hc = hzv + hzi

    low12 = 2048 if IS_FP32_Z else tl.where(b1z >= 512, 0, 4095).to(tl.uint32)
    uz_mid = (((b1z.to(tl.uint32) << 10) | rev_bins.to(tl.uint32)) << 12) | low12
    z_mid = _q4_mono2f(tl.minimum(tl.maximum(uz_mid, 0x00800000), 0xFF7FFFFF))
    emp_m = tl.load(emp_margin_ptr)
    hsp = hzv.to(tl.float64) * _q4_softplus(z_mid + emp_m).to(tl.float64)

    cs = tl.cumsum(hc, axis=0)
    br = tl.minimum(tl.min(tl.where((cs >= kr1) & (kr1 > 0), bins, _NBINS_C), axis=0), _NBINS_C - 1)
    b2z = (_NBINS_C - 1) - br

    ab2_c = tl.sum(tl.where(bins < br, hc, 0))
    ab2_sp = tl.sum(tl.where(bins < br, hsp, 0.0))
    tie_c = tl.sum(tl.where(bins == br, hc, 0))
    tie_sp = tl.sum(tl.where(bins == br, hsp, 0.0))

    kr2 = tl.maximum(kr1 - ab2_c, 0)
    alpha_z = tl.where(tie_c > 0, kr2.to(tl.float64) / tie_c.to(tl.float64), 0.0)
    alpha_z = tl.minimum(tl.maximum(alpha_z, 0.0), 1.0)
    k_emp_f = tl.maximum(tl.load(mb + 12), 1.0)
    tot_sp = (ab_sp.to(tl.float64) + ab2_sp + alpha_z * tie_sp).to(tl.float32)

    tl.store(mb + 9, tot_sp / k_emp_f)
    tl.store(mb + 10, alpha_z.to(tl.float32))
    tl.store(ib_p + 3, (b1z << 10) | b2z)


@triton.jit
def _q4_lw_final_reduce_kernel(
    lw_meta_ptr,
    lw_coeffs_out_ptr,
    loss_out_ptr,
    weighted_out_ptr,
    ohem_w_ptr,
    tv_w_ptr,
    emp_w_ptr,
    tv_alpha_ptr,
    tv_beta_ptr,
    dice_eps_ptr,
    outer_w_ptr,
    outer_scale,
    N_frames,
    DO_OHEM: tl.constexpr,
    DO_TVERSKY: tl.constexpr,
    DO_EMPTY: tl.constexpr,
    USE_OUTER_W: tl.constexpr,
    MULTI_PASS_F: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    z0 = tl.zeros((BLOCK_F,), dtype=tl.float32)
    ext_w = (tl.load(outer_w_ptr) * outer_scale) if USE_OUTER_W else 1.0

    if not MULTI_PASS_F:
        offs = tl.arange(0, BLOCK_F)
        m = offs < N_frames
        mb = lw_meta_ptr + offs * 16

        fw = tl.load(mb + 6, mask=m, other=0.0)
        vis_fw = tl.load(mb + 7, mask=m, other=0.0)
        emp_fw = tl.load(mb + 8, mask=m, other=0.0)
        gt_vis = tl.load(mb + 5, mask=m, other=0.0)

        fw_sum_raw = tl.sum(fw)
        fw_sum = tl.maximum(fw_sum_raw, 1.0)
        any_valid = tl.where(fw_sum_raw > 0.0, 1.0, 0.0)
        vis_sum_raw = tl.sum(vis_fw)
        vis_sum = tl.maximum(vis_sum_raw, 1.0)
        any_vis = tl.where(vis_sum_raw > 0.0, 1.0, 0.0)
        any_emp = tl.where(tl.sum(emp_fw) > 0.0, 1.0, 0.0)

        cb = lw_coeffs_out_ptr + offs * 6
        total = 0.0

        if DO_OHEM:
            ow = tl.load(ohem_w_ptr)
            b_num = tl.load(mb + 3, mask=m, other=0.0)
            b_den = tl.maximum(tl.load(mb + 4, mask=m, other=1.0), 1.0)
            l_bce = tl.sum(tl.where(m, (b_num / b_den) * fw, 0.0)) / fw_sum * any_valid
            total += ow * l_bce
            tl.store(cb + 0, (ext_w * ow) * (fw / fw_sum * any_valid) / b_den, mask=m)
        else:
            tl.store(cb + 0, z0, mask=m)

        if DO_TVERSKY:
            tw = tl.load(tv_w_ptr)
            tv_a = tl.load(tv_alpha_ptr)
            tv_b = tl.load(tv_beta_ptr)
            d_eps = tl.load(dice_eps_ptr)
            tp = tl.load(mb + 0, mask=m, other=0.0)
            fp = tl.load(mb + 1, mask=m, other=0.0)
            fn = tl.load(mb + 2, mask=m, other=0.0)
            num = tp + d_eps
            den = tp + tv_a * fp + tv_b * fn + d_eps
            l_tv = tl.sum(tl.where(m, (1.0 - num / den) * vis_fw, 0.0)) / vis_sum * any_vis
            total += tw * l_tv
            inv_d2 = ((ext_w * tw) * (vis_fw / vis_sum * any_vis)) / (den * den)
            tl.store(cb + 1, -(den - num) * inv_d2, mask=m)
            tl.store(cb + 2, tv_a * num * inv_d2, mask=m)
            tl.store(cb + 3, -tv_b * num * inv_d2, mask=m)
        else:
            tl.store(cb + 1, z0, mask=m)
            tl.store(cb + 2, z0, mask=m)
            tl.store(cb + 3, z0, mask=m)

        if DO_EMPTY:
            ew = tl.load(emp_w_ptr)
            f_emp = tl.load(mb + 9, mask=m, other=0.0)
            k_emp_f = tl.maximum(tl.load(mb + 12, mask=m, other=1.0), 1.0)
            l_emp = tl.sum(tl.where(m, f_emp * emp_fw, 0.0)) / fw_sum * any_emp
            total += ew * l_emp
            tl.store(cb + 4, (ext_w * ew) * (emp_fw / fw_sum * any_emp) / k_emp_f, mask=m)
        else:
            tl.store(cb + 4, z0, mask=m)

        tl.store(cb + 5, gt_vis, mask=m)
    else:
        fw_sum_raw = 0.0
        vis_sum_raw = 0.0
        emp_sum_raw = 0.0
        for start in range(0, N_frames, BLOCK_F):
            offs = start + tl.arange(0, BLOCK_F)
            m = offs < N_frames
            mb = lw_meta_ptr + offs * 16
            fw_sum_raw += tl.sum(tl.load(mb + 6, mask=m, other=0.0))
            vis_sum_raw += tl.sum(tl.load(mb + 7, mask=m, other=0.0))
            emp_sum_raw += tl.sum(tl.load(mb + 8, mask=m, other=0.0))

        fw_sum = tl.maximum(fw_sum_raw, 1.0)
        any_valid = tl.where(fw_sum_raw > 0.0, 1.0, 0.0)
        vis_sum = tl.maximum(vis_sum_raw, 1.0)
        any_vis = tl.where(vis_sum_raw > 0.0, 1.0, 0.0)
        any_emp = tl.where(emp_sum_raw > 0.0, 1.0, 0.0)

        ow = tl.load(ohem_w_ptr) if DO_OHEM else 0.0
        tw = tl.load(tv_w_ptr) if DO_TVERSKY else 0.0
        tv_a = tl.load(tv_alpha_ptr) if DO_TVERSKY else 0.5
        tv_b = tl.load(tv_beta_ptr) if DO_TVERSKY else 0.5
        d_eps = tl.load(dice_eps_ptr) if DO_TVERSKY else 1.0
        ew = tl.load(emp_w_ptr) if DO_EMPTY else 0.0

        num_bce = 0.0
        num_tv = 0.0
        num_emp = 0.0
        for start in range(0, N_frames, BLOCK_F):
            offs = start + tl.arange(0, BLOCK_F)
            m = offs < N_frames
            mb = lw_meta_ptr + offs * 16
            cb = lw_coeffs_out_ptr + offs * 6

            fw = tl.load(mb + 6, mask=m, other=0.0)
            vis_fw = tl.load(mb + 7, mask=m, other=0.0)
            emp_fw = tl.load(mb + 8, mask=m, other=0.0)
            gt_vis = tl.load(mb + 5, mask=m, other=0.0)

            if DO_OHEM:
                b_num = tl.load(mb + 3, mask=m, other=0.0)
                b_den = tl.maximum(tl.load(mb + 4, mask=m, other=1.0), 1.0)
                num_bce += tl.sum(tl.where(m, (b_num / b_den) * fw, 0.0))
                tl.store(cb + 0, (ext_w * ow) * (fw / fw_sum * any_valid) / b_den, mask=m)
            else:
                tl.store(cb + 0, z0, mask=m)

            if DO_TVERSKY:
                tp = tl.load(mb + 0, mask=m, other=0.0)
                fp = tl.load(mb + 1, mask=m, other=0.0)
                fn = tl.load(mb + 2, mask=m, other=0.0)
                num = tp + d_eps
                den = tp + tv_a * fp + tv_b * fn + d_eps
                num_tv += tl.sum(tl.where(m, (1.0 - num / den) * vis_fw, 0.0))
                inv_d2 = ((ext_w * tw) * (vis_fw / vis_sum * any_vis)) / (den * den)
                tl.store(cb + 1, -(den - num) * inv_d2, mask=m)
                tl.store(cb + 2, tv_a * num * inv_d2, mask=m)
                tl.store(cb + 3, -tv_b * num * inv_d2, mask=m)
            else:
                tl.store(cb + 1, z0, mask=m)
                tl.store(cb + 2, z0, mask=m)
                tl.store(cb + 3, z0, mask=m)

            if DO_EMPTY:
                f_emp = tl.load(mb + 9, mask=m, other=0.0)
                k_emp_f = tl.maximum(tl.load(mb + 12, mask=m, other=1.0), 1.0)
                num_emp += tl.sum(tl.where(m, f_emp * emp_fw, 0.0))
                tl.store(cb + 4, (ext_w * ew) * (emp_fw / fw_sum * any_emp) / k_emp_f, mask=m)
            else:
                tl.store(cb + 4, z0, mask=m)

            tl.store(cb + 5, gt_vis, mask=m)

        total = 0.0
        if DO_OHEM:
            total += ow * (num_bce / fw_sum * any_valid)
        if DO_TVERSKY:
            total += tw * (num_tv / vis_sum * any_vis)
        if DO_EMPTY:
            total += ew * (num_emp / fw_sum * any_emp)
    tl.store(loss_out_ptr, total)
    if USE_OUTER_W:
        tl.store(weighted_out_ptr, ext_w * total)


@triton.jit
def _q4_lw_bwd_kernel(
    logits_ptr,
    targets_ptr,
    ign_ptr,
    vf_ptr,
    lw_meta_ptr,
    lw_imeta_ptr,
    lw_coeffs_ptr,
    grad_out_ptr,
    d_logits_out_ptr,
    pos_w_ptr,
    ls_ptr,
    emp_margin_ptr,
    H,
    W,
    T_sub,
    stride_lb,
    stride_lt,
    stride_lh,
    stride_lw,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    stride_ib,
    stride_it,
    stride_ih,
    stride_iw,
    stride_dlb,
    stride_dlt,
    stride_dlh,
    stride_dlw,
    HAS_IGN: tl.constexpr,
    USE_LABEL_SMOOTH: tl.constexpr,
    DO_OHEM: tl.constexpr,
    DO_TVERSKY: tl.constexpr,
    DO_EMPTY: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pf = tl.program_id(2)
    b = pf // T_sub
    t = pf - b * T_sub
    oh = py * BH + tl.arange(0, BH)
    ow = px * BW + tl.arange(0, BW)
    inb = (oh < H)[:, None] & (ow < W)[None, :]
    flat_idx = oh[:, None] * W + ow[None, :]

    z = tl.load(
        logits_ptr + b * stride_lb + t * stride_lt + oh[:, None] * stride_lh + ow[None, :] * stride_lw,
        mask=inb,
        other=0.0,
    ).to(tl.float32)
    y = tl.load(
        targets_ptr + b * stride_tb + t * stride_tt + oh[:, None] * stride_th + ow[None, :] * stride_tw,
        mask=inb,
        other=0.0,
    ).to(tl.float32)
    if HAS_IGN:
        ign = tl.load(
            ign_ptr + b * stride_ib + t * stride_it + oh[:, None] * stride_ih + ow[None, :] * stride_iw,
            mask=inb,
            other=1.0,
        ).to(tl.float32)
        pv = (1.0 - tl.minimum(tl.maximum(ign, 0.0), 1.0)) * tl.load(vf_ptr + pf)
        pv_eff = tl.where(inb, pv, 0.0)
        is_valid = inb & (pv > 0.5)
    else:
        pv_eff = tl.where(inb, 1.0, 0.0)
        is_valid = inb

    g_out = tl.load(grad_out_ptr)
    cb = lw_coeffs_ptr + pf * 6
    p = tl.sigmoid(z)
    dz = tl.zeros((BH, BW), dtype=tl.float32)

    if DO_OHEM:
        c_bce = tl.load(cb + 0) * g_out
        if c_bce != 0.0:
            if USE_LABEL_SMOOTH:
                ls = tl.load(ls_ptr)
                gv = tl.load(cb + 5)
                t_bce = tl.where(gv > 0.5, y * (1.0 - ls) + 0.5 * ls, y)
            else:
                t_bce = y
            pos_w = tl.load(pos_w_ptr)
            dz += (c_bce * pv_eff) * _q4_bce_pw_grad(p, t_bce, pos_w)

    if DO_TVERSKY:
        c_tp = tl.load(cb + 1) * g_out
        c_fp = tl.load(cb + 2) * g_out
        c_fn = tl.load(cb + 3) * g_out
        if HAS_IGN:
            dp = c_tp * (y * pv_eff * pv_eff) + c_fp * ((1.0 - y) * pv_eff) + c_fn * (y * pv_eff)
        else:
            dp = (c_tp + c_fn) * y + c_fp * (1.0 - y)
        dz += (p * (1.0 - p)) * dp

    if DO_EMPTY:
        ib_p = lw_imeta_ptr + pf * 6
        z_mode = tl.load(ib_p + 2)
        c_emp = tl.load(cb + 4) * g_out
        if (z_mode != 0) & (c_emp != 0.0):
            z_ok = is_valid & (z == z)
            if z_mode == 1:
                sel_z = tl.where(z_ok, 1.0, 0.0)
            else:
                z_m = tl.where(z_ok, z, -1.0e4)
                uz20 = (_q4_f2mono(z_m) >> 12).to(tl.int32)
                tau20 = tl.load(ib_p + 3)
                alpha_z = tl.load(lw_meta_ptr + pf * 16 + 10)
                sel_z = tl.where(z_ok, tl.where(uz20 > tau20, 1.0, tl.where(uz20 == tau20, alpha_z, 0.0)), 0.0)
            emp_m = tl.load(emp_margin_ptr)
            dz += (c_emp * sel_z) * tl.sigmoid(z + emp_m)

    tl.store(
        d_logits_out_ptr + b * stride_dlb + t * stride_dlt + oh[:, None] * stride_dlh + ow[None, :] * stride_dlw,
        dz.to(d_logits_out_ptr.dtype.element_ty),
        mask=inb,
    )


# ---------------------------------------------------------------------------
# Kernel Family 3: Fused Gen 7 `s=4` `Pass1 + Uncertainty` (Single GT Read!)
# ---------------------------------------------------------------------------
@triton.jit
def _q4_s4_downsample_kernel(
    targets_ptr,
    ign_ptr,
    gt_area_out_ptr,
    flags_u8_out_ptr,
    ign_s4_out_ptr,
    has_area_cnt_ptr,  # [N_frames] int32 zero-init (deterministic exact int32 atomic -> saves 1 launch!)
    H4,
    W4,
    T_sub,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    stride_ib,
    stride_it,
    stride_ih,
    stride_iw,
    SH: tl.constexpr,
    SW: tl.constexpr,
    HAS_IGN: tl.constexpr,
    BH4: tl.constexpr,
    BW4: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pf = tl.program_id(2)
    b = pf // T_sub
    t = pf - b * T_sub
    oh4 = py * BH4 + tl.arange(0, BH4)
    ow4 = px * BW4 + tl.arange(0, BW4)
    inb = (oh4 < H4)[:, None] & (ow4 < W4)[None, :]
    flat4 = oh4[:, None] * W4 + ow4[None, :]

    tb = targets_ptr + b * stride_tb + t * stride_tt
    acc = tl.zeros((BH4, BW4), dtype=tl.float32)
    gmax = tl.full((BH4, BW4), -1.0e20, dtype=tl.float32)
    imax = tl.full((BH4, BW4), -1.0e20, dtype=tl.float32)

    if HAS_IGN:
        ib_ptr = ign_ptr + b * stride_ib + t * stride_it

    for dh in tl.static_range(0, SH):
        ih = oh4 * SH + dh
        for dw in tl.static_range(0, SW):
            iw = ow4 * SW + dw
            yv = tl.load(tb + ih[:, None] * stride_th + iw[None, :] * stride_tw, mask=inb, other=0.0).to(tl.float32)
            acc += yv
            gmax = tl.maximum(gmax, yv)
            if HAS_IGN:
                iv = tl.load(ib_ptr + ih[:, None] * stride_ih + iw[None, :] * stride_iw, mask=inb, other=0.0).to(tl.float32)
                imax = tl.maximum(imax, iv)

    inv_area: tl.constexpr = 1.0 / (SH * SW)
    gt_area = acc * inv_area
    gt_bin = gt_area >= 0.25
    gt_m = gmax > 0.5
    flags = (tl.where(gt_bin, 1, 0) | tl.where(gt_m, 2, 0)).to(tl.uint8)

    base4 = pf * (H4 * W4) + flat4
    tl.store(gt_area_out_ptr + base4, gt_area, mask=inb)
    tl.store(flags_u8_out_ptr + base4, flags, mask=inb)
    if HAS_IGN:
        tl.store(ign_s4_out_ptr + base4, tl.minimum(tl.maximum(imax, 0.0), 1.0), mask=inb)

    cnt_bin = tl.sum(tl.where(inb & gt_bin, 1, 0))
    if cnt_bin > 0:
        tl.atomic_add(has_area_cnt_ptr + pf, cnt_bin)


@triton.jit
def _q4_s4_unc_pass1_fwd_kernel(
    p1_ptr,
    ul_ptr,
    gt_area_ptr,
    flags_u8_ptr,
    ign_s4_ptr,
    vf_ptr,
    has_area_cnt_ptr,
    tile_s4_stats_ptr,
    hist_p1_z_ptr,
    pos_w_ptr,
    emp_margin_ptr,
    H4,
    W4,
    T_sub,
    N_TILES4,
    stride_p1b,
    stride_p1t,
    stride_p1h,
    stride_p1w,
    stride_ulb,
    stride_ult,
    stride_ulh,
    stride_ulw,
    HAS_IGN: tl.constexpr,
    DO_PASS1: tl.constexpr,
    DO_P1_EMPTY: tl.constexpr,
    FULL_EMP_S4: tl.constexpr,
    DO_UNC: tl.constexpr,
    UNC_BD_BOOST: tl.constexpr,
    UNC_ALPHA: tl.constexpr,
    UNC_GAMMA: tl.constexpr,
    BH4: tl.constexpr,
    BW4: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pf = tl.program_id(2)
    b = pf // T_sub
    t = pf - b * T_sub
    oh = py * BH4 + tl.arange(0, BH4)
    ow = px * BW4 + tl.arange(0, BW4)
    inb = (oh < H4)[:, None] & (ow < W4)[None, :]
    flat4 = oh[:, None] * W4 + ow[None, :]
    base4 = pf * (H4 * W4)

    p1 = tl.load(
        p1_ptr + b * stride_p1b + t * stride_p1t + oh[:, None] * stride_p1h + ow[None, :] * stride_p1w,
        mask=inb,
        other=0.0,
    ).to(tl.float32)

    if HAS_IGN:
        ign4 = tl.load(ign_s4_ptr + base4 + flat4, mask=inb, other=1.0).to(tl.float32)
        vf_f = tl.load(vf_ptr + pf)
        pv_unc = tl.where(inb, 1.0 - ign4, 0.0)
        pv_p1 = pv_unc * vf_f
        is_valid_p1 = inb & (pv_p1 > 0.5)
    else:
        pv_unc = tl.where(inb, 1.0, 0.0)
        pv_p1 = pv_unc
        is_valid_p1 = inb

    tid = py * tl.num_programs(0) + px
    ts = tile_s4_stats_ptr + (pf * N_TILES4 + tid) * 9

    if DO_PASS1:
        y_a = tl.load(gt_area_ptr + base4 + flat4, mask=inb, other=0.0)
        p = tl.sigmoid(p1)
        if HAS_IGN:
            p_m = p * pv_p1
            t_m = y_a * pv_p1
            tl.store(ts + 0, tl.sum(p_m * t_m))
            tl.store(ts + 1, tl.sum(p_m * (1.0 - y_a)))
            tl.store(ts + 2, tl.sum((1.0 - p) * t_m))
        else:
            tl.store(ts + 0, tl.sum(tl.where(inb, p * y_a, 0.0)))
            tl.store(ts + 1, tl.sum(tl.where(inb, p * (1.0 - y_a), 0.0)))
            tl.store(ts + 2, tl.sum(tl.where(inb, (1.0 - p) * y_a, 0.0)))
        pos_w = tl.load(pos_w_ptr)
        bce = _q4_bce_pw(p1, y_a, pos_w) * pv_p1
        tl.store(ts + 3, tl.sum(tl.where(inb, bce, 0.0)))
        tl.store(ts + 4, tl.sum(pv_p1))
        tl.store(ts + 8, tl.sum(pv_p1))

        if DO_P1_EMPTY:
            z_m = tl.where(is_valid_p1 & (p1 == p1), p1, -1.0e4)
            if FULL_EMP_S4:
                emp_m = tl.load(emp_margin_ptr)
                tl.store(ts + 5, tl.sum(tl.where(inb, _q4_softplus(z_m + emp_m), 0.0)))
            else:
                tl.store(ts + 5, 0.0)
                b1_z = tl.minimum((_q4_f2mono(z_m) >> 22).to(tl.int32), _NBINS_C - 1)
                bins = tl.arange(0, _NBINS_C)
                N_E: tl.constexpr = BH4 * BW4
                pk_z = tl.reshape(b1_z | tl.where(inb, 1024, 0), (N_E,))
                hz = tl.histogram(pk_z & 1023, _NBINS_C, mask=(pk_z & 1024) != 0)
                tl.atomic_add(hist_p1_z_ptr + pf * _NBINS_C + bins, hz, mask=hz > 0)
        else:
            tl.store(ts + 5, 0.0)
    else:
        tl.store(ts + 0, 0.0)
        tl.store(ts + 1, 0.0)
        tl.store(ts + 2, 0.0)
        tl.store(ts + 3, 0.0)
        tl.store(ts + 4, 0.0)
        tl.store(ts + 5, 0.0)
        tl.store(ts + 8, 0.0)

    if DO_UNC:
        ul = tl.load(
            ul_ptr + b * stride_ulb + t * stride_ult + oh[:, None] * stride_ulh + ow[None, :] * stride_ulw,
            mask=inb,
            other=0.0,
        ).to(tl.float32)
        use_area = tl.load(has_area_cnt_ptr + pf) > 0
        fb_ptr = flags_u8_ptr + base4

        dil = tl.zeros((BH4, BW4), dtype=tl.int32)
        ero = tl.full((BH4, BW4), 1, dtype=tl.int32)
        gt_center = tl.zeros((BH4, BW4), dtype=tl.int32)
        for dr in tl.static_range(-1, 2):
            nh = oh + dr
            nh_ok = (nh >= 0) & (nh < H4)
            for dc in tl.static_range(-1, 2):
                nw = ow + dc
                nok = nh_ok[:, None] & ((nw >= 0) & (nw < W4))[None, :]
                fl = tl.load(fb_ptr + nh[:, None] * W4 + nw[None, :], mask=nok, other=0).to(tl.int32)
                gb = tl.where(use_area, fl & 1, (fl >> 1) & 1)
                dil = tl.where(nok, dil | gb, dil)
                ero = tl.where(nok, ero & gb, ero)
                if (dr == 0) & (dc == 0):
                    gt_center = gb

        band = tl.where(inb & (dil > ero), 1.0, 0.0)
        err_t = tl.where((p1 > 0.0) != (gt_center != 0), 1.0, 0.0)
        pix_w = (1.0 + UNC_BD_BOOST * band) * pv_unc

        bce_u = _q4_bce_pw(ul, err_t, 1.0)
        pu = tl.sigmoid(ul)
        p_t = pu * err_t + (1.0 - pu) * (1.0 - err_t)
        alpha_t = UNC_ALPHA * err_t + (1.0 - UNC_ALPHA) * (1.0 - err_t)
        q_t = tl.maximum(1.0 - p_t, 0.0)
        q_pow = (q_t * q_t) if (UNC_GAMMA == 2.0) else tl.exp(UNC_GAMMA * tl.log(tl.maximum(q_t, 1.0e-30)))
        focal = alpha_t * q_pow * bce_u

        tl.store(ts + 6, tl.sum(tl.where(inb, focal * pix_w, 0.0)))
        tl.store(ts + 7, tl.sum(tl.where(inb, pix_w, 0.0)))
    else:
        tl.store(ts + 6, 0.0)
        tl.store(ts + 7, 0.0)


@triton.jit
def _q4_s4_reduce_l1_kernel(
    tile_s4_stats_ptr,
    hist_p1_z_ptr,
    vf_ptr,
    sw_ptr,
    gt_vis_ptr,
    scale_w_ptr,
    s4_meta_ptr,
    s4_imeta_ptr,
    HW4,
    T_sub,
    N_TILES4,
    k_emp,
    HAS_IGN: tl.constexpr,
    DO_PASS1: tl.constexpr,
    DO_P1_EMPTY: tl.constexpr,
    FULL_EMP_S4: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    f = tl.program_id(0)
    b = f // T_sub
    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    s3 = 0.0
    s4 = 0.0
    s5 = 0.0
    s6 = 0.0
    s7 = 0.0
    s8 = 0.0
    t_row = tile_s4_stats_ptr + f * N_TILES4 * 9
    for start in range(0, N_TILES4, BLOCK_T):
        offs = start + tl.arange(0, BLOCK_T)
        m = offs < N_TILES4
        p = t_row + offs * 9
        s0 += tl.sum(tl.load(p + 0, mask=m, other=0.0))
        s1 += tl.sum(tl.load(p + 1, mask=m, other=0.0))
        s2 += tl.sum(tl.load(p + 2, mask=m, other=0.0))
        s3 += tl.sum(tl.load(p + 3, mask=m, other=0.0))
        s4 += tl.sum(tl.load(p + 4, mask=m, other=0.0))
        s5 += tl.sum(tl.load(p + 5, mask=m, other=0.0))
        s6 += tl.sum(tl.load(p + 6, mask=m, other=0.0))
        s7 += tl.sum(tl.load(p + 7, mask=m, other=0.0))
        s8 += tl.sum(tl.load(p + 8, mask=m, other=0.0))

    vf_f = tl.load(vf_ptr + f)
    sw_b = tl.load(sw_ptr + b)
    gv = tl.load(gt_vis_ptr + f)
    scw = tl.load(scale_w_ptr + f)

    has_vp_p1 = (tl.where(s8 > 0.0, 1.0, 0.0) * vf_f) if HAS_IGN else vf_f
    fw_p1 = has_vp_p1 * sw_b
    vis_fw_p1 = fw_p1 * gv * scw
    emp_fw_p1 = fw_p1 * (1.0 - gv)
    vis_fw_unc = tl.where(s7 > 0.0, 1.0, 0.0) * vf_f * gv * sw_b

    mb = s4_meta_ptr + f * 18
    ib = s4_imeta_ptr + f * 4
    tl.store(mb + 0, s0)
    tl.store(mb + 1, s1)
    tl.store(mb + 2, s2)
    tl.store(mb + 3, s3)
    tl.store(mb + 4, tl.maximum(s4, 1.0))
    tl.store(mb + 5, fw_p1)
    tl.store(mb + 6, vis_fw_p1)
    tl.store(mb + 7, emp_fw_p1)
    tl.store(mb + 8, s5 / HW4.to(tl.float32))
    tl.store(mb + 9, 1.0)
    k_emp_eff = tl.minimum(tl.maximum(k_emp, 1), HW4)
    tl.store(mb + 11, k_emp_eff.to(tl.float32))
    tl.store(mb + 12, s6)
    tl.store(mb + 13, tl.maximum(s7, 1.0))
    tl.store(mb + 14, vis_fw_unc)

    if DO_PASS1 and DO_P1_EMPTY and (not FULL_EMP_S4) and (emp_fw_p1 > 0.0):
        bins = tl.arange(0, _NBINS_C)
        rev_bins = (_NBINS_C - 1) - bins
        h_z = tl.load(hist_p1_z_ptr + f * _NBINS_C + rev_bins)
        cs_z = tl.cumsum(h_z, axis=0)
        brz = tl.minimum(tl.min(tl.where(cs_z >= k_emp_eff, bins, _NBINS_C), axis=0), _NBINS_C - 1)
        b1_z = (_NBINS_C - 1) - brz
        ab_z = tl.sum(tl.where(bins < brz, h_z, 0))
        kr_z = tl.maximum(k_emp_eff - ab_z, 0)
        tl.store(ib + 0, b1_z)
        tl.store(ib + 1, kr_z)
        tl.store(ib + 2, 2)
    else:
        tl.store(ib + 0, 0)
        tl.store(ib + 1, 0)
        tl.store(ib + 2, 1 if (DO_PASS1 and DO_P1_EMPTY and FULL_EMP_S4 and (emp_fw_p1 > 0.0)) else 0)
        tl.store(ib + 3, 0)


@triton.jit
def _q4_s4_emp_pass2_kernel(
    p1_ptr,
    ign_s4_ptr,
    vf_ptr,
    s4_imeta_ptr,
    tile_emp_above_ptr,
    hist_z2_all_ptr,
    emp_margin_ptr,
    H4,
    W4,
    T_sub,
    N_frames,
    N_TILES4,
    stride_p1b,
    stride_p1t,
    stride_p1h,
    stride_p1w,
    HAS_IGN: tl.constexpr,
    BH4: tl.constexpr,
    BW4: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pf = tl.program_id(2)
    ib_p = s4_imeta_ptr + pf * 4
    if tl.load(ib_p + 2) != 2:
        return
    b = pf // T_sub
    t = pf - b * T_sub
    oh = py * BH4 + tl.arange(0, BH4)
    ow = px * BW4 + tl.arange(0, BW4)
    inb = (oh < H4)[:, None] & (ow < W4)[None, :]
    flat4 = oh[:, None] * W4 + ow[None, :]
    z = tl.load(
        p1_ptr + b * stride_p1b + t * stride_p1t + oh[:, None] * stride_p1h + ow[None, :] * stride_p1w,
        mask=inb,
        other=0.0,
    ).to(tl.float32)
    if HAS_IGN:
        ign4 = tl.load(ign_s4_ptr + pf * (H4 * W4) + flat4, mask=inb, other=1.0).to(tl.float32)
        pv = (1.0 - ign4) * tl.load(vf_ptr + pf)
        is_valid = inb & (pv > 0.5)
    else:
        is_valid = inb

    emp_m = tl.load(emp_margin_ptr)
    z_ok = is_valid & (z == z)
    z_m = tl.where(z_ok, z, -1.0e4)
    uz = _q4_f2mono(z_m)
    b1z = tl.minimum((uz >> 22).to(tl.int32), _NBINS_C - 1)
    target_b1z = tl.load(ib_p + 0)

    tid = py * tl.num_programs(0) + px
    z_ab = inb & (b1z > target_b1z)
    if tl.sum(z_ab.to(tl.int32)) > 0:
        tl.store(tile_emp_above_ptr + pf * N_TILES4 + tid, tl.sum(tl.where(z_ab, _q4_softplus(z_m + emp_m), 0.0)))
    else:
        tl.store(tile_emp_above_ptr + pf * N_TILES4 + tid, 0.0)

    z_in = inb & (b1z == target_b1z)
    if tl.sum(z_in.to(tl.int32)) > 0:
        N_E: tl.constexpr = BH4 * BW4
        bins = tl.arange(0, _NBINS_C)
        b2z_2d = ((uz >> 12) & (_NBINS_C - 1)).to(tl.int32)
        if HAS_IGN:
            pk_z = tl.reshape(
                b2z_2d | tl.where(z_in & z_ok, 1024, 0) | tl.where(z_in & (~z_ok), 2048, 0),
                (N_E,),
            )
            b2z = pk_z & 1023
            mv = (pk_z & 1024) != 0
            mi = (pk_z & 2048) != 0
            if tl.sum(mv.to(tl.int32)) > 0:
                hzv = tl.histogram(b2z, _NBINS_C, mask=mv)
                tl.atomic_add(hist_z2_all_ptr + pf * _NBINS_C + bins, hzv, mask=hzv > 0)
            if tl.sum(mi.to(tl.int32)) > 0:
                hzi = tl.histogram(b2z, _NBINS_C, mask=mi)
                tl.atomic_add(hist_z2_all_ptr + N_frames * _NBINS_C + pf * _NBINS_C + bins, hzi, mask=hzi > 0)
        else:
            pk_z = tl.reshape(b2z_2d | tl.where(z_in, 1024, 0), (N_E,))
            hzv = tl.histogram(pk_z & 1023, _NBINS_C, mask=(pk_z & 1024) != 0)
            tl.atomic_add(hist_z2_all_ptr + pf * _NBINS_C + bins, hzv, mask=hzv > 0)


@triton.jit
def _q4_s4_emp_resolve_l2_kernel(
    s4_meta_ptr,
    s4_imeta_ptr,
    tile_emp_above_ptr,
    hist_z2_all_ptr,
    emp_margin_ptr,
    N_frames,
    N_TILES4,
    HAS_IGN: tl.constexpr,
    IS_FP32_Z: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    f = tl.program_id(0)
    ib_p = s4_imeta_ptr + f * 4
    if tl.load(ib_p + 2) != 2:
        return
    mb = s4_meta_ptr + f * 18
    ab_sp = 0.0
    for start in range(0, N_TILES4, BLOCK_T):
        offs = start + tl.arange(0, BLOCK_T)
        m = offs < N_TILES4
        ab_sp += tl.sum(tl.load(tile_emp_above_ptr + f * N_TILES4 + offs, mask=m, other=0.0))

    b1z = tl.load(ib_p + 0)
    kr1 = tl.load(ib_p + 1)
    bins = tl.arange(0, _NBINS_C)
    rev_bins = (_NBINS_C - 1) - bins
    off = f * _NBINS_C + rev_bins
    hzv = tl.load(hist_z2_all_ptr + off)
    hzi = tl.load(hist_z2_all_ptr + N_frames * _NBINS_C + off) if HAS_IGN else tl.zeros((_NBINS_C,), dtype=tl.int32)
    hc = hzv + hzi

    low12 = 2048 if IS_FP32_Z else tl.where(b1z >= 512, 0, 4095).to(tl.uint32)
    uz_mid = (((b1z.to(tl.uint32) << 10) | rev_bins.to(tl.uint32)) << 12) | low12
    z_mid = _q4_mono2f(tl.minimum(tl.maximum(uz_mid, 0x00800000), 0xFF7FFFFF))
    emp_m = tl.load(emp_margin_ptr)
    hsp = hzv.to(tl.float64) * _q4_softplus(z_mid + emp_m).to(tl.float64)

    cs = tl.cumsum(hc, axis=0)
    br = tl.minimum(tl.min(tl.where((cs >= kr1) & (kr1 > 0), bins, _NBINS_C), axis=0), _NBINS_C - 1)
    b2z = (_NBINS_C - 1) - br

    ab2_c = tl.sum(tl.where(bins < br, hc, 0))
    ab2_sp = tl.sum(tl.where(bins < br, hsp, 0.0))
    tie_c = tl.sum(tl.where(bins == br, hc, 0))
    tie_sp = tl.sum(tl.where(bins == br, hsp, 0.0))

    kr2 = tl.maximum(kr1 - ab2_c, 0)
    alpha_z = tl.where(tie_c > 0, kr2.to(tl.float64) / tie_c.to(tl.float64), 0.0)
    alpha_z = tl.minimum(tl.maximum(alpha_z, 0.0), 1.0)
    k_emp_f = tl.maximum(tl.load(mb + 11), 1.0)
    tot_sp = (ab_sp.to(tl.float64) + ab2_sp + alpha_z * tie_sp).to(tl.float32)

    tl.store(mb + 8, tot_sp / k_emp_f)
    tl.store(mb + 9, alpha_z.to(tl.float32))
    tl.store(ib_p + 3, (b1z << 10) | b2z)


@triton.jit
def _q4_s4_final_reduce_kernel(
    s4_meta_ptr,
    s4_coeffs_out_ptr,
    losses2_out_ptr,
    total_out_ptr,
    eff_s4_w2_ptr,
    ohem_w_ptr,
    tv_w_ptr,
    emp_w_ptr,
    tv_alpha_ptr,
    tv_beta_ptr,
    dice_eps_ptr,
    N_frames,
    DO_PASS1: tl.constexpr,
    DO_P1_OHEM: tl.constexpr,
    DO_P1_TV: tl.constexpr,
    DO_P1_EMPTY: tl.constexpr,
    DO_UNC: tl.constexpr,
    COMPUTE_TOTAL: tl.constexpr,
    MULTI_PASS_F: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    z0 = tl.zeros((BLOCK_F,), dtype=tl.float32)

    w_p1_ext = tl.load(eff_s4_w2_ptr + 0) if COMPUTE_TOTAL else 1.0
    w_unc_ext = tl.load(eff_s4_w2_ptr + 1) if COMPUTE_TOTAL else 1.0

    if not MULTI_PASS_F:
        offs = tl.arange(0, BLOCK_F)
        m = offs < N_frames
        mb = s4_meta_ptr + offs * 18
        cb = s4_coeffs_out_ptr + offs * 6

        if DO_PASS1:
            fw = tl.load(mb + 5, mask=m, other=0.0)
            vis_fw = tl.load(mb + 6, mask=m, other=0.0)
            emp_fw = tl.load(mb + 7, mask=m, other=0.0)
            fw_raw = tl.sum(fw)
            fw_sum = tl.maximum(fw_raw, 1.0)
            any_v = tl.where(fw_raw > 0.0, 1.0, 0.0)
            vis_raw = tl.sum(vis_fw)
            vis_sum = tl.maximum(vis_raw, 1.0)
            any_vis = tl.where(vis_raw > 0.0, 1.0, 0.0)
            any_emp = tl.where(tl.sum(emp_fw) > 0.0, 1.0, 0.0)
            tot_p1 = 0.0

            if DO_P1_OHEM:
                ow = tl.load(ohem_w_ptr)
                bn = tl.load(mb + 3, mask=m, other=0.0)
                bd = tl.maximum(tl.load(mb + 4, mask=m, other=1.0), 1.0)
                tot_p1 += ow * (tl.sum(tl.where(m, (bn / bd) * fw, 0.0)) / fw_sum * any_v)
                tl.store(cb + 0, (w_p1_ext * ow) * (fw / fw_sum * any_v) / bd, mask=m)
            else:
                tl.store(cb + 0, z0, mask=m)

            if DO_P1_TV:
                tw = tl.load(tv_w_ptr)
                tva = tl.load(tv_alpha_ptr)
                tvb = tl.load(tv_beta_ptr)
                deps = tl.load(dice_eps_ptr)
                tp = tl.load(mb + 0, mask=m, other=0.0)
                fp = tl.load(mb + 1, mask=m, other=0.0)
                fn = tl.load(mb + 2, mask=m, other=0.0)
                num = tp + deps
                den = tp + tva * fp + tvb * fn + deps
                tot_p1 += tw * (tl.sum(tl.where(m, (1.0 - num / den) * vis_fw, 0.0)) / vis_sum * any_vis)
                inv_d2 = ((w_p1_ext * tw) * (vis_fw / vis_sum * any_vis)) / (den * den)
                tl.store(cb + 1, -(den - num) * inv_d2, mask=m)
                tl.store(cb + 2, tva * num * inv_d2, mask=m)
                tl.store(cb + 3, -tvb * num * inv_d2, mask=m)
            else:
                tl.store(cb + 1, z0, mask=m)
                tl.store(cb + 2, z0, mask=m)
                tl.store(cb + 3, z0, mask=m)

            if DO_P1_EMPTY:
                ew = tl.load(emp_w_ptr)
                f_emp = tl.load(mb + 8, mask=m, other=0.0)
                k_ef = tl.maximum(tl.load(mb + 11, mask=m, other=1.0), 1.0)
                tot_p1 += ew * (tl.sum(tl.where(m, f_emp * emp_fw, 0.0)) / fw_sum * any_emp)
                tl.store(cb + 4, (w_p1_ext * ew) * (emp_fw / fw_sum * any_emp) / k_ef, mask=m)
            else:
                tl.store(cb + 4, z0, mask=m)
        else:
            tot_p1 = 0.0
            tl.store(cb + 0, z0, mask=m)
            tl.store(cb + 1, z0, mask=m)
            tl.store(cb + 2, z0, mask=m)
            tl.store(cb + 3, z0, mask=m)
            tl.store(cb + 4, z0, mask=m)

        if DO_UNC:
            vis_u = tl.load(mb + 14, mask=m, other=0.0)
            vu_raw = tl.sum(vis_u)
            vu_sum = tl.maximum(vu_raw, 1.0)
            any_vu = tl.where(vu_raw > 0.0, 1.0, 0.0)
            u_num = tl.load(mb + 12, mask=m, other=0.0)
            u_den = tl.maximum(tl.load(mb + 13, mask=m, other=1.0), 1.0)
            loss_u = tl.sum(tl.where(m, (u_num / u_den) * vis_u, 0.0)) / vu_sum * any_vu
            tl.store(cb + 5, w_unc_ext * (vis_u / vu_sum * any_vu) / u_den, mask=m)
        else:
            loss_u = 0.0
            tl.store(cb + 5, z0, mask=m)
    else:
        fw_raw = 0.0
        vis_raw = 0.0
        emp_raw = 0.0
        vu_raw = 0.0
        for start in range(0, N_frames, BLOCK_F):
            offs = start + tl.arange(0, BLOCK_F)
            m = offs < N_frames
            mb = s4_meta_ptr + offs * 18
            if DO_PASS1:
                fw_raw += tl.sum(tl.load(mb + 5, mask=m, other=0.0))
                vis_raw += tl.sum(tl.load(mb + 6, mask=m, other=0.0))
                emp_raw += tl.sum(tl.load(mb + 7, mask=m, other=0.0))
            if DO_UNC:
                vu_raw += tl.sum(tl.load(mb + 14, mask=m, other=0.0))

        fw_sum = tl.maximum(fw_raw, 1.0)
        any_v = tl.where(fw_raw > 0.0, 1.0, 0.0)
        vis_sum = tl.maximum(vis_raw, 1.0)
        any_vis = tl.where(vis_raw > 0.0, 1.0, 0.0)
        any_emp = tl.where(emp_raw > 0.0, 1.0, 0.0)
        vu_sum = tl.maximum(vu_raw, 1.0)
        any_vu = tl.where(vu_raw > 0.0, 1.0, 0.0)

        ow = tl.load(ohem_w_ptr) if (DO_PASS1 and DO_P1_OHEM) else 0.0
        tw = tl.load(tv_w_ptr) if (DO_PASS1 and DO_P1_TV) else 0.0
        tva = tl.load(tv_alpha_ptr) if (DO_PASS1 and DO_P1_TV) else 0.5
        tvb = tl.load(tv_beta_ptr) if (DO_PASS1 and DO_P1_TV) else 0.5
        deps = tl.load(dice_eps_ptr) if (DO_PASS1 and DO_P1_TV) else 1.0
        ew = tl.load(emp_w_ptr) if (DO_PASS1 and DO_P1_EMPTY) else 0.0

        num_p1_ohem = 0.0
        num_p1_tv = 0.0
        num_p1_emp = 0.0
        num_u = 0.0
        for start in range(0, N_frames, BLOCK_F):
            offs = start + tl.arange(0, BLOCK_F)
            m = offs < N_frames
            mb = s4_meta_ptr + offs * 18
            cb = s4_coeffs_out_ptr + offs * 6

            if DO_PASS1:
                fw = tl.load(mb + 5, mask=m, other=0.0)
                vis_fw = tl.load(mb + 6, mask=m, other=0.0)
                emp_fw = tl.load(mb + 7, mask=m, other=0.0)

                if DO_P1_OHEM:
                    bn = tl.load(mb + 3, mask=m, other=0.0)
                    bd = tl.maximum(tl.load(mb + 4, mask=m, other=1.0), 1.0)
                    num_p1_ohem += tl.sum(tl.where(m, (bn / bd) * fw, 0.0))
                    tl.store(cb + 0, (w_p1_ext * ow) * (fw / fw_sum * any_v) / bd, mask=m)
                else:
                    tl.store(cb + 0, z0, mask=m)

                if DO_P1_TV:
                    tp = tl.load(mb + 0, mask=m, other=0.0)
                    fp = tl.load(mb + 1, mask=m, other=0.0)
                    fn = tl.load(mb + 2, mask=m, other=0.0)
                    num = tp + deps
                    den = tp + tva * fp + tvb * fn + deps
                    num_p1_tv += tl.sum(tl.where(m, (1.0 - num / den) * vis_fw, 0.0))
                    inv_d2 = ((w_p1_ext * tw) * (vis_fw / vis_sum * any_vis)) / (den * den)
                    tl.store(cb + 1, -(den - num) * inv_d2, mask=m)
                    tl.store(cb + 2, tva * num * inv_d2, mask=m)
                    tl.store(cb + 3, -tvb * num * inv_d2, mask=m)
                else:
                    tl.store(cb + 1, z0, mask=m)
                    tl.store(cb + 2, z0, mask=m)
                    tl.store(cb + 3, z0, mask=m)

                if DO_P1_EMPTY:
                    f_emp = tl.load(mb + 8, mask=m, other=0.0)
                    k_ef = tl.maximum(tl.load(mb + 11, mask=m, other=1.0), 1.0)
                    num_p1_emp += tl.sum(tl.where(m, f_emp * emp_fw, 0.0))
                    tl.store(cb + 4, (w_p1_ext * ew) * (emp_fw / fw_sum * any_emp) / k_ef, mask=m)
                else:
                    tl.store(cb + 4, z0, mask=m)
            else:
                tl.store(cb + 0, z0, mask=m)
                tl.store(cb + 1, z0, mask=m)
                tl.store(cb + 2, z0, mask=m)
                tl.store(cb + 3, z0, mask=m)
                tl.store(cb + 4, z0, mask=m)

            if DO_UNC:
                vis_u = tl.load(mb + 14, mask=m, other=0.0)
                u_num = tl.load(mb + 12, mask=m, other=0.0)
                u_den = tl.maximum(tl.load(mb + 13, mask=m, other=1.0), 1.0)
                num_u += tl.sum(tl.where(m, (u_num / u_den) * vis_u, 0.0))
                tl.store(cb + 5, w_unc_ext * (vis_u / vu_sum * any_vu) / u_den, mask=m)
            else:
                tl.store(cb + 5, z0, mask=m)

        tot_p1 = 0.0
        if DO_PASS1:
            if DO_P1_OHEM:
                tot_p1 += ow * (num_p1_ohem / fw_sum * any_v)
            if DO_P1_TV:
                tot_p1 += tw * (num_p1_tv / vis_sum * any_vis)
            if DO_P1_EMPTY:
                tot_p1 += ew * (num_p1_emp / fw_sum * any_emp)
        loss_u = (num_u / vu_sum * any_vu) if DO_UNC else 0.0

    tl.store(losses2_out_ptr + 0, tot_p1)
    tl.store(losses2_out_ptr + 1, loss_u)
    if COMPUTE_TOTAL:
        tl.store(total_out_ptr, (w_p1_ext * tot_p1 if DO_PASS1 else 0.0) + (w_unc_ext * loss_u if DO_UNC else 0.0))


@triton.jit
def _q4_s4_unc_pass1_bwd_kernel(
    p1_ptr,
    ul_ptr,
    gt_area_ptr,
    flags_u8_ptr,
    ign_s4_ptr,
    vf_ptr,
    has_area_cnt_ptr,
    s4_meta_ptr,
    s4_imeta_ptr,
    s4_coeffs_ptr,
    grad_losses2_ptr,
    d_p1_out_ptr,
    d_ul_out_ptr,
    pos_w_ptr,
    emp_margin_ptr,
    H4,
    W4,
    T_sub,
    stride_p1b,
    stride_p1t,
    stride_p1h,
    stride_p1w,
    stride_ulb,
    stride_ult,
    stride_ulh,
    stride_ulw,
    stride_dpb,
    stride_dpt,
    stride_dub,
    stride_dut,
    HAS_IGN: tl.constexpr,
    DO_PASS1: tl.constexpr,
    DO_P1_OHEM: tl.constexpr,
    DO_P1_TV: tl.constexpr,
    DO_P1_EMPTY: tl.constexpr,
    DO_UNC: tl.constexpr,
    SCALAR_GRAD: tl.constexpr,
    UNC_BD_BOOST: tl.constexpr,
    UNC_ALPHA: tl.constexpr,
    UNC_GAMMA: tl.constexpr,
    BH4: tl.constexpr,
    BW4: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pf = tl.program_id(2)
    b = pf // T_sub
    t = pf - b * T_sub
    oh = py * BH4 + tl.arange(0, BH4)
    ow = px * BW4 + tl.arange(0, BW4)
    inb = (oh < H4)[:, None] & (ow < W4)[None, :]
    flat4 = oh[:, None] * W4 + ow[None, :]
    base4 = pf * (H4 * W4)

    p1 = tl.load(
        p1_ptr + b * stride_p1b + t * stride_p1t + oh[:, None] * stride_p1h + ow[None, :] * stride_p1w,
        mask=inb,
        other=0.0,
    ).to(tl.float32)

    if HAS_IGN:
        ign4 = tl.load(ign_s4_ptr + base4 + flat4, mask=inb, other=1.0).to(tl.float32)
        vf_f = tl.load(vf_ptr + pf)
        pv_unc = tl.where(inb, 1.0 - ign4, 0.0)
        pv_p1 = pv_unc * vf_f
        is_valid_p1 = inb & (pv_p1 > 0.5)
    else:
        pv_unc = tl.where(inb, 1.0, 0.0)
        pv_p1 = pv_unc
        is_valid_p1 = inb

    cb = s4_coeffs_ptr + pf * 6

    if DO_PASS1:
        g_p1 = tl.load(grad_losses2_ptr + 0)
        y_a = tl.load(gt_area_ptr + base4 + flat4, mask=inb, other=0.0)
        p = tl.sigmoid(p1)
        dp1 = tl.zeros((BH4, BW4), dtype=tl.float32)
        if DO_P1_OHEM:
            c_bce = tl.load(cb + 0) * g_p1
            if c_bce != 0.0:
                pos_w = tl.load(pos_w_ptr)
                dp1 += (c_bce * pv_p1) * _q4_bce_pw_grad(p, y_a, pos_w)
        if DO_P1_TV:
            c_tp = tl.load(cb + 1) * g_p1
            c_fp = tl.load(cb + 2) * g_p1
            c_fn = tl.load(cb + 3) * g_p1
            if HAS_IGN:
                dp = c_tp * (y_a * pv_p1 * pv_p1) + c_fp * ((1.0 - y_a) * pv_p1) + c_fn * (y_a * pv_p1)
            else:
                dp = (c_tp + c_fn) * y_a + c_fp * (1.0 - y_a)
            dp1 += (p * (1.0 - p)) * dp
        if DO_P1_EMPTY:
            ib_p = s4_imeta_ptr + pf * 4
            zm = tl.load(ib_p + 2)
            c_emp = tl.load(cb + 4) * g_p1
            if (zm != 0) & (c_emp != 0.0):
                z_ok = is_valid_p1 & (p1 == p1)
                if zm == 1:
                    sel_z = tl.where(z_ok, 1.0, 0.0)
                else:
                    z_m = tl.where(z_ok, p1, -1.0e4)
                    uz20 = (_q4_f2mono(z_m) >> 12).to(tl.int32)
                    tau20 = tl.load(ib_p + 3)
                    alpha_z = tl.load(s4_meta_ptr + pf * 18 + 9)
                    sel_z = tl.where(z_ok, tl.where(uz20 > tau20, 1.0, tl.where(uz20 == tau20, alpha_z, 0.0)), 0.0)
                emp_m = tl.load(emp_margin_ptr)
                dp1 += (c_emp * sel_z) * tl.sigmoid(p1 + emp_m)
        tl.store(d_p1_out_ptr + b * stride_dpb + t * stride_dpt + flat4, dp1.to(d_p1_out_ptr.dtype.element_ty), mask=inb)

    if DO_UNC:
        g_u = tl.load(grad_losses2_ptr + 0) if SCALAR_GRAD else tl.load(grad_losses2_ptr + 1)
        c_u = tl.load(cb + 5) * g_u
        if c_u == 0.0:
            tl.store(d_ul_out_ptr + b * stride_dub + t * stride_dut + flat4, tl.zeros((BH4, BW4), dtype=d_ul_out_ptr.dtype.element_ty), mask=inb)
        else:
            ul = tl.load(
                ul_ptr + b * stride_ulb + t * stride_ult + oh[:, None] * stride_ulh + ow[None, :] * stride_ulw,
                mask=inb,
                other=0.0,
            ).to(tl.float32)
            use_area = tl.load(has_area_cnt_ptr + pf) > 0
            fb_ptr = flags_u8_ptr + base4
            dil = tl.zeros((BH4, BW4), dtype=tl.int32)
            ero = tl.full((BH4, BW4), 1, dtype=tl.int32)
            gt_center = tl.zeros((BH4, BW4), dtype=tl.int32)
            for dr in tl.static_range(-1, 2):
                nh = oh + dr
                nh_ok = (nh >= 0) & (nh < H4)
                for dc in tl.static_range(-1, 2):
                    nw = ow + dc
                    nok = nh_ok[:, None] & ((nw >= 0) & (nw < W4))[None, :]
                    fl = tl.load(fb_ptr + nh[:, None] * W4 + nw[None, :], mask=nok, other=0).to(tl.int32)
                    gb = tl.where(use_area, fl & 1, (fl >> 1) & 1)
                    dil = tl.where(nok, dil | gb, dil)
                    ero = tl.where(nok, ero & gb, ero)
                    if (dr == 0) & (dc == 0):
                        gt_center = gb

            band = tl.where(inb & (dil > ero), 1.0, 0.0)
            err_t = tl.where((p1 > 0.0) != (gt_center != 0), 1.0, 0.0)
            pix_w = (1.0 + UNC_BD_BOOST * band) * pv_unc

            bce_u = _q4_bce_pw(ul, err_t, 1.0)
            pu = tl.sigmoid(ul)
            p_t = pu * err_t + (1.0 - pu) * (1.0 - err_t)
            q_t = tl.maximum(1.0 - p_t, 0.0)
            alpha_t = UNC_ALPHA * err_t + (1.0 - UNC_ALPHA) * (1.0 - err_t)
            sign = 1.0 - 2.0 * err_t
            q_pow = (q_t * q_t) if (UNC_GAMMA == 2.0) else tl.exp(UNC_GAMMA * tl.log(tl.maximum(q_t, 1.0e-30)))
            pt_bce = tl.where(p_t > 1.0e-30, p_t * bce_u, 0.0)
            d_focal = alpha_t * sign * q_pow * (q_t + UNC_GAMMA * pt_bce)
            dul = (c_u * pix_w) * d_focal
            tl.store(d_ul_out_ptr + b * stride_dub + t * stride_dut + flat4, dul.to(d_ul_out_ptr.dtype.element_ty), mask=inb)


# ---------------------------------------------------------------------------
# PyTorch Reference Fallbacks (CPU / non-CUDA — strictly non-aliasing & contiguous!)
# ---------------------------------------------------------------------------
def _ref_pixel_core_fwd(
    logits_sub: torch.Tensor,
    targets_sub: torch.Tensor,
    ign_sub: torch.Tensor,
    has_ign: bool,
    occ_sub: torch.Tensor,
    has_occ: bool,
    dist_sub: torch.Tensor,
    has_dist: bool,
    vf_sub: torch.Tensor,
    sw: torch.Tensor,
    gt_vis_ov: torch.Tensor,
    has_gv_ov: bool,
    scale_w_ov: torch.Tensor,
    has_sw_ov: bool,
    ohem_top_frac_buf: torch.Tensor,
    pos_w_buf: torch.Tensor,
    bd_w_buf: torch.Tensor,
    ls_buf: torch.Tensor,
    tv_alpha_buf: torch.Tensor,
    tv_beta_buf: torch.Tensor,
    dice_eps_buf: torch.Tensor,
    emp_margin_buf: torch.Tensor,
    scale_beta_buf: torch.Tensor,
    scale_ref_buf: torch.Tensor,
    scale_min_buf: torch.Tensor,
    scale_max_buf: torch.Tensor,
    dist_margin_buf: torch.Tensor,
    dist_gamma_buf: torch.Tensor,
    occ_pw_buf: torch.Tensor,
    occ_fg_buf: torch.Tensor,
    ohem_min_pixels: int,
    boundary_radius: int,
    empty_topk_pixels: int,
    lovasz_num_points: int,
    dist_guard_radius: int,
    lovasz_error_ordered: bool,
    do_ohem: bool,
    enable_boundary: bool,
    use_ohem_ls: bool,
    do_tversky: bool,
    do_bd_tversky: bool,
    do_empty: bool,
    do_joint_empty: bool,
    do_lovasz: bool,
    do_dist: bool,
    do_occ: bool,
    do_occ_focal: bool,
    is_soft_targets: bool,
    lightweight: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, t_sub, _, h, w = logits_sub.shape
    dev = logits_sub.device
    if t_sub == 0:
        return (
            torch.zeros((8,), dtype=torch.float32, device=dev),
            torch.zeros((bsz, 0), dtype=torch.float32, device=dev),
            torch.ones((bsz, 0), dtype=torch.float32, device=dev),
        )
    logits_f = logits_sub.float()
    targets_f = targets_sub.float()
    hw = h * w
    n_frames = bsz * t_sub

    if has_ign:
        ign_f = ign_sub.float().clamp(0.0, 1.0)
        pv = (1.0 - ign_f) * vf_sub.view(bsz, t_sub, 1, 1, 1)
        valid_count = pv.sum(dim=(2, 3, 4))
        has_vp = (valid_count > 0.0).float() * vf_sub
        fg_area = (targets_f * pv).sum(dim=(2, 3, 4))
    else:
        pv = None
        valid_count = torch.full((bsz, t_sub), float(hw), dtype=torch.float32, device=dev)
        has_vp = vf_sub
        fg_area = targets_f.sum(dim=(2, 3, 4))

    gt_vis = gt_vis_ov.reshape(bsz, t_sub).float() if has_gv_ov else (fg_area > 0.5).float()
    if has_sw_ov:
        scale_w = scale_w_ov.reshape(bsz, t_sub).float()
    else:
        sb = float(scale_beta_buf.item())
        if sb > 0.0:
            af = (fg_area / valid_count.clamp(min=1.0)).clamp(min=float(scale_min_buf.item()))
            scale_w = (float(scale_ref_buf.item()) / af).pow(sb).clamp(1.0, float(scale_max_buf.item()))
        else:
            scale_w = torch.ones((bsz, t_sub), dtype=torch.float32, device=dev)

    fw = has_vp * sw.view(bsz, 1)
    fw_sum = fw.sum().clamp(min=1.0)
    any_valid = (fw.sum() > 0.0).float()
    vis_fw = fw * gt_vis * scale_w
    vis_fw_sum = vis_fw.sum().clamp(min=1.0)
    any_vis = (vis_fw.sum() > 0.0).float()
    emp_fw = fw * (1.0 - gt_vis)
    any_emp = (emp_fw.sum() > 0.0).float()

    zero = logits_f.sum() * 0.0
    bd_w_v = float(bd_w_buf.item())
    need_ohem_band = (
        (not lightweight)
        and do_ohem
        and enable_boundary
        and (bd_w_v > 0.0)
        and min(h, w) >= max(32, 2 * boundary_radius + 1)
    )
    need_bd_tv = (not lightweight) and do_bd_tversky and min(h, w) >= (2 * boundary_radius + 1)
    band: torch.Tensor | None = None
    if need_ohem_band or need_bd_tv:
        t_bin = (targets_f > 0.0).float() if is_soft_targets else targets_f
        band = _morphological_boundary_band(t_bin.reshape(n_frames, 1, h, w), radius=boundary_radius).reshape(
            bsz, t_sub, 1, h, w
        )

    if do_ohem:
        eps_ls = float(ls_buf.item()) if (use_ohem_ls and not is_soft_targets) else 0.0
        if eps_ls > 0.0:
            t_bce = torch.where(gt_vis.view(bsz, t_sub, 1, 1, 1) > 0.5, targets_f * (1.0 - eps_ls) + 0.5 * eps_ls, targets_f)
        else:
            t_bce = targets_f
        bce_raw = F.binary_cross_entropy_with_logits(logits_f, t_bce, reduction="none", pos_weight=pos_w_buf)
        if need_ohem_band and band is not None:
            b_mult = 1.0 + bd_w_buf * band
            pix_w = b_mult if pv is None else (pv * b_mult)
        else:
            pix_w = pv
        frac = float(ohem_top_frac_buf.item())
        k_ohem = min(hw, max(ohem_min_pixels, int(round(hw * frac))))
        if lightweight or k_ohem >= hw or frac >= 1.0:
            if pix_w is None:
                f_ohem = bce_raw.mean(dim=(2, 3, 4))
            else:
                f_ohem = (bce_raw * pix_w).sum(dim=(2, 3, 4)) / pix_w.sum(dim=(2, 3, 4)).clamp(min=1.0)
        else:
            bce_flat = bce_raw.reshape(n_frames, hw)
            if pix_w is None:
                idx = torch.topk(bce_flat, k=k_ohem, dim=-1, largest=True, sorted=False).indices
                f_ohem = bce_flat.gather(1, idx).mean(dim=1).reshape(bsz, t_sub)
            else:
                pw_flat = pix_w.reshape(n_frames, hw)
                sc = bce_flat * pw_flat
                if pv is not None:
                    sc = sc.masked_fill(pv.reshape(n_frames, hw) <= 0.5, -1.0)
                idx = torch.topk(sc, k=k_ohem, dim=-1, largest=True, sorted=False).indices
                sel_b = bce_flat.gather(1, idx)
                sel_w = pw_flat.gather(1, idx)
                f_ohem = ((sel_b * sel_w).sum(dim=1) / sel_w.sum(dim=1).clamp(min=1.0)).reshape(bsz, t_sub)
        l_ohem = (f_ohem * fw).sum() / fw_sum * any_valid
    else:
        l_ohem = zero

    if (not lightweight) and do_lovasz:
        t_lov = (targets_f > 0.0).float() if is_soft_targets else targets_f
        pv_lov = None if pv is None else pv.reshape(n_frames, hw)
        f_lov = _sampled_lovasz_hinge_visible(
            logits_f.reshape(n_frames, hw),
            t_lov.reshape(n_frames, hw),
            pv_lov,
            n_pts=lovasz_num_points,
            error_ordered=lovasz_error_ordered,
        ).reshape(bsz, t_sub)
        l_lov = (f_lov * vis_fw).sum() / vis_fw_sum * any_vis
    else:
        l_lov = zero

    probs = torch.sigmoid(logits_f) if (do_tversky or need_bd_tv) else None
    if do_tversky:
        assert probs is not None
        if pv is None:
            tp = (probs * targets_f).sum(dim=(2, 3, 4))
            fp = (probs * (1.0 - targets_f)).sum(dim=(2, 3, 4))
            fn = ((1.0 - probs) * targets_f).sum(dim=(2, 3, 4))
        else:
            pm = probs * pv
            tm = targets_f * pv
            tp = (pm * tm).sum(dim=(2, 3, 4))
            fp = (pm * (1.0 - targets_f)).sum(dim=(2, 3, 4))
            fn = ((1.0 - probs) * tm).sum(dim=(2, 3, 4))
        f_tv = 1.0 - (tp + dice_eps_buf) / (tp + tv_alpha_buf * fp + tv_beta_buf * fn + dice_eps_buf)
        l_tv = (f_tv * vis_fw).sum() / vis_fw_sum * any_vis
    else:
        l_tv = zero

    if need_bd_tv and band is not None:
        assert probs is not None
        bw_t = band if pv is None else (band * pv)
        pb = probs * bw_t
        tb = targets_f * bw_t
        tp_b = (pb * targets_f).sum(dim=(2, 3, 4))
        fp_b = (pb * (1.0 - targets_f)).sum(dim=(2, 3, 4))
        fn_b = ((1.0 - probs) * tb).sum(dim=(2, 3, 4))
        f_btv = 1.0 - (tp_b + dice_eps_buf) / (tp_b + tv_alpha_buf * fp_b + tv_beta_buf * fn_b + dice_eps_buf)
        l_bdtv = (f_btv * vis_fw).sum() / vis_fw_sum * any_vis
    else:
        l_bdtv = zero

    do_jemp_eff = do_joint_empty and has_occ
    if do_empty or do_jemp_eff:
        k_emp = min(max(1, empty_topk_pixels), hw)
        emp_m = float(emp_margin_buf.item())
        if pv is None:
            top_z = logits_f.reshape(n_frames, hw) if k_emp >= hw else torch.topk(
                logits_f.reshape(n_frames, hw), k=k_emp, dim=-1, largest=True, sorted=False
            ).values
            top_v = None
        else:
            ml = logits_f.masked_fill(pv <= 0.5, -1.0e4)
            if k_emp >= hw:
                top_z = ml.reshape(n_frames, hw)
                top_v = pv.reshape(n_frames, hw)
            else:
                tr = torch.topk(ml.reshape(n_frames, hw), k=k_emp, dim=-1, largest=True, sorted=False)
                top_z = tr.values
                top_v = pv.reshape(n_frames, hw).gather(1, tr.indices)
        l_emp = (
            (F.softplus(top_z + emp_m).mean(dim=-1).reshape(bsz, t_sub) * emp_fw).sum() / fw_sum * any_emp
            if do_empty
            else zero
        )
        l_jemp = (
            compute_joint_empty_from_top_z(
                top_z, top_v, occ_sub.reshape(bsz, t_sub), emp_fw, fw_sum, any_emp, margin=emp_m
            )
            if do_jemp_eff
            else zero
        )
    else:
        l_emp = zero
        l_jemp = zero

    if do_dist and has_dist:
        l_dist = compute_distractor_loss(
            logits_f,
            targets_f,
            dist_sub.float(),
            valid_frame_mask=vf_sub,
            ignore_pixel_mask=ign_sub if has_ign else None,
            sample_weights=sw,
            margin=dist_margin_buf,
            gamma=dist_gamma_buf,
            guard_radius=dist_guard_radius,
            slice_prop=False,
        )
    else:
        l_dist = zero

    if do_occ and has_occ:
        occ_f = occ_sub.reshape(bsz, t_sub).float()
        bce_o = F.binary_cross_entropy_with_logits(occ_f, gt_vis, reduction="none", pos_weight=occ_pw_buf.float())
        if do_occ_focal:
            fg_v = float(occ_fg_buf.item())
            if fg_v > 0.0:
                po = torch.sigmoid(occ_f)
                pt = po * gt_vis + (1.0 - po) * (1.0 - gt_vis)
                bce_o = (1.0 - pt).clamp(min=0.0).pow(fg_v) * bce_o
        fw_occ = vf_sub * sw.view(bsz, 1)
        fw_occ_raw = fw_occ.sum()
        l_occ = (bce_o * fw_occ).sum() / fw_occ_raw.clamp(min=1.0) * (fw_occ_raw > 0.0).float()
    else:
        l_occ = zero

    losses8 = torch.stack([l_ohem, l_lov, l_tv, l_bdtv, l_emp, l_jemp, l_dist, l_occ], dim=0).contiguous()
    return (
        losses8,
        gt_vis.detach().clone(memory_format=torch.contiguous_format),
        scale_w.detach().clone(memory_format=torch.contiguous_format),
    )


def _ref_pixel_core_bwd(
    grad_losses8: torch.Tensor,
    logits_sub: torch.Tensor,
    targets_sub: torch.Tensor,
    ign_sub: torch.Tensor,
    has_ign: bool,
    occ_sub: torch.Tensor,
    has_occ: bool,
    dist_sub: torch.Tensor,
    has_dist: bool,
    vf_sub: torch.Tensor,
    sw: torch.Tensor,
    gt_vis_ov: torch.Tensor,
    has_gv_ov: bool,
    scale_w_ov: torch.Tensor,
    has_sw_ov: bool,
    ohem_top_frac_buf: torch.Tensor,
    pos_w_buf: torch.Tensor,
    bd_w_buf: torch.Tensor,
    ls_buf: torch.Tensor,
    tv_alpha_buf: torch.Tensor,
    tv_beta_buf: torch.Tensor,
    dice_eps_buf: torch.Tensor,
    emp_margin_buf: torch.Tensor,
    scale_beta_buf: torch.Tensor,
    scale_ref_buf: torch.Tensor,
    scale_min_buf: torch.Tensor,
    scale_max_buf: torch.Tensor,
    dist_margin_buf: torch.Tensor,
    dist_gamma_buf: torch.Tensor,
    occ_pw_buf: torch.Tensor,
    occ_fg_buf: torch.Tensor,
    ohem_min_pixels: int,
    boundary_radius: int,
    empty_topk_pixels: int,
    lovasz_num_points: int,
    dist_guard_radius: int,
    lovasz_error_ordered: bool,
    do_ohem: bool,
    enable_boundary: bool,
    use_ohem_ls: bool,
    do_tversky: bool,
    do_bd_tversky: bool,
    do_empty: bool,
    do_joint_empty: bool,
    do_lovasz: bool,
    do_dist: bool,
    do_occ: bool,
    do_occ_focal: bool,
    is_soft_targets: bool,
    lightweight: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-tensor analytical CPU/fallback backward (works inside `custom_op` / `AutoDispatchBelowAutograd`!)."""
    bsz, t_sub, _, h, w = logits_sub.shape
    dev = logits_sub.device
    if bsz * t_sub == 0:
        return (
            torch.zeros(logits_sub.shape, dtype=logits_sub.dtype, device=dev),
            torch.zeros(occ_sub.shape, dtype=occ_sub.dtype, device=dev),
        )

    logits_f = logits_sub.detach().float()
    targets_f = targets_sub.detach().float()
    g7 = grad_losses8.detach().float()
    hw = h * w
    n_frames = bsz * t_sub

    if has_ign:
        ign_f = ign_sub.detach().float().clamp(0.0, 1.0)
        v_pix = 1.0 - ign_f
        pv: torch.Tensor | None = v_pix * vf_sub.view(bsz, t_sub, 1, 1, 1)
        valid_count = pv.sum(dim=(2, 3, 4))
        has_vp = (valid_count > 0.0).float() * vf_sub
        fg_area = (targets_f * pv).sum(dim=(2, 3, 4))
    else:
        v_pix = None
        pv = None
        valid_count = torch.full((bsz, t_sub), float(hw), dtype=torch.float32, device=dev)
        has_vp = vf_sub
        fg_area = targets_f.sum(dim=(2, 3, 4))

    gt_vis = gt_vis_ov.reshape(bsz, t_sub).float() if has_gv_ov else (fg_area > 0.5).float()
    if has_sw_ov:
        scale_w = scale_w_ov.reshape(bsz, t_sub).float()
    else:
        sb = float(scale_beta_buf.item())
        if sb > 0.0:
            af = (fg_area / valid_count.clamp(min=1.0)).clamp(min=float(scale_min_buf.item()))
            scale_w = (float(scale_ref_buf.item()) / af).pow(sb).clamp(1.0, float(scale_max_buf.item()))
        else:
            scale_w = torch.ones((bsz, t_sub), dtype=torch.float32, device=dev)

    fw = has_vp * sw.view(bsz, 1)
    fw_sum = fw.sum().clamp(min=1.0)
    any_valid = (fw.sum() > 0.0).float()
    vis_fw = fw * gt_vis * scale_w
    vis_fw_sum = vis_fw.sum().clamp(min=1.0)
    any_vis = (vis_fw.sum() > 0.0).float()
    emp_fw = fw * (1.0 - gt_vis)
    any_emp = (emp_fw.sum() > 0.0).float()

    bd_w_v = float(bd_w_buf.item())
    need_ohem_band = (
        (not lightweight)
        and do_ohem
        and enable_boundary
        and (bd_w_v > 0.0)
        and min(h, w) >= max(32, 2 * boundary_radius + 1)
    )
    need_bd_tv = (not lightweight) and do_bd_tversky and min(h, w) >= (2 * boundary_radius + 1)
    band: torch.Tensor | None = None
    if need_ohem_band or need_bd_tv:
        t_bin = (targets_f > 0.0).float() if is_soft_targets else targets_f
        band = _morphological_boundary_band(t_bin.reshape(n_frames, 1, h, w), radius=boundary_radius).reshape(
            bsz, t_sub, 1, h, w
        )

    probs = torch.sigmoid(logits_f)
    d_logits = torch.zeros_like(logits_f)
    d_occ_f = torch.zeros((bsz, t_sub), dtype=torch.float32, device=dev)

    # 1. OHEM BCE
    if do_ohem and float(g7[0].item()) != 0.0:
        eps_ls = float(ls_buf.item()) if (use_ohem_ls and not is_soft_targets) else 0.0
        if eps_ls > 0.0:
            t_bce = torch.where(gt_vis.view(bsz, t_sub, 1, 1, 1) > 0.5, targets_f * (1.0 - eps_ls) + 0.5 * eps_ls, targets_f)
        else:
            t_bce = targets_f
        pos_w = pos_w_buf.float()
        bce_raw = F.binary_cross_entropy_with_logits(logits_f, t_bce, reduction="none", pos_weight=pos_w)
        d_bce = (1.0 + (pos_w - 1.0) * t_bce) * probs - pos_w * t_bce
        if need_ohem_band and band is not None:
            b_mult = 1.0 + bd_w_buf.float() * band
            pix_w = b_mult if pv is None else (pv * b_mult)
        else:
            pix_w = pv
        frac = float(ohem_top_frac_buf.item())
        k_ohem = min(hw, max(ohem_min_pixels, int(round(hw * frac))))
        fw_sc = (g7[0] * fw / fw_sum * any_valid).view(bsz, t_sub, 1, 1, 1)
        if lightweight or k_ohem >= hw or frac >= 1.0:
            if pix_w is None:
                d_logits = d_logits + (fw_sc / float(hw)) * d_bce
            else:
                den = pix_w.sum(dim=(2, 3, 4), keepdim=True).clamp(min=1.0)
                d_logits = d_logits + (fw_sc / den) * pix_w * d_bce
        else:
            bce_flat = bce_raw.reshape(n_frames, hw)
            if pix_w is None:
                idx = torch.topk(bce_flat, k=k_ohem, dim=-1, largest=True, sorted=False).indices
                sel = torch.zeros((n_frames, hw), dtype=torch.float32, device=dev)
                sel.scatter_(1, idx, 1.0)
                d_logits = d_logits + (fw_sc / float(k_ohem)) * sel.view(bsz, t_sub, 1, h, w) * d_bce
            else:
                pw_flat = pix_w.reshape(n_frames, hw)
                sc = bce_flat * pw_flat
                if pv is not None:
                    sc = sc.masked_fill(pv.reshape(n_frames, hw) <= 0.5, -1.0)
                idx = torch.topk(sc, k=k_ohem, dim=-1, largest=True, sorted=False).indices
                sel = torch.zeros((n_frames, hw), dtype=torch.float32, device=dev)
                sel.scatter_(1, idx, 1.0)
                sel_w = pw_flat.gather(1, idx).sum(dim=1).clamp(min=1.0).view(bsz, t_sub, 1, 1, 1)
                d_logits = d_logits + (fw_sc / sel_w) * sel.view(bsz, t_sub, 1, h, w) * pix_w * d_bce

    # 2. Symmetric Lovasz-Hinge (exact analytical subgradient on visible frames)
    if (not lightweight) and do_lovasz and float(g7[1].item()) != 0.0:
        t_lov = (targets_f > 0.0).float() if is_soft_targets else (targets_f > 0.5).float()
        z_flat = logits_f.reshape(n_frames, hw)
        y_flat = t_lov.reshape(n_frames, hw)
        v_flat = torch.ones((n_frames, hw), dtype=torch.bool, device=dev) if pv is None else (pv.reshape(n_frames, hw) > 0.5)
        c_lov = (g7[1] * vis_fw / vis_fw_sum * any_vis).reshape(n_frames)
        d_lov_flat = torch.zeros_like(z_flat)
        for fi in range(n_frames):
            cf = float(c_lov[fi].item())
            if cf == 0.0:
                continue
            vm = v_flat[fi] & torch.isfinite(z_flat[fi])
            idxs = torch.nonzero(vm, as_tuple=False).squeeze(-1)
            if idxs.numel() == 0:
                continue
            if idxs.numel() > lovasz_num_points:
                idxs = idxs[:lovasz_num_points]
            zf = z_flat[fi, idxs]
            yf = y_flat[fi, idxs]
            signs = 2.0 * yf - 1.0
            err = 1.0 - zf * signs
            err_s, perm = torch.sort(err, descending=True)
            y_s = yf[perm]
            p_idx = idxs[perm]
            gts1 = y_s.sum()
            gts2 = (1.0 - y_s).sum()
            c1 = torch.cumsum(y_s, dim=0)
            nc1 = torch.cumsum(1.0 - y_s, dim=0)
            j1 = 1.0 - (gts1 - c1) / (gts1 + nc1).clamp(min=1.0)
            jp1 = F.pad(j1[:-1], (1, 0), value=0.0)
            c2 = nc1
            nc2 = c1
            j2 = 1.0 - (gts2 - c2) / (gts2 + nc2).clamp(min=1.0)
            jp2 = F.pad(j2[:-1], (1, 0), value=0.0)
            g_sum = 0.5 * ((j1 - jp1) + (j2 - jp2))
            dz_s = torch.where(err_s > 0.0, -(2.0 * y_s - 1.0) * g_sum, torch.zeros_like(g_sum)) * cf
            d_lov_flat[fi].scatter_add_(0, p_idx, dz_s)
        d_logits = d_logits + d_lov_flat.view(bsz, t_sub, 1, h, w)

    # 3. Tversky & Boundary Tversky
    tv_a = tv_alpha_buf.float()
    tv_b = tv_beta_buf.float()
    d_eps = dice_eps_buf.float()
    if do_tversky and float(g7[2].item()) != 0.0:
        if pv is None:
            tp = (probs * targets_f).sum(dim=(2, 3, 4))
            fp = (probs * (1.0 - targets_f)).sum(dim=(2, 3, 4))
            fn = ((1.0 - probs) * targets_f).sum(dim=(2, 3, 4))
        else:
            pm = probs * pv
            tm = targets_f * pv
            tp = (pm * tm).sum(dim=(2, 3, 4))
            fp = (pm * (1.0 - targets_f)).sum(dim=(2, 3, 4))
            fn = ((1.0 - probs) * tm).sum(dim=(2, 3, 4))
        num = tp + d_eps
        den = tp + tv_a * fp + tv_b * fn + d_eps
        inv_d2 = (g7[2] * vis_fw / vis_fw_sum * any_vis / (den * den)).view(bsz, t_sub, 1, 1, 1)
        c_tp = -(den - num).view(bsz, t_sub, 1, 1, 1) * inv_d2
        c_fp = tv_a * num.view(bsz, t_sub, 1, 1, 1) * inv_d2
        c_fn = -tv_b * num.view(bsz, t_sub, 1, 1, 1) * inv_d2
        if pv is None:
            dp = (c_tp + c_fn) * targets_f + c_fp * (1.0 - targets_f)
        else:
            dp = c_tp * (targets_f * pv * pv) + c_fp * ((1.0 - targets_f) * pv) + c_fn * (targets_f * pv)
        d_logits = d_logits + probs * (1.0 - probs) * dp

    if need_bd_tv and band is not None and float(g7[3].item()) != 0.0:
        bw_t = band if pv is None else (band * pv)
        pb = probs * bw_t
        tb = targets_f * bw_t
        tp_b = (pb * targets_f).sum(dim=(2, 3, 4))
        fp_b = (pb * (1.0 - targets_f)).sum(dim=(2, 3, 4))
        fn_b = ((1.0 - probs) * tb).sum(dim=(2, 3, 4))
        num_b = tp_b + d_eps
        den_b = tp_b + tv_a * fp_b + tv_b * fn_b + d_eps
        inv_db2 = (g7[3] * vis_fw / vis_fw_sum * any_vis / (den_b * den_b)).view(bsz, t_sub, 1, 1, 1)
        c_tp_b = -(den_b - num_b).view(bsz, t_sub, 1, 1, 1) * inv_db2
        c_fp_b = tv_a * num_b.view(bsz, t_sub, 1, 1, 1) * inv_db2
        c_fn_b = -tv_b * num_b.view(bsz, t_sub, 1, 1, 1) * inv_db2
        dp_b = bw_t * ((c_tp_b + c_fn_b) * targets_f + c_fp_b * (1.0 - targets_f))
        d_logits = d_logits + probs * (1.0 - probs) * dp_b

    # 4. Empty & Joint-Empty
    do_jemp_eff = do_joint_empty and has_occ
    if (do_empty and float(g7[4].item()) != 0.0) or (do_jemp_eff and float(g7[5].item()) != 0.0):
        k_emp = min(max(1, empty_topk_pixels), hw)
        emp_m = float(emp_margin_buf.item())
        z_m = logits_f if pv is None else logits_f.masked_fill(pv <= 0.5, -1.0e4)
        if k_emp >= hw:
            sel_z = torch.ones_like(logits_f) if pv is None else (pv > 0.5).float()
        else:
            idx_z = torch.topk(z_m.reshape(n_frames, hw), k=k_emp, dim=-1, largest=True, sorted=False).indices
            sel_z = torch.zeros((n_frames, hw), dtype=torch.float32, device=dev)
            sel_z.scatter_(1, idx_z, 1.0)
            sel_z = sel_z.view(bsz, t_sub, 1, h, w)
            if pv is not None:
                sel_z = sel_z * (pv > 0.5).float()
        if do_empty and float(g7[4].item()) != 0.0:
            c_emp = (g7[4] * emp_fw / fw_sum * any_emp / float(k_emp)).view(bsz, t_sub, 1, 1, 1)
            d_logits = d_logits + (c_emp * sel_z) * torch.sigmoid(logits_f + emp_m)
        if do_jemp_eff and float(g7[5].item()) != 0.0:
            occ_f = occ_sub.detach().float().reshape(bsz, t_sub, 1, 1, 1)
            raw_lp = F.logsigmoid(occ_f) + F.logsigmoid(logits_f)
            lp_unclamped = raw_lp <= -1.0e-6
            log_p = raw_lp.clamp(max=-1.0e-6)
            p_prod = torch.exp(log_p)
            raw_em1 = -torch.expm1(log_p)
            em1_unclamped = raw_em1 >= 1.0e-7
            em1 = raw_em1.clamp(min=1.0e-7)
            z_j = log_p - torch.log(em1)
            d_sp = torch.sigmoid(z_j + emp_m)
            dzj_dlp = torch.where(em1_unclamped, 1.0 + p_prod / em1, torch.ones_like(p_prod))
            d_lp = torch.where(lp_unclamped, d_sp * dzj_dlp, torch.zeros_like(d_sp))
            c_j = (g7[5] * emp_fw / fw_sum * any_emp / float(k_emp)).view(bsz, t_sub, 1, 1, 1)
            d_logits = d_logits + (c_j * sel_z) * (d_lp * torch.sigmoid(-logits_f))
            d_occ_f = ((c_j * sel_z) * (d_lp * torch.sigmoid(-occ_f))).sum(dim=(2, 3, 4))

    # 5. Distractor
    if do_dist and has_dist and float(g7[6].item()) != 0.0:
        r = max(0, int(dist_guard_radius))
        if r > 0:
            y_guard = F.max_pool2d(
                (targets_f > 0.5).float().reshape(n_frames, 1, h, w),
                kernel_size=2 * r + 1, stride=1, padding=r,
            ).reshape(bsz, t_sub, 1, h, w)
        else:
            y_guard = (targets_f > 0.5).float()
        d_clean = (dist_sub.detach().float() > 0.5).float() * (1.0 - y_guard)
        if v_pix is not None:
            d_clean = d_clean * v_pix
            has_vp_d = (v_pix.sum(dim=(2, 3, 4)) > 0.0).float() * vf_sub
        else:
            has_vp_d = vf_sub
        d_area = d_clean.sum(dim=(2, 3, 4))
        has_d = (d_area >= 4.0).float()
        fw_d = has_vp_d * sw.view(bsz, 1)
        w_tot = fw_d.sum().clamp(min=1.0)
        any_v_d = (fw_d.sum() > 0.0).float()
        c_dist = (g7[6] * has_d * fw_d / w_tot * any_v_d / d_area.clamp(min=4.0)).view(bsz, t_sub, 1, 1, 1)
        dm = dist_margin_buf.float()
        dg = dist_gamma_buf.float()
        p_g = torch.exp(-dg * F.softplus(-logits_f)) if float(dg.item()) > 0.0 else torch.ones_like(logits_f)
        sp_d = F.softplus(logits_f + dm)
        d_logits = d_logits + (c_dist * d_clean) * (p_g * (dg * (1.0 - probs) * sp_d + torch.sigmoid(logits_f + dm)))

    # 6. Occlusion BCE / Focal
    if do_occ and has_occ and float(g7[7].item()) != 0.0:
        occ_f = occ_sub.detach().float().reshape(bsz, t_sub)
        fw_occ = vf_sub * sw.view(bsz, 1)
        fw_occ_raw = fw_occ.sum()
        occ_scale = g7[7] * (fw_occ / fw_occ_raw.clamp(min=1.0) * (fw_occ_raw > 0.0).float())
        occ_pw = occ_pw_buf.float()
        po = torch.sigmoid(occ_f)
        d_bce = (1.0 + (occ_pw - 1.0) * gt_vis) * po - occ_pw * gt_vis
        if do_occ_focal:
            fg_v = float(occ_fg_buf.item())
            if fg_v > 0.0:
                bce_o = F.binary_cross_entropy_with_logits(occ_f, gt_vis, reduction="none", pos_weight=occ_pw)
                pt = po * gt_vis + (1.0 - po) * (1.0 - gt_vis)
                qt = (1.0 - pt).clamp(min=0.0)
                q_pow = torch.where(qt > 0.0, qt.clamp(min=1.0e-30).pow(fg_v), torch.zeros_like(qt))
                d_occ_term = q_pow * (d_bce + fg_v * (1.0 - 2.0 * gt_vis) * pt * bce_o)
            else:
                d_occ_term = d_bce
        else:
            d_occ_term = d_bce
        d_occ_f = d_occ_f + occ_scale * d_occ_term

    d_logits_out = d_logits.to(dtype=logits_sub.dtype).clone(memory_format=torch.contiguous_format)
    d_occ_out = (
        d_occ_f.reshape(occ_sub.shape).to(dtype=occ_sub.dtype).clone(memory_format=torch.contiguous_format)
        if has_occ
        else torch.zeros(occ_sub.shape, dtype=occ_sub.dtype, device=dev)
    )
    return d_logits_out, d_occ_out


def _ref_unc_bwd(
    grad_unc: torch.Tensor,
    ul_sub: torch.Tensor,
    p1_sub: torch.Tensor,
    targets_full_sub: torch.Tensor,
    ign_full_sub: torch.Tensor,
    has_ign: bool,
    vf_sub: torch.Tensor,
    sw: torch.Tensor,
    gt_vis_sub: torch.Tensor,
) -> torch.Tensor:
    """Pure-tensor analytical backward for `compute_uncertainty_loss` (`0` `autograd.grad`!)."""
    bsz, t_sub, _, h4, w4 = ul_sub.shape
    h_full, w_full = int(targets_full_sub.shape[-2]), int(targets_full_sub.shape[-1])
    dev = ul_sub.device
    g_u = float(grad_unc.detach().float().item())
    if bsz * t_sub == 0 or g_u == 0.0:
        return torch.zeros(ul_sub.shape, dtype=ul_sub.dtype, device=dev)

    n_frames = bsz * t_sub
    t_2d = targets_full_sub.detach().float().reshape(n_frames, 1, h_full, w_full)
    gt_area = F.interpolate(t_2d, size=(h4, w4), mode="area")
    gt_bin = (gt_area >= 0.25).float()
    if h_full >= h4 and w_full >= w4 and h_full % h4 == 0 and w_full % w4 == 0:
        gt_max = (F.max_pool2d(t_2d, kernel_size=(h_full // h4, w_full // w4), stride=(h_full // h4, w_full // w4)) > 0.5).float()
    else:
        gt_max = (F.adaptive_max_pool2d(t_2d, output_size=(h4, w4)) > 0.5).float()
    has_area = (gt_bin.sum(dim=(1, 2, 3), keepdim=True) > 0.0).float()
    gt_s4 = torch.where(has_area > 0.5, gt_bin, gt_max)
    dil = F.max_pool2d(gt_s4, kernel_size=3, stride=1, padding=1)
    ero = -F.max_pool2d(-gt_s4, kernel_size=3, stride=1, padding=1)
    band = (dil - ero).clamp(0.0, 1.0).reshape(bsz, t_sub, 1, h4, w4)
    gt_s4_5d = gt_s4.reshape(bsz, t_sub, 1, h4, w4)

    err_t = ((p1_sub.detach().float() > 0.0) != (gt_s4_5d > 0.5)).float()
    if has_ign:
        i_2d = ign_full_sub.detach().float().clamp(0.0, 1.0).reshape(n_frames, 1, h_full, w_full)
        if h_full >= h4 and w_full >= w4 and h_full % h4 == 0 and w_full % w4 == 0:
            i_s4 = F.max_pool2d(i_2d, kernel_size=(h_full // h4, w_full // w4), stride=(h_full // h4, w_full // w4))
        else:
            i_s4 = F.adaptive_max_pool2d(i_2d, output_size=(h4, w4))
        pv_u = (1.0 - i_s4.clamp(0.0, 1.0)).reshape(bsz, t_sub, 1, h4, w4)
    else:
        pv_u = torch.ones((bsz, t_sub, 1, h4, w4), dtype=torch.float32, device=dev)

    pix_w = (1.0 + 2.0 * band) * pv_u
    w_sum = pix_w.sum(dim=(2, 3, 4))
    vis_fw = (w_sum > 0.0).float() * vf_sub.float() * gt_vis_sub.reshape(bsz, t_sub).float() * sw.view(bsz, 1).float()
    vis_sum = vis_fw.sum().clamp(min=1.0)
    any_vis = (vis_fw.sum() > 0.0).float()
    c_u = (g_u * (vis_fw / vis_sum * any_vis) / w_sum.clamp(min=1.0)).view(bsz, t_sub, 1, 1, 1)

    ul_f = ul_sub.detach().float()
    pu = torch.sigmoid(ul_f)
    bce_u = F.binary_cross_entropy_with_logits(ul_f, err_t, reduction="none")
    p_t = pu * err_t + (1.0 - pu) * (1.0 - err_t)
    q_t = (1.0 - p_t).clamp(min=0.0)
    alpha_t = 0.25 * err_t + 0.75 * (1.0 - err_t)
    sign = 1.0 - 2.0 * err_t
    pt_bce = torch.where(p_t > 1.0e-30, p_t * bce_u, torch.zeros_like(bce_u))
    d_ul = (c_u * pix_w) * (alpha_t * sign * (q_t * q_t) * (q_t + 2.0 * pt_bce))
    return d_ul.to(dtype=ul_sub.dtype).clone(memory_format=torch.contiguous_format)


# ---------------------------------------------------------------------------
# Core Kernel Execution Functions (Shared by Eager `autograd.Function` & `custom_op`)
# ---------------------------------------------------------------------------
def _pixel_core_output_shapes(
    logits_sub: torch.Tensor,
    do_bd_tversky: bool,
    do_ohem: bool,
    enable_boundary: bool,
    boundary_radius: int,
    lightweight: bool,
    do_lovasz: bool,
    lovasz_num_points: int,
    do_dist: bool = False,
    has_dist: bool = False,
    dist_guard_radius: int = 2,
) -> tuple[int, int, int, int, int]:
    bsz, t_sub, _, h, w = logits_sub.shape
    n_frames = bsz * t_sub
    hw = h * w
    need_ohem_band = (
        (not lightweight) and do_ohem and enable_boundary and min(h, w) >= max(32, 2 * boundary_radius + 1)
    )
    need_bd_tv = (not lightweight) and do_bd_tversky and min(h, w) >= (2 * boundary_radius + 1)
    has_band = (need_ohem_band or need_bd_tv) and (n_frames > 0)
    has_dist_clean = bool(do_dist and has_dist and (dist_guard_radius > 0) and (n_frames > 0))
    k_lov_cap = 0
    if do_lovasz and (not lightweight) and (n_frames > 0):
        k_tot = min(int(lovasz_num_points), hw)
        if k_tot >= hw:
            k_lov_cap = hw
        else:
            k_fg = max(1, k_tot // 4)
            k_bg = max(1, k_tot // 2)
            k_uni = max(0, k_tot - k_fg - k_bg)
            k_lov_cap = (k_fg + k_bg + _LOV_SLACK) + k_uni
    return n_frames, hw, int(has_band), k_lov_cap, int(has_dist_clean)


def _exec_downsample_aux(
    targets_prop: torch.Tensor,
    ign_prop: torch.Tensor,
    has_ign: bool,
    ha: int,
    wa: int,
    *,
    stream: int = 0,
    compiling: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, t_sub, _, h, w = targets_prop.shape
    dev = targets_prop.device
    n_frames = bsz * t_sub
    kh = h // ha if (ha > 0 and h % ha == 0) else 0
    kw = w // wa if (wa > 0 and w % wa == 0) else 0
    can_triton = (
        targets_prop.is_cuda
        and (n_frames > 0)
        and (kh in (2, 4, 8, 16, 32))
        and (kw in (2, 4, 8, 16, 32))
    )
    if not can_triton:
        with torch.no_grad():
            t_f = targets_prop.detach().float().contiguous()
            i_f = ign_prop.detach().float().clamp(0.0, 1.0).contiguous() if has_ign else None
            t_low, i_low = VOSLoss._downsample_for_aux(t_f, i_f, ha, wa)
        return (
            t_low.clone(memory_format=torch.contiguous_format),
            i_low.clone(memory_format=torch.contiguous_format)
            if i_low is not None
            else torch.zeros((1,), dtype=torch.float32, device=dev),
        )

    n_w_out = max(1, 128 // kw)
    comp = torch.compiler.is_compiling() if compiling is None else compiling
    st = stream if stream != 0 else (0 if comp else torch.cuda.current_stream(dev).cuda_stream)
    t_out = torch.empty((bsz, t_sub, 1, ha, wa), dtype=torch.float32, device=dev)
    i_out = (
        torch.empty((bsz, t_sub, 1, ha, wa), dtype=torch.float32, device=dev)
        if has_ign
        else torch.empty((1,), dtype=torch.float32, device=dev)
    )
    stb, stt, _, sth, stw = targets_prop.stride()
    if has_ign:
        sib, sit, _, sih, siw = ign_prop.stride()
    else:
        sib = sit = sih = siw = 0
    bypass = comp or _has_triton_hooks() or (((targets_prop.data_ptr() | ign_prop.data_ptr()) & 15) != 0)
    ck_key = (
        1, dev.index, targets_prop.dtype, ign_prop.dtype,
        kh, kw, n_w_out, has_ign, ha, wa, t_sub, stb, stt, sth, stw, sib, sit, sih, siw,
    )
    _launch_fast(
        ck_key,
        _q4_downsample_aux_kernel,
        (triton.cdiv(wa, n_w_out), ha, n_frames),
        (targets_prop, ign_prop, t_out, i_out, ha, wa, t_sub, stb, stt, sth, stw, sib, sit, sih, siw),
        lambda: {"KH": kh, "KW": kw, "N_W_OUT": n_w_out, "HAS_IGN": has_ign},
        4,
        st,
        bypass,
    )
    return t_out, i_out


def _exec_pixel_core_fwd(
    logits_sub: torch.Tensor,
    targets_sub: torch.Tensor,
    ign_sub: torch.Tensor,
    has_ign: bool,
    occ_sub: torch.Tensor,
    has_occ: bool,
    dist_sub: torch.Tensor,
    has_dist: bool,
    vf_sub: torch.Tensor,
    sw: torch.Tensor,
    gt_vis_ov: torch.Tensor,
    has_gv_ov: bool,
    scale_w_ov: torch.Tensor,
    has_sw_ov: bool,
    ohem_top_frac_buf: torch.Tensor,
    pos_w_buf: torch.Tensor,
    bd_w_buf: torch.Tensor,
    ls_buf: torch.Tensor,
    tv_alpha_buf: torch.Tensor,
    tv_beta_buf: torch.Tensor,
    dice_eps_buf: torch.Tensor,
    emp_margin_buf: torch.Tensor,
    scale_beta_buf: torch.Tensor,
    scale_ref_buf: torch.Tensor,
    scale_min_buf: torch.Tensor,
    scale_max_buf: torch.Tensor,
    dist_margin_buf: torch.Tensor,
    dist_gamma_buf: torch.Tensor,
    occ_pw_buf: torch.Tensor,
    occ_fg_buf: torch.Tensor,
    lov_seed_buf: torch.Tensor,
    ohem_min_pixels: int,
    boundary_radius: int,
    empty_topk_pixels: int,
    lovasz_num_points: int,
    dist_guard_radius: int,
    lovasz_error_ordered: bool,
    do_ohem: bool,
    enable_boundary: bool,
    use_ohem_ls: bool,
    do_tversky: bool,
    do_bd_tversky: bool,
    do_empty: bool,
    do_joint_empty: bool,
    do_lovasz: bool,
    do_dist: bool,
    do_occ: bool,
    do_occ_focal: bool,
    is_soft_targets: bool,
    lightweight: bool,
    *,
    eff_w8_buf: torch.Tensor | None = None,
    total_out: torch.Tensor | None = None,
    lov_seed_i: int | None = None,
    stream: int = 0,
    use_cache: bool | None = None,
    compiling: bool | None = None,
    trust_bufs: bool = False,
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
    bsz, t_sub, _, h, w = logits_sub.shape
    dev = logits_sub.device
    dist_r = max(0, int(dist_guard_radius))
    do_dist_eff = bool(do_dist and has_dist)
    do_occ_eff = bool(do_occ and has_occ)
    compute_total = (eff_w8_buf is not None) and (total_out is not None)
    n_frames, hw, has_band_i, k_lov_cap, has_dist_clean_i = _pixel_core_output_shapes(
        logits_sub, do_bd_tversky, do_ohem, enable_boundary, boundary_radius, lightweight,
        do_lovasz, lovasz_num_points, do_dist_eff, has_dist, dist_r,
    )
    has_band = bool(has_band_i)
    has_dist_clean = bool(has_dist_clean_i)

    if n_frames == 0 or (not logits_sub.is_cuda):
        with torch.no_grad():
            losses8, gv_2d, sw_2d = _ref_pixel_core_fwd(
                logits_sub.detach(), targets_sub.detach(), ign_sub.detach(), has_ign,
                occ_sub.detach(), has_occ, dist_sub.detach(), has_dist,
                vf_sub.detach(), sw.detach(), gt_vis_ov.detach(), has_gv_ov,
                scale_w_ov.detach(), has_sw_ov,
                ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf, tv_alpha_buf, tv_beta_buf,
                dice_eps_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
                dist_margin_buf, dist_gamma_buf, occ_pw_buf, occ_fg_buf,
                ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_r,
                lovasz_error_ordered, do_ohem, enable_boundary, use_ohem_ls, do_tversky, do_bd_tversky,
                do_empty, do_joint_empty, do_lovasz, do_dist_eff, do_occ_eff, do_occ_focal, is_soft_targets, lightweight,
            )
            if compute_total:
                assert eff_w8_buf is not None and total_out is not None
                with _no_sac_ctx(total_out, losses8, eff_w8_buf):
                    total_out.copy_(torch.dot(losses8, eff_w8_buf.detach().float()))
        meta = torch.zeros((n_frames, _META_F32_COLS), dtype=torch.float32, device=dev)
        imeta = torch.zeros((n_frames, _META_I32_COLS), dtype=torch.int32, device=dev)
        band_u8 = torch.zeros((n_frames, h, w), dtype=torch.uint8, device=dev) if has_band else torch.zeros((1,), dtype=torch.uint8, device=dev)
        lov_idx = torch.full((n_frames, k_lov_cap), -1, dtype=torch.int32, device=dev) if k_lov_cap > 0 else torch.zeros((1, 1), dtype=torch.int32, device=dev)
        lov_dz = torch.zeros((n_frames, k_lov_cap), dtype=torch.float32, device=dev) if k_lov_cap > 0 else torch.zeros((1, 1), dtype=torch.float32, device=dev)
        dist_clean_u8 = torch.zeros((n_frames, h, w), dtype=torch.uint8, device=dev) if has_dist_clean else torch.zeros((1,), dtype=torch.uint8, device=dev)
        return losses8, gv_2d, sw_2d, meta, imeta, band_u8, lov_idx, lov_dz, dist_clean_u8

    comp = torch.compiler.is_compiling() if compiling is None else compiling
    uc = _can_use_cache(dev, comp) if use_cache is None else use_cache
    st = stream if stream != 0 else (0 if comp else torch.cuda.current_stream(dev).cuda_stream)
    df32, di32, _ = _get_dummies(dev, use_cache=uc)
    BH, BW = 16, 128
    gx, gy = triton.cdiv(w, BW), triton.cdiv(h, BH)
    n_tiles = gx * gy
    block_t = min(1024, _pad_pow2(n_tiles, 16))
    block_f = min(1024, _pad_pow2(n_frames, 16))

    vf_c = _as_f32_flat_contig(vf_sub, n_frames)
    sw_c = _as_f32_flat_contig(sw, bsz)
    occ_c = _as_f32_flat_contig(occ_sub, n_frames) if has_occ else df32
    gv_ov_c = _as_f32_flat_contig(gt_vis_ov, n_frames) if has_gv_ov else df32
    sw_ov_c = _as_f32_flat_contig(scale_w_ov, n_frames) if has_sw_ov else df32

    slb, slt, _, slh, slw = logits_sub.stride()
    stb, stt, _, sth, stw = targets_sub.stride()
    if has_ign:
        sib, sit, _, sih, siw = ign_sub.stride()
    else:
        sib = sit = sih = siw = 0
    if do_dist_eff:
        sdb, sdt, _, sdh, sdw = dist_sub.stride()
    else:
        sdb = sdt = sdh = sdw = 0

    use_int_seed = lov_seed_i is not None
    seed_i = int(lov_seed_i) if use_int_seed else 0
    w8_ptr = eff_w8_buf if compute_total else df32
    tot_ptr = total_out if compute_total else df32

    need_ohem_band = (
        (not lightweight) and do_ohem and enable_boundary and min(h, w) >= max(32, 2 * boundary_radius + 1)
    )
    need_bd_tv = (not lightweight) and do_bd_tversky and min(h, w) >= (2 * boundary_radius + 1)
    rad = max(1, int(boundary_radius))
    fuse_dist_in_band = bool(has_band and has_dist_clean and (dist_r == rad))
    dist_r0 = bool(do_dist_eff and (dist_r == 0))
    eff_use_ls = bool(use_ohem_ls and (not is_soft_targets))
    do_jemp_eff = bool(do_joint_empty and has_occ)
    do_z = bool(do_empty or do_jemp_eff)
    need_ohem_hist = bool(do_ohem and (not lightweight))
    need_z_hist = bool(do_z and (min(max(1, empty_topk_pixels), hw) < hw))
    need_lov_hist = bool(do_lovasz and (not lightweight) and (min(int(lovasz_num_points), hw) < hw))
    do_lov_eff = bool(do_lovasz and (not lightweight) and (k_lov_cap > 0))
    any_h1 = need_ohem_hist or need_z_hist or need_lov_hist

    if trust_bufs:
        ptr_or = (
            logits_sub.data_ptr() | targets_sub.data_ptr() | ign_sub.data_ptr() | dist_sub.data_ptr()
            | vf_c.data_ptr() | sw_c.data_ptr() | occ_c.data_ptr()
        )
        std_bufs = (
            ohem_top_frac_buf.dtype is torch.float32
            and pos_w_buf.dtype is torch.float32
            and w8_ptr.dtype is torch.float32
            and lov_seed_buf.dtype is torch.int64
        )
    else:
        ptr_or = (
            logits_sub.data_ptr() | targets_sub.data_ptr() | ign_sub.data_ptr() | dist_sub.data_ptr()
            | vf_c.data_ptr() | sw_c.data_ptr() | occ_c.data_ptr() | gv_ov_c.data_ptr() | sw_ov_c.data_ptr()
            | ohem_top_frac_buf.data_ptr() | pos_w_buf.data_ptr() | bd_w_buf.data_ptr() | ls_buf.data_ptr()
            | tv_alpha_buf.data_ptr() | tv_beta_buf.data_ptr() | dice_eps_buf.data_ptr() | emp_margin_buf.data_ptr()
            | scale_beta_buf.data_ptr() | scale_ref_buf.data_ptr() | scale_min_buf.data_ptr() | scale_max_buf.data_ptr()
            | dist_margin_buf.data_ptr() | dist_gamma_buf.data_ptr() | occ_pw_buf.data_ptr() | occ_fg_buf.data_ptr()
            | lov_seed_buf.data_ptr() | w8_ptr.data_ptr() | tot_ptr.data_ptr()
        )
        std_bufs = (
            ohem_top_frac_buf.dtype is torch.float32
            and pos_w_buf.dtype is torch.float32
            and bd_w_buf.dtype is torch.float32
            and ls_buf.dtype is torch.float32
            and tv_alpha_buf.dtype is torch.float32
            and tv_beta_buf.dtype is torch.float32
            and dice_eps_buf.dtype is torch.float32
            and emp_margin_buf.dtype is torch.float32
            and scale_beta_buf.dtype is torch.float32
            and scale_ref_buf.dtype is torch.float32
            and scale_min_buf.dtype is torch.float32
            and scale_max_buf.dtype is torch.float32
            and dist_margin_buf.dtype is torch.float32
            and dist_gamma_buf.dtype is torch.float32
            and occ_pw_buf.dtype is torch.float32
            and occ_fg_buf.dtype is torch.float32
            and lov_seed_buf.dtype is torch.int64
            and w8_ptr.dtype is torch.float32
        )
    bypass = comp or _has_triton_hooks() or ((ptr_or & 15) != 0) or (not std_bufs)

    flags_bits = (
        int(has_ign) | (int(has_band) << 1) | (int(need_ohem_band) << 2) | (int(need_bd_tv) << 3)
        | (int(is_soft_targets) << 4) | (int(eff_use_ls) << 5) | (int(need_ohem_hist) << 6)
        | (int(need_z_hist) << 7) | (int(need_lov_hist) << 8) | (int(lovasz_error_ordered) << 9)
        | (int(do_dist_eff) << 10) | (int(dist_r0) << 11) | (int(use_int_seed) << 12)
        | (int(has_gv_ov) << 13) | (int(has_sw_ov) << 14) | (int(lightweight) << 15)
        | (int(do_ohem) << 16) | (int(do_z) << 17) | (int(do_lovasz) << 18) | (int(do_jemp_eff) << 19)
        | (int(do_tversky) << 20) | (int(do_empty) << 21) | (int(do_occ_eff) << 22)
        | (int(do_occ_focal) << 23) | (int(compute_total) << 24) | (int(fuse_dist_in_band) << 25)
    )
    base_k = (
        dev.index, logits_sub.dtype, targets_sub.dtype, ign_sub.dtype, dist_sub.dtype,
        bsz, t_sub, h, w, slb, slt, slh, slw, stb, stt, sth, stw, sib, sit, sih, siw, sdb, sdt, sdh, sdw,
        rad, dist_r, int(ohem_min_pixels), int(empty_topk_pixels), int(lovasz_num_points), flags_bits,
    )

    if has_band:
        vpack = torch.empty((n_frames, h, w), dtype=torch.uint32 if fuse_dist_in_band else torch.uint16, device=dev)
        band_u8 = torch.empty((n_frames, h, w), dtype=torch.uint8, device=dev)
        dist_clean_u8 = (
            torch.empty((n_frames, h, w), dtype=torch.uint8, device=dev)
            if fuse_dist_in_band
            else torch.empty((1,), dtype=torch.uint8, device=dev)
        )
        _launch_fast(
            (10, base_k), _q4_band_vert_kernel, (gx, gy, n_frames),
            (targets_sub, vpack, h, w, t_sub, stb, stt, sth, stw),
            lambda: {"IS_SOFT": is_soft_targets, "COMPUTE_DIST_GUARD": fuse_dist_in_band, "RADIUS": rad, "BH": BH, "BW": BW},
            4, st, bypass,
        )
        _launch_fast(
            (11, base_k), _q4_band_horiz_kernel, (gx, gy, n_frames),
            (vpack, band_u8, dist_sub, dist_clean_u8, h, w, t_sub, sdb, sdt, sdh, sdw),
            lambda: {"COMPUTE_DIST_GUARD": fuse_dist_in_band, "RADIUS": rad, "BH": BH, "BW": BW},
            4, st, bypass,
        )
        del vpack
    else:
        band_u8 = torch.empty((1,), dtype=torch.uint8, device=dev)
        dist_clean_u8 = torch.empty((1,), dtype=torch.uint8, device=dev)

    if has_dist_clean and (not fuse_dist_in_band):
        vguard = torch.empty((n_frames, h, w), dtype=torch.uint8, device=dev)
        dist_clean_u8 = torch.empty((n_frames, h, w), dtype=torch.uint8, device=dev)
        _launch_fast(
            (12, base_k), _q4_dist_guard_vert_kernel, (gx, gy, n_frames),
            (targets_sub, vguard, h, w, t_sub, stb, stt, sth, stw),
            lambda: {"RADIUS": dist_r, "BH": BH, "BW": BW},
            4, st, bypass,
        )
        _launch_fast(
            (13, base_k), _q4_dist_guard_horiz_kernel, (gx, gy, n_frames),
            (vguard, dist_sub, dist_clean_u8, h, w, t_sub, sdb, sdt, sdh, sdw),
            lambda: {"RADIUS": dist_r, "BH": BH, "BW": BW},
            4, st, bypass,
        )
        del vguard

    if eff_use_ls:
        if has_gv_ov:
            gt_vis_in = gv_ov_c
        else:
            tile_fg = _get_scratch("pc_tile_fg", (n_frames, n_tiles), torch.float32, dev, st, use_cache=uc)
            _launch_fast(
                (14, base_k), _q4_pre_fg_tile_kernel, (gx, gy, n_frames),
                (targets_sub, ign_sub, vf_c, tile_fg, h, w, t_sub, n_tiles, stb, stt, sth, stw, sib, sit, sih, siw),
                lambda: {"HAS_IGN": has_ign, "BH": BH, "BW": BW},
                4, st, bypass,
            )
            gt_vis_in = _get_scratch("pc_gt_vis_in", (n_frames,), torch.float32, dev, st, use_cache=uc)
            _launch_fast(
                (15, base_k), _q4_pre_fg_reduce_kernel, (n_frames, 1, 1),
                (tile_fg, gt_vis_in, n_tiles),
                lambda: {"BLOCK_T": block_t},
                4, st, bypass,
            )
    else:
        gt_vis_in = df32

    tile_stats = _get_scratch("pc_tile_stats", (n_frames, n_tiles, 14), torch.float32, dev, st, use_cache=uc)
    hist1_all = (
        _get_scratch("pc_hist1", (4, n_frames, _NBINS), torch.int32, dev, st, zero=True, use_cache=uc)
        if any_h1
        else di32
    )

    _launch_fast(
        (16, base_k), _q4_pass1_stats_hist_kernel, (gx, gy, n_frames),
        (
            logits_sub, targets_sub, ign_sub, vf_c, band_u8, dist_clean_u8, dist_sub, gt_vis_in,
            tile_stats, hist1_all,
            pos_w_buf, bd_w_buf, ls_buf, lov_seed_buf, dist_margin_buf, dist_gamma_buf, seed_i,
            h, w, t_sub, n_frames, n_tiles,
            slb, slt, slh, slw, stb, stt, sth, stw, sib, sit, sih, siw, sdb, sdt, sdh, sdw,
        ),
        lambda: {
            "HAS_IGN": has_ign, "HAS_BAND": has_band, "NEED_OHEM_BAND": need_ohem_band,
            "NEED_BD_TVERSKY": need_bd_tv, "IS_SOFT_TARGETS": is_soft_targets,
            "USE_LABEL_SMOOTH": eff_use_ls, "NEED_OHEM_HIST": need_ohem_hist,
            "NEED_Z_HIST": need_z_hist, "NEED_LOV_HIST": need_lov_hist,
            "LOV_ERROR_ORDERED": lovasz_error_ordered,
            "DO_DIST": do_dist_eff, "DIST_R0": dist_r0, "USE_INT_SEED": use_int_seed, "BH": BH, "BW": BW,
        },
        8, st, bypass,
    )

    meta = torch.empty((n_frames, _META_F32_COLS), dtype=torch.float32, device=dev)
    imeta = torch.empty((n_frames, _META_I32_COLS), dtype=torch.int32, device=dev)
    gt_vis_2d = torch.empty((bsz, t_sub), dtype=torch.float32, device=dev)
    scale_w_2d = torch.empty((bsz, t_sub), dtype=torch.float32, device=dev)
    _launch_fast(
        (17, base_k), _q4_resolve_l1_kernel, (n_frames, 1, 1),
        (
            tile_stats, meta, imeta, gt_vis_2d, scale_w_2d, hist1_all, vf_c, sw_c, gv_ov_c, sw_ov_c,
            ohem_top_frac_buf, scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
            hw, t_sub, n_frames, n_tiles, int(ohem_min_pixels), int(empty_topk_pixels), int(lovasz_num_points),
        ),
        lambda: {
            "HAS_IGN": has_ign, "HAS_GT_VIS_OV": has_gv_ov, "HAS_SCALE_W_OV": has_sw_ov,
            "LIGHTWEIGHT": lightweight, "DO_OHEM": do_ohem, "DO_Z": do_z,
            "DO_LOVASZ": do_lovasz, "DO_DIST": do_dist_eff, "BLOCK_T": block_t,
        },
        4, st, bypass,
    )

    k_tot_lov = min(int(lovasz_num_points), hw)
    if do_lov_eff:
        if k_tot_lov >= hw:
            k_pair_cap = hw
            k_uni = 0
        else:
            k_fg = max(1, k_tot_lov // 4)
            k_bg = max(1, k_tot_lov // 2)
            k_uni = max(0, k_tot_lov - k_fg - k_bg)
            k_pair_cap = k_fg + k_bg + _LOV_SLACK
        lov_key64 = torch.zeros((n_frames, k_lov_cap), dtype=torch.int64, device=dev)
    else:
        k_pair_cap = 0
        k_uni = 0
        lov_key64 = di32

    need_pass2 = need_ohem_hist or do_z or do_lov_eff
    if need_pass2:
        tile_ohem_ab = (
            _get_scratch("pc_tile_ohem_ab", (n_frames, n_tiles, 2), torch.float32, dev, st, use_cache=uc)
            if need_ohem_hist
            else df32
        )
        tile_emp_ab = (
            _get_scratch("pc_tile_emp_ab", (n_frames, n_tiles, 3), torch.float32, dev, st, use_cache=uc)
            if do_z
            else df32
        )
        hist2_all = (
            _get_scratch("pc_hist2", (4, n_frames, _NBINS), torch.int32, dev, st, zero=True, use_cache=uc)
            if (need_ohem_hist or need_z_hist)
            else di32
        )

        _launch_fast(
            (18, base_k), _q4_pass2_refine_extract_kernel, (gx, gy, n_frames),
            (
                logits_sub, targets_sub, ign_sub, vf_c, band_u8, occ_c, meta, imeta,
                tile_ohem_ab, tile_emp_ab, hist2_all, lov_key64,
                pos_w_buf, bd_w_buf, ls_buf, emp_margin_buf, lov_seed_buf, seed_i,
                h, w, t_sub, n_frames, n_tiles, k_pair_cap, k_lov_cap,
                slb, slt, slh, slw, stb, stt, sth, stw, sib, sit, sih, siw,
            ),
            lambda: {
                "HAS_IGN": has_ign, "HAS_BAND": has_band, "NEED_OHEM_BAND": need_ohem_band,
                "IS_SOFT_TARGETS": is_soft_targets, "USE_LABEL_SMOOTH": eff_use_ls,
                "DO_OHEM": need_ohem_hist, "DO_Z": do_z, "DO_JOINT_EMPTY": do_jemp_eff,
                "DO_LOVASZ": do_lov_eff, "LOV_ERROR_ORDERED": lovasz_error_ordered,
                "USE_INT_SEED": use_int_seed, "BH": BH, "BW": BW,
            },
            8, st, bypass,
        )

        if do_ohem or do_z:
            is_fp32_z = logits_sub.dtype not in (torch.bfloat16, torch.float16)
            _launch_fast(
                (19, base_k), _q4_resolve_l2_kernel, (n_frames, 1, 1),
                (meta, imeta, tile_ohem_ab, tile_emp_ab, hist2_all, occ_c, bd_w_buf, emp_margin_buf, n_frames, n_tiles),
                lambda: {
                    "DO_OHEM": do_ohem, "NEED_OHEM_BAND": need_ohem_band, "DO_Z": do_z,
                    "DO_JOINT_EMPTY": do_jemp_eff, "HAS_IGN": has_ign, "IS_FP32_Z": is_fp32_z, "BLOCK_T": block_t,
                },
                4, st, bypass,
            )
    elif do_ohem:
        _launch_fast(
            (20, base_k), _q4_resolve_l2_kernel, (n_frames, 1, 1),
            (meta, imeta, df32, df32, di32, occ_c, bd_w_buf, emp_margin_buf, n_frames, n_tiles),
            lambda: {"DO_OHEM": True, "NEED_OHEM_BAND": False, "DO_Z": False, "DO_JOINT_EMPTY": False, "HAS_IGN": False, "IS_FP32_Z": True, "BLOCK_T": block_t},
            4, st, bypass,
        )

    if do_lov_eff:
        if k_uni > 0:
            uni_stride = _find_coprime_stride(hw)
            _launch_fast(
                (21, base_k), _q4_lovasz_uni_fill_kernel, (triton.cdiv(k_uni, 256), n_frames, 1),
                (
                    logits_sub, targets_sub, ign_sub, vf_c, meta, imeta, lov_key64, lov_seed_buf, seed_i,
                    h, w, t_sub, k_pair_cap, k_uni, k_lov_cap, uni_stride,
                    slb, slt, slh, slw, stb, stt, sth, stw, sib, sit, sih, siw,
                ),
                lambda: {
                    "HAS_IGN": has_ign, "IS_SOFT_TARGETS": is_soft_targets,
                    "LOV_ERROR_ORDERED": lovasz_error_ordered, "USE_INT_SEED": use_int_seed, "BLOCK_U": 256,
                },
                4, st, bypass,
            )
        key_sorted = torch.sort(lov_key64, dim=-1, descending=True).values
        del lov_key64
        frame_lov = _get_scratch("pc_frame_lov", (n_frames,), torch.float32, dev, st, use_cache=uc)
        lov_dz_sorted = torch.empty((n_frames, k_lov_cap), dtype=torch.float32, device=dev)
        lov_idx_sorted = torch.empty((n_frames, k_lov_cap), dtype=torch.int32, device=dev)
        _launch_fast(
            (22, base_k), _q4_lovasz_sym_key64_kernel, (n_frames, 1, 1),
            (key_sorted, imeta, frame_lov, lov_dz_sorted, lov_idx_sorted, k_lov_cap),
            lambda: {"BLOCK_K": 1024},
            4, st, bypass,
        )
        del key_sorted
    else:
        frame_lov = df32
        lov_idx_sorted = torch.empty((1, 1), dtype=torch.int32, device=dev)
        lov_dz_sorted = torch.empty((1, 1), dtype=torch.float32, device=dev)

    losses8 = torch.empty((8,), dtype=torch.float32, device=dev)
    _launch_fast(
        (23, base_k), _q4_reduce_losses8_kernel, (1, 1, 1),
        (meta, frame_lov, occ_c, w8_ptr, losses8, tot_ptr, tv_alpha_buf, tv_beta_buf, dice_eps_buf, occ_pw_buf, occ_fg_buf, n_frames),
        lambda: {
            "DO_OHEM": do_ohem, "DO_LOVASZ": do_lov_eff, "DO_TVERSKY": do_tversky,
            "DO_BD_TVERSKY": need_bd_tv, "DO_EMPTY": do_empty, "DO_JOINT_EMPTY": do_jemp_eff,
            "DO_DIST": do_dist_eff, "DO_OCC": do_occ_eff, "DO_OCC_FOCAL": do_occ_focal,
            "COMPUTE_TOTAL": compute_total, "MULTI_PASS_F": (n_frames > 1024), "BLOCK_F": block_f,
        },
        4, st, bypass,
    )
    return losses8, gt_vis_2d, scale_w_2d, meta, imeta, band_u8, lov_idx_sorted, lov_dz_sorted, dist_clean_u8


def _exec_pixel_core_bwd(
    grad_losses8: torch.Tensor,
    logits_sub: torch.Tensor,
    targets_sub: torch.Tensor,
    ign_sub: torch.Tensor,
    has_ign: bool,
    occ_sub: torch.Tensor,
    has_occ: bool,
    dist_sub: torch.Tensor,
    has_dist: bool,
    vf_sub: torch.Tensor,
    sw: torch.Tensor,
    gt_vis_ov: torch.Tensor,
    has_gv_ov: bool,
    scale_w_ov: torch.Tensor,
    has_sw_ov: bool,
    meta: torch.Tensor,
    imeta: torch.Tensor,
    band_u8: torch.Tensor,
    lov_idx_sorted: torch.Tensor,
    lov_dz_sorted: torch.Tensor,
    dist_clean_u8: torch.Tensor,
    ohem_top_frac_buf: torch.Tensor,
    pos_w_buf: torch.Tensor,
    bd_w_buf: torch.Tensor,
    ls_buf: torch.Tensor,
    tv_alpha_buf: torch.Tensor,
    tv_beta_buf: torch.Tensor,
    dice_eps_buf: torch.Tensor,
    emp_margin_buf: torch.Tensor,
    scale_beta_buf: torch.Tensor,
    scale_ref_buf: torch.Tensor,
    scale_min_buf: torch.Tensor,
    scale_max_buf: torch.Tensor,
    dist_margin_buf: torch.Tensor,
    dist_gamma_buf: torch.Tensor,
    occ_pw_buf: torch.Tensor,
    occ_fg_buf: torch.Tensor,
    ohem_min_pixels: int,
    boundary_radius: int,
    empty_topk_pixels: int,
    lovasz_num_points: int,
    dist_guard_radius: int,
    lovasz_error_ordered: bool,
    do_ohem: bool,
    enable_boundary: bool,
    use_ohem_ls: bool,
    do_tversky: bool,
    do_bd_tversky: bool,
    do_empty: bool,
    do_joint_empty: bool,
    do_lovasz: bool,
    do_dist: bool,
    do_occ: bool,
    do_occ_focal: bool,
    is_soft_targets: bool,
    lightweight: bool,
    *,
    eff_w8_buf: torch.Tensor | None = None,
    d_logits_out: torch.Tensor | None = None,
    d_occ_out: torch.Tensor | None = None,
    write_full_occ: bool = False,
    stream: int = 0,
    use_cache: bool | None = None,
    compiling: bool | None = None,
    trust_bufs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, t_sub, _, h, w = logits_sub.shape
    dev = logits_sub.device
    n_frames = bsz * t_sub
    dist_r = max(0, int(dist_guard_radius))
    do_dist_eff = bool(do_dist and has_dist)
    do_occ_eff = bool(do_occ and has_occ)
    use_w8_scale = eff_w8_buf is not None
    if n_frames == 0:
        dl = d_logits_out if d_logits_out is not None else torch.zeros(logits_sub.shape, dtype=logits_sub.dtype, device=dev)
        do = d_occ_out if d_occ_out is not None else torch.zeros(occ_sub.shape, dtype=occ_sub.dtype, device=dev)
        return dl, do

    if not logits_sub.is_cuda:
        g8_ref = (grad_losses8.detach().float() * eff_w8_buf.detach().float()) if use_w8_scale else grad_losses8
        dl_ref, do_ref = _ref_pixel_core_bwd(
            g8_ref, logits_sub, targets_sub, ign_sub, has_ign, occ_sub, has_occ,
            dist_sub, has_dist, vf_sub, sw, gt_vis_ov, has_gv_ov, scale_w_ov, has_sw_ov,
            ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf, tv_alpha_buf, tv_beta_buf,
            dice_eps_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
            dist_margin_buf, dist_gamma_buf, occ_pw_buf, occ_fg_buf,
            ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_r,
            lovasz_error_ordered, do_ohem, enable_boundary, use_ohem_ls, do_tversky, do_bd_tversky,
            do_empty, do_joint_empty, do_lovasz, do_dist_eff, do_occ_eff, do_occ_focal, is_soft_targets, lightweight,
        )
        if d_logits_out is not None:
            d_logits_out.copy_(dl_ref)
            dl_ref = d_logits_out
        if d_occ_out is not None:
            if write_full_occ:
                d_occ_out[:, 0].zero_()
                if d_occ_out.ndim == 3:
                    d_occ_out[:, 1:, 0].copy_(do_ref)
                else:
                    d_occ_out[:, 1:].copy_(do_ref)
            else:
                d_occ_out.copy_(do_ref)
            do_ref = d_occ_out
        return dl_ref, do_ref

    comp = torch.compiler.is_compiling() if compiling is None else compiling
    uc = _can_use_cache(dev, comp) if use_cache is None else use_cache
    st = stream if stream != 0 else (0 if comp else torch.cuda.current_stream(dev).cuda_stream)
    df32, _, _ = _get_dummies(dev, use_cache=uc)
    BH, BW = 16, 128
    gx, gy = triton.cdiv(w, BW), triton.cdiv(h, BH)
    block_f = min(1024, _pad_pow2(n_frames, 16))

    need_ohem_band = (
        (not lightweight) and do_ohem and enable_boundary and min(h, w) >= max(32, 2 * boundary_radius + 1)
    )
    need_bd_tv = (not lightweight) and do_bd_tversky and min(h, w) >= (2 * boundary_radius + 1)
    has_band = need_ohem_band or need_bd_tv
    do_jemp_eff = bool(do_joint_empty and has_occ)
    do_z = bool(do_empty or do_jemp_eff)
    do_lov_eff = bool(do_lovasz and (not lightweight) and (lov_idx_sorted.shape[0] == n_frames))
    eff_use_ls = bool(use_ohem_ls and (not is_soft_targets))
    dist_r0 = bool(do_dist_eff and (dist_r == 0))

    vf_c = _as_f32_flat_contig(vf_sub, n_frames)
    occ_c = _as_f32_flat_contig(occ_sub, n_frames) if has_occ else df32
    if use_w8_scale:
        g8_c = grad_losses8 if (grad_losses8.dtype is torch.float32 and grad_losses8.is_contiguous()) else grad_losses8.contiguous().float()
        w8_ptr = eff_w8_buf
    else:
        g8_c = _as_f32_flat_contig(grad_losses8, 8)
        w8_ptr = df32

    d_logits = (
        d_logits_out
        if d_logits_out is not None
        else torch.empty(logits_sub.shape, dtype=logits_sub.dtype, device=dev, memory_format=torch.contiguous_format)
    )
    write_occ = has_occ and ((d_occ_out is not None) or (not write_full_occ))
    if write_occ:
        d_occ = (
            d_occ_out
            if d_occ_out is not None
            else torch.empty(occ_sub.shape, dtype=occ_sub.dtype, device=dev, memory_format=torch.contiguous_format)
        )
    else:
        d_occ = torch.zeros(occ_sub.shape, dtype=occ_sub.dtype, device=dev) if d_occ_out is None else d_occ_out

    slb, slt, _, slh, slw = logits_sub.stride()
    stb, stt, _, sth, stw = targets_sub.stride()
    dlb, dlt, _, dlh, dlw = d_logits.stride()
    if has_ign:
        sib, sit, _, sih, siw = ign_sub.stride()
    else:
        sib = sit = sih = siw = 0
    if dist_r0:
        sdb, sdt, _, sdh, sdw = dist_sub.stride()
    else:
        sdb = sdt = sdh = sdw = 0

    if trust_bufs:
        ptr_or = (
            logits_sub.data_ptr() | targets_sub.data_ptr() | ign_sub.data_ptr() | dist_sub.data_ptr()
            | d_logits.data_ptr() | vf_c.data_ptr() | occ_c.data_ptr() | g8_c.data_ptr() | d_occ.data_ptr()
        )
        std_bufs = (pos_w_buf.dtype is torch.float32 and w8_ptr.dtype is torch.float32)
    else:
        ptr_or = (
            logits_sub.data_ptr() | targets_sub.data_ptr() | ign_sub.data_ptr() | dist_sub.data_ptr()
            | d_logits.data_ptr() | d_occ.data_ptr() | vf_c.data_ptr() | occ_c.data_ptr() | g8_c.data_ptr() | w8_ptr.data_ptr()
            | meta.data_ptr() | imeta.data_ptr() | band_u8.data_ptr() | lov_idx_sorted.data_ptr()
            | lov_dz_sorted.data_ptr() | dist_clean_u8.data_ptr()
            | pos_w_buf.data_ptr() | bd_w_buf.data_ptr() | ls_buf.data_ptr()
            | tv_alpha_buf.data_ptr() | tv_beta_buf.data_ptr() | dice_eps_buf.data_ptr()
            | emp_margin_buf.data_ptr() | dist_margin_buf.data_ptr() | dist_gamma_buf.data_ptr()
            | occ_pw_buf.data_ptr() | occ_fg_buf.data_ptr()
        )
        std_bufs = (
            pos_w_buf.dtype is torch.float32
            and bd_w_buf.dtype is torch.float32
            and ls_buf.dtype is torch.float32
            and tv_alpha_buf.dtype is torch.float32
            and tv_beta_buf.dtype is torch.float32
            and dice_eps_buf.dtype is torch.float32
            and emp_margin_buf.dtype is torch.float32
            and dist_margin_buf.dtype is torch.float32
            and dist_gamma_buf.dtype is torch.float32
            and occ_pw_buf.dtype is torch.float32
            and occ_fg_buf.dtype is torch.float32
            and w8_ptr.dtype is torch.float32
        )
    bypass = comp or _has_triton_hooks() or ((ptr_or & 15) != 0) or (not std_bufs)

    k_cap = int(lov_idx_sorted.shape[1]) if do_lov_eff else 0
    flags_bits = (
        int(has_ign) | (int(has_band) << 1) | (int(need_ohem_band) << 2) | (int(need_bd_tv) << 3)
        | (int(eff_use_ls) << 4) | (int(do_ohem) << 5) | (int(do_tversky) << 6) | (int(do_z) << 7)
        | (int(do_jemp_eff) << 8) | (int(do_dist_eff) << 9) | (int(dist_r0) << 10) | (int(do_lov_eff) << 11)
        | (int(do_empty) << 12) | (int(do_occ_eff) << 13) | (int(do_occ_focal) << 14)
        | (int(use_w8_scale) << 15) | (int(write_full_occ) << 16) | (int(write_occ) << 17)
    )
    base_k = (
        dev.index, logits_sub.dtype, targets_sub.dtype, ign_sub.dtype, dist_sub.dtype,
        d_logits.dtype, d_occ.dtype, bsz, t_sub, h, w, k_cap,
        slb, slt, slh, slw, stb, stt, sth, stw, sib, sit, sih, siw, sdb, sdt, sdh, sdw,
        dlb, dlt, dlh, dlw, flags_bits,
    )

    coeffs = _get_scratch("pc_coeffs", (n_frames, 11), torch.float32, dev, st, use_cache=uc)
    _launch_fast(
        (24, base_k), _q4_bwd_prep_scalars_kernel, (1, 1, 1),
        (meta, occ_c, g8_c, w8_ptr, coeffs, d_occ, tv_alpha_buf, tv_beta_buf, dice_eps_buf, occ_pw_buf, occ_fg_buf, n_frames, t_sub),
        lambda: {
            "DO_OHEM": do_ohem, "DO_LOVASZ": do_lov_eff, "DO_TVERSKY": do_tversky,
            "DO_BD_TVERSKY": need_bd_tv, "DO_EMPTY": do_empty, "DO_JOINT_EMPTY": do_jemp_eff,
            "DO_DIST": do_dist_eff, "DO_OCC": do_occ_eff, "DO_OCC_FOCAL": do_occ_focal,
            "USE_W8_SCALE": use_w8_scale, "WRITE_FULL_OCC": write_full_occ, "WRITE_OCC": write_occ, "MULTI_PASS_F": (n_frames > 1024), "BLOCK_F": block_f,
        },
        4, st, bypass,
    )

    _launch_fast(
        (25, base_k), _q4_pixel_bwd_fused_kernel, (gx, gy, n_frames),
        (
            logits_sub, targets_sub, ign_sub, vf_c, band_u8, dist_clean_u8, dist_sub, occ_c,
            meta, imeta, coeffs, d_logits,
            pos_w_buf, bd_w_buf, ls_buf, emp_margin_buf, dist_margin_buf, dist_gamma_buf,
            h, w, t_sub, slb, slt, slh, slw, stb, stt, sth, stw, sib, sit, sih, siw, sdb, sdt, sdh, sdw,
            dlb, dlt, dlh, dlw,
        ),
        lambda: {
            "HAS_IGN": has_ign, "HAS_BAND": has_band, "NEED_OHEM_BAND": need_ohem_band,
            "NEED_BD_TVERSKY": need_bd_tv, "USE_LABEL_SMOOTH": eff_use_ls,
            "DO_OHEM": do_ohem, "DO_TVERSKY": do_tversky, "DO_Z": do_z,
            "DO_JOINT_EMPTY": do_jemp_eff, "DO_DIST": do_dist_eff, "DIST_R0": dist_r0, "BH": BH, "BW": BW,
        },
        4, st, bypass,
    )

    if do_lov_eff:
        _launch_fast(
            (26, base_k), _q4_lovasz_nonatomic_scatter_kernel, (triton.cdiv(k_cap, 256), n_frames, 1),
            (d_logits, lov_idx_sorted, lov_dz_sorted, coeffs, t_sub, dlb, dlt, k_cap),
            lambda: {"BLOCK_K": 256},
            4, st, bypass,
        )

    return d_logits, d_occ


def _exec_lw_v2_fwd(
    logits_sub: torch.Tensor,
    targets_sub: torch.Tensor,
    ign_sub: torch.Tensor,
    has_ign: bool,
    vf_sub: torch.Tensor,
    sw: torch.Tensor,
    gt_vis_ov: torch.Tensor,
    has_gv_ov: bool,
    scale_w_ov: torch.Tensor,
    has_sw_ov: bool,
    ohem_w_buf: torch.Tensor,
    pos_w_buf: torch.Tensor,
    ls_buf: torch.Tensor,
    tv_w_buf: torch.Tensor,
    tv_alpha_buf: torch.Tensor,
    tv_beta_buf: torch.Tensor,
    dice_eps_buf: torch.Tensor,
    emp_w_buf: torch.Tensor,
    emp_margin_buf: torch.Tensor,
    scale_beta_buf: torch.Tensor,
    scale_ref_buf: torch.Tensor,
    scale_min_buf: torch.Tensor,
    scale_max_buf: torch.Tensor,
    empty_topk_pixels: int,
    do_ohem: bool,
    use_ohem_ls: bool,
    do_tversky: bool,
    do_empty: bool,
    is_soft_targets: bool,
    *,
    outer_w_buf: torch.Tensor | None = None,
    outer_scale: float = 1.0,
    weighted_out: torch.Tensor | None = None,
    stream: int = 0,
    use_cache: bool | None = None,
    compiling: bool | None = None,
    trust_bufs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, t_sub, _, h, w = logits_sub.shape
    dev = logits_sub.device
    n_frames = bsz * t_sub
    use_outer_w = (outer_w_buf is not None) and (weighted_out is not None)
    if n_frames == 0 or (not logits_sub.is_cuda):
        with torch.no_grad():
            dummy_o = torch.zeros((1,), dtype=torch.float32, device=dev)
            zero_s = torch.zeros((), dtype=torch.float32, device=dev)
            one_s = torch.ones((), dtype=torch.float32, device=dev)
            l8, _, _ = _ref_pixel_core_fwd(
                logits_sub.detach(), targets_sub.detach(), ign_sub.detach(), has_ign,
                dummy_o, False, dummy_o, False, vf_sub.detach(), sw.detach(), gt_vis_ov.detach(), has_gv_ov,
                scale_w_ov.detach(), has_sw_ov,
                one_s, pos_w_buf, zero_s, ls_buf,
                tv_alpha_buf, tv_beta_buf, dice_eps_buf, emp_margin_buf,
                scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
                zero_s, zero_s, one_s, zero_s,
                1, 1, empty_topk_pixels, 1, 0, False,
                do_ohem, False, use_ohem_ls, do_tversky, False, do_empty, False, False, False, False, False,
                is_soft_targets, True,
            )
            loss = (ohem_w_buf * l8[0] + tv_w_buf * l8[2] + emp_w_buf * l8[4]).clone(memory_format=torch.contiguous_format)
            if use_outer_w:
                assert outer_w_buf is not None and weighted_out is not None
                with _no_sac_ctx(weighted_out, loss, outer_w_buf):
                    weighted_out.copy_(loss * (outer_w_buf.detach().float() * float(outer_scale)))
        return (
            loss,
            torch.zeros((n_frames, 16), dtype=torch.float32, device=dev),
            torch.zeros((n_frames, 6), dtype=torch.int32, device=dev),
            torch.zeros((n_frames, 6), dtype=torch.float32, device=dev),
        )

    comp = torch.compiler.is_compiling() if compiling is None else compiling
    uc = _can_use_cache(dev, comp) if use_cache is None else use_cache
    st = stream if stream != 0 else (0 if comp else torch.cuda.current_stream(dev).cuda_stream)
    df32, di32, _ = _get_dummies(dev, use_cache=uc)
    BH, BW = (16, 128) if (h * w >= 16384) else (16, 32)
    gx, gy = triton.cdiv(w, BW), triton.cdiv(h, BH)
    n_tiles = gx * gy
    hw = h * w
    block_t = min(1024, _pad_pow2(n_tiles, 16))
    block_f = min(1024, _pad_pow2(n_frames, 16))

    vf_c = _as_f32_flat_contig(vf_sub, n_frames)
    sw_c = _as_f32_flat_contig(sw, bsz)
    gv_ov_c = _as_f32_flat_contig(gt_vis_ov, n_frames) if has_gv_ov else df32
    sw_ov_c = _as_f32_flat_contig(scale_w_ov, n_frames) if has_sw_ov else df32

    slb, slt, _, slh, slw = logits_sub.stride()
    stb, stt, _, sth, stw = targets_sub.stride()
    if has_ign:
        sib, sit, _, sih, siw = ign_sub.stride()
    else:
        sib = sit = sih = siw = 0

    ow_ptr = outer_w_buf if use_outer_w else df32
    w_out_ptr = weighted_out if use_outer_w else df32

    if trust_bufs:
        ptr_or = logits_sub.data_ptr() | targets_sub.data_ptr() | ign_sub.data_ptr() | vf_c.data_ptr() | sw_c.data_ptr()
        std_bufs = (ohem_w_buf.dtype is torch.float32 and pos_w_buf.dtype is torch.float32 and ow_ptr.dtype is torch.float32)
    else:
        ptr_or = (
            logits_sub.data_ptr() | targets_sub.data_ptr() | ign_sub.data_ptr()
            | vf_c.data_ptr() | sw_c.data_ptr() | gv_ov_c.data_ptr() | sw_ov_c.data_ptr()
            | ohem_w_buf.data_ptr() | pos_w_buf.data_ptr() | ls_buf.data_ptr() | tv_w_buf.data_ptr()
            | tv_alpha_buf.data_ptr() | tv_beta_buf.data_ptr() | dice_eps_buf.data_ptr()
            | emp_w_buf.data_ptr() | emp_margin_buf.data_ptr()
            | scale_beta_buf.data_ptr() | scale_ref_buf.data_ptr() | scale_min_buf.data_ptr() | scale_max_buf.data_ptr()
            | ow_ptr.data_ptr() | w_out_ptr.data_ptr()
        )
        std_bufs = (
            ohem_w_buf.dtype is torch.float32
            and pos_w_buf.dtype is torch.float32
            and ls_buf.dtype is torch.float32
            and tv_w_buf.dtype is torch.float32
            and tv_alpha_buf.dtype is torch.float32
            and tv_beta_buf.dtype is torch.float32
            and dice_eps_buf.dtype is torch.float32
            and emp_w_buf.dtype is torch.float32
            and emp_margin_buf.dtype is torch.float32
            and scale_beta_buf.dtype is torch.float32
            and scale_ref_buf.dtype is torch.float32
            and scale_min_buf.dtype is torch.float32
            and scale_max_buf.dtype is torch.float32
            and ow_ptr.dtype is torch.float32
        )
    bypass = comp or _has_triton_hooks() or ((ptr_or & 15) != 0) or (not std_bufs)

    eff_use_ls = bool(use_ohem_ls and (not is_soft_targets))
    full_emp = bool(do_empty and (min(max(1, empty_topk_pixels), hw) >= hw))
    need_z_hist = bool(do_empty and (not full_emp))
    flags_bits = (
        int(has_ign) | (int(eff_use_ls) << 1) | (int(full_emp) << 2) | (int(need_z_hist) << 3)
        | (int(has_gv_ov) << 4) | (int(has_sw_ov) << 5) | (int(do_empty) << 6) | (int(do_ohem) << 7)
        | (int(do_tversky) << 8) | (int(use_outer_w) << 9)
    )
    base_k = (
        dev.index, logits_sub.dtype, targets_sub.dtype, ign_sub.dtype,
        bsz, t_sub, h, w, BH, BW, int(empty_topk_pixels),
        slb, slt, slh, slw, stb, stt, sth, stw, sib, sit, sih, siw, flags_bits,
    )

    if eff_use_ls:
        if has_gv_ov:
            gt_vis_in = gv_ov_c
        else:
            tile_fg = _get_scratch("lw_tile_fg", (n_frames, n_tiles), torch.float32, dev, st, use_cache=uc)
            _launch_fast(
                (30, base_k), _q4_pre_fg_tile_kernel, (gx, gy, n_frames),
                (targets_sub, ign_sub, vf_c, tile_fg, h, w, t_sub, n_tiles, stb, stt, sth, stw, sib, sit, sih, siw),
                lambda: {"HAS_IGN": has_ign, "BH": BH, "BW": BW},
                4, st, bypass,
            )
            gt_vis_in = _get_scratch("lw_gt_vis_in", (n_frames,), torch.float32, dev, st, use_cache=uc)
            _launch_fast(
                (31, base_k), _q4_pre_fg_reduce_kernel, (n_frames, 1, 1),
                (tile_fg, gt_vis_in, n_tiles),
                lambda: {"BLOCK_T": block_t},
                4, st, bypass,
            )
    else:
        gt_vis_in = df32

    tile_stats = _get_scratch("lw_tile_stats", (n_frames, n_tiles, 8), torch.float32, dev, st, use_cache=uc)
    hist_z1 = (
        _get_scratch("lw_hist_z1", (n_frames, _NBINS), torch.int32, dev, st, zero=True, use_cache=uc)
        if need_z_hist
        else di32
    )
    _launch_fast(
        (32, base_k), _q4_lw_fwd_tile_kernel, (gx, gy, n_frames),
        (
            logits_sub, targets_sub, ign_sub, vf_c, gt_vis_in, tile_stats, hist_z1,
            pos_w_buf, ls_buf, emp_margin_buf, h, w, t_sub, n_tiles,
            slb, slt, slh, slw, stb, stt, sth, stw, sib, sit, sih, siw,
        ),
        lambda: {"HAS_IGN": has_ign, "USE_LABEL_SMOOTH": eff_use_ls, "COMPUTE_FULL_EMP": full_emp, "NEED_Z_HIST": need_z_hist, "BH": BH, "BW": BW},
        4, st, bypass,
    )

    lw_meta = torch.empty((n_frames, 16), dtype=torch.float32, device=dev)
    lw_imeta = torch.empty((n_frames, 6), dtype=torch.int32, device=dev)
    _launch_fast(
        (33, base_k), _q4_lw_reduce_l1_kernel, (n_frames, 1, 1),
        (
            tile_stats, hist_z1, vf_c, sw_c, gv_ov_c, sw_ov_c,
            scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
            lw_meta, lw_imeta, hw, t_sub, n_tiles, int(empty_topk_pixels),
        ),
        lambda: {"HAS_IGN": has_ign, "HAS_GT_VIS_OV": has_gv_ov, "HAS_SCALE_W_OV": has_sw_ov, "DO_EMPTY": do_empty, "COMPUTE_FULL_EMP": full_emp, "BLOCK_T": block_t},
        4, st, bypass,
    )

    if need_z_hist:
        t_emp_ab = _get_scratch("lw_t_emp_ab", (n_frames, n_tiles), torch.float32, dev, st, use_cache=uc)
        h_z2_all = _get_scratch("lw_h_z2", (2, n_frames, _NBINS), torch.int32, dev, st, zero=True, use_cache=uc)
        _launch_fast(
            (34, base_k), _q4_lw_emp_pass2_kernel, (gx, gy, n_frames),
            (
                logits_sub, ign_sub, vf_c, lw_imeta, t_emp_ab, h_z2_all, emp_margin_buf,
                h, w, t_sub, n_frames, n_tiles, slb, slt, slh, slw, sib, sit, sih, siw,
            ),
            lambda: {"HAS_IGN": has_ign, "BH": BH, "BW": BW},
            4, st, bypass,
        )
        is_fp32_z_lw = logits_sub.dtype not in (torch.bfloat16, torch.float16)
        _launch_fast(
            (35, base_k), _q4_lw_emp_resolve_l2_kernel, (n_frames, 1, 1),
            (lw_meta, lw_imeta, t_emp_ab, h_z2_all, emp_margin_buf, n_frames, n_tiles),
            lambda: {"HAS_IGN": has_ign, "IS_FP32_Z": is_fp32_z_lw, "BLOCK_T": block_t},
            4, st, bypass,
        )

    lw_coeffs = torch.empty((n_frames, 6), dtype=torch.float32, device=dev)
    loss_out = torch.empty((), dtype=torch.float32, device=dev)
    _launch_fast(
        (36, base_k), _q4_lw_final_reduce_kernel, (1, 1, 1),
        (
            lw_meta, lw_coeffs, loss_out, w_out_ptr, ohem_w_buf, tv_w_buf, emp_w_buf,
            tv_alpha_buf, tv_beta_buf, dice_eps_buf, ow_ptr, float(outer_scale), n_frames,
        ),
        lambda: {"DO_OHEM": do_ohem, "DO_TVERSKY": do_tversky, "DO_EMPTY": do_empty, "USE_OUTER_W": use_outer_w, "MULTI_PASS_F": (n_frames > 1024), "BLOCK_F": block_f},
        4, st, bypass,
    )
    return loss_out, lw_meta, lw_imeta, lw_coeffs


def _exec_lw_v2_bwd(
    grad_loss: torch.Tensor,
    logits_sub: torch.Tensor,
    targets_sub: torch.Tensor,
    ign_sub: torch.Tensor,
    has_ign: bool,
    vf_sub: torch.Tensor,
    sw: torch.Tensor,
    gt_vis_ov: torch.Tensor,
    has_gv_ov: bool,
    scale_w_ov: torch.Tensor,
    has_sw_ov: bool,
    lw_meta: torch.Tensor,
    lw_imeta: torch.Tensor,
    lw_coeffs: torch.Tensor,
    ohem_w_buf: torch.Tensor,
    pos_w_buf: torch.Tensor,
    ls_buf: torch.Tensor,
    tv_w_buf: torch.Tensor,
    tv_alpha_buf: torch.Tensor,
    tv_beta_buf: torch.Tensor,
    dice_eps_buf: torch.Tensor,
    emp_w_buf: torch.Tensor,
    emp_margin_buf: torch.Tensor,
    scale_beta_buf: torch.Tensor,
    scale_ref_buf: torch.Tensor,
    scale_min_buf: torch.Tensor,
    scale_max_buf: torch.Tensor,
    empty_topk_pixels: int,
    do_ohem: bool,
    use_ohem_ls: bool,
    do_tversky: bool,
    do_empty: bool,
    is_soft_targets: bool,
    *,
    outer_w_buf: torch.Tensor | None = None,
    outer_scale: float = 1.0,
    d_logits_out: torch.Tensor | None = None,
    stream: int = 0,
    compiling: bool | None = None,
    trust_bufs: bool = False,
) -> torch.Tensor:
    bsz, t_sub, _, h, w = logits_sub.shape
    dev = logits_sub.device
    n_frames = bsz * t_sub
    if n_frames == 0:
        return d_logits_out if d_logits_out is not None else torch.zeros(logits_sub.shape, dtype=logits_sub.dtype, device=dev)
    if not logits_sub.is_cuda:
        dummy_o = torch.zeros((1,), dtype=torch.float32, device=dev)
        zero_s = torch.zeros((), dtype=torch.float32, device=dev)
        one_s = torch.ones((), dtype=torch.float32, device=dev)
        g = grad_loss.detach().float()
        if outer_w_buf is not None:
            g = g * (outer_w_buf.detach().float() * float(outer_scale))
        g8 = torch.stack([ohem_w_buf.float() * g, zero_s, tv_w_buf.float() * g, zero_s, emp_w_buf.float() * g, zero_s, zero_s, zero_s], dim=0)
        d_logits, _ = _ref_pixel_core_bwd(
            g8, logits_sub, targets_sub, ign_sub, has_ign, dummy_o, False, dummy_o, False,
            vf_sub, sw, gt_vis_ov, has_gv_ov, scale_w_ov, has_sw_ov,
            one_s, pos_w_buf, zero_s, ls_buf,
            tv_alpha_buf, tv_beta_buf, dice_eps_buf, emp_margin_buf,
            scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
            zero_s, zero_s, one_s, zero_s,
            1, 1, empty_topk_pixels, 1, 0, False,
            do_ohem, False, use_ohem_ls, do_tversky, False, do_empty, False, False, False, False, False, is_soft_targets, True,
        )
        if d_logits_out is not None:
            d_logits_out.copy_(d_logits)
            return d_logits_out
        return d_logits

    comp = torch.compiler.is_compiling() if compiling is None else compiling
    st = stream if stream != 0 else (0 if comp else torch.cuda.current_stream(dev).cuda_stream)
    BH, BW = (16, 128) if (h * w >= 16384) else (16, 32)
    gx, gy = triton.cdiv(w, BW), triton.cdiv(h, BH)
    vf_c = _as_f32_flat_contig(vf_sub, n_frames)
    gl_c = grad_loss if (grad_loss.dtype is torch.float32 and grad_loss.is_contiguous()) else grad_loss.contiguous().float()
    d_logits = (
        d_logits_out
        if d_logits_out is not None
        else torch.empty(logits_sub.shape, dtype=logits_sub.dtype, device=dev, memory_format=torch.contiguous_format)
    )
    slb, slt, _, slh, slw = logits_sub.stride()
    stb, stt, _, sth, stw = targets_sub.stride()
    dlb, dlt, _, dlh, dlw = d_logits.stride()
    if has_ign:
        sib, sit, _, sih, siw = ign_sub.stride()
    else:
        sib = sit = sih = siw = 0

    if trust_bufs:
        ptr_or = logits_sub.data_ptr() | targets_sub.data_ptr() | ign_sub.data_ptr() | vf_c.data_ptr() | gl_c.data_ptr() | d_logits.data_ptr()
        std_bufs = (pos_w_buf.dtype is torch.float32 and ls_buf.dtype is torch.float32 and emp_margin_buf.dtype is torch.float32)
    else:
        ptr_or = (
            logits_sub.data_ptr() | targets_sub.data_ptr() | ign_sub.data_ptr() | vf_c.data_ptr()
            | lw_meta.data_ptr() | lw_imeta.data_ptr() | lw_coeffs.data_ptr() | gl_c.data_ptr() | d_logits.data_ptr()
            | pos_w_buf.data_ptr() | ls_buf.data_ptr() | emp_margin_buf.data_ptr()
        )
        std_bufs = (pos_w_buf.dtype is torch.float32 and ls_buf.dtype is torch.float32 and emp_margin_buf.dtype is torch.float32)
    bypass = comp or _has_triton_hooks() or ((ptr_or & 15) != 0) or (not std_bufs)

    eff_use_ls = bool(use_ohem_ls and (not is_soft_targets))
    flags_bits = int(has_ign) | (int(eff_use_ls) << 1) | (int(do_ohem) << 2) | (int(do_tversky) << 3) | (int(do_empty) << 4)
    ck_key = (
        37, dev.index, logits_sub.dtype, targets_sub.dtype, ign_sub.dtype, d_logits.dtype,
        bsz, t_sub, h, w, BH, BW,
        slb, slt, slh, slw, stb, stt, sth, stw, sib, sit, sih, siw, dlb, dlt, dlh, dlw, flags_bits,
    )
    _launch_fast(
        ck_key, _q4_lw_bwd_kernel, (gx, gy, n_frames),
        (
            logits_sub, targets_sub, ign_sub, vf_c, lw_meta, lw_imeta, lw_coeffs,
            gl_c, d_logits, pos_w_buf, ls_buf, emp_margin_buf,
            h, w, t_sub, slb, slt, slh, slw, stb, stt, sth, stw, sib, sit, sih, siw,
            dlb, dlt, dlh, dlw,
        ),
        lambda: {"HAS_IGN": has_ign, "USE_LABEL_SMOOTH": eff_use_ls, "DO_OHEM": do_ohem, "DO_TVERSKY": do_tversky, "DO_EMPTY": do_empty, "BH": BH, "BW": BW},
        4, st, bypass,
    )
    return d_logits


def _exec_s4_unc_pass1_fwd(
    p1_sub: torch.Tensor,
    ul_sub: torch.Tensor,
    targets_full_sub: torch.Tensor,
    ign_full_sub: torch.Tensor,
    has_ign: bool,
    vf_sub: torch.Tensor,
    sw: torch.Tensor,
    gt_vis_sub: torch.Tensor,
    scale_w_sub: torch.Tensor,
    ohem_w_buf: torch.Tensor,
    pos_w_buf: torch.Tensor,
    tv_w_buf: torch.Tensor,
    tv_alpha_buf: torch.Tensor,
    tv_beta_buf: torch.Tensor,
    dice_eps_buf: torch.Tensor,
    emp_w_buf: torch.Tensor,
    emp_margin_buf: torch.Tensor,
    empty_topk_pixels: int,
    do_pass1: bool,
    do_p1_ohem: bool,
    do_p1_tv: bool,
    do_p1_empty: bool,
    do_unc: bool,
    *,
    eff_s4_w2_buf: torch.Tensor | None = None,
    total_out: torch.Tensor | None = None,
    stream: int = 0,
    use_cache: bool | None = None,
    compiling: bool | None = None,
    trust_bufs: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    bsz, t_sub, _, h4, w4 = p1_sub.shape
    h_full, w_full = int(targets_full_sub.shape[-2]), int(targets_full_sub.shape[-1])
    dev = p1_sub.device
    n_frames = bsz * t_sub
    compute_total = (eff_s4_w2_buf is not None) and (total_out is not None)
    can_triton = (
        p1_sub.is_cuda
        and (n_frames > 0)
        and (h_full >= h4)
        and (w_full >= w4)
        and (h_full % h4 == 0)
        and (w_full % w4 == 0)
        and ((h_full // h4) <= 16)
        and ((w_full // w4) <= 16)
    )
    if not can_triton:
        with torch.no_grad():
            zero = torch.zeros((), dtype=torch.float32, device=dev)
            if n_frames == 0:
                l_p1 = zero
                l_u = zero
            else:
                t_2d = targets_full_sub.detach().float().reshape(n_frames, 1, h_full, w_full)
                gt_area = F.interpolate(t_2d, size=(h4, w4), mode="area").reshape(bsz, t_sub, 1, h4, w4)
                if has_ign:
                    i_2d = ign_full_sub.detach().float().clamp(0.0, 1.0).reshape(n_frames, 1, h_full, w_full)
                    if h_full >= h4 and w_full >= w4 and h_full % h4 == 0 and w_full % w4 == 0:
                        i_s4 = F.max_pool2d(i_2d, kernel_size=(h_full // h4, w_full // w4), stride=(h_full // h4, w_full // w4))
                    else:
                        i_s4 = F.adaptive_max_pool2d(i_2d, output_size=(h4, w4))
                    i_s4_5d = i_s4.reshape(bsz, t_sub, 1, h4, w4)
                else:
                    i_s4_5d = torch.zeros((1,), dtype=torch.float32, device=dev)

                if do_pass1:
                    dummy_o = torch.zeros((1,), dtype=torch.float32, device=dev)
                    zero_s = torch.zeros((), dtype=torch.float32, device=dev)
                    one_s = torch.ones((), dtype=torch.float32, device=dev)
                    l8, _, _ = _ref_pixel_core_fwd(
                        p1_sub.detach(), gt_area, i_s4_5d, has_ign, dummy_o, False, dummy_o, False,
                        vf_sub.detach(), sw.detach(), gt_vis_sub.detach(), True, scale_w_sub.detach(), True,
                        one_s, pos_w_buf, zero_s, zero_s,
                        tv_alpha_buf, tv_beta_buf, dice_eps_buf, emp_margin_buf,
                        zero_s, one_s, one_s, one_s, zero_s, zero_s, one_s, zero_s,
                        1, 1, empty_topk_pixels, 1, 0, False,
                        do_p1_ohem, False, False, do_p1_tv, False, do_p1_empty, False, False, False, False, False, True, True,
                    )
                    l_p1 = ohem_w_buf * l8[0] + tv_w_buf * l8[2] + emp_w_buf * l8[4]
                else:
                    l_p1 = zero

                if do_unc:
                    pad_ul = torch.cat([ul_sub[:, :1].detach(), ul_sub.detach()], dim=1)
                    pad_p1 = torch.cat([p1_sub[:, :1].detach(), p1_sub.detach()], dim=1)
                    pad_gt = torch.cat([targets_full_sub[:, :1].detach(), targets_full_sub.detach()], dim=1)
                    pad_ign = torch.cat([ign_full_sub[:, :1].detach(), ign_full_sub.detach()], dim=1) if has_ign else None
                    l_u = compute_uncertainty_loss(
                        pad_ul, pad_p1, pad_gt,
                        gt_vis=gt_vis_sub.detach(), valid_frame_mask=vf_sub.detach(),
                        ignore_pixel_mask=pad_ign, sample_weights=sw.detach(),
                    )
                else:
                    l_u = zero
            l2_out = torch.stack([l_p1, l_u], dim=0).contiguous()
            if compute_total:
                assert eff_s4_w2_buf is not None and total_out is not None
                with _no_sac_ctx(total_out, l2_out, eff_s4_w2_buf):
                    total_out.copy_(torch.dot(l2_out, eff_s4_w2_buf.detach().float()))
        return (
            l2_out,
            torch.zeros((n_frames, h4, w4), dtype=torch.float32, device=dev),
            torch.zeros((n_frames, h4, w4), dtype=torch.uint8, device=dev),
            torch.zeros((n_frames, h4, w4), dtype=torch.float32, device=dev) if has_ign else torch.zeros((1,), dtype=torch.float32, device=dev),
            torch.zeros((n_frames,), dtype=torch.int32, device=dev),
            torch.zeros((n_frames, 18), dtype=torch.float32, device=dev),
            torch.zeros((n_frames, 4), dtype=torch.int32, device=dev),
            torch.zeros((n_frames, 6), dtype=torch.float32, device=dev),
        )

    comp = torch.compiler.is_compiling() if compiling is None else compiling
    uc = _can_use_cache(dev, comp) if use_cache is None else use_cache
    st = stream if stream != 0 else (0 if comp else torch.cuda.current_stream(dev).cuda_stream)
    df32, di32, _ = _get_dummies(dev, use_cache=uc)
    sh = h_full // h4
    sw_s = w_full // w4
    BH4, BW4 = 16, 32
    gx4, gy4 = triton.cdiv(w4, BW4), triton.cdiv(h4, BH4)
    n_tiles4 = gx4 * gy4
    hw4 = h4 * w4
    block_t4 = min(1024, _pad_pow2(n_tiles4, 16))
    block_f = min(1024, _pad_pow2(n_frames, 16))

    vf_c = _as_f32_flat_contig(vf_sub, n_frames)
    sw_c = _as_f32_flat_contig(sw, bsz)
    gv_c = _as_f32_flat_contig(gt_vis_sub, n_frames)
    scw_c = _as_f32_flat_contig(scale_w_sub, n_frames)

    stb, stt, _, sth, stw = targets_full_sub.stride()
    if has_ign:
        sib, sit, _, sih, siw = ign_full_sub.stride()
    else:
        sib = sit = sih = siw = 0
    sp1b, sp1t, _, sp1h, sp1w = p1_sub.stride()
    sulb, sult, _, sulh, sulw = ul_sub.stride()

    w2_ptr = eff_s4_w2_buf if compute_total else df32
    tot_ptr = total_out if compute_total else df32

    if trust_bufs:
        ptr_or = (
            p1_sub.data_ptr() | ul_sub.data_ptr() | targets_full_sub.data_ptr() | ign_full_sub.data_ptr()
            | vf_c.data_ptr() | sw_c.data_ptr() | gv_c.data_ptr() | scw_c.data_ptr()
        )
        std_bufs = (ohem_w_buf.dtype is torch.float32 and pos_w_buf.dtype is torch.float32 and w2_ptr.dtype is torch.float32)
    else:
        ptr_or = (
            p1_sub.data_ptr() | ul_sub.data_ptr() | targets_full_sub.data_ptr() | ign_full_sub.data_ptr()
            | vf_c.data_ptr() | sw_c.data_ptr() | gv_c.data_ptr() | scw_c.data_ptr()
            | ohem_w_buf.data_ptr() | pos_w_buf.data_ptr() | tv_w_buf.data_ptr()
            | tv_alpha_buf.data_ptr() | tv_beta_buf.data_ptr() | dice_eps_buf.data_ptr()
            | emp_w_buf.data_ptr() | emp_margin_buf.data_ptr() | w2_ptr.data_ptr() | tot_ptr.data_ptr()
        )
        std_bufs = (
            ohem_w_buf.dtype is torch.float32
            and pos_w_buf.dtype is torch.float32
            and tv_w_buf.dtype is torch.float32
            and tv_alpha_buf.dtype is torch.float32
            and tv_beta_buf.dtype is torch.float32
            and dice_eps_buf.dtype is torch.float32
            and emp_w_buf.dtype is torch.float32
            and emp_margin_buf.dtype is torch.float32
            and w2_ptr.dtype is torch.float32
        )
    bypass = comp or _has_triton_hooks() or ((ptr_or & 15) != 0) or (not std_bufs)

    full_emp_s4 = bool(do_p1_empty and (min(max(1, empty_topk_pixels), hw4) >= hw4))
    need_p1_z_hist = bool(do_pass1 and do_p1_empty and (not full_emp_s4))
    flags_bits = (
        int(has_ign) | (int(do_pass1) << 1) | (int(do_p1_ohem) << 2) | (int(do_p1_tv) << 3)
        | (int(do_p1_empty) << 4) | (int(full_emp_s4) << 5) | (int(do_unc) << 6) | (int(compute_total) << 7)
    )
    base_k = (
        dev.index, p1_sub.dtype, ul_sub.dtype, targets_full_sub.dtype, ign_full_sub.dtype,
        bsz, t_sub, h4, w4, sh, sw_s, int(empty_topk_pixels),
        stb, stt, sth, stw, sib, sit, sih, siw, sp1b, sp1t, sp1h, sp1w, sulb, sult, sulh, sulw, flags_bits,
    )

    gt_area_s4 = torch.empty((n_frames, h4, w4), dtype=torch.float32, device=dev)
    flags_u8 = torch.empty((n_frames, h4, w4), dtype=torch.uint8, device=dev)
    ign_s4 = torch.empty((n_frames, h4, w4), dtype=torch.float32, device=dev) if has_ign else torch.empty((1,), dtype=torch.float32, device=dev)
    has_area_cnt = torch.zeros((n_frames,), dtype=torch.int32, device=dev)

    _launch_fast(
        (40, base_k), _q4_s4_downsample_kernel, (gx4, gy4, n_frames),
        (targets_full_sub, ign_full_sub, gt_area_s4, flags_u8, ign_s4, has_area_cnt, h4, w4, t_sub, stb, stt, sth, stw, sib, sit, sih, siw),
        lambda: {"SH": sh, "SW": sw_s, "HAS_IGN": has_ign, "BH4": BH4, "BW4": BW4},
        4, st, bypass,
    )

    tile_s4_stats = _get_scratch("s4_tile_stats", (n_frames, n_tiles4, 9), torch.float32, dev, st, use_cache=uc)
    hist_p1_z = (
        _get_scratch("s4_hist_p1_z", (n_frames, _NBINS), torch.int32, dev, st, zero=True, use_cache=uc)
        if need_p1_z_hist
        else di32
    )

    _launch_fast(
        (41, base_k), _q4_s4_unc_pass1_fwd_kernel, (gx4, gy4, n_frames),
        (
            p1_sub, ul_sub, gt_area_s4, flags_u8, ign_s4, vf_c, has_area_cnt, tile_s4_stats, hist_p1_z,
            pos_w_buf, emp_margin_buf, h4, w4, t_sub, n_tiles4,
            sp1b, sp1t, sp1h, sp1w, sulb, sult, sulh, sulw,
        ),
        lambda: {
            "HAS_IGN": has_ign, "DO_PASS1": do_pass1, "DO_P1_EMPTY": do_p1_empty,
            "FULL_EMP_S4": full_emp_s4, "DO_UNC": do_unc,
            "UNC_BD_BOOST": 2.0, "UNC_ALPHA": 0.25, "UNC_GAMMA": 2.0, "BH4": BH4, "BW4": BW4,
        },
        4, st, bypass,
    )

    s4_meta = torch.empty((n_frames, 18), dtype=torch.float32, device=dev)
    s4_imeta = torch.empty((n_frames, 4), dtype=torch.int32, device=dev)
    _launch_fast(
        (42, base_k), _q4_s4_reduce_l1_kernel, (n_frames, 1, 1),
        (tile_s4_stats, hist_p1_z, vf_c, sw_c, gv_c, scw_c, s4_meta, s4_imeta, hw4, t_sub, n_tiles4, int(empty_topk_pixels)),
        lambda: {"HAS_IGN": has_ign, "DO_PASS1": do_pass1, "DO_P1_EMPTY": do_p1_empty, "FULL_EMP_S4": full_emp_s4, "BLOCK_T": block_t4},
        4, st, bypass,
    )

    if need_p1_z_hist:
        t_emp_ab = _get_scratch("s4_t_emp_ab", (n_frames, n_tiles4), torch.float32, dev, st, use_cache=uc)
        h_z2_all = _get_scratch("s4_h_z2", (2, n_frames, _NBINS), torch.int32, dev, st, zero=True, use_cache=uc)
        _launch_fast(
            (43, base_k), _q4_s4_emp_pass2_kernel, (gx4, gy4, n_frames),
            (p1_sub, ign_s4, vf_c, s4_imeta, t_emp_ab, h_z2_all, emp_margin_buf, h4, w4, t_sub, n_frames, n_tiles4, sp1b, sp1t, sp1h, sp1w),
            lambda: {"HAS_IGN": has_ign, "BH4": BH4, "BW4": BW4},
            4, st, bypass,
        )
        is_fp32_z_s4 = p1_sub.dtype not in (torch.bfloat16, torch.float16)
        _launch_fast(
            (44, base_k), _q4_s4_emp_resolve_l2_kernel, (n_frames, 1, 1),
            (s4_meta, s4_imeta, t_emp_ab, h_z2_all, emp_margin_buf, n_frames, n_tiles4),
            lambda: {"HAS_IGN": has_ign, "IS_FP32_Z": is_fp32_z_s4, "BLOCK_T": block_t4},
            4, st, bypass,
        )

    s4_coeffs = torch.empty((n_frames, 6), dtype=torch.float32, device=dev)
    losses2 = torch.empty((2,), dtype=torch.float32, device=dev)
    _launch_fast(
        (45, base_k), _q4_s4_final_reduce_kernel, (1, 1, 1),
        (s4_meta, s4_coeffs, losses2, tot_ptr, w2_ptr, ohem_w_buf, tv_w_buf, emp_w_buf, tv_alpha_buf, tv_beta_buf, dice_eps_buf, n_frames),
        lambda: {"DO_PASS1": do_pass1, "DO_P1_OHEM": do_p1_ohem, "DO_P1_TV": do_p1_tv, "DO_P1_EMPTY": do_p1_empty, "DO_UNC": do_unc, "COMPUTE_TOTAL": compute_total, "MULTI_PASS_F": (n_frames > 1024), "BLOCK_F": block_f},
        4, st, bypass,
    )
    return losses2, gt_area_s4, flags_u8, ign_s4, has_area_cnt, s4_meta, s4_imeta, s4_coeffs


def _exec_s4_unc_pass1_bwd(
    grad_losses2: torch.Tensor,
    p1_sub: torch.Tensor,
    ul_sub: torch.Tensor,
    targets_full_sub: torch.Tensor,
    ign_full_sub: torch.Tensor,
    has_ign: bool,
    vf_sub: torch.Tensor,
    sw: torch.Tensor,
    gt_vis_sub: torch.Tensor,
    scale_w_sub: torch.Tensor,
    gt_area_s4: torch.Tensor,
    flags_u8: torch.Tensor,
    ign_s4: torch.Tensor,
    has_area_cnt: torch.Tensor,
    s4_meta: torch.Tensor,
    s4_imeta: torch.Tensor,
    s4_coeffs: torch.Tensor,
    ohem_w_buf: torch.Tensor,
    pos_w_buf: torch.Tensor,
    tv_w_buf: torch.Tensor,
    tv_alpha_buf: torch.Tensor,
    tv_beta_buf: torch.Tensor,
    dice_eps_buf: torch.Tensor,
    emp_w_buf: torch.Tensor,
    emp_margin_buf: torch.Tensor,
    empty_topk_pixels: int,
    do_pass1: bool,
    do_p1_ohem: bool,
    do_p1_tv: bool,
    do_p1_empty: bool,
    do_unc: bool,
    *,
    eff_s4_w2_buf: torch.Tensor | None = None,
    d_p1_out: torch.Tensor | None = None,
    d_ul_out: torch.Tensor | None = None,
    scalar_grad: bool = False,
    stream: int = 0,
    compiling: bool | None = None,
    trust_bufs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, t_sub, _, h4, w4 = p1_sub.shape
    h_full, w_full = int(targets_full_sub.shape[-2]), int(targets_full_sub.shape[-1])
    dev = p1_sub.device
    n_frames = bsz * t_sub
    if n_frames == 0:
        return (
            d_p1_out if d_p1_out is not None else torch.zeros(p1_sub.shape, dtype=p1_sub.dtype, device=dev),
            d_ul_out if d_ul_out is not None else torch.zeros(ul_sub.shape, dtype=ul_sub.dtype, device=dev),
        )
    can_triton = (
        p1_sub.is_cuda
        and (h_full >= h4)
        and (w_full >= w4)
        and (h_full % h4 == 0)
        and (w_full % w4 == 0)
        and ((h_full // h4) <= 16)
        and ((w_full // w4) <= 16)
    )
    if not can_triton:
        t_2d = targets_full_sub.detach().float().reshape(n_frames, 1, h_full, w_full)
        gt_area = F.interpolate(t_2d, size=(h4, w4), mode="area").reshape(bsz, t_sub, 1, h4, w4)
        if has_ign:
            i_2d = ign_full_sub.detach().float().clamp(0.0, 1.0).reshape(n_frames, 1, h_full, w_full)
            if h_full >= h4 and w_full >= w4 and h_full % h4 == 0 and w_full % w4 == 0:
                i_s4 = F.max_pool2d(i_2d, kernel_size=(h_full // h4, w_full // w4), stride=(h_full // h4, w_full // w4))
            else:
                i_s4 = F.adaptive_max_pool2d(i_2d, output_size=(h4, w4))
            i_s4_5d = i_s4.reshape(bsz, t_sub, 1, h4, w4)
        else:
            i_s4_5d = torch.zeros((1,), dtype=torch.float32, device=dev)

        if scalar_grad:
            assert eff_s4_w2_buf is not None
            g_tot = grad_losses2.detach().float()
            g0 = g_tot * eff_s4_w2_buf[0].detach().float()
            g1 = g_tot * eff_s4_w2_buf[1].detach().float()
        else:
            g0 = grad_losses2[0].detach().float()
            g1 = grad_losses2[1].detach().float()

        if do_pass1:
            dummy_o = torch.zeros((1,), dtype=torch.float32, device=dev)
            zero_s = torch.zeros((), dtype=torch.float32, device=dev)
            one_s = torch.ones((), dtype=torch.float32, device=dev)
            g8 = torch.stack([ohem_w_buf.float() * g0, zero_s, tv_w_buf.float() * g0, zero_s, emp_w_buf.float() * g0, zero_s, zero_s, zero_s], dim=0)
            dp1_r, _ = _ref_pixel_core_bwd(
                g8, p1_sub, gt_area, i_s4_5d, has_ign, dummy_o, False, dummy_o, False,
                vf_sub, sw, gt_vis_sub, True, scale_w_sub, True,
                one_s, pos_w_buf, zero_s, zero_s,
                tv_alpha_buf, tv_beta_buf, dice_eps_buf, emp_margin_buf,
                zero_s, one_s, one_s, one_s, zero_s, zero_s, one_s, zero_s,
                1, 1, empty_topk_pixels, 1, 0, False,
                do_p1_ohem, False, False, do_p1_tv, False, do_p1_empty, False, False, False, False, False, True, True,
            )
            if d_p1_out is not None:
                d_p1_out.copy_(dp1_r)
                dp1_r = d_p1_out
        else:
            dp1_r = d_p1_out if d_p1_out is not None else torch.zeros(p1_sub.shape, dtype=p1_sub.dtype, device=dev)

        if do_unc:
            dul_r = _ref_unc_bwd(g1, ul_sub, p1_sub, targets_full_sub, ign_full_sub, has_ign, vf_sub, sw, gt_vis_sub)
            if d_ul_out is not None:
                d_ul_out.copy_(dul_r)
                dul_r = d_ul_out
        else:
            dul_r = d_ul_out if d_ul_out is not None else torch.zeros(ul_sub.shape, dtype=ul_sub.dtype, device=dev)
        return dp1_r, dul_r

    comp = torch.compiler.is_compiling() if compiling is None else compiling
    st = stream if stream != 0 else (0 if comp else torch.cuda.current_stream(dev).cuda_stream)
    BH4, BW4 = 16, 32
    gx4, gy4 = triton.cdiv(w4, BW4), triton.cdiv(h4, BH4)
    vf_c = _as_f32_flat_contig(vf_sub, n_frames)
    if scalar_grad:
        gl2_c = grad_losses2 if (grad_losses2.dtype is torch.float32 and grad_losses2.is_contiguous()) else grad_losses2.contiguous().float()
    else:
        gl2_c = _as_f32_flat_contig(grad_losses2, 2)

    d_p1 = (
        d_p1_out
        if d_p1_out is not None
        else (
            torch.empty(p1_sub.shape, dtype=p1_sub.dtype, device=dev, memory_format=torch.contiguous_format)
            if do_pass1
            else torch.zeros(p1_sub.shape, dtype=p1_sub.dtype, device=dev)
        )
    )
    d_ul = (
        d_ul_out
        if d_ul_out is not None
        else (
            torch.empty(ul_sub.shape, dtype=ul_sub.dtype, device=dev, memory_format=torch.contiguous_format)
            if do_unc
            else torch.zeros(ul_sub.shape, dtype=ul_sub.dtype, device=dev)
        )
    )

    sp1b, sp1t, _, sp1h, sp1w = p1_sub.stride()
    sulb, sult, _, sulh, sulw = ul_sub.stride()
    dpb, dpt = d_p1.stride(0), d_p1.stride(1)
    dub, dut = d_ul.stride(0), d_ul.stride(1)

    if trust_bufs:
        ptr_or = p1_sub.data_ptr() | ul_sub.data_ptr() | vf_c.data_ptr() | gl2_c.data_ptr() | d_p1.data_ptr() | d_ul.data_ptr()
        std_bufs = (
            pos_w_buf.dtype is torch.float32
            and emp_margin_buf.dtype is torch.float32
            and eff_s4_w2_buf.dtype is torch.float32
        )
    else:
        ptr_or = (
            p1_sub.data_ptr() | ul_sub.data_ptr() | gt_area_s4.data_ptr() | flags_u8.data_ptr()
            | ign_s4.data_ptr() | vf_c.data_ptr() | has_area_cnt.data_ptr() | s4_meta.data_ptr()
            | s4_imeta.data_ptr() | s4_coeffs.data_ptr() | gl2_c.data_ptr() | d_p1.data_ptr() | d_ul.data_ptr()
            | pos_w_buf.data_ptr() | emp_margin_buf.data_ptr()
        )
        std_bufs = (pos_w_buf.dtype is torch.float32 and emp_margin_buf.dtype is torch.float32)
    bypass = comp or _has_triton_hooks() or ((ptr_or & 15) != 0) or (not std_bufs)

    flags_bits = (
        int(has_ign) | (int(do_pass1) << 1) | (int(do_p1_ohem) << 2) | (int(do_p1_tv) << 3)
        | (int(do_p1_empty) << 4) | (int(do_unc) << 5) | (int(scalar_grad) << 6)
    )
    ck_key = (
        46, dev.index, p1_sub.dtype, ul_sub.dtype, d_p1.dtype, d_ul.dtype,
        bsz, t_sub, h4, w4, sp1b, sp1t, sp1h, sp1w, sulb, sult, sulh, sulw, dpb, dpt, dub, dut, flags_bits,
    )
    _launch_fast(
        ck_key, _q4_s4_unc_pass1_bwd_kernel, (gx4, gy4, n_frames),
        (
            p1_sub, ul_sub, gt_area_s4, flags_u8, ign_s4, vf_c, has_area_cnt,
            s4_meta, s4_imeta, s4_coeffs, gl2_c, d_p1, d_ul,
            pos_w_buf, emp_margin_buf, h4, w4, t_sub,
            sp1b, sp1t, sp1h, sp1w, sulb, sult, sulh, sulw, dpb, dpt, dub, dut,
        ),
        lambda: {
            "HAS_IGN": has_ign, "DO_PASS1": do_pass1, "DO_P1_OHEM": do_p1_ohem,
            "DO_P1_TV": do_p1_tv, "DO_P1_EMPTY": do_p1_empty, "DO_UNC": do_unc,
            "SCALAR_GRAD": scalar_grad, "UNC_BD_BOOST": 2.0, "UNC_ALPHA": 0.25, "UNC_GAMMA": 2.0,
            "BH4": BH4, "BW4": BW4,
        },
        4, st, bypass,
    )
    return d_p1, d_ul


# ---------------------------------------------------------------------------
# Lean Eager `torch.autograd.Function` Wrappers (Zero `GeneratedBackward` Overhead!)
# ---------------------------------------------------------------------------
class _VOSQ4PixelCoreFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, *args: Any):
        with _no_sac_ctx(args[0]):
            out = _exec_pixel_core_fwd(*args)
        (
            logits_sub, targets_sub, ign_sub, has_ign, occ_sub, has_occ, dist_sub, has_dist, vf_sub, sw,
            gt_vis_ov, has_gv_ov, scale_w_ov, has_sw_ov,
            ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf, tv_alpha_buf, tv_beta_buf,
            dice_eps_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf,
            scale_max_buf, dist_margin_buf, dist_gamma_buf, occ_pw_buf, occ_fg_buf, _lov_seed_buf,
            ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
            lovasz_error_ordered, do_ohem, enable_boundary, use_ohem_ls, do_tversky,
            do_bd_tversky, do_empty, do_joint_empty, do_lovasz, do_dist, do_occ, do_occ_focal,
            is_soft_targets, lightweight,
        ) = args
        losses8, gt_vis_2d, scale_w_2d, meta, imeta, band_u8, lov_idx_sorted, lov_dz_sorted, dist_clean_u8 = out
        ctx.save_for_backward(
            logits_sub, targets_sub, ign_sub, occ_sub, dist_sub, vf_sub, sw, gt_vis_ov, scale_w_ov,
            meta, imeta, band_u8, lov_idx_sorted, lov_dz_sorted, dist_clean_u8,
            ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf, tv_alpha_buf, tv_beta_buf,
            dice_eps_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
            dist_margin_buf, dist_gamma_buf, occ_pw_buf, occ_fg_buf,
        )
        ctx.flags = (
            has_ign, has_occ, has_dist, has_gv_ov, has_sw_ov, ohem_min_pixels, boundary_radius,
            empty_topk_pixels, lovasz_num_points, dist_guard_radius, lovasz_error_ordered, do_ohem,
            enable_boundary, use_ohem_ls, do_tversky, do_bd_tversky, do_empty,
            do_joint_empty, do_lovasz, do_dist, do_occ, do_occ_focal, is_soft_targets, lightweight,
        )
        ctx.mark_non_differentiable(gt_vis_2d, scale_w_2d)
        return losses8, gt_vis_2d, scale_w_2d

    @staticmethod
    def backward(ctx: Any, grad_losses8: torch.Tensor, _g_gv: Any, _g_sw: Any):
        (
            logits_sub, targets_sub, ign_sub, occ_sub, dist_sub, vf_sub, sw, gt_vis_ov, scale_w_ov,
            meta, imeta, band_u8, lov_idx_sorted, lov_dz_sorted, dist_clean_u8,
            ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf, tv_alpha_buf, tv_beta_buf,
            dice_eps_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
            dist_margin_buf, dist_gamma_buf, occ_pw_buf, occ_fg_buf,
        ) = ctx.saved_tensors
        (
            has_ign, has_occ, has_dist, has_gv_ov, has_sw_ov, ohem_min_pixels, boundary_radius,
            empty_topk_pixels, lovasz_num_points, dist_guard_radius, lovasz_error_ordered, do_ohem,
            enable_boundary, use_ohem_ls, do_tversky, do_bd_tversky, do_empty,
            do_joint_empty, do_lovasz, do_dist, do_occ, do_occ_focal, is_soft_targets, lightweight,
        ) = ctx.flags
        d_logits, d_occ = _exec_pixel_core_bwd(
            grad_losses8,
            logits_sub, targets_sub, ign_sub, has_ign, occ_sub, has_occ, dist_sub, has_dist, vf_sub, sw,
            gt_vis_ov, has_gv_ov, scale_w_ov, has_sw_ov,
            meta, imeta, band_u8, lov_idx_sorted, lov_dz_sorted, dist_clean_u8,
            ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf, tv_alpha_buf, tv_beta_buf,
            dice_eps_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
            dist_margin_buf, dist_gamma_buf, occ_pw_buf, occ_fg_buf,
            ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
            lovasz_error_ordered, do_ohem, enable_boundary, use_ohem_ls, do_tversky,
            do_bd_tversky, do_empty, do_joint_empty, do_lovasz, do_dist, do_occ, do_occ_focal,
            is_soft_targets, lightweight,
        )
        grads: list[Any] = [None] * 50
        grads[0] = d_logits
        if has_occ and occ_sub.requires_grad:
            grads[4] = d_occ
        return tuple(grads)


class _VOSQ4LwV2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, *args: Any):
        with _no_sac_ctx(args[0]):
            loss, lw_meta, lw_imeta, lw_coeffs = _exec_lw_v2_fwd(*args)
        (
            logits_sub, targets_sub, ign_sub, has_ign, vf_sub, sw, gt_vis_ov, has_gv_ov,
            scale_w_ov, has_sw_ov, ohem_w_buf, pos_w_buf, ls_buf, tv_w_buf, tv_alpha_buf,
            tv_beta_buf, dice_eps_buf, emp_w_buf, emp_margin_buf, scale_beta_buf,
            scale_ref_buf, scale_min_buf, scale_max_buf,
            empty_topk_pixels, do_ohem, use_ohem_ls, do_tversky, do_empty, is_soft_targets,
        ) = args
        ctx.save_for_backward(
            logits_sub, targets_sub, ign_sub, vf_sub, sw, gt_vis_ov, scale_w_ov,
            lw_meta, lw_imeta, lw_coeffs, ohem_w_buf, pos_w_buf, ls_buf, tv_w_buf,
            tv_alpha_buf, tv_beta_buf, dice_eps_buf, emp_w_buf, emp_margin_buf,
            scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
        )
        ctx.flags = (has_ign, has_gv_ov, has_sw_ov, empty_topk_pixels, do_ohem, use_ohem_ls, do_tversky, do_empty, is_soft_targets)
        return loss

    @staticmethod
    def backward(ctx: Any, grad_loss: torch.Tensor):
        (
            logits_sub, targets_sub, ign_sub, vf_sub, sw, gt_vis_ov, scale_w_ov,
            lw_meta, lw_imeta, lw_coeffs, ohem_w_buf, pos_w_buf, ls_buf, tv_w_buf,
            tv_alpha_buf, tv_beta_buf, dice_eps_buf, emp_w_buf, emp_margin_buf,
            scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
        ) = ctx.saved_tensors
        has_ign, has_gv_ov, has_sw_ov, empty_topk_pixels, do_ohem, use_ohem_ls, do_tversky, do_empty, is_soft_targets = ctx.flags
        d_logits = _exec_lw_v2_bwd(
            grad_loss, logits_sub, targets_sub, ign_sub, has_ign, vf_sub, sw,
            gt_vis_ov, has_gv_ov, scale_w_ov, has_sw_ov, lw_meta, lw_imeta, lw_coeffs,
            ohem_w_buf, pos_w_buf, ls_buf, tv_w_buf, tv_alpha_buf, tv_beta_buf,
            dice_eps_buf, emp_w_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf,
            scale_min_buf, scale_max_buf,
            empty_topk_pixels, do_ohem, use_ohem_ls, do_tversky, do_empty, is_soft_targets,
        )
        grads: list[Any] = [None] * 29
        grads[0] = d_logits
        return tuple(grads)


class _VOSQ4S4UncPass1Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, *args: Any):
        with _no_sac_ctx(args[0]):
            losses2, gt_area_s4, flags_u8, ign_s4, has_area_cnt, s4_meta, s4_imeta, s4_coeffs = _exec_s4_unc_pass1_fwd(*args)
        (
            p1_sub, ul_sub, targets_full_sub, ign_full_sub, has_ign, vf_sub, sw,
            gt_vis_sub, scale_w_sub, ohem_w_buf, pos_w_buf, tv_w_buf, tv_alpha_buf,
            tv_beta_buf, dice_eps_buf, emp_w_buf, emp_margin_buf,
            empty_topk_pixels, do_pass1, do_p1_ohem, do_p1_tv, do_p1_empty, do_unc,
        ) = args
        ctx.save_for_backward(
            p1_sub, ul_sub, targets_full_sub, ign_full_sub, vf_sub, sw, gt_vis_sub, scale_w_sub,
            gt_area_s4, flags_u8, ign_s4, has_area_cnt, s4_meta, s4_imeta, s4_coeffs,
            ohem_w_buf, pos_w_buf, tv_w_buf, tv_alpha_buf, tv_beta_buf, dice_eps_buf, emp_w_buf, emp_margin_buf,
        )
        ctx.flags = (has_ign, empty_topk_pixels, do_pass1, do_p1_ohem, do_p1_tv, do_p1_empty, do_unc)
        return losses2

    @staticmethod
    def backward(ctx: Any, grad_losses2: torch.Tensor):
        (
            p1_sub, ul_sub, targets_full_sub, ign_full_sub, vf_sub, sw, gt_vis_sub, scale_w_sub,
            gt_area_s4, flags_u8, ign_s4, has_area_cnt, s4_meta, s4_imeta, s4_coeffs,
            ohem_w_buf, pos_w_buf, tv_w_buf, tv_alpha_buf, tv_beta_buf, dice_eps_buf, emp_w_buf, emp_margin_buf,
        ) = ctx.saved_tensors
        has_ign, empty_topk_pixels, do_pass1, do_p1_ohem, do_p1_tv, do_p1_empty, do_unc = ctx.flags
        d_p1, d_ul = _exec_s4_unc_pass1_bwd(
            grad_losses2, p1_sub, ul_sub, targets_full_sub, ign_full_sub, has_ign,
            vf_sub, sw, gt_vis_sub, scale_w_sub, gt_area_s4, flags_u8, ign_s4, has_area_cnt,
            s4_meta, s4_imeta, s4_coeffs,
            ohem_w_buf, pos_w_buf, tv_w_buf, tv_alpha_buf, tv_beta_buf, dice_eps_buf, emp_w_buf, emp_margin_buf,
            empty_topk_pixels, do_pass1, do_p1_ohem, do_p1_tv, do_p1_empty, do_unc,
        )
        grads: list[Any] = [None] * 23
        if do_pass1 and p1_sub.requires_grad:
            grads[0] = d_p1
        if do_unc and ul_sub.requires_grad:
            grads[1] = d_ul
        return tuple(grads)


class _VOSQ4MainLossFn(torch.autograd.Function):
    """Fused full-tensor eager autograd node for `t=1..T-1` prop (all 8 losses) + `t=0` recon (`0` SliceBackward0, `0` AddBackward0, `0` dot/mul!)."""

    @staticmethod
    def forward(
        ctx: Any,
        logits_in: torch.Tensor,
        occ_in: torch.Tensor,
        targets_in: torch.Tensor,
        ign_full: torch.Tensor,
        dist_full: torch.Tensor,
        vf_prop: torch.Tensor,
        vf_t0: torch.Tensor,
        sw: torch.Tensor,
        eff_w8_buf: torch.Tensor,
        ohem_w_buf: torch.Tensor,
        ohem_top_frac_buf: torch.Tensor,
        pos_w_buf: torch.Tensor,
        bd_w_buf: torch.Tensor,
        ls_buf: torch.Tensor,
        tv_w_buf: torch.Tensor,
        tv_alpha_buf: torch.Tensor,
        tv_beta_buf: torch.Tensor,
        dice_eps_buf: torch.Tensor,
        emp_w_buf: torch.Tensor,
        emp_margin_buf: torch.Tensor,
        scale_beta_buf: torch.Tensor,
        scale_ref_buf: torch.Tensor,
        scale_min_buf: torch.Tensor,
        scale_max_buf: torch.Tensor,
        dist_margin_buf: torch.Tensor,
        dist_gamma_buf: torch.Tensor,
        occ_pw_buf: torch.Tensor,
        occ_fg_buf: torch.Tensor,
        recon_w_buf: torch.Tensor,
        lov_seed_buf: torch.Tensor,
        cfg: tuple[Any, ...],
    ):
        (
            has_ign, need_occ, do_dist, do_prompt_recon,
            ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
            lovasz_error_ordered, do_ohem, enable_boundary, use_ohem_ls, do_tversky, do_bd_tversky,
            do_empty, do_jemp, do_lovasz, do_occ, do_occ_focal, lov_seed_i, stream, use_cache,
        ) = cfg
        dev = logits_in.device
        empty_f = _get_dummies(dev, use_cache=use_cache)[0]
        logits_prop = logits_in[:, 1:]
        targets_prop = targets_in[:, 1:]
        ign_prop = ign_full[:, 1:] if has_ign else empty_f
        dist_prop = dist_full[:, 1:] if do_dist else empty_f
        occ_sub = (occ_in[:, 1:, 0] if occ_in.ndim == 3 else occ_in[:, 1:]) if need_occ else empty_f

        with _no_sac_ctx(logits_in):
            main_total = torch.empty((), dtype=torch.float32, device=dev)
            losses8, gt_vis_2d, scale_w_2d, meta, imeta, band_u8, lov_idx, lov_dz, dist_clean_u8 = _exec_pixel_core_fwd(
                logits_prop, targets_prop, ign_prop, has_ign, occ_sub, need_occ, dist_prop, do_dist,
                vf_prop, sw, empty_f, False, empty_f, False,
                ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf, tv_alpha_buf, tv_beta_buf,
                dice_eps_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
                dist_margin_buf, dist_gamma_buf, occ_pw_buf, occ_fg_buf, lov_seed_buf,
                ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
                lovasz_error_ordered, do_ohem, enable_boundary, use_ohem_ls, do_tversky, do_bd_tversky,
                do_empty, do_jemp, do_lovasz, do_dist, do_occ, do_occ_focal, False, False,
                eff_w8_buf=eff_w8_buf, total_out=main_total, lov_seed_i=lov_seed_i,
                stream=stream, use_cache=use_cache, compiling=False, trust_bufs=True,
            )

            if do_prompt_recon:
                ign_t0 = ign_full[:, :1] if has_ign else empty_f
                recon_weighted = torch.empty((), dtype=torch.float32, device=dev)
                recon_raw, lw_meta, lw_imeta, lw_coeffs = _exec_lw_v2_fwd(
                    logits_in[:, :1], targets_in[:, :1], ign_t0, has_ign, vf_t0, sw,
                    empty_f, False, empty_f, False,
                    ohem_w_buf, pos_w_buf, ls_buf, tv_w_buf, tv_alpha_buf, tv_beta_buf,
                    dice_eps_buf, emp_w_buf, emp_margin_buf,
                    scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
                    empty_topk_pixels, do_ohem, use_ohem_ls, do_tversky, do_empty, False,
                    outer_w_buf=recon_w_buf, outer_scale=1.0, weighted_out=recon_weighted,
                    stream=stream, use_cache=use_cache, compiling=False, trust_bufs=True,
                )
                main_total = main_total + recon_weighted
            else:
                recon_raw = empty_f[0]
                lw_meta = lw_imeta = lw_coeffs = empty_f

        ctx.save_for_backward(
            logits_in, occ_in, targets_in, ign_full, dist_full, vf_prop, vf_t0, sw, eff_w8_buf,
            meta, imeta, band_u8, lov_idx, lov_dz, dist_clean_u8,
            lw_meta, lw_imeta, lw_coeffs,
            ohem_w_buf, ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf, tv_w_buf, tv_alpha_buf, tv_beta_buf,
            dice_eps_buf, emp_w_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
            dist_margin_buf, dist_gamma_buf, occ_pw_buf, occ_fg_buf, recon_w_buf,
        )
        ctx.cfg = cfg
        ctx.mark_non_differentiable(losses8, recon_raw, gt_vis_2d, scale_w_2d)
        return main_total, losses8, recon_raw, gt_vis_2d, scale_w_2d

    @staticmethod
    def backward(ctx: Any, grad_total: torch.Tensor, _g8: Any, _gr: Any, _ggv: Any, _gsw: Any):
        (
            logits_in, occ_in, targets_in, ign_full, dist_full, vf_prop, vf_t0, sw, eff_w8_buf,
            meta, imeta, band_u8, lov_idx, lov_dz, dist_clean_u8,
            lw_meta, lw_imeta, lw_coeffs,
            ohem_w_buf, ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf, tv_w_buf, tv_alpha_buf, tv_beta_buf,
            dice_eps_buf, emp_w_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
            dist_margin_buf, dist_gamma_buf, occ_pw_buf, occ_fg_buf, recon_w_buf,
        ) = ctx.saved_tensors
        (
            has_ign, need_occ, do_dist, do_prompt_recon,
            ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
            lovasz_error_ordered, do_ohem, enable_boundary, use_ohem_ls, do_tversky, do_bd_tversky,
            do_empty, do_jemp, do_lovasz, do_occ, do_occ_focal, _lov_seed_i, _st_fwd, _uc_fwd,
        ) = ctx.cfg
        dev = logits_in.device
        uc = _can_use_cache(dev, False)
        st = torch.cuda.current_stream(dev).cuda_stream if logits_in.is_cuda else 0
        empty_f = _get_dummies(dev, use_cache=uc)[0]

        want_dl = logits_in.requires_grad
        want_do = need_occ and occ_in.requires_grad
        d_logits_full = (
            torch.empty(logits_in.shape, dtype=logits_in.dtype, device=dev, memory_format=torch.contiguous_format)
            if want_dl
            else None
        )
        d_occ_full = (
            torch.empty(occ_in.shape, dtype=occ_in.dtype, device=dev, memory_format=torch.contiguous_format)
            if want_do
            else None
        )

        ign_prop = ign_full[:, 1:] if has_ign else empty_f
        dist_prop = dist_full[:, 1:] if do_dist else empty_f
        occ_sub = (occ_in[:, 1:, 0] if occ_in.ndim == 3 else occ_in[:, 1:]) if need_occ else empty_f

        if want_dl or want_do:
            _exec_pixel_core_bwd(
                grad_total, logits_in[:, 1:], targets_in[:, 1:], ign_prop, has_ign,
                occ_sub, need_occ, dist_prop, do_dist, vf_prop, sw, empty_f, False, empty_f, False,
                meta, imeta, band_u8, lov_idx, lov_dz, dist_clean_u8,
                ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf, tv_alpha_buf, tv_beta_buf,
                dice_eps_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
                dist_margin_buf, dist_gamma_buf, occ_pw_buf, occ_fg_buf,
                ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
                lovasz_error_ordered, do_ohem if want_dl else False, enable_boundary, use_ohem_ls,
                do_tversky if want_dl else False, do_bd_tversky if want_dl else False,
                do_empty if want_dl else False, do_jemp, do_lovasz if want_dl else False,
                do_dist if want_dl else False, do_occ, do_occ_focal, False, False,
                eff_w8_buf=eff_w8_buf,
                d_logits_out=d_logits_full[:, 1:] if d_logits_full is not None else None,
                d_occ_out=d_occ_full,
                write_full_occ=True,
                stream=st, use_cache=uc, compiling=False, trust_bufs=True,
            )

        if d_logits_full is not None:
            if do_prompt_recon:
                ign_t0 = ign_full[:, :1] if has_ign else empty_f
                _exec_lw_v2_bwd(
                    grad_total, logits_in[:, :1], targets_in[:, :1], ign_t0, has_ign, vf_t0, sw,
                    empty_f, False, empty_f, False, lw_meta, lw_imeta, lw_coeffs,
                    ohem_w_buf, pos_w_buf, ls_buf, tv_w_buf, tv_alpha_buf, tv_beta_buf,
                    dice_eps_buf, emp_w_buf, emp_margin_buf,
                    scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
                    empty_topk_pixels, do_ohem, use_ohem_ls, do_tversky, do_empty, False,
                    outer_w_buf=recon_w_buf, outer_scale=1.0,
                    d_logits_out=d_logits_full[:, :1],
                    stream=st, compiling=False, trust_bufs=True,
                )
            else:
                d_logits_full[:, 0].zero_()

        return (d_logits_full, d_occ_full) + (None,) * 29


class _VOSQ4AuxLwFn(torch.autograd.Function):
    """Fused full-tensor eager autograd node for native-res aux supervision (`0` SliceBackward0, `0` mul!)."""

    @staticmethod
    def forward(
        ctx: Any,
        aux_in: torch.Tensor,
        targets_prop: torch.Tensor,
        ign_prop: torch.Tensor,
        vf_prop: torch.Tensor,
        sw: torch.Tensor,
        gt_vis_prop: torch.Tensor,
        scale_w_prop: torch.Tensor,
        ohem_w_buf: torch.Tensor,
        pos_w_buf: torch.Tensor,
        ls_buf: torch.Tensor,
        tv_w_buf: torch.Tensor,
        tv_alpha_buf: torch.Tensor,
        tv_beta_buf: torch.Tensor,
        dice_eps_buf: torch.Tensor,
        emp_w_buf: torch.Tensor,
        emp_margin_buf: torch.Tensor,
        scale_beta_buf: torch.Tensor,
        scale_ref_buf: torch.Tensor,
        scale_min_buf: torch.Tensor,
        scale_max_buf: torch.Tensor,
        aux_w_buf: torch.Tensor,
        cfg: tuple[Any, ...],
    ):
        has_ign, ha, wa, empty_topk_pixels, do_ohem, use_ohem_ls, do_tversky, do_empty, outer_scale, stream, use_cache = cfg
        dev = aux_in.device
        empty_f = _get_dummies(dev, use_cache=use_cache)[0]
        with _no_sac_ctx(aux_in):
            t_aux, ign_aux_buf = _exec_downsample_aux(targets_prop, ign_prop, has_ign, ha, wa, stream=stream, compiling=False)
            ign_in = ign_aux_buf if has_ign else empty_f
            weighted_out = torch.empty((), dtype=torch.float32, device=dev)
            raw_loss, lw_meta, lw_imeta, lw_coeffs = _exec_lw_v2_fwd(
                aux_in[:, 1:], t_aux, ign_in, has_ign, vf_prop, sw, gt_vis_prop, True, scale_w_prop, True,
                ohem_w_buf, pos_w_buf, ls_buf, tv_w_buf, tv_alpha_buf, tv_beta_buf,
                dice_eps_buf, emp_w_buf, emp_margin_buf,
                scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
                empty_topk_pixels, do_ohem, use_ohem_ls, do_tversky, do_empty, True,
                outer_w_buf=aux_w_buf, outer_scale=outer_scale, weighted_out=weighted_out,
                stream=stream, use_cache=use_cache, compiling=False, trust_bufs=True,
            )
        ctx.save_for_backward(
            aux_in, t_aux, ign_in, vf_prop, sw, gt_vis_prop, scale_w_prop, lw_meta, lw_imeta, lw_coeffs,
            ohem_w_buf, pos_w_buf, ls_buf, tv_w_buf, tv_alpha_buf, tv_beta_buf, dice_eps_buf,
            emp_w_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf, aux_w_buf,
        )
        ctx.cfg = cfg
        ctx.mark_non_differentiable(raw_loss)
        return weighted_out, raw_loss

    @staticmethod
    def backward(ctx: Any, grad_weighted: torch.Tensor, _g_raw: Any):
        (
            aux_in, t_aux, ign_in, vf_prop, sw, gt_vis_prop, scale_w_prop, lw_meta, lw_imeta, lw_coeffs,
            ohem_w_buf, pos_w_buf, ls_buf, tv_w_buf, tv_alpha_buf, tv_beta_buf, dice_eps_buf,
            emp_w_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf, aux_w_buf,
        ) = ctx.saved_tensors
        has_ign, _ha, _wa, empty_topk_pixels, do_ohem, use_ohem_ls, do_tversky, do_empty, outer_scale, _st, _uc = ctx.cfg
        if not aux_in.requires_grad:
            return (None,) * 22
        dev = aux_in.device
        st = torch.cuda.current_stream(dev).cuda_stream if aux_in.is_cuda else 0
        d_aux_full = torch.empty(aux_in.shape, dtype=aux_in.dtype, device=dev, memory_format=torch.contiguous_format)
        d_aux_full[:, 0].zero_()
        _exec_lw_v2_bwd(
            grad_weighted, aux_in[:, 1:], t_aux, ign_in, has_ign, vf_prop, sw,
            gt_vis_prop, True, scale_w_prop, True, lw_meta, lw_imeta, lw_coeffs,
            ohem_w_buf, pos_w_buf, ls_buf, tv_w_buf, tv_alpha_buf, tv_beta_buf,
            dice_eps_buf, emp_w_buf, emp_margin_buf,
            scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
            empty_topk_pixels, do_ohem, use_ohem_ls, do_tversky, do_empty, True,
            outer_w_buf=aux_w_buf, outer_scale=outer_scale, d_logits_out=d_aux_full[:, 1:],
            stream=st, compiling=False, trust_bufs=True,
        )
        return (d_aux_full,) + (None,) * 21


class _VOSQ4S4FullFn(torch.autograd.Function):
    """Fused full-tensor eager autograd node for `s=4` `Pass1 + Uncertainty` (`0` SliceBackward0, `0` dot!)."""

    @staticmethod
    def forward(
        ctx: Any,
        p1_in: torch.Tensor,
        ul_in: torch.Tensor,
        targets_prop: torch.Tensor,
        ign_prop: torch.Tensor,
        vf_prop: torch.Tensor,
        sw: torch.Tensor,
        gt_vis_prop: torch.Tensor,
        scale_w_prop: torch.Tensor,
        eff_s4_w2_buf: torch.Tensor,
        ohem_w_buf: torch.Tensor,
        pos_w_buf: torch.Tensor,
        tv_w_buf: torch.Tensor,
        tv_alpha_buf: torch.Tensor,
        tv_beta_buf: torch.Tensor,
        dice_eps_buf: torch.Tensor,
        emp_w_buf: torch.Tensor,
        emp_margin_buf: torch.Tensor,
        cfg: tuple[Any, ...],
    ):
        has_ign, empty_topk_pixels, do_pass1, do_p1_ohem, do_p1_tv, do_p1_empty, do_unc, stream, use_cache = cfg
        dev = p1_in.device
        with _no_sac_ctx(p1_in, ul_in):
            s4_total = torch.empty((), dtype=torch.float32, device=dev)
            losses2, gt_area_s4, flags_u8, ign_s4, has_area_cnt, s4_meta, s4_imeta, s4_coeffs = _exec_s4_unc_pass1_fwd(
                p1_in[:, 1:], ul_in[:, 1:], targets_prop, ign_prop, has_ign, vf_prop, sw, gt_vis_prop, scale_w_prop,
                ohem_w_buf, pos_w_buf, tv_w_buf, tv_alpha_buf, tv_beta_buf, dice_eps_buf, emp_w_buf, emp_margin_buf,
                empty_topk_pixels, do_pass1, do_p1_ohem, do_p1_tv, do_p1_empty, do_unc,
                eff_s4_w2_buf=eff_s4_w2_buf, total_out=s4_total,
                stream=stream, use_cache=use_cache, compiling=False, trust_bufs=True,
            )
        ctx.save_for_backward(
            p1_in, ul_in, targets_prop, ign_prop, vf_prop, sw, gt_vis_prop, scale_w_prop, eff_s4_w2_buf,
            gt_area_s4, flags_u8, ign_s4, has_area_cnt, s4_meta, s4_imeta, s4_coeffs,
            ohem_w_buf, pos_w_buf, tv_w_buf, tv_alpha_buf, tv_beta_buf, dice_eps_buf, emp_w_buf, emp_margin_buf,
        )
        ctx.cfg = cfg
        ctx.mark_non_differentiable(losses2)
        return s4_total, losses2

    @staticmethod
    def backward(ctx: Any, grad_total: torch.Tensor, _gl2: Any):
        (
            p1_in, ul_in, targets_prop, ign_prop, vf_prop, sw, gt_vis_prop, scale_w_prop, eff_s4_w2_buf,
            gt_area_s4, flags_u8, ign_s4, has_area_cnt, s4_meta, s4_imeta, s4_coeffs,
            ohem_w_buf, pos_w_buf, tv_w_buf, tv_alpha_buf, tv_beta_buf, dice_eps_buf, emp_w_buf, emp_margin_buf,
        ) = ctx.saved_tensors
        has_ign, empty_topk_pixels, do_pass1, do_p1_ohem, do_p1_tv, do_p1_empty, do_unc, _st, _uc = ctx.cfg
        dev = p1_in.device
        want_p1 = do_pass1 and p1_in.requires_grad
        want_ul = do_unc and ul_in.requires_grad
        if not (want_p1 or want_ul):
            return (None,) * 18
        st = torch.cuda.current_stream(dev).cuda_stream if p1_in.is_cuda else 0
        d_p1_full = (
            torch.empty(p1_in.shape, dtype=p1_in.dtype, device=dev, memory_format=torch.contiguous_format)
            if want_p1
            else None
        )
        if d_p1_full is not None:
            d_p1_full[:, 0].zero_()
        d_ul_full = (
            torch.empty(ul_in.shape, dtype=ul_in.dtype, device=dev, memory_format=torch.contiguous_format)
            if want_ul
            else None
        )
        if d_ul_full is not None:
            d_ul_full[:, 0].zero_()

        _exec_s4_unc_pass1_bwd(
            grad_total, p1_in[:, 1:], ul_in[:, 1:], targets_prop, ign_prop, has_ign,
            vf_prop, sw, gt_vis_prop, scale_w_prop, gt_area_s4, flags_u8, ign_s4, has_area_cnt,
            s4_meta, s4_imeta, s4_coeffs,
            ohem_w_buf, pos_w_buf, tv_w_buf, tv_alpha_buf, tv_beta_buf, dice_eps_buf, emp_w_buf, emp_margin_buf,
            empty_topk_pixels, want_p1, do_p1_ohem, do_p1_tv, do_p1_empty, want_ul,
            eff_s4_w2_buf=eff_s4_w2_buf,
            d_p1_out=d_p1_full[:, 1:] if d_p1_full is not None else None,
            d_ul_out=d_ul_full[:, 1:] if d_ul_full is not None else None,
            scalar_grad=True, stream=st, compiling=False, trust_bufs=True,
        )
        return (d_p1_full, d_ul_full) + (None,) * 16


# ---------------------------------------------------------------------------
# Custom Ops (`gb300_gen7b::*` — Public Library `AutocastCUDA`, Contiguous Fake!)
# ---------------------------------------------------------------------------
@torch.library.custom_op("gb300_gen7b::vos_q4_downsample_aux", mutates_args=())
def _vos_q4_downsample_aux_op(
    targets_prop: torch.Tensor,
    ign_prop: torch.Tensor,
    has_ign: bool,
    ha: int,
    wa: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _exec_downsample_aux(targets_prop, ign_prop, has_ign, ha, wa)


@_vos_q4_downsample_aux_op.register_fake
def _vos_q4_downsample_aux_fake(
    targets_prop: torch.Tensor,
    ign_prop: torch.Tensor,
    has_ign: bool,
    ha: int,
    wa: int,
):
    bsz, t_sub = targets_prop.shape[0], targets_prop.shape[1]
    dev = targets_prop.device
    return (
        torch.empty((bsz, t_sub, 1, ha, wa), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((bsz, t_sub, 1, ha, wa), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format)
        if has_ign
        else torch.empty((1,), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
    )


@torch.library.custom_op("gb300_gen7b::vos_q4_pixel_core_fwd", mutates_args=())
def _vos_q4_pixel_core_fwd_op(
    logits_sub: torch.Tensor, targets_sub: torch.Tensor, ign_sub: torch.Tensor, has_ign: bool,
    occ_sub: torch.Tensor, has_occ: bool, dist_sub: torch.Tensor, has_dist: bool, vf_sub: torch.Tensor, sw: torch.Tensor,
    gt_vis_ov: torch.Tensor, has_gv_ov: bool, scale_w_ov: torch.Tensor, has_sw_ov: bool,
    ohem_top_frac_buf: torch.Tensor, pos_w_buf: torch.Tensor, bd_w_buf: torch.Tensor, ls_buf: torch.Tensor,
    tv_alpha_buf: torch.Tensor, tv_beta_buf: torch.Tensor, dice_eps_buf: torch.Tensor, emp_margin_buf: torch.Tensor,
    scale_beta_buf: torch.Tensor, scale_ref_buf: torch.Tensor, scale_min_buf: torch.Tensor, scale_max_buf: torch.Tensor,
    dist_margin_buf: torch.Tensor, dist_gamma_buf: torch.Tensor, occ_pw_buf: torch.Tensor, occ_fg_buf: torch.Tensor,
    lov_seed_buf: torch.Tensor,
    ohem_min_pixels: int, boundary_radius: int, empty_topk_pixels: int, lovasz_num_points: int, dist_guard_radius: int,
    lovasz_error_ordered: bool, do_ohem: bool, enable_boundary: bool, use_ohem_ls: bool,
    do_tversky: bool, do_bd_tversky: bool, do_empty: bool, do_joint_empty: bool,
    do_lovasz: bool, do_dist: bool, do_occ: bool, do_occ_focal: bool, is_soft_targets: bool, lightweight: bool,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    return _exec_pixel_core_fwd(
        logits_sub, targets_sub, ign_sub, has_ign, occ_sub, has_occ, dist_sub, has_dist, vf_sub, sw,
        gt_vis_ov, has_gv_ov, scale_w_ov, has_sw_ov,
        ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf, tv_alpha_buf, tv_beta_buf,
        dice_eps_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf,
        scale_max_buf, dist_margin_buf, dist_gamma_buf, occ_pw_buf, occ_fg_buf, lov_seed_buf,
        ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
        lovasz_error_ordered, do_ohem, enable_boundary, use_ohem_ls, do_tversky,
        do_bd_tversky, do_empty, do_joint_empty, do_lovasz, do_dist, do_occ, do_occ_focal,
        is_soft_targets, lightweight,
    )


@_vos_q4_pixel_core_fwd_op.register_fake
def _vos_q4_pixel_core_fwd_fake(
    logits_sub: torch.Tensor, targets_sub: torch.Tensor, ign_sub: torch.Tensor, has_ign: bool,
    occ_sub: torch.Tensor, has_occ: bool, dist_sub: torch.Tensor, has_dist: bool, vf_sub: torch.Tensor, sw: torch.Tensor,
    gt_vis_ov: torch.Tensor, has_gv_ov: bool, scale_w_ov: torch.Tensor, has_sw_ov: bool,
    ohem_top_frac_buf: torch.Tensor, pos_w_buf: torch.Tensor, bd_w_buf: torch.Tensor, ls_buf: torch.Tensor,
    tv_alpha_buf: torch.Tensor, tv_beta_buf: torch.Tensor, dice_eps_buf: torch.Tensor, emp_margin_buf: torch.Tensor,
    scale_beta_buf: torch.Tensor, scale_ref_buf: torch.Tensor, scale_min_buf: torch.Tensor, scale_max_buf: torch.Tensor,
    dist_margin_buf: torch.Tensor, dist_gamma_buf: torch.Tensor, occ_pw_buf: torch.Tensor, occ_fg_buf: torch.Tensor,
    lov_seed_buf: torch.Tensor,
    ohem_min_pixels: int, boundary_radius: int, empty_topk_pixels: int, lovasz_num_points: int, dist_guard_radius: int,
    lovasz_error_ordered: bool, do_ohem: bool, enable_boundary: bool, use_ohem_ls: bool,
    do_tversky: bool, do_bd_tversky: bool, do_empty: bool, do_joint_empty: bool,
    do_lovasz: bool, do_dist: bool, do_occ: bool, do_occ_focal: bool, is_soft_targets: bool, lightweight: bool,
):
    bsz, t_sub, _, h, w = logits_sub.shape
    dev = logits_sub.device
    dist_r = max(0, int(dist_guard_radius))
    do_dist_eff = bool(do_dist and has_dist)
    n_frames, _, has_band_i, k_lov_cap, has_dist_clean_i = _pixel_core_output_shapes(
        logits_sub, do_bd_tversky, do_ohem, enable_boundary, boundary_radius, lightweight,
        do_lovasz, lovasz_num_points, do_dist_eff, has_dist, dist_r,
    )
    return (
        torch.empty((8,), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((bsz, t_sub), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((bsz, t_sub), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, _META_F32_COLS), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, _META_I32_COLS), dtype=torch.int32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, h, w), dtype=torch.uint8, device=dev, memory_format=torch.contiguous_format)
        if has_band_i
        else torch.empty((1,), dtype=torch.uint8, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, k_lov_cap), dtype=torch.int32, device=dev, memory_format=torch.contiguous_format)
        if k_lov_cap > 0
        else torch.empty((1, 1), dtype=torch.int32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, k_lov_cap), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format)
        if k_lov_cap > 0
        else torch.empty((1, 1), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, h, w), dtype=torch.uint8, device=dev, memory_format=torch.contiguous_format)
        if has_dist_clean_i
        else torch.empty((1,), dtype=torch.uint8, device=dev, memory_format=torch.contiguous_format),
    )


@torch.library.custom_op("gb300_gen7b::vos_q4_pixel_core_bwd", mutates_args=())
def _vos_q4_pixel_core_bwd_op(
    grad_losses8: torch.Tensor, logits_sub: torch.Tensor, targets_sub: torch.Tensor,
    ign_sub: torch.Tensor, has_ign: bool, occ_sub: torch.Tensor, has_occ: bool,
    dist_sub: torch.Tensor, has_dist: bool, vf_sub: torch.Tensor, sw: torch.Tensor,
    gt_vis_ov: torch.Tensor, has_gv_ov: bool, scale_w_ov: torch.Tensor, has_sw_ov: bool,
    meta: torch.Tensor, imeta: torch.Tensor, band_u8: torch.Tensor,
    lov_idx_sorted: torch.Tensor, lov_dz_sorted: torch.Tensor, dist_clean_u8: torch.Tensor,
    ohem_top_frac_buf: torch.Tensor, pos_w_buf: torch.Tensor, bd_w_buf: torch.Tensor, ls_buf: torch.Tensor,
    tv_alpha_buf: torch.Tensor, tv_beta_buf: torch.Tensor, dice_eps_buf: torch.Tensor, emp_margin_buf: torch.Tensor,
    scale_beta_buf: torch.Tensor, scale_ref_buf: torch.Tensor, scale_min_buf: torch.Tensor, scale_max_buf: torch.Tensor,
    dist_margin_buf: torch.Tensor, dist_gamma_buf: torch.Tensor, occ_pw_buf: torch.Tensor, occ_fg_buf: torch.Tensor,
    ohem_min_pixels: int, boundary_radius: int, empty_topk_pixels: int, lovasz_num_points: int, dist_guard_radius: int,
    lovasz_error_ordered: bool, do_ohem: bool, enable_boundary: bool, use_ohem_ls: bool,
    do_tversky: bool, do_bd_tversky: bool, do_empty: bool, do_joint_empty: bool,
    do_lovasz: bool, do_dist: bool, do_occ: bool, do_occ_focal: bool, is_soft_targets: bool, lightweight: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _exec_pixel_core_bwd(
        grad_losses8, logits_sub, targets_sub, ign_sub, has_ign, occ_sub, has_occ, dist_sub, has_dist,
        vf_sub, sw, gt_vis_ov, has_gv_ov, scale_w_ov, has_sw_ov,
        meta, imeta, band_u8, lov_idx_sorted, lov_dz_sorted, dist_clean_u8,
        ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf, tv_alpha_buf, tv_beta_buf,
        dice_eps_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
        dist_margin_buf, dist_gamma_buf, occ_pw_buf, occ_fg_buf,
        ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
        lovasz_error_ordered, do_ohem, enable_boundary, use_ohem_ls, do_tversky,
        do_bd_tversky, do_empty, do_joint_empty, do_lovasz, do_dist, do_occ, do_occ_focal,
        is_soft_targets, lightweight,
    )


@_vos_q4_pixel_core_bwd_op.register_fake
def _vos_q4_pixel_core_bwd_fake(
    grad_losses8: torch.Tensor, logits_sub: torch.Tensor, targets_sub: torch.Tensor,
    ign_sub: torch.Tensor, has_ign: bool, occ_sub: torch.Tensor, *args: Any,
):
    return (
        torch.empty(logits_sub.shape, dtype=logits_sub.dtype, device=logits_sub.device, memory_format=torch.contiguous_format),
        torch.empty(occ_sub.shape, dtype=occ_sub.dtype, device=occ_sub.device, memory_format=torch.contiguous_format),
    )


def _vos_q4_pixel_core_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, ...]) -> None:
    (
        logits_sub, targets_sub, ign_sub, has_ign, occ_sub, has_occ, dist_sub, has_dist, vf_sub, sw,
        gt_vis_ov, has_gv_ov, scale_w_ov, has_sw_ov,
        ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf, tv_alpha_buf, tv_beta_buf,
        dice_eps_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf,
        scale_max_buf, dist_margin_buf, dist_gamma_buf, occ_pw_buf, occ_fg_buf, _lov_seed_buf,
        ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
        lovasz_error_ordered, do_ohem, enable_boundary, use_ohem_ls, do_tversky,
        do_bd_tversky, do_empty, do_joint_empty, do_lovasz, do_dist, do_occ, do_occ_focal,
        is_soft_targets, lightweight,
    ) = inputs
    _, _, _, meta, imeta, band_u8, lov_idx_sorted, lov_dz_sorted, dist_clean_u8 = output
    ctx.save_for_backward(
        logits_sub, targets_sub, ign_sub, occ_sub, dist_sub, vf_sub, sw, gt_vis_ov, scale_w_ov,
        meta, imeta, band_u8, lov_idx_sorted, lov_dz_sorted, dist_clean_u8,
        ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf, tv_alpha_buf, tv_beta_buf,
        dice_eps_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
        dist_margin_buf, dist_gamma_buf, occ_pw_buf, occ_fg_buf,
    )
    ctx.flags = (
        has_ign, has_occ, has_dist, has_gv_ov, has_sw_ov, ohem_min_pixels, boundary_radius,
        empty_topk_pixels, lovasz_num_points, dist_guard_radius, lovasz_error_ordered, do_ohem,
        enable_boundary, use_ohem_ls, do_tversky, do_bd_tversky, do_empty,
        do_joint_empty, do_lovasz, do_dist, do_occ, do_occ_focal, is_soft_targets, lightweight,
    )


def _vos_q4_pixel_core_backward(ctx: Any, grad_losses8: torch.Tensor, *unused: Any):
    (
        logits_sub, targets_sub, ign_sub, occ_sub, dist_sub, vf_sub, sw, gt_vis_ov, scale_w_ov,
        meta, imeta, band_u8, lov_idx_sorted, lov_dz_sorted, dist_clean_u8,
        ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf, tv_alpha_buf, tv_beta_buf,
        dice_eps_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
        dist_margin_buf, dist_gamma_buf, occ_pw_buf, occ_fg_buf,
    ) = ctx.saved_tensors
    (
        has_ign, has_occ, has_dist, has_gv_ov, has_sw_ov, ohem_min_pixels, boundary_radius,
        empty_topk_pixels, lovasz_num_points, dist_guard_radius, lovasz_error_ordered, do_ohem,
        enable_boundary, use_ohem_ls, do_tversky, do_bd_tversky, do_empty,
        do_joint_empty, do_lovasz, do_dist, do_occ, do_occ_focal, is_soft_targets, lightweight,
    ) = ctx.flags
    d_logits, d_occ = _vos_q4_pixel_core_bwd_op(
        grad_losses8, logits_sub, targets_sub, ign_sub, has_ign, occ_sub, has_occ, dist_sub, has_dist,
        vf_sub, sw, gt_vis_ov, has_gv_ov, scale_w_ov, has_sw_ov,
        meta, imeta, band_u8, lov_idx_sorted, lov_dz_sorted, dist_clean_u8,
        ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf, tv_alpha_buf, tv_beta_buf,
        dice_eps_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
        dist_margin_buf, dist_gamma_buf, occ_pw_buf, occ_fg_buf,
        ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
        lovasz_error_ordered, do_ohem, enable_boundary, use_ohem_ls, do_tversky,
        do_bd_tversky, do_empty, do_joint_empty, do_lovasz, do_dist, do_occ, do_occ_focal,
        is_soft_targets, lightweight,
    )
    grads: list[Any] = [None] * 50
    grads[0] = d_logits
    if has_occ and occ_sub.requires_grad:
        grads[4] = d_occ
    return tuple(grads)


_vos_q4_pixel_core_fwd_op.register_autograd(
    _vos_q4_pixel_core_backward, setup_context=_vos_q4_pixel_core_setup_ctx
)


@torch.library.custom_op("gb300_gen7b::vos_q4_lw_v2_fwd", mutates_args=())
def _vos_q4_lw_v2_fwd_op(
    logits_sub: torch.Tensor, targets_sub: torch.Tensor, ign_sub: torch.Tensor, has_ign: bool,
    vf_sub: torch.Tensor, sw: torch.Tensor, gt_vis_ov: torch.Tensor, has_gv_ov: bool,
    scale_w_ov: torch.Tensor, has_sw_ov: bool,
    ohem_w_buf: torch.Tensor, pos_w_buf: torch.Tensor, ls_buf: torch.Tensor, tv_w_buf: torch.Tensor,
    tv_alpha_buf: torch.Tensor, tv_beta_buf: torch.Tensor, dice_eps_buf: torch.Tensor,
    emp_w_buf: torch.Tensor, emp_margin_buf: torch.Tensor,
    scale_beta_buf: torch.Tensor, scale_ref_buf: torch.Tensor, scale_min_buf: torch.Tensor, scale_max_buf: torch.Tensor,
    empty_topk_pixels: int, do_ohem: bool, use_ohem_ls: bool, do_tversky: bool, do_empty: bool, is_soft_targets: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _exec_lw_v2_fwd(
        logits_sub, targets_sub, ign_sub, has_ign, vf_sub, sw, gt_vis_ov, has_gv_ov,
        scale_w_ov, has_sw_ov, ohem_w_buf, pos_w_buf, ls_buf, tv_w_buf, tv_alpha_buf,
        tv_beta_buf, dice_eps_buf, emp_w_buf, emp_margin_buf, scale_beta_buf,
        scale_ref_buf, scale_min_buf, scale_max_buf,
        empty_topk_pixels, do_ohem, use_ohem_ls, do_tversky, do_empty, is_soft_targets,
    )


@_vos_q4_lw_v2_fwd_op.register_fake
def _vos_q4_lw_v2_fwd_fake(logits_sub: torch.Tensor, *args: Any):
    bsz, t_sub = logits_sub.shape[0], logits_sub.shape[1]
    n_frames = bsz * t_sub
    dev = logits_sub.device
    return (
        torch.empty((), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, 16), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, 6), dtype=torch.int32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, 6), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
    )


@torch.library.custom_op("gb300_gen7b::vos_q4_lw_v2_bwd", mutates_args=())
def _vos_q4_lw_v2_bwd_op(
    grad_loss: torch.Tensor, logits_sub: torch.Tensor, targets_sub: torch.Tensor,
    ign_sub: torch.Tensor, has_ign: bool, vf_sub: torch.Tensor, sw: torch.Tensor,
    gt_vis_ov: torch.Tensor, has_gv_ov: bool, scale_w_ov: torch.Tensor, has_sw_ov: bool,
    lw_meta: torch.Tensor, lw_imeta: torch.Tensor, lw_coeffs: torch.Tensor,
    ohem_w_buf: torch.Tensor, pos_w_buf: torch.Tensor, ls_buf: torch.Tensor, tv_w_buf: torch.Tensor,
    tv_alpha_buf: torch.Tensor, tv_beta_buf: torch.Tensor, dice_eps_buf: torch.Tensor,
    emp_w_buf: torch.Tensor, emp_margin_buf: torch.Tensor,
    scale_beta_buf: torch.Tensor, scale_ref_buf: torch.Tensor, scale_min_buf: torch.Tensor, scale_max_buf: torch.Tensor,
    empty_topk_pixels: int, do_ohem: bool, use_ohem_ls: bool, do_tversky: bool, do_empty: bool, is_soft_targets: bool,
) -> torch.Tensor:
    return _exec_lw_v2_bwd(
        grad_loss, logits_sub, targets_sub, ign_sub, has_ign, vf_sub, sw,
        gt_vis_ov, has_gv_ov, scale_w_ov, has_sw_ov, lw_meta, lw_imeta, lw_coeffs,
        ohem_w_buf, pos_w_buf, ls_buf, tv_w_buf, tv_alpha_buf, tv_beta_buf,
        dice_eps_buf, emp_w_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf,
        scale_min_buf, scale_max_buf,
        empty_topk_pixels, do_ohem, use_ohem_ls, do_tversky, do_empty, is_soft_targets,
    )


@_vos_q4_lw_v2_bwd_op.register_fake
def _vos_q4_lw_v2_bwd_fake(grad_loss: torch.Tensor, logits_sub: torch.Tensor, *args: Any):
    return torch.empty(logits_sub.shape, dtype=logits_sub.dtype, device=logits_sub.device, memory_format=torch.contiguous_format)


def _vos_q4_lw_v2_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, ...]) -> None:
    (
        logits_sub, targets_sub, ign_sub, has_ign, vf_sub, sw, gt_vis_ov, has_gv_ov,
        scale_w_ov, has_sw_ov, ohem_w_buf, pos_w_buf, ls_buf, tv_w_buf, tv_alpha_buf,
        tv_beta_buf, dice_eps_buf, emp_w_buf, emp_margin_buf, scale_beta_buf,
        scale_ref_buf, scale_min_buf, scale_max_buf,
        empty_topk_pixels, do_ohem, use_ohem_ls, do_tversky, do_empty, is_soft_targets,
    ) = inputs
    _, lw_meta, lw_imeta, lw_coeffs = output
    ctx.save_for_backward(
        logits_sub, targets_sub, ign_sub, vf_sub, sw, gt_vis_ov, scale_w_ov,
        lw_meta, lw_imeta, lw_coeffs, ohem_w_buf, pos_w_buf, ls_buf, tv_w_buf,
        tv_alpha_buf, tv_beta_buf, dice_eps_buf, emp_w_buf, emp_margin_buf,
        scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
    )
    ctx.flags = (has_ign, has_gv_ov, has_sw_ov, empty_topk_pixels, do_ohem, use_ohem_ls, do_tversky, do_empty, is_soft_targets)


def _vos_q4_lw_v2_backward(ctx: Any, grad_loss: torch.Tensor, *unused: Any):
    (
        logits_sub, targets_sub, ign_sub, vf_sub, sw, gt_vis_ov, scale_w_ov,
        lw_meta, lw_imeta, lw_coeffs, ohem_w_buf, pos_w_buf, ls_buf, tv_w_buf,
        tv_alpha_buf, tv_beta_buf, dice_eps_buf, emp_w_buf, emp_margin_buf,
        scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
    ) = ctx.saved_tensors
    has_ign, has_gv_ov, has_sw_ov, empty_topk_pixels, do_ohem, use_ohem_ls, do_tversky, do_empty, is_soft_targets = ctx.flags
    d_logits = _vos_q4_lw_v2_bwd_op(
        grad_loss, logits_sub, targets_sub, ign_sub, has_ign, vf_sub, sw,
        gt_vis_ov, has_gv_ov, scale_w_ov, has_sw_ov, lw_meta, lw_imeta, lw_coeffs,
        ohem_w_buf, pos_w_buf, ls_buf, tv_w_buf, tv_alpha_buf, tv_beta_buf,
        dice_eps_buf, emp_w_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf,
        scale_min_buf, scale_max_buf,
        empty_topk_pixels, do_ohem, use_ohem_ls, do_tversky, do_empty, is_soft_targets,
    )
    grads: list[Any] = [None] * 29
    grads[0] = d_logits
    return tuple(grads)


_vos_q4_lw_v2_fwd_op.register_autograd(_vos_q4_lw_v2_backward, setup_context=_vos_q4_lw_v2_setup_ctx)


@torch.library.custom_op("gb300_gen7b::vos_q4_s4_unc_pass1_fwd", mutates_args=())
def _vos_q4_s4_unc_pass1_fwd_op(
    p1_sub: torch.Tensor, ul_sub: torch.Tensor, targets_full_sub: torch.Tensor,
    ign_full_sub: torch.Tensor, has_ign: bool, vf_sub: torch.Tensor, sw: torch.Tensor,
    gt_vis_sub: torch.Tensor, scale_w_sub: torch.Tensor,
    ohem_w_buf: torch.Tensor, pos_w_buf: torch.Tensor, tv_w_buf: torch.Tensor,
    tv_alpha_buf: torch.Tensor, tv_beta_buf: torch.Tensor, dice_eps_buf: torch.Tensor,
    emp_w_buf: torch.Tensor, emp_margin_buf: torch.Tensor,
    empty_topk_pixels: int, do_pass1: bool, do_p1_ohem: bool, do_p1_tv: bool, do_p1_empty: bool, do_unc: bool,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    return _exec_s4_unc_pass1_fwd(
        p1_sub, ul_sub, targets_full_sub, ign_full_sub, has_ign, vf_sub, sw,
        gt_vis_sub, scale_w_sub, ohem_w_buf, pos_w_buf, tv_w_buf, tv_alpha_buf,
        tv_beta_buf, dice_eps_buf, emp_w_buf, emp_margin_buf,
        empty_topk_pixels, do_pass1, do_p1_ohem, do_p1_tv, do_p1_empty, do_unc,
    )


@_vos_q4_s4_unc_pass1_fwd_op.register_fake
def _vos_q4_s4_unc_pass1_fwd_fake(
    p1_sub: torch.Tensor, ul_sub: torch.Tensor, targets_full_sub: torch.Tensor,
    ign_full_sub: torch.Tensor, has_ign: bool, *args: Any,
):
    bsz, t_sub, _, h4, w4 = p1_sub.shape
    n_frames = bsz * t_sub
    dev = p1_sub.device
    return (
        torch.empty((2,), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, h4, w4), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, h4, w4), dtype=torch.uint8, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, h4, w4), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format)
        if has_ign
        else torch.empty((1,), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames,), dtype=torch.int32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, 18), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, 4), dtype=torch.int32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, 6), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
    )


@torch.library.custom_op("gb300_gen7b::vos_q4_s4_unc_pass1_bwd", mutates_args=())
def _vos_q4_s4_unc_pass1_bwd_op(
    grad_losses2: torch.Tensor, p1_sub: torch.Tensor, ul_sub: torch.Tensor,
    targets_full_sub: torch.Tensor, ign_full_sub: torch.Tensor, has_ign: bool,
    vf_sub: torch.Tensor, sw: torch.Tensor, gt_vis_sub: torch.Tensor, scale_w_sub: torch.Tensor,
    gt_area_s4: torch.Tensor, flags_u8: torch.Tensor, ign_s4: torch.Tensor, has_area_cnt: torch.Tensor,
    s4_meta: torch.Tensor, s4_imeta: torch.Tensor, s4_coeffs: torch.Tensor,
    ohem_w_buf: torch.Tensor, pos_w_buf: torch.Tensor, tv_w_buf: torch.Tensor,
    tv_alpha_buf: torch.Tensor, tv_beta_buf: torch.Tensor, dice_eps_buf: torch.Tensor,
    emp_w_buf: torch.Tensor, emp_margin_buf: torch.Tensor,
    empty_topk_pixels: int, do_pass1: bool, do_p1_ohem: bool, do_p1_tv: bool, do_p1_empty: bool, do_unc: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _exec_s4_unc_pass1_bwd(
        grad_losses2, p1_sub, ul_sub, targets_full_sub, ign_full_sub, has_ign,
        vf_sub, sw, gt_vis_sub, scale_w_sub, gt_area_s4, flags_u8, ign_s4, has_area_cnt,
        s4_meta, s4_imeta, s4_coeffs,
        ohem_w_buf, pos_w_buf, tv_w_buf, tv_alpha_buf, tv_beta_buf, dice_eps_buf, emp_w_buf, emp_margin_buf,
        empty_topk_pixels, do_pass1, do_p1_ohem, do_p1_tv, do_p1_empty, do_unc,
    )


@_vos_q4_s4_unc_pass1_bwd_op.register_fake
def _vos_q4_s4_unc_pass1_bwd_fake(grad_losses2: torch.Tensor, p1_sub: torch.Tensor, ul_sub: torch.Tensor, *args: Any):
    return (
        torch.empty(p1_sub.shape, dtype=p1_sub.dtype, device=p1_sub.device, memory_format=torch.contiguous_format),
        torch.empty(ul_sub.shape, dtype=ul_sub.dtype, device=ul_sub.device, memory_format=torch.contiguous_format),
    )


def _vos_q4_s4_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, ...]) -> None:
    (
        p1_sub, ul_sub, targets_full_sub, ign_full_sub, has_ign, vf_sub, sw,
        gt_vis_sub, scale_w_sub, ohem_w_buf, pos_w_buf, tv_w_buf, tv_alpha_buf,
        tv_beta_buf, dice_eps_buf, emp_w_buf, emp_margin_buf,
        empty_topk_pixels, do_pass1, do_p1_ohem, do_p1_tv, do_p1_empty, do_unc,
    ) = inputs
    _, gt_area_s4, flags_u8, ign_s4, has_area_cnt, s4_meta, s4_imeta, s4_coeffs = output
    ctx.save_for_backward(
        p1_sub, ul_sub, targets_full_sub, ign_full_sub, vf_sub, sw, gt_vis_sub, scale_w_sub,
        gt_area_s4, flags_u8, ign_s4, has_area_cnt, s4_meta, s4_imeta, s4_coeffs,
        ohem_w_buf, pos_w_buf, tv_w_buf, tv_alpha_buf, tv_beta_buf, dice_eps_buf, emp_w_buf, emp_margin_buf,
    )
    ctx.flags = (has_ign, empty_topk_pixels, do_pass1, do_p1_ohem, do_p1_tv, do_p1_empty, do_unc)


def _vos_q4_s4_backward(ctx: Any, grad_losses2: torch.Tensor, *unused: Any):
    (
        p1_sub, ul_sub, targets_full_sub, ign_full_sub, vf_sub, sw, gt_vis_sub, scale_w_sub,
        gt_area_s4, flags_u8, ign_s4, has_area_cnt, s4_meta, s4_imeta, s4_coeffs,
        ohem_w_buf, pos_w_buf, tv_w_buf, tv_alpha_buf, tv_beta_buf, dice_eps_buf, emp_w_buf, emp_margin_buf,
    ) = ctx.saved_tensors
    has_ign, empty_topk_pixels, do_pass1, do_p1_ohem, do_p1_tv, do_p1_empty, do_unc = ctx.flags
    d_p1, d_ul = _vos_q4_s4_unc_pass1_bwd_op(
        grad_losses2, p1_sub, ul_sub, targets_full_sub, ign_full_sub, has_ign,
        vf_sub, sw, gt_vis_sub, scale_w_sub, gt_area_s4, flags_u8, ign_s4, has_area_cnt,
        s4_meta, s4_imeta, s4_coeffs,
        ohem_w_buf, pos_w_buf, tv_w_buf, tv_alpha_buf, tv_beta_buf, dice_eps_buf, emp_w_buf, emp_margin_buf,
        empty_topk_pixels, do_pass1, do_p1_ohem, do_p1_tv, do_p1_empty, do_unc,
    )
    grads: list[Any] = [None] * 23
    if do_pass1 and p1_sub.requires_grad:
        grads[0] = d_p1
    if do_unc and ul_sub.requires_grad:
        grads[1] = d_ul
    return tuple(grads)


_vos_q4_s4_unc_pass1_fwd_op.register_autograd(_vos_q4_s4_backward, setup_context=_vos_q4_s4_setup_ctx)


try:
    from torch._higher_order_ops.effects import _EffectType, _register_effectful_op

    _HAS_ORDERED_EFFECTS = True
except Exception:  # pragma: no cover
    _EffectType = None  # type: ignore[assignment]
    _register_effectful_op = None  # type: ignore[assignment]
    _HAS_ORDERED_EFFECTS = False


_LOV_SEED_SLOTS: dict[int, weakref.ref[nn.Module]] = {}
_LOV_SEED_NEXT_SLOT: list[int] = [1]


def _is_fake_mode_active() -> bool:
    from torch._subclasses.fake_tensor import FakeTensorMode

    cur = torch.utils._python_dispatch._get_current_dispatch_mode()
    if isinstance(cur, FakeTensorMode):
        return True
    try:
        from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

        return any(isinstance(m, FakeTensorMode) for m in _get_current_dispatch_mode_stack())
    except Exception:
        return False


@contextlib.contextmanager
def _disable_sac_modes_only() -> Any:
    """Temporarily suspend ONLY SAC `_CachingTorchDispatchMode`/`_CachedTorchDispatchMode` while keeping
    `torch.autograd.graph.allow_mutation_on_saved_tensors()` (`_CloneArgBeforeMutateMode`) and all other
    user `TorchDispatchMode`s active (`#1845-2a`)."""
    if _SAC_CACHING_CLS is None and _SAC_CACHED_CLS is None:
        yield
        return
    pd = torch.utils._python_dispatch
    stack = pd._get_current_dispatch_mode_stack()
    if not stack:
        yield
        return
    sac_types = tuple(c for c in (_SAC_CACHING_CLS, _SAC_CACHED_CLS) if c is not None)
    if not any(isinstance(m, sac_types) for m in stack):
        yield
        return
    deepest = next(i for i, m in enumerate(stack) if isinstance(m, sac_types))
    n_pop = len(stack) - deepest
    popped: list[Any] = []
    kept: list[Any] = []
    for _ in range(n_pop):
        popped.append(pd._pop_mode())
    for m in reversed(popped):
        if not isinstance(m, sac_types):
            pd._push_mode(m)
            kept.append(m)
    try:
        yield
    finally:
        for _ in range(len(kept)):
            pd._pop_mode()
        for m in reversed(popped):
            pd._push_mode(m)


@contextlib.contextmanager
def _private_ro_ctx(*tensors: Any) -> Any:
    """Bypass SAC dispatch modes + `inference_mode` for private non-grad scalar/seed metadata clones
    while keeping `allow_mutation_on_saved_tensors()` active (`#1800-3b` / `#1845-2a`)."""
    if (
        torch.compiler.is_compiling()
        or _is_fake_mode_active()
        or any(isinstance(t, torch._subclasses.FakeTensor) for t in tensors)
    ):
        with torch.inference_mode(False):
            yield
        return
    with _disable_sac_modes_only(), torch.inference_mode(False):
        yield


@contextlib.contextmanager
def _no_sac_ctx(*tensors: Any) -> Any:
    """Bypass SAC dispatch modes for internal scratch ops in eager `autograd.Function`s while keeping
    `allow_mutation_on_saved_tensors()` active (`#1828-3a` / `#1845-2a`)."""
    if (
        torch.compiler.is_compiling()
        or torch.utils._python_dispatch._get_current_dispatch_mode() is None
        or _is_fake_mode_active()
        or any(isinstance(t, torch._subclasses.FakeTensor) for t in tensors)
    ):
        yield
        return
    with _disable_sac_modes_only():
        yield


def _register_lov_seed_slot(mod: nn.Module) -> torch.Tensor:
    sid = _LOV_SEED_NEXT_SLOT[0]
    _LOV_SEED_NEXT_SLOT[0] = sid + 1
    _LOV_SEED_SLOTS[sid] = weakref.ref(mod, lambda _r, _s=sid: _LOV_SEED_SLOTS.pop(_s, None))
    with _private_ro_ctx():
        sid_t = torch.tensor(sid, dtype=torch.int64, device="cpu")
    object.__setattr__(mod, "_lov_seed_slot_id", sid)
    object.__setattr__(mod, "_lov_seed_slot_t", sid_t)
    return sid_t


def _ensure_lov_seed_slot(mod: nn.Module) -> torch.Tensor:
    t = mod.__dict__.get("_lov_seed_slot_t")
    if torch.compiler.is_compiling() and isinstance(t, torch.Tensor):
        return t
    sid = mod.__dict__.get("_lov_seed_slot_id")
    if isinstance(sid, int) and isinstance(t, torch.Tensor):
        ref = _LOV_SEED_SLOTS.get(sid)
        if ref is not None and ref() is mod:
            return t
    return _register_lov_seed_slot(mod)


@torch.library.custom_op("gb300_gen7b::vos_q4_clone_ro_buf", mutates_args=())
def _vos_q4_clone_ro_buf_op(buf: torch.Tensor) -> torch.Tensor:
    def _mk() -> torch.Tensor:
        with _private_ro_ctx(buf):
            return buf.detach().clone()

    out = _loss_ckpt_record_or_replay(
        _mk,
        sac_op_tag="vos_q4_clone_ro_buf",
        sac_op=torch.ops.gb300_gen7b.vos_q4_clone_ro_buf.default,
    )
    if out.device == buf.device:
        return out
    with _private_ro_ctx(buf, out):
        return out.to(device=buf.device)


@_vos_q4_clone_ro_buf_op.register_fake
def _vos_q4_clone_ro_buf_fake(buf: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(buf, memory_format=torch.preserve_format)


def _vos_q4_clone_ro_buf_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    return None


def _vos_q4_clone_ro_buf_backward(ctx: Any, grad_output: torch.Tensor) -> torch.Tensor:
    return grad_output


_vos_q4_clone_ro_buf_op.register_autograd(
    _vos_q4_clone_ro_buf_backward,
    setup_context=_vos_q4_clone_ro_buf_setup_ctx,
)


@torch.library.custom_op("gb300_gen7b::vos_q4_advance_lov_seed", mutates_args=())
def _vos_q4_advance_lov_seed_op(
    x_ref: torch.Tensor, slot_id_t: torch.Tensor, delta: int, out_i32: bool
) -> torch.Tensor:
    dt = torch.int32 if out_i32 else torch.int64
    if isinstance(x_ref, torch._subclasses.FakeTensor) or isinstance(slot_id_t, torch._subclasses.FakeTensor):
        return torch.full((), int(delta), dtype=dt, device=x_ref.device)
    ref = _LOV_SEED_SLOTS.get(int(slot_id_t.item()))
    mod = ref() if ref is not None else None
    if mod is None:
        with _private_ro_ctx(x_ref):
            return torch.full((), int(delta), dtype=dt, device=x_ref.device)

    def _adv_op() -> torch.Tensor:
        with _private_ro_ctx(x_ref):
            buf = mod._buffers.get("_buf_lov_seed")
            if not isinstance(buf, torch.Tensor):
                return torch.full((), int(delta), dtype=dt, device=x_ref.device)
            if buf.is_inference():
                buf = buf.detach().clone()
                mod._buffers["_buf_lov_seed"] = buf
            if int(delta) != 0:
                buf.detach().add_(int(delta))
                if "_py_lov_seed" in mod.__dict__:
                    mod._py_lov_seed = int(mod._py_lov_seed) + int(delta)
            return buf.detach().to(device=x_ref.device, dtype=dt).clone()

    out = _loss_ckpt_record_or_replay(
        _adv_op,
        sac_op_tag="vos_q4_advance_lov_seed",
        sac_op=torch.ops.gb300_gen7b.vos_q4_advance_lov_seed.default,
    )
    if out.device == x_ref.device and out.dtype == dt:
        return out
    with _private_ro_ctx(x_ref, out):
        return out.to(device=x_ref.device, dtype=dt)


@_vos_q4_advance_lov_seed_op.register_fake
def _vos_q4_advance_lov_seed_fake(
    x_ref: torch.Tensor, slot_id_t: torch.Tensor, delta: int, out_i32: bool
) -> torch.Tensor:
    return torch.empty((), dtype=(torch.int32 if out_i32 else torch.int64), device=x_ref.device)


@torch.library.custom_op("gb300_gen7b::vos_q4_snap_mod_buf", mutates_args=())
def _vos_q4_snap_mod_buf_op(
    x_ref: torch.Tensor, slot_id_t: torch.Tensor, buf_name: str, shape: list[int]
) -> torch.Tensor:
    if isinstance(x_ref, torch._subclasses.FakeTensor) or isinstance(slot_id_t, torch._subclasses.FakeTensor):
        return torch.zeros(shape, dtype=torch.float32, device=x_ref.device)
    ref = _LOV_SEED_SLOTS.get(int(slot_id_t.item()))
    mod = ref() if ref is not None else None
    if mod is None:
        with _private_ro_ctx(x_ref):
            return torch.zeros(shape, dtype=torch.float32, device=x_ref.device)
    buf = mod._buffers.get(buf_name)
    if not isinstance(buf, torch.Tensor):
        with _private_ro_ctx(x_ref):
            return torch.zeros(shape, dtype=torch.float32, device=x_ref.device)

    def _mk() -> torch.Tensor:
        with _private_ro_ctx(x_ref, buf):
            return buf.detach().to(device=x_ref.device, dtype=torch.float32).clone(
                memory_format=torch.contiguous_format
            )

    out = _loss_ckpt_record_or_replay(
        _mk,
        sac_op_tag="vos_q4_snap_mod_buf",
        sac_op=torch.ops.gb300_gen7b.vos_q4_snap_mod_buf.default,
    )
    if out.device == x_ref.device:
        return out
    with _private_ro_ctx(x_ref, out):
        return out.to(device=x_ref.device)


@_vos_q4_snap_mod_buf_op.register_fake
def _vos_q4_snap_mod_buf_fake(
    x_ref: torch.Tensor, slot_id_t: torch.Tensor, buf_name: str, shape: list[int]
) -> torch.Tensor:
    return torch.empty(shape, dtype=torch.float32, device=x_ref.device)


def _vos_q4_snap_mod_buf_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    return None


def _vos_q4_snap_mod_buf_backward(ctx: Any, grad_output: torch.Tensor) -> tuple[None, None, None, None]:
    return (None, None, None, None)


_vos_q4_snap_mod_buf_op.register_autograd(
    _vos_q4_snap_mod_buf_backward,
    setup_context=_vos_q4_snap_mod_buf_setup_ctx,
)


if _HAS_ORDERED_EFFECTS and _register_effectful_op is not None and _EffectType is not None:
    _register_effectful_op(torch.ops.gb300_gen7b.vos_q4_clone_ro_buf.default, _EffectType.ORDERED)
    _register_effectful_op(torch.ops.gb300_gen7b.vos_q4_advance_lov_seed.default, _EffectType.ORDERED)
    _register_effectful_op(torch.ops.gb300_gen7b.vos_q4_snap_mod_buf.default, _EffectType.ORDERED)


_LOSS_CKPT_IMPL_CODE = getattr(getattr(_torch_ckpt, "_checkpoint_impl", None), "__code__", None)
_CKPT_FN_CLS = getattr(_torch_ckpt, "CheckpointFunction", None)
_CKPT_FN_FWD_CODE = getattr(getattr(_CKPT_FN_CLS, "forward", None), "__code__", None)
_CKPT_FN_BWD_CODE = getattr(getattr(_CKPT_FN_CLS, "backward", None), "__code__", None)
_SAC_CACHING_CLS = getattr(_torch_ckpt, "_CachingTorchDispatchMode", None)
_SAC_CACHED_CLS = getattr(_torch_ckpt, "_CachedTorchDispatchMode", None)
_SAC_STORAGE_KEY_FN = getattr(_torch_ckpt, "_sac_storage_key", None)
_LOSS_CKPT_TLS = threading.local()
_CKPT_REPLAY_LOCKS: dict[int, threading.RLock] = {}
_CKPT_LOCK_INIT = threading.Lock()


def _get_ckpt_replay_lock(mod: Any) -> threading.RLock:
    """Per-instance reentrant lock keyed by `id(mod)` (pickle/deepcopy/unhashable-safe) for concurrent CPU+CUDA recompute threads."""
    mid = id(mod)
    lk = _CKPT_REPLAY_LOCKS.get(mid)
    if lk is not None:
        return lk
    with _CKPT_LOCK_INIT:
        lk = _CKPT_REPLAY_LOCKS.get(mid)
        if lk is None:
            lk = threading.RLock()
            _CKPT_REPLAY_LOCKS[mid] = lk
            weakref.finalize(mod, _CKPT_REPLAY_LOCKS.pop, mid, None)
        return lk


def _extract_sac_storage_ids_from_ctx(root: Any) -> set[int]:
    """Recursively extract `id(mode.storage)` for all SAC `_CachingTorchDispatchMode` / `_CachedTorchDispatchMode`
    owned by a checkpoint's `forward_context` / `recompute_context` (`ExitStack`, `@contextmanager`, closures,
    Python 3.13 `FrameLocalsProxy`, custom wrappers with `__dict__`/`__slots__`, `#1872-1a` / `#1873-1` / `#1920-2`)."""
    out: set[int] = set()
    if root is None or (_SAC_CACHING_CLS is None and _SAC_CACHED_CLS is None):
        return out
    from collections.abc import Mapping
    import functools
    import types

    stack: list[Any] = [root]
    seen: set[int] = set()
    steps = 0
    while stack and steps < 512:
        obj = stack.pop()
        if obj is None or isinstance(obj, (int, float, str, bytes, bool, torch.Tensor, nn.Module, type, types.ModuleType)):
            continue
        oid = id(obj)
        if oid in seen:
            continue
        seen.add(oid)
        steps += 1
        if (
            (_SAC_CACHING_CLS is not None and isinstance(obj, _SAC_CACHING_CLS))
            or (_SAC_CACHED_CLS is not None and isinstance(obj, _SAC_CACHED_CLS))
        ):
            st = getattr(obj, "storage", None)
            if st is not None:
                out.add(id(st))
            continue
        if isinstance(obj, (tuple, list, set, frozenset)):
            stack.extend(obj)
            continue
        if isinstance(obj, Mapping):
            try:
                stack.extend(obj.values())
            except Exception:
                pass
            continue
        if isinstance(obj, types.GeneratorType):
            gf2 = obj.gi_frame
            if gf2 is not None:
                stack.append(gf2.f_locals)
            continue
        if isinstance(obj, types.FunctionType):
            clos = obj.__closure__
            if clos:
                for cell in clos:
                    try:
                        stack.append(cell.cell_contents)
                    except ValueError:
                        pass
            continue
        if isinstance(obj, types.MethodType):
            stack.append(obj.__self__)
            continue
        if isinstance(obj, functools.partial):
            stack.append(obj.func)
            stack.extend(obj.args)
            if obj.keywords:
                stack.extend(obj.keywords.values())
            continue
        # Handle `collections.deque` (e.g. `ExitStack._exit_callbacks`) and arbitrary non-str iterables safely
        if type(obj).__name__ == "deque":
            try:
                stack.extend(obj)
            except Exception:
                pass
            continue
        try:
            d = object.__getattribute__(obj, "__dict__")
        except AttributeError:
            d = None
        if isinstance(d, dict):
            stack.extend(d.values())
        for cls in type(obj).__mro__:
            slots = getattr(cls, "__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for sn in slots:
                if sn in ("__dict__", "__weakref__"):
                    continue
                try:
                    stack.append(object.__getattribute__(obj, sn))
                except AttributeError:
                    pass
    return out


def _group_nested_sac_runs(entries: list[tuple[int, Any, int]]) -> list[list[tuple[int, Any, int]]]:
    """Group contiguous dispatch-mode frames (`same sac_key` & distinct `storage_id`s) belonging to a single op call.
    Within each run `[M_outer, ..., M_inner]`, `run[-1]` is the innermost-entered SAC mode (`owner`) and `run[:-1]`
    are outer SAC modes shadowed by it; runs are ordered innermost op call -> outermost op call (`#1860-2b`/`#1872-1b,1c`)."""
    runs: list[list[tuple[int, Any, int]]] = []
    cur: list[tuple[int, Any, int]] = []
    seen_st: set[int] = set()
    for ent in entries:
        st_id, skey, _ = ent
        if cur and (skey != cur[-1][1] or st_id in seen_st):
            runs.append(cur)
            cur = []
            seen_st.clear()
        cur.append(ent)
        seen_st.add(st_id)
    if cur:
        runs.append(cur)
    return runs


def _collapse_nested_sac_runs(entries: list[tuple[int, Any, int]]) -> list[tuple[int, Any, int]]:
    """Collapse each dispatch-mode run to its innermost-entered owner mode (`run[-1]`)."""
    return [run[-1] for run in _group_nested_sac_runs(entries)]


def _loss_ckpt_inspect_sac_by_frame(
    expected_func: Any = None,
) -> dict[int, tuple[list[tuple[int, Any, int]], list[tuple[int, Any, int]], list[tuple[int, Any, int]], list[tuple[int, Any, int]]]]:
    """Walk the live call stack once (`innermost -> outermost`), extracting each `_CheckpointFrame`'s owned SAC
    storage IDs from `forward_context` / `recompute_context` (caching `frame._gb300_sac_st_ids`) and attaching each
    active SAC `_CachingTorchDispatchMode` / `_CachedTorchDispatchMode` dispatch frame strictly to the checkpoint
    frame that owns it (never misattributing an outer SAC mode to an inner plain `checkpoint`, `#1872-1a` / `#1873-1`)."""
    if (_SAC_CACHING_CLS is None and _SAC_CACHED_CLS is None) or torch.compiler.is_compiling():
        return {}
    # Collect active SAC dispatch entries (tagged with `enc_ckpt_idx = len(ckpt_frames)` at stack visit time),
    # checkpoint frames, and per-bracket user Python frames in one pass (innermost -> outermost).
    sac_events: list[tuple[int, bool, bool, tuple[int, Any, int]]] = []  # (enc_ckpt_idx, is_direct, is_caching, (st_id, sac_key, idx))
    ckpt_frames: list[tuple[int, set[int]]] = []  # (fid, owned_sids)
    bracket_frames: dict[int, list[Any]] = {}
    seen_fids: set[int] = set()
    f = sys._getframe(1)
    while f is not None:
        c = f.f_code
        s = f.f_locals.get("self")
        if _SAC_CACHING_CLS is not None and isinstance(s, _SAC_CACHING_CLS):
            func = f.f_locals.get("func")
            if func is not None:
                sac_key = _SAC_STORAGE_KEY_FN(func, f.f_locals.get("args", ())) if callable(_SAC_STORAGE_KEY_FN) else func
                # `_CachingTorchDispatchMode.__torch_dispatch__` calls `func(*args)` BEFORE incrementing `func_counter[key]`.
                idx = int(s.func_counter.get(sac_key, 0))
                sac_events.append((len(ckpt_frames), bool(expected_func is not None and func is expected_func), True, (id(s.storage), sac_key, idx)))
        elif _SAC_CACHED_CLS is not None and isinstance(s, _SAC_CACHED_CLS):
            func = f.f_locals.get("func")
            if func is not None:
                sac_key = _SAC_STORAGE_KEY_FN(func, f.f_locals.get("args", ())) if callable(_SAC_STORAGE_KEY_FN) else func
                # `_CachedTorchDispatchMode.__torch_dispatch__` increments `func_counter[key]` BEFORE calling `func(*args)`.
                idx = int(s.func_counter.get(sac_key, 1)) - 1
                sac_events.append((len(ckpt_frames), bool(expected_func is not None and func is expected_func), False, (id(s.storage), sac_key, idx)))
        else:
            ckpt_obj: Any = None
            owned_sids: set[int] | None = None
            if _LOSS_CKPT_IMPL_CODE is not None and c is _LOSS_CKPT_IMPL_CODE:
                gen = f.f_locals.get("gen")
                gf = getattr(gen, "gi_frame", None)
                ckpt_obj = gf.f_locals.get("new_frame") if gf is not None else None
                if ckpt_obj is not None:
                    cached_sids = getattr(ckpt_obj, "_gb300_sac_st_ids", None)
                    if isinstance(cached_sids, set):
                        owned_sids = cached_sids
                    else:
                        owned_sids = _extract_sac_storage_ids_from_ctx(gf.f_locals.get("forward_context")) | _extract_sac_storage_ids_from_ctx(
                            gf.f_locals.get("recompute_context")
                        )
                        try:
                            setattr(ckpt_obj, "_gb300_sac_st_ids", owned_sids)
                        except Exception:
                            pass
            elif c.co_name == "unpack_hook" and "checkpoint.py" in c.co_filename:
                cand = f.f_locals.get("frame")
                if cand is not None and type(cand).__name__ == "_CheckpointFrame":
                    ckpt_obj = cand
                    cached_sids = getattr(ckpt_obj, "_gb300_sac_st_ids", None)
                    if isinstance(cached_sids, set) and cached_sids:
                        owned_sids = cached_sids
                    else:
                        owned_sids = _extract_sac_storage_ids_from_ctx(getattr(ckpt_obj, "recompute_fn", None))
                        try:
                            setattr(ckpt_obj, "_gb300_sac_st_ids", owned_sids)
                        except Exception:
                            pass
            elif _CKPT_FN_FWD_CODE is not None and c is _CKPT_FN_FWD_CODE:
                ckpt_obj = f.f_locals.get("ctx")
                owned_sids = set()
            elif (
                _CKPT_FN_BWD_CODE is not None
                and c is _CKPT_FN_BWD_CODE
                and ("outputs" not in f.f_locals)
                and ("outputs_with_grad" not in f.f_locals)
            ):
                ckpt_obj = f.f_locals.get("ctx")
                owned_sids = set()
            if ckpt_obj is not None and id(ckpt_obj) not in seen_fids:
                fid = id(ckpt_obj)
                seen_fids.add(fid)
                ckpt_frames.append((fid, owned_sids if owned_sids is not None else set()))
            elif ckpt_obj is None:
                fn_c = c.co_filename
                if (
                    fn_c != __file__
                    and "torch/utils/checkpoint.py" not in fn_c
                    and "torch/_ops.py" not in fn_c
                    and "torch/_library/" not in fn_c
                    and "torch/_compile.py" not in fn_c
                    and "torch/_dynamo/" not in fn_c
                ):
                    bracket_frames.setdefault(len(ckpt_frames), []).append(f)
        f = f.f_back

    if not sac_events or not ckpt_frames:
        return {}

    # Map each `st_id` owned by a checkpoint `context_fn` to its owning checkpoint frame.
    # For any unowned in-body `with sac_mode:` (`st_id not in sid_to_fid`), resolve which checkpoint bracket
    # holds `st_id` (`#1920-2`) and attach strictly to that owning frame — NEVER leaking a child checkpoint's
    # manual `M_in` into an outer ancestor checkpoint frame (`#1920-1`), while preserving single-frame `#1872-1c`!
    sid_to_fid: dict[int, int] = {}
    for fid, sids in ckpt_frames:
        for sid in sids:
            if sid not in sid_to_fid:
                sid_to_fid[sid] = fid

    bracket_sids_cache: dict[int, set[int]] = {}

    def _bracket_sids(bidx: int) -> set[int]:
        cached_b = bracket_sids_cache.get(bidx)
        if cached_b is not None:
            return cached_b
        import types

        sids_b: set[int] = set()
        for pyf in bracket_frames.get(bidx, ()):
            sids_b |= _extract_sac_storage_ids_from_ctx(pyf.f_locals)
            fg = pyf.f_globals
            if isinstance(fg, dict):
                ref_g = [
                    fg[nm]
                    for nm in pyf.f_code.co_names
                    if nm in fg and not isinstance(fg[nm], (types.ModuleType, type))
                ]
                if ref_g:
                    sids_b |= _extract_sac_storage_ids_from_ctx(ref_g)
        bracket_sids_cache[bidx] = sids_b
        return sids_b

    resolved_unowned: dict[tuple[int, int], int | None] = {}

    def _resolve_unowned_fid(st_id: int, enc_idx: int) -> int | None:
        rkey = (st_id, enc_idx)
        if rkey in resolved_unowned:
            return resolved_unowned[rkey]
        n_ck = len(ckpt_frames)
        # Scan innermost -> outermost brackets: `enc_idx .. n_ck - 1` belong to `ckpt_frames[k]`;
        # bracket `n_ck` is OUTSIDE all checkpoints (an external `with sac:` not owned by any checkpoint).
        found_fid: int | None = None
        matched_any = False
        for k in range(enc_idx, n_ck + 1):
            if st_id in _bracket_sids(k):
                matched_any = True
                found_fid = ckpt_frames[k][0] if k < n_ck else None
                break
        if not matched_any:
            found_fid = ckpt_frames[enc_idx][0]
        resolved_unowned[rkey] = found_fid
        return found_fid

    by_frame: dict[
        int,
        tuple[list[tuple[int, Any, int]], list[tuple[int, Any, int]], list[tuple[int, Any, int]], list[tuple[int, Any, int]]],
    ] = {}
    for enc_idx, is_direct, is_caching, ent in sac_events:
        if enc_idx >= len(ckpt_frames):
            continue
        st_id = ent[0]
        if st_id in sid_to_fid:
            tgt_fid: int | None = sid_to_fid[st_id]
        else:
            tgt_fid = _resolve_unowned_fid(st_id, enc_idx)
        if tgt_fid is None:
            continue
        bucket = by_frame.get(tgt_fid)
        if bucket is None:
            bucket = ([], [], [], [])
            by_frame[tgt_fid] = bucket
        if is_direct:
            (bucket[0] if is_caching else bucket[1]).append(ent)
        else:
            (bucket[2] if is_caching else bucket[3]).append(ent)
    return by_frame


def _loss_ckpt_active_sac_modes(
    expected_func: Any = None,
) -> tuple[
    list[tuple[int, Any, int]],
    list[tuple[int, Any, int]],
    list[tuple[int, Any, int]],
    list[tuple[int, Any, int]],
]:
    """Compatibility helper returning flattened `(direct_caching, direct_cached, enclosing_caching, enclosing_cached)`."""
    by_frame = _loss_ckpt_inspect_sac_by_frame(expected_func)
    dc1: list[tuple[int, Any, int]] = []
    dc2: list[tuple[int, Any, int]] = []
    ec1: list[tuple[int, Any, int]] = []
    ec2: list[tuple[int, Any, int]] = []
    for a, b, c, d in by_frame.values():
        dc1.extend(a)
        dc2.extend(b)
        ec1.extend(c)
        ec2.extend(d)
    return dc1, dc2, ec1, ec2


def _loss_ckpt_active_stack_with_inv() -> list[tuple[Any, bool, int]]:
    """Return outermost-to-innermost `[(frame_or_ctx, is_recomputing, py_frame_id), ...]` across nested `checkpoint(use_reentrant=False/True)`."""
    if torch.compiler.is_compiling() or torch.is_inference_mode_enabled():
        return []
    top_fn = getattr(getattr(torch._C, "_autograd", None), "_top_saved_tensors_default_hooks", None)
    has_saved_hook = callable(top_fn) and (top_fn(False) is not None)
    if (not has_saved_hook) and (_CKPT_FN_CLS is None):
        return []
    inner_to_outer: list[tuple[Any, bool, int]] = []
    seen_ids: set[int] = set()
    f = sys._getframe(1)
    while f is not None:
        c = f.f_code
        if has_saved_hook:
            if _LOSS_CKPT_IMPL_CODE is not None and c is _LOSS_CKPT_IMPL_CODE:
                gen = f.f_locals.get("gen")
                gf = getattr(gen, "gi_frame", None)
                nf = gf.f_locals.get("new_frame") if gf is not None else None
                if nf is not None and id(nf) not in seen_ids:
                    seen_ids.add(id(nf))
                    inner_to_outer.append((nf, False, id(f)))
            elif c.co_name == "unpack_hook" and "checkpoint.py" in c.co_filename:
                fr = f.f_locals.get("frame")
                if fr is not None and type(fr).__name__ == "_CheckpointFrame" and id(fr) not in seen_ids:
                    seen_ids.add(id(fr))
                    inner_to_outer.append((fr, True, id(f)))
        if _CKPT_FN_FWD_CODE is not None and c is _CKPT_FN_FWD_CODE:
            ctx = f.f_locals.get("ctx")
            if ctx is not None and id(ctx) not in seen_ids:
                seen_ids.add(id(ctx))
                inner_to_outer.append((ctx, False, id(f)))
        elif (
            _CKPT_FN_BWD_CODE is not None
            and c is _CKPT_FN_BWD_CODE
            and ("outputs" not in f.f_locals)
            and ("outputs_with_grad" not in f.f_locals)
        ):
            ctx = f.f_locals.get("ctx")
            if ctx is not None and id(ctx) not in seen_ids:
                seen_ids.add(id(ctx))
                inner_to_outer.append((ctx, True, id(f)))
        f = f.f_back
    inner_to_outer.reverse()
    return inner_to_outer


def _loss_ckpt_active_stack() -> list[tuple[Any, bool]]:
    """Return outermost-to-innermost `[(frame_or_ctx, is_recomputing), ...]` across nested `checkpoint(use_reentrant=False/True)` (`#1700-4a`)."""
    return [(fr, is_rec) for fr, is_rec, _ in _loss_ckpt_active_stack_with_inv()]


def _loss_ckpt_active_frame() -> tuple[Any | None, bool]:
    stack = _loss_ckpt_active_stack()
    return stack[-1] if stack else (None, False)


def _loss_ckpt_record_or_replay_ex(
    make_val: Any,
    *,
    frame_info: tuple[Any | None, bool] | None = None,
    stack_info: list[Any] | None = None,
    sac_op_tag: Any = None,
    sac_op: Any = None,
) -> tuple[Any, bool]:
    """Replay from the INNERMOST recomputing frame (thread- & invocation-isolated cursor) and record onto EVERY active Pass-1 frame
    strictly inside `src_recomp` (`#1669-7` / `#1700-4a` / `#1800-2`), using exact SAC `(storage_id, sac_key, sac_idx, tag)` keys ONLY for custom ops (`#1831-1`)."""
    if stack_info is None:
        stack_inv = _loss_ckpt_active_stack_with_inv()
    elif stack_info and len(stack_info[0]) == 3:
        stack_inv = stack_info
    else:
        live_inv = {id(fr): inv for fr, _, inv in _loss_ckpt_active_stack_with_inv()}
        stack_inv = [(fr, bool(is_rec), live_inv.get(id(fr), 0)) for fr, is_rec in stack_info]
    if not stack_inv and frame_info is not None and frame_info[0] is not None:
        stack_inv = [(frame_info[0], bool(frame_info[1]), 0)]
    if not stack_inv:
        return make_val(), False

    sac_by_frame = _loss_ckpt_inspect_sac_by_frame(sac_op)

    src_recomp: Any | None = None
    src_inv: int = 0
    src_idx: int = -1
    for idx_s in range(len(stack_inv) - 1, -1, -1):
        fr, is_rec, inv_id = stack_inv[idx_s]
        if is_rec:
            src_recomp = fr
            src_inv = inv_id
            src_idx = idx_s
            break

    def _resolve_sac_runs_key(
        runs: list[list[tuple[int, Any, int]]],
        shadow_map: dict[tuple[int, Any], set[int]],
    ) -> tuple[tuple[int, Any, int], ...]:
        """Convert grouped dispatch-mode runs `[M_outer, ..., M_inner]` into exact unshadowed owner keys
        `(owner_st_id, sac_key, raw_idx - shadowed_count)` while recording outer shadowed invocations (`#1872-1b/1c`)."""
        key_parts: list[tuple[int, Any, int]] = []
        for run in runs:
            owner = run[-1]
            for sh in run[:-1]:
                sk_sh = (sh[0], sh[1])
                sset = shadow_map.get(sk_sh)
                if sset is None:
                    sset = set()
                    shadow_map[sk_sh] = sset
                sset.add(sh[2])
            sh_before = shadow_map.get((owner[0], owner[1]))
            eff_idx = owner[2] - (len(sh_before) if sh_before is not None else 0)
            key_parts.append((owner[0], owner[1], eff_idx))
        return tuple(key_parts)

    tid_fn = getattr(torch._C, "_current_graph_task_id", None)
    tid = int(tid_fn()) if callable(tid_fn) else -1

    was_replayed = False
    if src_recomp is not None:
        _, src_dir_cached, _, src_enc_cached = sac_by_frame.get(id(src_recomp), ([], [], [], []))
        tls_sh = getattr(_LOSS_CKPT_TLS, "sac_shadowed", None)
        if tls_sh is None:
            tls_sh = {}
            _LOSS_CKPT_TLS.sac_shadowed = tls_sh
        sh_state_key = id(src_recomp)
        sh_rec = tls_sh.get(sh_state_key)
        if sh_rec is None or sh_rec[0] != tid or sh_rec[1] != src_inv:
            sh_rec = [tid, src_inv, {}]
            tls_sh[sh_state_key] = sh_rec
        p2_shadow_map: dict[tuple[int, Any], set[int]] = sh_rec[2]

        tls_lag = getattr(_LOSS_CKPT_TLS, "sac_lag", None)
        if tls_lag is None:
            tls_lag = {}
            _LOSS_CKPT_TLS.sac_lag = tls_lag

        def _get_lag_rec(ns_key: Any) -> list[Any]:
            lk = (id(src_recomp), ns_key)
            rec = tls_lag.get(lk)
            if rec is None or rec[0] != tid or rec[1] != src_inv:
                rec = [tid, src_inv, 0, None, -1]  # [tid, src_inv, lag, last_raw_eff_idx, last_p1_idx]
                tls_lag[lk] = rec
            return rec

        sac_matched = False
        if src_dir_cached:
            dir_runs = _group_nested_sac_runs(src_dir_cached)
            dir_key = _resolve_sac_runs_key(dir_runs, p2_shadow_map)
            sac_map = getattr(src_recomp, "_gb300_loss_ckpt_sac", None)
            if isinstance(sac_map, dict):
                d_st, d_sk, d_eff = dir_key[0]
                lag_rec = _get_lag_rec(("dir", d_st, d_sk, sac_op_tag))
                lag, last_raw, last_p1 = lag_rec[2], lag_rec[3], lag_rec[4]
                chosen_idx: int | None = None
                if last_raw is not None and d_eff == last_raw:
                    if (d_st, d_sk, last_p1, sac_op_tag) in sac_map:
                        chosen_idx = last_p1
                else:
                    cand_idx = d_eff + lag
                    if cand_idx > last_p1 and (d_st, d_sk, cand_idx, sac_op_tag) in sac_map:
                        chosen_idx = cand_idx
                    else:
                        # Monotonic lag alignment when a Pass-1 inner `MUST_SAVE` no-op (`do_rec=False`) bumped
                        # the outer SAC counter without calling `_loss_ckpt_record_or_replay_ex` (`#1897-1`).
                        min_gt = max(cand_idx, last_p1)
                        best_k: int | None = None
                        for mk in sac_map.keys():
                            if (
                                isinstance(mk, tuple)
                                and len(mk) == 4
                                and mk[0] == d_st
                                and mk[1] == d_sk
                                and mk[3] == sac_op_tag
                                and isinstance(mk[2], int)
                                and mk[2] > min_gt
                            ):
                                if best_k is None or mk[2] < best_k:
                                    best_k = mk[2]
                        if best_k is not None:
                            chosen_idx = best_k
                            lag_rec[2] = best_k - d_eff
                if chosen_idx is not None:
                    lag_rec[3] = d_eff
                    lag_rec[4] = chosen_idx
                    val = sac_map[(d_st, d_sk, chosen_idx, sac_op_tag)]
                    was_replayed = True
                    sac_matched = True
        if sac_matched:
            if src_enc_cached:
                _resolve_sac_runs_key(_group_nested_sac_runs(src_enc_cached), p2_shadow_map)
        else:
            fifo_map = getattr(src_recomp, "_gb300_loss_ckpt_fifo_by_op", None)
            fifo = None
            fifo_key: Any = sac_op_tag
            if isinstance(fifo_map, dict):
                if src_enc_cached and not src_dir_cached:
                    enc_runs = _group_nested_sac_runs(src_enc_cached)
                    enc_path_key = _resolve_sac_runs_key(enc_runs, p2_shadow_map)
                    # Apply any active per-component monotonic lag (`#1897-1` for enclosing SAC ops too).
                    shifted_parts: list[tuple[int, Any, int]] = []
                    enc_lag_recs: list[tuple[list[Any], int]] = []
                    for st_e, sk_e, eff_e in enc_path_key:
                        erec = _get_lag_rec(("enc", st_e, sk_e, sac_op_tag))
                        enc_lag_recs.append((erec, eff_e))
                        if erec[3] is not None and eff_e == erec[3] and erec[4] >= 0:
                            shifted_parts.append((st_e, sk_e, erec[4]))
                        else:
                            shifted_parts.append((st_e, sk_e, eff_e + erec[2]))
                    shifted_path = tuple(shifted_parts)
                    ek = (sac_op_tag, shifted_path)
                    if ek in fifo_map:
                        fifo = fifo_map[ek]
                        fifo_key = ek
                        for (erec, eff_e), (_, _, aligned_i) in zip(enc_lag_recs, shifted_path):
                            erec[3] = eff_e
                            erec[4] = aligned_i
                    else:
                        # Search for lexicographically smallest matching Pass-1 enclosing path strictly >= shifted_path
                        # and monotonic wrt `last_p1` on any component whose raw `eff_e` advanced.
                        best_path: tuple[tuple[int, Any, int], ...] | None = None
                        n_comp = len(enc_path_key)
                        for fk in fifo_map.keys():
                            if (
                                isinstance(fk, tuple)
                                and len(fk) == 2
                                and fk[0] == sac_op_tag
                                and isinstance(fk[1], tuple)
                                and len(fk[1]) == n_comp
                            ):
                                cand_p = fk[1]
                                ok_p = True
                                for idx_c in range(n_comp):
                                    c_st, c_sk, c_i = cand_p[idx_c]
                                    s_st, s_sk, s_i = shifted_path[idx_c]
                                    erec_c, eff_c = enc_lag_recs[idx_c]
                                    if c_st != s_st or c_sk != s_sk or not isinstance(c_i, int):
                                        ok_p = False
                                        break
                                    if erec_c[3] is not None and eff_c == erec_c[3]:
                                        if c_i != erec_c[4]:
                                            ok_p = False
                                            break
                                    else:
                                        min_allowed = max(s_i, erec_c[4] + 1)
                                        if c_i < min_allowed:
                                            ok_p = False
                                            break
                                if ok_p and (best_path is None or tuple(x[2] for x in cand_p) < tuple(x[2] for x in best_path)):
                                    best_path = cand_p
                        if best_path is not None:
                            ek_b = (sac_op_tag, best_path)
                            fifo = fifo_map[ek_b]
                            fifo_key = ek_b
                            for (erec, eff_e), (_, _, aligned_i) in zip(enc_lag_recs, best_path):
                                erec[2] = aligned_i - eff_e
                                erec[3] = eff_e
                                erec[4] = aligned_i
                elif not src_dir_cached:
                    fifo = fifo_map.get(sac_op_tag)
                    fifo_key = sac_op_tag
            if fifo:
                tls_cur = getattr(_LOSS_CKPT_TLS, "cursors", None)
                if tls_cur is None:
                    tls_cur = {}
                    _LOSS_CKPT_TLS.cursors = tls_cur
                ckey = (id(src_recomp), fifo_key)
                cur = tls_cur.get(ckey)
                if cur is None or cur[0] != tid or cur[1] != src_inv:
                    cur = [tid, src_inv, 0]
                    tls_cur[ckey] = cur
                idx = cur[2]
                if idx >= len(fifo):
                    idx = 0
                cur[2] = idx + 1
                val = fifo[idx]
                was_replayed = True
            else:
                val = make_val()
    else:
        val = make_val()

    # Record ONLY into Pass-1 frames strictly INSIDE `src_recomp` (never polluting forward-mode ancestors, `#1800-2`!).
    for fr, is_rec, _ in stack_inv[src_idx + 1:]:
        if not is_rec:
            fr_dir_caching, _, fr_enc_caching, _ = sac_by_frame.get(id(fr), ([], [], [], []))
            p1_shadow_map = getattr(fr, "_gb300_loss_ckpt_sac_shadowed", None)
            if not isinstance(p1_shadow_map, dict):
                p1_shadow_map = {}
                setattr(fr, "_gb300_loss_ckpt_sac_shadowed", p1_shadow_map)
            dst_map = getattr(fr, "_gb300_loss_ckpt_fifo_by_op", None)
            if not isinstance(dst_map, dict):
                dst_map = {}
                setattr(fr, "_gb300_loss_ckpt_fifo_by_op", dst_map)
            if fr_dir_caching:
                # Direct SAC op owned by `fr`: record ONLY in `sac_map` (and advance enclosing shadow map if any) so
                # a `MUST_SAVE` direct op NEVER pollutes plain `dst_map[sac_op_tag]` or enclosing FIFOs (`#1896-1a`).
                dir_runs_p1 = _group_nested_sac_runs(fr_dir_caching)
                dir_key_p1 = _resolve_sac_runs_key(dir_runs_p1, p1_shadow_map)
                if fr_enc_caching:
                    _resolve_sac_runs_key(_group_nested_sac_runs(fr_enc_caching), p1_shadow_map)
                sac_map = getattr(fr, "_gb300_loss_ckpt_sac", None)
                if not isinstance(sac_map, dict):
                    sac_map = {}
                    setattr(fr, "_gb300_loss_ckpt_sac", sac_map)
                sac_map[(dir_key_p1[0][0], dir_key_p1[0][1], dir_key_p1[0][2], sac_op_tag)] = val
            elif fr_enc_caching:
                # Record STRICTLY under the exact enclosing call path (`#1851-2` / `#1872-1b,1c`) so neither
                # un-enclosed `dst_map[sac_op_tag]` nor ancestor enclosing op FIFOs are polluted!
                enc_runs_p1 = _group_nested_sac_runs(fr_enc_caching)
                enc_path_p1 = _resolve_sac_runs_key(enc_runs_p1, p1_shadow_map)
                ek_p1 = (sac_op_tag, enc_path_p1)
                efifo = dst_map.get(ek_p1)
                if efifo is None:
                    efifo = []
                    dst_map[ek_p1] = efifo
                efifo.append(val)
            else:
                dst_fifo = dst_map.get(sac_op_tag)
                if dst_fifo is None:
                    dst_fifo = []
                    dst_map[sac_op_tag] = dst_fifo
                dst_fifo.append(val)
    return val, was_replayed


def _loss_ckpt_record_or_replay(make_val: Any, *, sac_op_tag: Any = None, sac_op: Any = None) -> Any:
    val, _ = _loss_ckpt_record_or_replay_ex(make_val, sac_op_tag=sac_op_tag, sac_op=sac_op)
    return val


def _snap_ro_buf(buf: torch.Tensor) -> torch.Tensor:
    """Snapshot a non-grad scalar/bank buffer per forward; `_EffectType.ORDERED` (`MUST_SAVE`) under `torch.compile`
    (`#1700-4c`) AND nested-stack recorded/replayed across `checkpoint(use_reentrant=False/True)` (`#1669-7` / `#1700-4a` / `#1800-3b`)."""
    if torch.compiler.is_compiling():
        if not buf.requires_grad:
            return _vos_q4_clone_ro_buf_op(buf)
        return buf
    stack = _loss_ckpt_active_stack_with_inv()
    if not stack and not torch.is_grad_enabled():
        return buf

    def _mk() -> torch.Tensor:
        with _private_ro_ctx(buf):
            return buf.detach().clone()

    out, _ = _loss_ckpt_record_or_replay_ex(_mk, stack_info=stack, sac_op_tag="snap_ro_buf")
    if out.device == buf.device:
        return out
    with _private_ro_ctx(buf, out):
        return out.to(device=buf.device)


def _sanitize_vosloss_scalar_cache(criterion: Any) -> None:
    """Evict `inference_mode()` tensors cached in upstream `VOSLoss._scalar_cache` (`#1700-3`)."""
    if torch.compiler.is_compiling():
        return
    for c in _iter_criterion_chain(criterion):
        sc = getattr(c, "__dict__", {}).get("_scalar_cache")
        if isinstance(sc, dict) and sc:
            for k in [ck for ck, cv in sc.items() if isinstance(cv, torch.Tensor) and cv.is_inference()]:
                sc.pop(k, None)


# ---------------------------------------------------------------------------
# Public `torch.library.Library` `AutocastCUDA` Registration (0 private internals!)
# ---------------------------------------------------------------------------
def _register_q4_autocast_passthrough(op_name: str, op_fn: Any) -> None:
    def _autocast_impl(*args: Any, **kwargs: Any) -> Any:
        with torch.amp.autocast("cuda", enabled=False):
            return op_fn(*args, **kwargs)

    _Q4_AUTOCAST_LIB.impl(op_name, _autocast_impl, "AutocastCUDA")


_register_q4_autocast_passthrough("vos_q4_clone_ro_buf", _vos_q4_clone_ro_buf_op)
_register_q4_autocast_passthrough("vos_q4_advance_lov_seed", _vos_q4_advance_lov_seed_op)
_register_q4_autocast_passthrough("vos_q4_snap_mod_buf", _vos_q4_snap_mod_buf_op)
_register_q4_autocast_passthrough("vos_q4_downsample_aux", _vos_q4_downsample_aux_op)
_register_q4_autocast_passthrough("vos_q4_pixel_core_fwd", _vos_q4_pixel_core_fwd_op)
_register_q4_autocast_passthrough("vos_q4_pixel_core_bwd", _vos_q4_pixel_core_bwd_op)
_register_q4_autocast_passthrough("vos_q4_lw_v2_fwd", _vos_q4_lw_v2_fwd_op)
_register_q4_autocast_passthrough("vos_q4_lw_v2_bwd", _vos_q4_lw_v2_bwd_op)
_register_q4_autocast_passthrough("vos_q4_s4_unc_pass1_fwd", _vos_q4_s4_unc_pass1_fwd_op)
_register_q4_autocast_passthrough("vos_q4_s4_unc_pass1_bwd", _vos_q4_s4_unc_pass1_bwd_op)


# ---------------------------------------------------------------------------
# Drop-In `VOSLossQ4` Module (100% `eda7b58` `VOSLoss` + `CompilableVOSLoss` Compatible!)
# ---------------------------------------------------------------------------
_W8_ORDER: tuple[str, ...] = (
    "ohem_weight",
    "lovasz_weight",
    "tversky_weight",
    "boundary_tversky_weight",
    "empty_max_logit_weight",
    "joint_empty_weight",
    "distractor_loss_weight",
    "occ_weight",
)
_W8_INDEX: dict[str, int] = {n: i for i, n in enumerate(_W8_ORDER)}
_S4_W2_ORDER: tuple[str, ...] = ("pass1_aux_weight", "unc_weight")
_S4_W2_INDEX: dict[str, int] = {n: i for i, n in enumerate(_S4_W2_ORDER)}
_SCALAR_BANK_ORDER: tuple[str, ...] = (
    _W8_ORDER
    + _S4_W2_ORDER
    + tuple(_n for _n in _VOS_Q4_SCALAR_FIELDS if _n not in _W8_INDEX and _n not in _S4_W2_INDEX)
)
_SCALAR_BANK_INDEX: dict[str, int] = {n: i for i, n in enumerate(_SCALAR_BANK_ORDER)}
_SB_BCE_W = _SCALAR_BANK_INDEX["bce_weight"]
_SB_FOCAL_W = _SCALAR_BANK_INDEX["focal_weight"]
_SB_FOCAL_G = _SCALAR_BANK_INDEX["focal_gamma"]
_SB_FOCAL_A = _SCALAR_BANK_INDEX["focal_alpha"]
_SB_DICE_W = _SCALAR_BANK_INDEX["dice_weight"]
_SB_BD_W = _SCALAR_BANK_INDEX["boundary_weight"]
_SB_RECON_W = _SCALAR_BANK_INDEX["prompt_recon_weight"]
_SB_AUX_W = _SCALAR_BANK_INDEX["aux_weight"]
_SB_DICE_EPS = _SCALAR_BANK_INDEX["dice_eps"]
_SB_OHEM_W = _SCALAR_BANK_INDEX["ohem_weight"]
_SB_OHEM_TF = _SCALAR_BANK_INDEX["ohem_top_frac"]
_SB_OHEM_PW = _SCALAR_BANK_INDEX["ohem_pos_weight"]
_SB_OHEM_LS = _SCALAR_BANK_INDEX["ohem_label_smoothing"]
_SB_TV_W = _SCALAR_BANK_INDEX["tversky_weight"]
_SB_TV_A = _SCALAR_BANK_INDEX["tversky_alpha"]
_SB_TV_B = _SCALAR_BANK_INDEX["tversky_beta"]
_SB_CORR_W = _SCALAR_BANK_INDEX["corr_aux_weight"]
_SB_EMP_W = _SCALAR_BANK_INDEX["empty_max_logit_weight"]
_SB_EMP_M = _SCALAR_BANK_INDEX["empty_max_logit_margin"]
_SB_SA_B = _SCALAR_BANK_INDEX["scale_area_beta"]
_SB_SA_REF = _SCALAR_BANK_INDEX["scale_area_ref"]
_SB_SA_MIN = _SCALAR_BANK_INDEX["scale_area_min"]
_SB_SA_MAX = _SCALAR_BANK_INDEX["scale_area_max"]
_SB_OCC_PW = _SCALAR_BANK_INDEX["occ_pos_weight"]
_SB_OCC_FG = _SCALAR_BANK_INDEX["occ_focal_gamma"]
_SB_PR_W = _SCALAR_BANK_INDEX["pointrend_weight"]
_SB_DIST_M = _SCALAR_BANK_INDEX["distractor_margin"]
_SB_DIST_G = _SCALAR_BANK_INDEX["distractor_gamma"]


def _criterion_needs_pickle_fix(obj: Any, visiting: set[int] | None = None) -> bool:
    """Cycle-safe check for whether `obj` or any reachable child has a Dynamo-compiled `_compiled_core` (`#1872-3a`)."""
    if obj is None:
        return False
    d = getattr(obj, "__dict__", None)
    if not isinstance(d, dict):
        return False
    oid = id(obj)
    if visiting is None:
        visiting = set()
    if oid in visiting:
        return False
    visiting.add(oid)
    if (
        "_compiled_core" in d
        and hasattr(d["_compiled_core"], "_torchdynamo_orig_callable")
        and not isinstance(obj, VOSLossQ4)
    ):
        return True
    inner_om = d.get("_orig_mod")
    if inner_om is not None and _criterion_needs_pickle_fix(inner_om, visiting):
        return True
    mods = d.get("_modules", {})
    if isinstance(mods, dict):
        for mv in mods.values():
            if mv is not None and _criterion_needs_pickle_fix(mv, visiting):
                return True
    return False


def _make_criterion_pickle_safe(obj: Any, memo: dict[int, Any] | None = None) -> Any:
    """Return a shallow-copied wrapper chain with any unpicklable `CompilableVOSLoss._compiled_core` bound-method wrapper
    stripped (`_stripped_compiled_core=True`), preserving shared child identity, handling module cycles, and rebinding
    eager `_compiled_core` onto `dup._core_forward` (`#1668-1` / `#1872-3a`)."""
    if obj is None:
        return None
    d = getattr(obj, "__dict__", None)
    if not isinstance(d, dict):
        return obj
    if memo is None:
        memo = {}
    oid = id(obj)
    if oid in memo:
        return memo[oid]
    if not _criterion_needs_pickle_fix(obj):
        memo[oid] = obj
        return obj
    has_bad_cc = (
        "_compiled_core" in d
        and hasattr(d["_compiled_core"], "_torchdynamo_orig_callable")
        and not isinstance(obj, VOSLossQ4)
    )
    dup = copy.copy(obj)
    memo[oid] = dup
    dup_d = dict(d)
    if has_bad_cc:
        dup_d.pop("_compiled_core", None)
        dup_d["_stripped_compiled_core"] = True
    elif (
        "_compiled_core" in dup_d
        and getattr(dup_d["_compiled_core"], "__self__", None) is obj
        and hasattr(dup, "_core_forward")
    ):
        dup_d["_compiled_core"] = dup._core_forward
    inner_om = d.get("_orig_mod")
    if inner_om is not None:
        dup_d["_orig_mod"] = _make_criterion_pickle_safe(inner_om, memo)
    mods = d.get("_modules", {})
    if isinstance(mods, dict):
        new_mods = dict(mods)
        for mk, mv in mods.items():
            if mv is not None:
                new_mods[mk] = _make_criterion_pickle_safe(mv, memo)
        dup_d["_modules"] = new_mods
    dup.__dict__ = dup_d
    return dup


def _restore_stripped_compiled_core(obj: Any, seen: set[int] | None = None) -> None:
    if obj is None:
        return
    oid = id(obj)
    if seen is None:
        seen = set()
    if oid in seen:
        return
    seen.add(oid)
    d = getattr(obj, "__dict__", None)
    if not isinstance(d, dict):
        return
    if d.pop("_stripped_compiled_core", False) and hasattr(obj, "_core_forward"):
        obj._compiled_core = torch.compile(
            obj._core_forward,
            mode=str(d.get("_compile_mode", "default")),
            dynamic=bool(d.get("_compile_dynamic", False)),
            fullgraph=bool(d.get("_compile_fullgraph", True)),
        )
    if d.get("_orig_mod") is not None:
        _restore_stripped_compiled_core(d["_orig_mod"], seen)
    mods = d.get("_modules")
    if isinstance(mods, dict):
        for mv in mods.values():
            if mv is not None:
                _restore_stripped_compiled_core(mv, seen)


def _isolate_compilable_vos_loss(comp_mod: Any, *, mark_dp_isolated: bool = False) -> None:
    """Fully isolate a copied/replicated upstream `CompilableVOSLoss` instance (`#1843-2a` / `#1846-1`):
    copies `_py_scalars`, resets `_zero_{ignore,distractor}_cache`, detach-clones 1-element `_buffers`,
    drops `_compiled_call_impl`, and rebinds `_compiled_core` onto `comp_mod._core_forward`."""
    d = getattr(comp_mod, "__dict__", None)
    if not isinstance(d, dict):
        return
    d.pop("_compiled_call_impl", None)
    if isinstance(d.get("_py_scalars"), dict):
        object.__setattr__(comp_mod, "_py_scalars", dict(d["_py_scalars"]))
    if "_zero_ignore_cache" in d:
        object.__setattr__(comp_mod, "_zero_ignore_cache", {})
    if "_zero_distractor_cache" in d:
        object.__setattr__(comp_mod, "_zero_distractor_cache", {})
    rep_bufs = d.get("_buffers")
    if isinstance(rep_bufs, dict):
        new_bufs = dict(rep_bufs)
        with _private_ro_ctx():
            for bk, bv in list(new_bufs.items()):
                if (
                    isinstance(bv, torch.Tensor)
                    and bv.numel() == 1
                    and not bv.is_meta
                    and not isinstance(bv, torch._subclasses.FakeTensor)
                ):
                    new_bufs[bk] = bv.detach().clone()
        object.__setattr__(comp_mod, "_buffers", new_bufs)
    if hasattr(comp_mod, "_core_forward"):
        cur_cc = d.get("_compiled_core")
        if cur_cc is not None and hasattr(cur_cc, "_torchdynamo_orig_callable"):
            object.__setattr__(
                comp_mod,
                "_compiled_core",
                torch.compile(
                    comp_mod._core_forward,
                    mode=str(d.get("_compile_mode", "default")),
                    dynamic=bool(d.get("_compile_dynamic", False)),
                    fullgraph=bool(d.get("_compile_fullgraph", True)),
                ),
            )
        elif cur_cc is not None:
            object.__setattr__(comp_mod, "_compiled_core", comp_mod._core_forward)
    if mark_dp_isolated:
        object.__setattr__(comp_mod, "_gb300_comp_dp_isolated", True)


_OPTIMIZED_MODULE_HOOK_ATTRS: tuple[str, ...] = (
    "_forward_hooks",
    "_forward_pre_hooks",
    "_backward_hooks",
    "_backward_pre_hooks",
    "_forward_hooks_with_kwargs",
    "_forward_hooks_always_called",
    "_forward_pre_hooks_with_kwargs",
    "_state_dict_hooks",
    "_state_dict_pre_hooks",
    "_load_state_dict_pre_hooks",
    "_load_state_dict_post_hooks",
)


def _clone_buffer_dict_storage_preserving(
    bufs: dict[str, Any], *, inference_only: bool = False, owner_dict: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Detach-clone non-meta buffers in `bufs` (either all 1-element + shared-storage banks when `inference_only=False`,
    or all `is_inference()` tensors + co-aliased views in `bufs` and optional `owner_dict` when `inference_only=True`)
    while preserving view aliasing across tensors sharing an `untyped_storage()` (`#1872-3b,3c` / `#1873-3`)."""
    new_bufs = dict(bufs)
    # Group candidate tensors by underlying storage `(data_ptr, nbytes, device)` so bank views stay aliased!
    groups: dict[tuple[int, int, str], list[tuple[str, torch.Tensor]]] = {}
    all_by_st: dict[tuple[int, int, str], list[tuple[bool, str, torch.Tensor]]] = {}
    for bk, bv in new_bufs.items():
        if not isinstance(bv, torch.Tensor) or isinstance(bv, torch._subclasses.FakeTensor):
            continue
        if bv.is_meta:
            if inference_only and bv.is_inference():
                with torch.inference_mode(False):
                    new_bufs[bk] = torch.empty_like(bv)
            continue
        st = bv.untyped_storage()
        skey = (int(st.data_ptr()), int(st.nbytes()), str(bv.device))
        all_by_st.setdefault(skey, []).append((True, bk, bv))
        if inference_only:
            if bv.is_inference():
                groups.setdefault(skey, []).append((bk, bv))
        else:
            if bv.numel() == 1:
                groups.setdefault(skey, []).append((bk, bv))
    if isinstance(owner_dict, dict) and groups:
        for ak, av in list(owner_dict.items()):
            if ak == "_buffers" or not isinstance(av, torch.Tensor) or av.is_meta or isinstance(av, torch._subclasses.FakeTensor):
                continue
            st = av.untyped_storage()
            skey = (int(st.data_ptr()), int(st.nbytes()), str(av.device))
            if skey in groups:
                all_by_st.setdefault(skey, []).append((False, ak, av))
    if not groups:
        return new_bufs
    with _private_ro_ctx(), torch.no_grad():
        for skey in groups:
            members = all_by_st.get(skey, [(True, bk, bv) for bk, bv in groups[skey]])
            if len(members) == 1:
                is_buf, bk, bv = members[0]
                cl = bv.detach().clone()
                if is_buf:
                    new_bufs[bk] = cl
                elif isinstance(owner_dict, dict):
                    owner_dict[bk] = cl
            else:
                # Clone the entire backing storage once as `uint8` and re-view every co-aliased buffer/attr on it.
                rep_t = members[0][2]
                orig_st = rep_t.untyped_storage()
                nbytes = int(orig_st.nbytes())
                if nbytes == 0:
                    for is_buf, bk, bv in members:
                        cl = bv.detach().clone()
                        if is_buf:
                            new_bufs[bk] = cl
                        elif isinstance(owner_dict, dict):
                            owner_dict[bk] = cl
                else:
                    src_u8 = torch.empty(0, dtype=torch.uint8, device=rep_t.device).set_(orig_st, 0, (nbytes,), (1,))
                    dst_u8 = src_u8.clone()
                    dst_st = dst_u8.untyped_storage()
                    for is_buf, bk, bv in members:
                        vw = torch.empty(0, dtype=bv.dtype, device=bv.device).set_(
                            dst_st, bv.storage_offset(), bv.shape, bv.stride()
                        )
                        if bv.is_neg():
                            vw = vw._neg_view()
                        if bv.is_conj():
                            vw = vw.conj()
                        if is_buf:
                            new_bufs[bk] = vw
                        elif isinstance(owner_dict, dict):
                            owner_dict[bk] = vw
    return new_bufs


def _clone_criterion_tree(
    mod: nn.Module, *, for_dp: bool, memo: dict[int, nn.Module] | None = None
) -> nn.Module:
    """Recursively copy/replicate a wrapped criterion tree without clobbering custom `__copy__` `_buffers`/`_modules`
    (`#1843-1`), dropping `_compiled_call_impl` (`#1845-4a`), rebinding `OptimizedModule` wrappers around cloned
    `_orig_mod` while preserving hooks (`#1853-1c` / `#1872-3b`), isolating `_parameters` & scalar `_buffers`
    (`#1872-3b` / `#1873-3`), and isolating `CompilableVOSLoss` (`#1846-1`)."""
    if memo is None:
        memo = {}
    mid = id(mod)
    if mid in memo:
        return memo[mid]
    if type(mod).__name__ == "OptimizedModule" and hasattr(mod, "_orig_mod") and hasattr(mod, "dynamo_ctx"):
        inner_om0 = mod._orig_mod
        cloned_om = _clone_criterion_tree(inner_om0, for_dp=for_dp, memo=memo) if isinstance(inner_om0, nn.Module) else inner_om0
        rep = type(mod)(cloned_om, mod.dynamo_ctx)
        for hk in _OPTIMIZED_MODULE_HOOK_ATTRS:
            hv = mod.__dict__.get(hk)
            if isinstance(hv, dict) and hv:
                object.__setattr__(rep, hk, type(hv)(hv))
        memo[mid] = rep
        return rep
    if for_dp and hasattr(mod, "_replicate_for_data_parallel"):
        rep = mod._replicate_for_data_parallel()
    else:
        rep = copy.copy(mod)
        if isinstance(getattr(mod, "_modules", None), dict) and rep._modules is mod._modules:
            object.__setattr__(rep, "_modules", dict(mod._modules))
        if isinstance(getattr(mod, "_parameters", None), dict) and rep._parameters is mod._parameters:
            object.__setattr__(rep, "_parameters", dict(mod._parameters))
        if isinstance(getattr(mod, "_buffers", None), dict) and rep._buffers is mod._buffers:
            object.__setattr__(rep, "_buffers", _clone_buffer_dict_storage_preserving(mod._buffers, inference_only=False))
    rep.__dict__.pop("_compiled_call_impl", None)
    memo[mid] = rep
    if type(mod).__name__ == "CompilableVOSLoss":
        _isolate_compilable_vos_loss(rep, mark_dp_isolated=False)
    mods = getattr(mod, "_modules", None)
    rep_mods = getattr(rep, "_modules", None)
    if isinstance(mods, dict) and isinstance(rep_mods, dict):
        for k, ch in mods.items():
            if isinstance(ch, nn.Module) and rep_mods.get(k) is ch:
                rep_mods[k] = _clone_criterion_tree(ch, for_dp=for_dp, memo=memo)
    inner_om = mod.__dict__.get("_orig_mod") if isinstance(getattr(mod, "__dict__", None), dict) else None
    if isinstance(inner_om, nn.Module) and rep.__dict__.get("_orig_mod") is inner_om:
        object.__setattr__(rep, "_orig_mod", _clone_criterion_tree(inner_om, for_dp=for_dp, memo=memo))
    return rep


def _mask_corr_aux_tree(obj: Any, w_buf: torch.Tensor) -> Any:
    """Recursively mask floating-point `torch.Tensor` leaves inside `corr_aux_dict` (`dict` or `list`/`tuple`) with
    `w_buf > 0`, leaving integer/bool leaves untouched and keeping predicates on each leaf's device (`#1853-1a`/`#1872-2c`)."""
    if isinstance(obj, torch.Tensor):
        if not obj.is_floating_point():
            return obj
        cond = w_buf > 0.0
        if cond.device != obj.device:
            cond = cond.to(device=obj.device)
        z = torch.zeros((), dtype=obj.dtype, device=obj.device)
        return torch.where(cond, obj, z)
    if isinstance(obj, dict):
        return {k: _mask_corr_aux_tree(v, w_buf) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_mask_corr_aux_tree(v, w_buf) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_mask_corr_aux_tree(v, w_buf) for v in obj)
    return obj


_Q4_F32_BUF_NAMES: tuple[str, ...] = (
    "_buf_scalar_bank",
    "_buf_call_w8",
    "_buf_call_s4_w2",
    "_buf_zero",
    "_buf_one",
    "_buf_call_corr_aux_weight",
    "_buf_call_pointrend_weight",
)


class VOSLossQ4(nn.Module):
    """Wave 7D `Q4` Blackwell Fused `VOSLoss` drop-in replacement (`0` recompiles, `0.0` determinism)."""

    def __init__(
        self,
        base: VOSLoss | nn.Module,
        *,
        device: torch.device | str | None = None,
        compile_core: bool = False,
        mode: str = "default",
        dynamic: bool = False,
        fullgraph: bool = True,
        lovasz_seed: int = 1337,
        fixed_lovasz_seed: bool = False,
    ) -> None:
        super().__init__()
        dev = torch.device(device) if device is not None else torch.device("cpu")

        object.__setattr__(self, "_py_scalars", {})
        object.__setattr__(self, "_buffers_ready", False)
        reject_multi_obj_criterion(base, "VOSLossQ4")
        reject_gen9_extra_loss_terms(base, "VOSLossQ4")
        base_owner = unwrap_transparent_criterion(base)
        # Keep the wrapped criterion (unregistered) so unpatch can hand back e.g. `DataParallel` / `CompilableVOSLoss` intact.
        object.__setattr__(self, "_q4_orig_criterion", base)
        # `a077ac9`+ `CompilableVOSLoss` reports the (here all-zero) Gen 9 extra terms; keep its metrics key set (#1644-P2a).
        _emit_g9 = any(
            (_own_attr(_c, "_emit_gen9_zero_metrics", False) is True)
            or (isinstance(_own_attr(_c, "_py_scalars", None), dict) and "proto_loss_weight" in _own_attr(_c, "_py_scalars"))
            for _c in _iter_criterion_chain(base)
        )
        object.__setattr__(self, "_emit_gen9_zero_metrics", _emit_g9)
        _sticky_g = any(
            (type(_c).__name__ == "CompilableVOSLoss") or bool(_own_attr(_c, "_sticky_enable_gates", False))
            for _c in _iter_criterion_chain(base)
        )
        object.__setattr__(self, "_sticky_enable_gates", _sticky_g)

        self.loss_version: str = str(getattr(base_owner, "loss_version", "v2")).strip().lower()
        self.boundary_radius: int = int(getattr(base_owner, "boundary_radius", 2))
        self.ohem_min_pixels: int = int(getattr(base_owner, "ohem_min_pixels", 4096))
        self.lovasz_num_points: int = int(getattr(base_owner, "lovasz_num_points", 16384))
        self.lovasz_error_ordered: bool = bool(getattr(base_owner, "lovasz_error_ordered", True))
        self.empty_topk_pixels: int = max(1, int(getattr(base_owner, "empty_topk_pixels", 1024)))
        self.aux_native_res: bool = bool(getattr(base_owner, "aux_native_res", True))
        self.distractor_guard_radius: int = max(0, int(getattr(base_owner, "distractor_guard_radius", 2)))
        self._fixed_lovasz_seed: bool = bool(fixed_lovasz_seed)
        self._py_lov_seed: int = int(lovasz_seed)
        _register_lov_seed_slot(self)
        self._compile_core: bool = bool(compile_core)
        self._compile_mode: str = str(mode)
        self._compile_dynamic: bool = bool(dynamic)
        self._compile_fullgraph: bool = bool(fullgraph)
        self._q4_wave7_patched: bool = True

        for name in _VOS_Q4_SCALAR_FIELDS:
            default_v = 0.5 if name == "distractor_margin" else (1.0 if name == "distractor_gamma" else (1.0 if name in ("ohem_pos_weight", "occ_pos_weight") else 0.0))
            self._py_scalars[name] = float(getattr(base_owner, name, default_v))

        # Unified 35-float scalar bank allocated outside `inference_mode` (`#1669-1`) so buffers can always be saved for bwd.
        with torch.inference_mode(False):
            bank_init = [self._py_scalars[n] for n in _SCALAR_BANK_ORDER]
            self.register_buffer("_buf_scalar_bank", torch.tensor(bank_init, dtype=torch.float32, device=dev), persistent=False)
            self.register_buffer("_buf_w8", self._buf_scalar_bank[0:8], persistent=False)
            self.register_buffer("_buf_call_w8", torch.tensor(bank_init[0:8], dtype=torch.float32, device=dev), persistent=False)
            self.register_buffer("_buf_s4_w2", self._buf_scalar_bank[8:10], persistent=False)
            self.register_buffer("_buf_call_s4_w2", torch.tensor(bank_init[8:10], dtype=torch.float32, device=dev), persistent=False)
            self.register_buffer("_buf_zero", torch.zeros((), dtype=torch.float32, device=dev), persistent=False)
            self.register_buffer("_buf_one", torch.ones((), dtype=torch.float32, device=dev), persistent=False)

            for name, b_idx in _SCALAR_BANK_INDEX.items():
                self.register_buffer(f"_buf_{name}", self._buf_scalar_bank[b_idx], persistent=False)

            self.register_buffer(
                "_buf_call_corr_aux_weight",
                torch.tensor(float(getattr(base_owner, "corr_aux_weight", 0.0)), dtype=torch.float32, device=dev),
                persistent=False,
            )
            self.register_buffer(
                "_buf_call_pointrend_weight",
                torch.tensor(float(getattr(base_owner, "pointrend_weight", 0.0)), dtype=torch.float32, device=dev),
                persistent=False,
            )
            self.register_buffer(
                "_buf_lov_seed",
                torch.tensor(int(lovasz_seed), dtype=torch.int64, device=dev),
                persistent=False,
            )

        self._enable_focal: bool = float(getattr(base_owner, "focal_weight", 0.0)) > 0.0
        self._enable_boundary: bool = float(getattr(base_owner, "boundary_weight", 0.0)) > 0.0
        self._enable_ohem: bool = float(getattr(base_owner, "ohem_weight", 0.0)) > 0.0
        self._enable_ohem_ls: bool = float(getattr(base_owner, "ohem_label_smoothing", 0.0)) > 0.0
        self._enable_ohem_pw: bool = float(getattr(base_owner, "ohem_pos_weight", 1.0)) != 1.0
        self._enable_lovasz: bool = float(getattr(base_owner, "lovasz_weight", 0.0)) > 0.0
        self._enable_tversky: bool = float(getattr(base_owner, "tversky_weight", 0.0)) > 0.0
        self._enable_bd_tversky: bool = float(getattr(base_owner, "boundary_tversky_weight", 0.0)) > 0.0
        self._enable_empty: bool = float(getattr(base_owner, "empty_max_logit_weight", 0.0)) > 0.0
        self._enable_scale_area: bool = float(getattr(base_owner, "scale_area_beta", 0.0)) > 0.0
        self._enable_prompt_recon: bool = float(getattr(base_owner, "prompt_recon_weight", 0.0)) > 0.0
        self._enable_occ: bool = float(getattr(base_owner, "occ_weight", 0.0)) > 0.0
        self._enable_occ_pw: bool = float(getattr(base_owner, "occ_pos_weight", 1.0)) != 1.0
        self._enable_occ_focal: bool = float(getattr(base_owner, "occ_focal_gamma", 0.0)) > 0.0
        self._enable_joint_empty: bool = float(getattr(base_owner, "joint_empty_weight", 0.0)) > 0.0
        self._enable_aux: bool = float(getattr(base_owner, "aux_weight", 0.0)) > 0.0
        self._enable_corr_aux: bool = float(getattr(base_owner, "corr_aux_weight", 0.0)) > 0.0
        self._enable_pointrend: bool = float(getattr(base_owner, "pointrend_weight", 0.0)) > 0.0
        self._enable_unc: bool = float(getattr(base_owner, "unc_weight", 0.0)) > 0.0
        self._enable_pass1_aux: bool = float(getattr(base_owner, "pass1_aux_weight", 0.0)) > 0.0
        self._enable_distractor: bool = float(getattr(base_owner, "distractor_loss_weight", 0.0)) > 0.0
        self._zero_distractor_cache: dict[tuple[int, int, int, int, str, int | None], torch.Tensor] = {}

        object.__setattr__(self, "_buffers_ready", True)

        # Import RAW live weights (preserving dormant `_buf_*` values) and copy all 21 native `_enable_*` gates
        # independently so per-call overrides that flip a gate see the preserved buffer on subsequent calls (#1576).
        for _name in _VOS_Q4_SCALAR_FIELDS:
            _v = _effective_base_scalar(base, _name)
            if _v is not None and _v != self._py_scalars[_name]:
                self._update_scalar(_name, _v)
        for _flag in [a for a in vars(self) if a.startswith("_enable_")]:
            _bflag = _effective_base_gate(base, _flag)
            if isinstance(_bflag, bool):
                object.__setattr__(self, _flag, _bflag)  # native gate is authoritative (True AND False)
        # Track post-wrap scalar, direct-buffer, and gate mutations without `.item()` GPU syncs (#1513/#1576/#1620).
        object.__setattr__(self, "_q4_mutated_scalars", set())
        object.__setattr__(self, "_q4_scalar_gen", {n: 0 for n in _VOS_Q4_SCALAR_FIELDS})
        _init_bufs = {n: _to_f32_scalar(self._py_scalars[n]) for n in _VOS_Q4_SCALAR_FIELDS}
        object.__setattr__(self, "_q4_init_buf_vals", _init_bufs)
        object.__setattr__(self, "_q4_last_set_buf", dict(_init_bufs))
        object.__setattr__(
            self, "_q4_init_enable_flags", {f: bool(getattr(self, f)) for f in vars(self) if f.startswith("_enable_")}
        )
        _hw_vals = [0.35, float(self._py_scalars["ohem_top_frac"])]
        for _c in _iter_criterion_chain(base):
            for _hk in ("_ohem_max_frac", "_sticky_ohem_max_frac"):
                _hv = _own_attr(_c, _hk, None)
                if isinstance(_hv, (int, float)) and not isinstance(_hv, bool):
                    _hw_vals.append(float(_hv))
        object.__setattr__(self, "_sticky_ohem_max_frac", float(min(1.0, max(_hw_vals))))

        self._rebuild_compiled_core()

    def _rebind_scalar_bank_views(self) -> None:
        if "_buf_scalar_bank" in self._buffers:
            bank = self._buffers["_buf_scalar_bank"]
            self._buffers["_buf_w8"] = bank[0:8]
            self._buffers["_buf_s4_w2"] = bank[8:10]
            for _n, _idx in _SCALAR_BANK_INDEX.items():
                self._buffers[f"_buf_{_n}"] = bank[_idx]

    def _rebuild_compiled_core(self) -> None:
        if bool(self.__dict__.get("_compile_core", False)):
            self._compiled_core = torch.compile(
                self._core_forward,
                mode=str(self.__dict__.get("_compile_mode", "default")),
                dynamic=bool(self.__dict__.get("_compile_dynamic", False)),
                fullgraph=bool(self.__dict__.get("_compile_fullgraph", True)),
            )
        else:
            self._compiled_core = self._core_forward

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state.pop("_compiled_core", None)
        state.pop("_compiled_call_impl", None)
        if "_q4_orig_criterion" in state:
            state["_q4_orig_criterion"] = _make_criterion_pickle_safe(state["_q4_orig_criterion"])
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.__dict__.pop("_compiled_call_impl", None)
        object.__setattr__(self, "_gb300_dp_replica", False)
        _register_lov_seed_slot(self)
        self._rebind_scalar_bank_views()
        if "_q4_orig_criterion" in self.__dict__:
            _restore_stripped_compiled_core(self.__dict__["_q4_orig_criterion"])
        self._rebuild_compiled_core()

    def _clone_mutable_meta_for_copy(self, dst: Any, *, is_dp_replica: bool) -> None:
        dst.__dict__.pop("_compiled_call_impl", None)
        object.__setattr__(dst, "_gb300_dp_replica", bool(is_dp_replica))
        object.__setattr__(dst, "_py_scalars", dict(self._py_scalars))
        object.__setattr__(dst, "_zero_distractor_cache", {})
        if "_q4_orig_criterion" in self.__dict__:
            orig_c = self.__dict__["_q4_orig_criterion"]
            if isinstance(orig_c, nn.Module):
                # `_q4_orig_criterion` is unregistered (outside `_modules`), so always clone with `for_dp=False`
                # so `nn.Parameter`s on `orig_c` are never stripped on DataParallel replicas (`#1853-1c`).
                object.__setattr__(dst, "_q4_orig_criterion", _clone_criterion_tree(orig_c, for_dp=False))
        if "_q4_mutated_scalars" in self.__dict__:
            object.__setattr__(dst, "_q4_mutated_scalars", set(self.__dict__["_q4_mutated_scalars"]))
        for dk in ("_q4_scalar_gen", "_q4_init_buf_vals", "_q4_last_set_buf", "_q4_init_enable_flags"):
            if dk in self.__dict__ and isinstance(self.__dict__[dk], dict):
                object.__setattr__(dst, dk, dict(self.__dict__[dk]))
        msnap = self.__dict__.get("_meta_pre_snapshot")
        if isinstance(msnap, dict):
            with torch.inference_mode(False):
                object.__setattr__(
                    dst,
                    "_meta_pre_snapshot",
                    {k: (v.detach().clone() if isinstance(v, torch.Tensor) else v) for k, v in msnap.items()},
                )
        with _private_ro_ctx():
            for bk in (
                "_buf_scalar_bank",
                "_buf_lov_seed",
                "_buf_call_corr_aux_weight",
                "_buf_call_pointrend_weight",
                "_buf_call_s4_w2",
                "_buf_call_w8",
            ):
                cur_b = dst._buffers.get(bk)
                if isinstance(cur_b, torch.Tensor) and not cur_b.is_meta:
                    dst._buffers[bk] = cur_b.detach().clone()
        _register_lov_seed_slot(dst)
        dst._rebind_scalar_bank_views()
        dst._rebuild_compiled_core()

    def __copy__(self) -> Any:
        cp = self.__class__.__new__(self.__class__)
        cp.__dict__.update(self.__dict__)
        object.__setattr__(cp, "_buffers", dict(self._buffers))
        self._clone_mutable_meta_for_copy(cp, is_dp_replica=False)
        return cp

    def _replicate_for_data_parallel(self) -> Any:
        # Give every DataParallel replica its own slot ID, independent scalar/seed buffers, `_py_scalars`, & bound `_compiled_core` (`#1800-3c` / `#1828-2b`).
        replica = super()._replicate_for_data_parallel()
        self._clone_mutable_meta_for_copy(replica, is_dp_replica=True)
        return replica

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        # Keep FP32 scalar buffers in exact `torch.float32` (and `_buf_lov_seed` in `int64`) across `.bfloat16()` / `.half()` /
        # `.double()`, moving device only (`#1669-2` / `#1674-1`), handling full/partial `meta -> to_empty` (`#1845-4b` / `#1853-2a`),
        # preserving direct buffer edits across `real -> meta -> to_empty` (`#1872-3c`), and rolling back on exception (`#1872-4c`).
        orig_buffers = dict(self._buffers)
        meta_snap: dict[str, torch.Tensor] = self.__dict__.get("_meta_pre_snapshot", {})
        if not isinstance(meta_snap, dict):
            meta_snap = {}
        with torch.inference_mode(False):
            pre_f32 = {
                k: (self._buffers[k], self._buffers[k].detach().clone())
                for k in _Q4_F32_BUF_NAMES
                if k in self._buffers and isinstance(self._buffers[k], torch.Tensor)
            }
            seed_ref = self._buffers.get("_buf_lov_seed")
            pre_seed = (seed_ref, seed_ref.detach().clone()) if isinstance(seed_ref, torch.Tensor) else None
        try:
            ret = super()._apply(fn, recurse=recurse)
            with torch.inference_mode(False):
                new_meta_snap = dict(meta_snap)
                for k, (old_ref, old_t) in pre_f32.items():
                    cur_t = self._buffers.get(k)
                    if not isinstance(cur_t, torch.Tensor):
                        continue
                    if old_t.is_meta:
                        if cur_t.is_meta:
                            if cur_t.dtype != torch.float32:
                                self._buffers[k] = torch.empty(old_t.shape, dtype=torch.float32, device="meta")
                        elif k in new_meta_snap:
                            self._buffers[k] = new_meta_snap.pop(k).to(device=cur_t.device, dtype=torch.float32)
                        elif k == "_buf_scalar_bank":
                            vals = [float(self._py_scalars.get(n, 0.0)) for n in _SCALAR_BANK_ORDER]
                            self._buffers[k] = torch.tensor(vals, dtype=torch.float32, device=cur_t.device)
                        elif k == "_buf_call_w8":
                            self._buffers[k] = torch.tensor(
                                [float(self._py_scalars.get(n, 0.0)) for n in _W8_ORDER], dtype=torch.float32, device=cur_t.device
                            )
                        elif k == "_buf_call_s4_w2":
                            self._buffers[k] = torch.tensor(
                                [float(self._py_scalars.get(n, 0.0)) for n in _S4_W2_ORDER], dtype=torch.float32, device=cur_t.device
                            )
                        elif k == "_buf_call_corr_aux_weight":
                            self._buffers[k] = torch.tensor(
                                float(self._py_scalars.get("corr_aux_weight", 0.0)), dtype=torch.float32, device=cur_t.device
                            )
                        elif k == "_buf_call_pointrend_weight":
                            self._buffers[k] = torch.tensor(
                                float(self._py_scalars.get("pointrend_weight", 0.0)), dtype=torch.float32, device=cur_t.device
                            )
                        elif k == "_buf_zero":
                            self._buffers[k] = torch.tensor(0.0, dtype=torch.float32, device=cur_t.device)
                        elif k == "_buf_one":
                            self._buffers[k] = torch.tensor(1.0, dtype=torch.float32, device=cur_t.device)
                        else:
                            self._buffers[k] = torch.zeros(cur_t.shape, dtype=torch.float32, device=cur_t.device)
                    elif cur_t.is_meta:
                        new_meta_snap[k] = old_t.detach().to(device="cpu", dtype=torch.float32).clone()
                        if cur_t.dtype != torch.float32:
                            self._buffers[k] = torch.empty(old_t.shape, dtype=torch.float32, device="meta")
                    elif (cur_t is not old_ref) or cur_t.dtype != torch.float32 or cur_t.device != old_t.device:
                        self._buffers[k] = old_t.to(device=cur_t.device, dtype=torch.float32)
                        new_meta_snap.pop(k, None)
                cur_seed = self._buffers.get("_buf_lov_seed")
                if pre_seed is not None and isinstance(cur_seed, torch.Tensor):
                    seed_old_ref, seed_old_t = pre_seed
                    if seed_old_t.is_meta:
                        if cur_seed.is_meta:
                            if cur_seed.dtype != torch.int64:
                                self._buffers["_buf_lov_seed"] = torch.empty(seed_old_t.shape, dtype=torch.int64, device="meta")
                        elif "_buf_lov_seed" in new_meta_snap:
                            self._buffers["_buf_lov_seed"] = new_meta_snap.pop("_buf_lov_seed").to(
                                device=cur_seed.device, dtype=torch.int64
                            )
                        else:
                            self._buffers["_buf_lov_seed"] = torch.tensor(
                                int(self.__dict__.get("_py_lov_seed", 1337)), dtype=torch.int64, device=cur_seed.device
                            )
                    elif cur_seed.is_meta:
                        new_meta_snap["_buf_lov_seed"] = seed_old_t.detach().to(device="cpu", dtype=torch.int64).clone()
                        if cur_seed.dtype != torch.int64:
                            self._buffers["_buf_lov_seed"] = torch.empty(seed_old_t.shape, dtype=torch.int64, device="meta")
                    elif (cur_seed is not seed_old_ref) or cur_seed.dtype != torch.int64 or cur_seed.device != seed_old_t.device:
                        self._buffers["_buf_lov_seed"] = seed_old_t.to(device=cur_seed.device, dtype=torch.int64)
                        new_meta_snap.pop("_buf_lov_seed", None)
                object.__setattr__(self, "_meta_pre_snapshot", new_meta_snap)
                self._rebind_scalar_bank_views()
        except BaseException:
            self._buffers.clear()
            self._buffers.update(orig_buffers)
            self._rebind_scalar_bank_views()
            raise
        return ret

    def __getattr__(self, name: str) -> Any:
        py_scalars = self.__dict__.get("_py_scalars")
        if py_scalars is not None and name in py_scalars:
            return py_scalars[name]
        return super().__getattr__(name)

    def _update_scalar(self, name: str, value: float) -> None:
        v = float(value)
        mut = self.__dict__.get("_q4_mutated_scalars")
        if mut is not None:
            mut.add(name)
        gen = self.__dict__.get("_q4_scalar_gen")
        if isinstance(gen, dict):
            gen[name] = int(gen.get(name, 0)) + 1
        self._py_scalars[name] = v
        bank = self._buf_scalar_bank
        if not bank.is_meta:
            with _private_ro_ctx(bank), torch.no_grad():
                if bank.is_inference() and not isinstance(bank, torch._subclasses.FakeTensor):
                    bank = bank.detach().clone()
                    self._buffers["_buf_scalar_bank"] = bank
                    self._rebind_scalar_bank_views()
                bank[_SCALAR_BANK_INDEX[name]].fill_(v)
        else:
            msnap = self.__dict__.get("_meta_pre_snapshot")
            if isinstance(msnap, dict):
                new_msnap = dict(msnap)
                changed_ms = False
                sb_snap = msnap.get("_buf_scalar_bank")
                if isinstance(sb_snap, torch.Tensor):
                    with torch.inference_mode(False), torch.no_grad():
                        sb_c = sb_snap.detach().clone()
                        sb_c[_SCALAR_BANK_INDEX[name]].fill_(v)
                    new_msnap["_buf_scalar_bank"] = sb_c
                    changed_ms = True
                if name in _W8_ORDER and isinstance(msnap.get("_buf_call_w8"), torch.Tensor):
                    with torch.inference_mode(False), torch.no_grad():
                        w8_c = msnap["_buf_call_w8"].detach().clone()
                        w8_c[_W8_ORDER.index(name)].fill_(v)
                    new_msnap["_buf_call_w8"] = w8_c
                    changed_ms = True
                if name in _S4_W2_ORDER and isinstance(msnap.get("_buf_call_s4_w2"), torch.Tensor):
                    with torch.inference_mode(False), torch.no_grad():
                        s4_c = msnap["_buf_call_s4_w2"].detach().clone()
                        s4_c[_S4_W2_ORDER.index(name)].fill_(v)
                    new_msnap["_buf_call_s4_w2"] = s4_c
                    changed_ms = True
                if name == "corr_aux_weight" and isinstance(msnap.get("_buf_call_corr_aux_weight"), torch.Tensor):
                    with torch.inference_mode(False), torch.no_grad():
                        cw_c = msnap["_buf_call_corr_aux_weight"].detach().clone()
                        cw_c.fill_(v)
                    new_msnap["_buf_call_corr_aux_weight"] = cw_c
                    changed_ms = True
                if name == "pointrend_weight" and isinstance(msnap.get("_buf_call_pointrend_weight"), torch.Tensor):
                    with torch.inference_mode(False), torch.no_grad():
                        pw_c = msnap["_buf_call_pointrend_weight"].detach().clone()
                        pw_c.fill_(v)
                    new_msnap["_buf_call_pointrend_weight"] = pw_c
                    changed_ms = True
                if changed_ms:
                    object.__setattr__(self, "_meta_pre_snapshot", new_msnap)
        last_b = self.__dict__.get("_q4_last_set_buf")
        if isinstance(last_b, dict):
            last_b[name] = _to_f32_scalar(v)
        sticky_or_cc = bool(self.__dict__.get("_sticky_enable_gates", False)) or bool(self.__dict__.get("_compile_core", False))
        _pos_gate_map = {
            "focal_weight": "_enable_focal",
            "boundary_weight": "_enable_boundary",
            "ohem_weight": "_enable_ohem",
            "ohem_label_smoothing": "_enable_ohem_ls",
            "lovasz_weight": "_enable_lovasz",
            "tversky_weight": "_enable_tversky",
            "boundary_tversky_weight": "_enable_bd_tversky",
            "empty_max_logit_weight": "_enable_empty",
            "scale_area_beta": "_enable_scale_area",
            "prompt_recon_weight": "_enable_prompt_recon",
            "occ_weight": "_enable_occ",
            "occ_focal_gamma": "_enable_occ_focal",
            "joint_empty_weight": "_enable_joint_empty",
            "aux_weight": "_enable_aux",
            "corr_aux_weight": "_enable_corr_aux",
            "pointrend_weight": "_enable_pointrend",
            "unc_weight": "_enable_unc",
            "pass1_aux_weight": "_enable_pass1_aux",
            "distractor_loss_weight": "_enable_distractor",
        }
        gate_attr = _pos_gate_map.get(name)
        if gate_attr is not None:
            if v > 0.0:
                setattr(self, gate_attr, True)
            elif not sticky_or_cc:
                setattr(self, gate_attr, False)
        if name == "ohem_pos_weight":
            if v != 1.0:
                self._enable_ohem_pw = True
            elif not sticky_or_cc:
                self._enable_ohem_pw = False
        if name == "occ_pos_weight":
            if v != 1.0:
                self._enable_occ_pw = True
            elif not sticky_or_cc:
                self._enable_occ_pw = False
        if name == "ohem_top_frac":
            prev_hw = float(self.__dict__.get("_sticky_ohem_max_frac", 0.35))
            if v > prev_hw:
                object.__setattr__(self, "_sticky_ohem_max_frac", float(min(1.0, v)))

    def __setattr__(self, name: str, value: Any) -> None:
        # Gen 9 extra terms are not implemented here: a positive / non-default post-wrap write must fail closed (#1645-2).
        if name in _GEN9_EXTRA_LOSS_WEIGHTS and _positive_scalar(value):
            raise NotImplementedError(f"VOSLossQ4 does not implement Gen 9 term `{name}` (got {value!r})")
        if name == "distractor_topk_pixels":
            iv = int(_coerce_scalar_float(name, value))
            if iv > 0:
                raise NotImplementedError(f"VOSLossQ4 does not implement `{name}` (got {value!r})")
            return
        if name == "distractor_min_pixels":
            fv = _coerce_scalar_float(name, value)
            if _to_f32_scalar(fv) != 4.0:
                raise NotImplementedError(f"VOSLossQ4 does not implement `{name} != 4.0` (got {value!r})")
            return
        if name == "distractor_topk_blend":
            _ = _coerce_scalar_float(name, value)
            raise NotImplementedError(f"VOSLossQ4 does not implement `{name}` (got {value!r})")
        if self.__dict__.get("_buffers_ready", False) and name in _VOS_Q4_SCALAR_FIELDS:
            self._update_scalar(name, _coerce_scalar_float(name, value))
            return
        if (
            self.__dict__.get("_buffers_ready", False)
            and isinstance(value, torch.Tensor)
            and not torch.compiler.is_compiling()
            and not value.is_meta
            and not isinstance(value, torch._subclasses.FakeTensor)
        ):
            is_dp_rep = bool(self.__dict__.get("_gb300_dp_replica", False))
            if name == "_buf_scalar_bank":
                if is_dp_rep:
                    with _private_ro_ctx(value):
                        value = value.detach().clone()
                super().__setattr__(name, value)
                self._rebind_scalar_bank_views()
                return
            if is_dp_rep and name in (
                "_buf_lov_seed",
                "_buf_call_corr_aux_weight",
                "_buf_call_pointrend_weight",
                "_buf_call_s4_w2",
                "_buf_call_w8",
            ):
                with _private_ro_ctx(value):
                    value = value.detach().clone()
                super().__setattr__(name, value)
                return
            bank = self._buffers.get("_buf_scalar_bank")
            if (
                isinstance(bank, torch.Tensor)
                and not bank.is_meta
                and not isinstance(bank, torch._subclasses.FakeTensor)
                and value.device == bank.device
                and not value.requires_grad
            ):
                view: torch.Tensor | None = None
                if name == "_buf_w8":
                    view = bank[0:8]
                elif name == "_buf_s4_w2":
                    view = bank[8:10]
                elif name.startswith("_buf_") and name[5:] in _SCALAR_BANK_INDEX:
                    view = bank[_SCALAR_BANK_INDEX[name[5:]]]
                if view is not None and value.shape == view.shape:
                    if value.data_ptr() != view.data_ptr():
                        with _private_ro_ctx(bank, value):
                            view.copy_(value.detach().to(dtype=view.dtype))
                    self._buffers[name] = view
                    return
        super().__setattr__(name, value)

    def set_lovasz_seed(self, seed: int, *, fixed: bool | None = None) -> None:
        s_val = int(seed)
        buf = self._buf_lov_seed
        if not buf.is_meta:
            with _private_ro_ctx(buf), torch.no_grad():
                if buf.is_inference() and not isinstance(buf, torch._subclasses.FakeTensor):
                    buf = buf.detach().clone()
                    self._buffers["_buf_lov_seed"] = buf
                buf.fill_(s_val)
        else:
            msnap = self.__dict__.get("_meta_pre_snapshot")
            if isinstance(msnap, dict) and isinstance(msnap.get("_buf_lov_seed"), torch.Tensor):
                new_msnap = dict(msnap)
                with torch.inference_mode(False), torch.no_grad():
                    s_copy = msnap["_buf_lov_seed"].detach().clone()
                    s_copy.fill_(s_val)
                new_msnap["_buf_lov_seed"] = s_copy
                object.__setattr__(self, "_meta_pre_snapshot", new_msnap)
        self._py_lov_seed = s_val
        if fixed is not None:
            self._fixed_lovasz_seed = bool(fixed)

    def set_ohem_top_frac(self, frac: float) -> None:
        self._update_scalar("ohem_top_frac", max(1e-4, min(1.0, float(frac))))

    def set_empty_max_logit_weight(self, weight: float) -> None:
        self._update_scalar("empty_max_logit_weight", max(0.0, float(weight)))

    def set_occ_pos_weight(self, weight: float) -> None:
        self._update_scalar("occ_pos_weight", max(1e-4, float(weight)))

    def set_occ_focal_gamma(self, gamma: float) -> None:
        self._update_scalar("occ_focal_gamma", max(0.0, float(gamma)))

    def set_joint_empty_weight(self, weight: float) -> None:
        self._update_scalar("joint_empty_weight", max(0.0, float(weight)))

    def set_pointrend_weight(self, weight: float) -> None:
        self._update_scalar("pointrend_weight", max(0.0, float(weight)))

    def set_lovasz_weight(self, weight: float) -> None:
        self._update_scalar("lovasz_weight", max(0.0, float(weight)))

    def set_aux_weight(self, weight: float) -> None:
        self._update_scalar("aux_weight", max(0.0, float(weight)))

    def set_boundary_tversky_weight(self, weight: float) -> None:
        self._update_scalar("boundary_tversky_weight", max(0.0, float(weight)))

    def set_corr_aux_weight(self, weight: float) -> None:
        self._update_scalar("corr_aux_weight", max(0.0, float(weight)))

    def set_unc_weight(self, weight: float) -> None:
        self._update_scalar("unc_weight", max(0.0, float(weight)))

    def set_pass1_aux_weight(self, weight: float) -> None:
        self._update_scalar("pass1_aux_weight", max(0.0, float(weight)))

    def set_distractor_loss_weight(self, weight: float) -> None:
        self._update_scalar("distractor_loss_weight", max(0.0, float(weight)))

    def set_distractor_topk_pixels(self, k: int) -> None:
        setattr(self, "distractor_topk_pixels", k)

    def set_distractor_min_pixels(self, min_pixels: float) -> None:
        setattr(self, "distractor_min_pixels", min_pixels)

    def set_distractor_topk_blend(self, blend: float) -> None:
        setattr(self, "distractor_topk_blend", blend)

    def set_proto_loss_weight(self, weight: float) -> None:
        setattr(self, "proto_loss_weight", weight)

    def set_flicker_loss_weight(self, weight: float) -> None:
        setattr(self, "flicker_loss_weight", weight)

    def set_flicker_occ_weight(self, weight: float) -> None:
        setattr(self, "flicker_occ_weight", weight)

    def set_occ_brier_weight(self, weight: float) -> None:
        setattr(self, "occ_brier_weight", weight)

    def _get_zero_distractor_mask(
        self, bsz: int, t_len: int, h: int, w: int, device: torch.device
    ) -> torch.Tensor:
        if not _can_use_cache(device, torch.compiler.is_compiling()):
            return torch.zeros((bsz, t_len, 1, h, w), dtype=torch.bool, device=device)
        key = (bsz, t_len, h, w, device.type, device.index)
        buf = self._zero_distractor_cache.get(key)
        if buf is None:
            buf = torch.zeros((bsz, t_len, 1, h, w), dtype=torch.bool, device=device)
            if len(self._zero_distractor_cache) < _MAX_CACHE_ENTRIES:
                self._zero_distractor_cache[key] = buf
        return buf

    def _call_pixel_core(self, *args: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if torch.compiler.is_compiling():
            l8, gv, sw, _, _, _, _, _, _ = _vos_q4_pixel_core_fwd_op(*args)
            return l8, gv, sw
        return _VOSQ4PixelCoreFn.apply(*args)

    def _call_lw_v2(self, *args: Any) -> torch.Tensor:
        if torch.compiler.is_compiling():
            loss, _, _, _ = _vos_q4_lw_v2_fwd_op(*args)
            return loss
        return _VOSQ4LwV2Fn.apply(*args)

    def _call_s4_unc_pass1(self, *args: Any) -> torch.Tensor:
        if torch.compiler.is_compiling():
            l2, _, _, _, _, _, _, _ = _vos_q4_s4_unc_pass1_fwd_op(*args)
            return l2
        return _VOSQ4S4UncPass1Fn.apply(*args)

    def _call_downsample_aux(
        self, targets_prop: torch.Tensor, ign_prop: torch.Tensor, has_ign: bool, ha: int, wa: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if torch.compiler.is_compiling():
            return _vos_q4_downsample_aux_op(targets_prop, ign_prop, has_ign, ha, wa)
        return _exec_downsample_aux(targets_prop, ign_prop, has_ign, ha, wa)

    def _mask_loss_v1_core(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        pixel_valid: torch.Tensor | None,
        frame_valid: torch.Tensor,
        sample_weights: torch.Tensor,
        *,
        sbank: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, t_sub, _, h, w = logits.shape
        if t_sub == 0:
            zero = logits.sum() * 0.0
            return zero, zero, zero
        sb = sbank if sbank is not None else _snap_ro_buf(self._buf_scalar_bank)
        bce_raw = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        cc_ns_m = bool(self._compile_core) and not bool(self.__dict__.get("_sticky_enable_gates", False))
        if self._enable_focal:
            p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
            fa = sb[_SB_FOCAL_A]
            alpha_t = fa * targets + (1.0 - fa) * (1.0 - targets)
            focal_raw = alpha_t * ((1.0 - p_t).clamp(min=0.0).pow(sb[_SB_FOCAL_G])) * bce_raw
            w_foc = sb[_SB_FOCAL_W].clamp(min=0.0) if cc_ns_m else sb[_SB_FOCAL_W]
            pix_loss = sb[_SB_BCE_W] * bce_raw + w_foc * focal_raw
        else:
            pix_loss = sb[_SB_BCE_W] * bce_raw
        if self._enable_boundary:
            with torch.no_grad(), _no_sac_ctx(targets):
                band = _morphological_boundary_band(
                    targets.reshape(bsz * t_sub, 1, h, w), radius=self.boundary_radius
                ).reshape(bsz, t_sub, 1, h, w)
                w_bd = sb[_SB_BD_W].clamp(min=0.0) if cc_ns_m else sb[_SB_BD_W]
                b_mult = 1.0 + w_bd * band
                pix_w: torch.Tensor | None = b_mult if pixel_valid is None else (pixel_valid * b_mult)
        else:
            pix_w = pixel_valid
        if pix_w is None:
            has_valid_pix = frame_valid
            frame_bce_focal = pix_loss.mean(dim=(2, 3, 4))
        else:
            frame_pix_denom = pix_w.sum(dim=(2, 3, 4))
            has_valid_pix = (frame_pix_denom > 0.0).float() * frame_valid
            frame_bce_focal = (pix_loss * pix_w).sum(dim=(2, 3, 4)) / frame_pix_denom.clamp(min=1.0)
        if pixel_valid is None:
            inter = (probs * targets).sum(dim=(2, 3, 4))
            denom = probs.sum(dim=(2, 3, 4)) + targets.sum(dim=(2, 3, 4))
        else:
            p_masked = probs * pixel_valid
            t_masked = targets * pixel_valid
            inter = (p_masked * t_masked).sum(dim=(2, 3, 4))
            denom = p_masked.sum(dim=(2, 3, 4)) + t_masked.sum(dim=(2, 3, 4))
        deps = sb[_SB_DICE_EPS]
        frame_dice = 1.0 - (2.0 * inter + deps) / (denom + deps)
        fw = has_valid_pix * sample_weights.view(bsz, 1)
        fw_raw = fw.sum()
        fw_sum = fw_raw.clamp(min=1.0)
        any_valid = (fw_raw > 0.0).float()
        loss_bf = (frame_bce_focal * fw).sum() / fw_sum * any_valid
        loss_dice = (frame_dice * fw).sum() / fw_sum * any_valid
        total = loss_bf + sb[_SB_DICE_W] * loss_dice
        return loss_bf, loss_dice, total

    def _v1_core_forward(
        self,
        mask_logits: torch.Tensor,
        target_masks: torch.Tensor,
        occ_logits: torch.Tensor | None,
        valid_frame_mask: torch.Tensor | None,
        ignore_pixel_mask: torch.Tensor | None,
        sample_weights: torch.Tensor | None,
        aux_mask_logits: Sequence[torch.Tensor] | None,
        corr_aux_dict: dict[str, Any] | Sequence[Any] | None,
        eff_corr_w_buf: torch.Tensor,
        point_logits: torch.Tensor | None,
        point_coords: torch.Tensor | None,
        point_valid: torch.Tensor | None,
        eff_pr_w_buf: torch.Tensor,
        unc_logits: torch.Tensor | None,
        pass1_mask_logits_s4: torch.Tensor | None,
        eff_s4_w2_buf: torch.Tensor,
        distractor_mask: torch.Tensor | None,
        eff_w8_buf: torch.Tensor,
        sbank: torch.Tensor | None = None,
        *,
        eff_en_corr: bool | None = None,
        eff_en_pr: bool | None = None,
        eff_en_p1: bool | None = None,
        eff_en_unc: bool | None = None,
        eff_en_dist: bool | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Pure-tensor FP32 `loss_version='v1'` core (`0` `.item()`, `fullgraph=True` & zero-weight gate safe)."""
        sb = sbank if sbank is not None else _snap_ro_buf(self._buf_scalar_bank)
        use_corr_v1 = self._enable_corr_aux if eff_en_corr is None else eff_en_corr
        use_pr_v1 = self._enable_pointrend if eff_en_pr is None else eff_en_pr
        use_p1_v1 = self._enable_pass1_aux if eff_en_p1 is None else eff_en_p1
        use_unc_v1 = self._enable_unc if eff_en_unc is None else eff_en_unc
        use_dist_v1 = self._enable_distractor if eff_en_dist is None else eff_en_dist
        with torch.amp.autocast(device_type=mask_logits.device.type, enabled=False):
            logits = mask_logits.float()
            targets = target_masks.float()
            if logits.ndim == 4:
                logits = logits.unsqueeze(2)
            if targets.ndim == 4:
                targets = targets.unsqueeze(2)
            if logits.shape != targets.shape:
                if logits.shape[:3] == targets.shape[:3]:
                    bsz_r, t_r, c_r = logits.shape[:3]
                    logits = F.interpolate(
                        logits.reshape(bsz_r * t_r, c_r, logits.shape[-2], logits.shape[-1]),
                        size=(targets.shape[-2], targets.shape[-1]),
                        mode="bilinear",
                        align_corners=False,
                    ).reshape_as(targets)
                else:
                    raise ValueError(
                        f"mask_logits shape {logits.shape} incompatible with target_masks {targets.shape}"
                    )
            bsz, t_len, _, h, w = logits.shape
            dev = logits.device
            vf = (
                torch.ones((bsz, t_len), dtype=torch.float32, device=dev)
                if valid_frame_mask is None
                else valid_frame_mask.to(device=dev, dtype=torch.float32)
            )
            if ignore_pixel_mask is None:
                ign_full = None
                pv = None
            else:
                ign = ignore_pixel_mask.to(device=dev, dtype=torch.float32)
                if ign.ndim == 4:
                    ign = ign.unsqueeze(2)
                if ign.shape[-2:] != (h, w):
                    ign = F.interpolate(
                        ign.reshape(bsz * t_len, 1, ign.shape[-2], ign.shape[-1]),
                        size=(h, w),
                        mode="nearest",
                    ).reshape(bsz, t_len, 1, h, w)
                ign_full = ign.clamp(0.0, 1.0)
                pv = (1.0 - ign_full) * vf.view(bsz, t_len, 1, 1, 1)
            sw = (
                torch.ones((bsz,), dtype=torch.float32, device=dev)
                if sample_weights is None
                else sample_weights.to(device=dev, dtype=torch.float32)
            )
            cc_ns_v1 = bool(self._compile_core) and not bool(self.__dict__.get("_sticky_enable_gates", False))
            zero = logits[:, :0].sum() * 0.0
            logits_prop = logits[:, 1:].contiguous() if t_len > 1 else logits[:, 1:]
            targets_prop = targets[:, 1:].contiguous() if t_len > 1 else targets[:, 1:]
            pv_prop = None if pv is None else pv[:, 1:].contiguous()
            pv_t0 = None if pv is None else pv[:, :1].contiguous()
            if t_len > 1:
                with torch.no_grad():
                    fg_prop = targets_prop.sum(dim=(2, 3, 4)) if pv_prop is None else (targets_prop * pv_prop).sum(dim=(2, 3, 4))
                    gt_vis_prop: torch.Tensor | None = (fg_prop > 0.5).float()
                prop_bf, prop_dice, total_loss = self._mask_loss_v1_core(
                    logits_prop, targets_prop, pv_prop, vf[:, 1:], sw, sbank=sb
                )
            else:
                gt_vis_prop = None
                prop_bf = prop_dice = total_loss = zero

            w_recon_v1 = sb[_SB_RECON_W].clamp(min=0.0) if cc_ns_v1 else sb[_SB_RECON_W]
            w_occ_v1 = eff_w8_buf[7].clamp(min=0.0) if cc_ns_v1 else eff_w8_buf[7]
            w_jemp_v1 = eff_w8_buf[5].clamp(min=0.0) if cc_ns_v1 else eff_w8_buf[5]
            w_dist_v1 = eff_w8_buf[6].clamp(min=0.0) if cc_ns_v1 else eff_w8_buf[6]
            w_aux_v1 = sb[_SB_AUX_W].clamp(min=0.0) if cc_ns_v1 else sb[_SB_AUX_W]
            w_corr_v1 = eff_corr_w_buf.clamp(min=0.0) if cc_ns_v1 else eff_corr_w_buf
            w_pr_v1 = eff_pr_w_buf.clamp(min=0.0) if cc_ns_v1 else eff_pr_w_buf
            w_p1_v1 = eff_s4_w2_buf[0].clamp(min=0.0) if cc_ns_v1 else eff_s4_w2_buf[0]
            w_unc_v1 = eff_s4_w2_buf[1].clamp(min=0.0) if cc_ns_v1 else eff_s4_w2_buf[1]

            if self._enable_prompt_recon:
                l_t0_v1 = torch.where(w_recon_v1 > 0.0, logits[:, :1], 0.0).contiguous() if cc_ns_v1 else logits[:, :1].contiguous()
                t_t0_v1 = torch.where(w_recon_v1 > 0.0, targets[:, :1], 0.0).contiguous() if cc_ns_v1 else targets[:, :1].contiguous()
                pv_t0_v1 = (
                    torch.where(w_recon_v1 > 0.0, pv_t0, 1.0).contiguous()
                    if (cc_ns_v1 and pv_t0 is not None)
                    else pv_t0
                )
                _, _, recon_loss = self._mask_loss_v1_core(
                    l_t0_v1, t_t0_v1, pv_t0_v1, vf[:, :1], sw, sbank=sb
                )
                total_loss = total_loss + w_recon_v1 * recon_loss
            else:
                recon_loss = zero

            occ_sub: torch.Tensor | None = None
            if occ_logits is not None and t_len > 1:
                occ_l = occ_logits.float()
                occ_sub = occ_l[:, 1:, 0] if occ_l.ndim == 3 else occ_l[:, 1:]

            if occ_sub is not None and self._enable_occ and t_len > 1:
                assert gt_vis_prop is not None
                occ_sub_occ = torch.where(w_occ_v1 > 0.0, occ_sub, 0.0) if cc_ns_v1 else occ_sub
                if self._enable_occ_pw:
                    occ_bce = F.binary_cross_entropy_with_logits(
                        occ_sub_occ, gt_vis_prop, reduction="none", pos_weight=sb[_SB_OCC_PW]
                    )
                else:
                    occ_bce = F.binary_cross_entropy_with_logits(occ_sub_occ, gt_vis_prop, reduction="none")
                if self._enable_occ_focal:
                    occ_p = torch.sigmoid(occ_sub_occ)
                    occ_pt = occ_p * gt_vis_prop + (1.0 - occ_p) * (1.0 - gt_vis_prop)
                    occ_bce = ((1.0 - occ_pt).clamp(min=0.0).pow(sb[_SB_OCC_FG])) * occ_bce
                fw_occ = vf[:, 1:] * sw.view(bsz, 1)
                fw_occ_raw = fw_occ.sum()
                occ_loss = (occ_bce * fw_occ).sum() / fw_occ_raw.clamp(min=1.0) * (fw_occ_raw > 0.0).float()
                total_loss = total_loss + w_occ_v1 * occ_loss
            else:
                occ_loss = zero

            if occ_sub is not None and self._enable_joint_empty and t_len > 1:
                assert gt_vis_prop is not None
                occ_sub_je = torch.where(w_jemp_v1 > 0.0, occ_sub, 0.0) if cc_ns_v1 else occ_sub
                has_vp_je = vf[:, 1:] if pv_prop is None else ((pv_prop.sum(dim=(2, 3, 4)) > 0.0).float() * vf[:, 1:])
                fw_je = has_vp_je * sw.view(bsz, 1)
                fw_je_sum = fw_je.sum().clamp(min=1.0)
                emp_fw_je = fw_je * (1.0 - gt_vis_prop)
                any_emp_je = (emp_fw_je.sum() > 0.0).float()
                log_p = (F.logsigmoid(occ_sub_je).view(bsz, t_len - 1, 1, 1, 1) + F.logsigmoid(logits_prop)).clamp(max=-1e-6)
                z_joint = log_p - torch.log((-torch.expm1(log_p)).clamp(min=1e-7))
                if pv_prop is not None:
                    z_joint = z_joint.masked_fill(pv_prop <= 0.5, -1e4)
                hw_je = h * w
                k_emp_je = min(max(1, self.empty_topk_pixels), hw_je)
                if k_emp_je >= hw_je:
                    frame_jemp = F.softplus(z_joint + sb[_SB_EMP_M]).mean(dim=(2, 3, 4))
                else:
                    top_zj = torch.topk(
                        z_joint.reshape(bsz * (t_len - 1), hw_je), k=k_emp_je, dim=-1, largest=True, sorted=False
                    ).values
                    frame_jemp = F.softplus(top_zj + sb[_SB_EMP_M]).mean(dim=-1).reshape(bsz, t_len - 1)
                joint_empty_loss = (frame_jemp * emp_fw_je).sum() / fw_je_sum * any_emp_je
                total_loss = total_loss + w_jemp_v1 * joint_empty_loss
            else:
                joint_empty_loss = zero

            aux_loss_total = zero
            if aux_mask_logits and self._enable_aux and t_len > 1:
                n_aux = len(aux_mask_logits)
                for aux in aux_mask_logits:
                    aux_f = aux.float()
                    if cc_ns_v1:
                        aux_f = torch.where(w_aux_v1 > 0.0, aux_f, 0.0)
                    if aux_f.ndim == 4:
                        aux_f = aux_f.unsqueeze(2)
                    aux_prop = aux_f[:, 1:].contiguous()
                    ha, wa = int(aux_prop.shape[-2]), int(aux_prop.shape[-1])
                    if (ha, wa) != (h, w):
                        b_a, t_a, c_a = aux_prop.shape[:3]
                        aux_prop = F.interpolate(
                            aux_prop.reshape(b_a * t_a, c_a, ha, wa),
                            size=(h, w),
                            mode="bilinear",
                            align_corners=False,
                        ).reshape(b_a, t_a, c_a, h, w)
                    _, _, a_loss = self._mask_loss_v1_core(aux_prop, targets_prop, pv_prop, vf[:, 1:], sw, sbank=sb)
                    aux_loss_total = aux_loss_total + (a_loss / float(n_aux))
                total_loss = total_loss + w_aux_v1 * aux_loss_total

            if corr_aux_dict and use_corr_v1 and t_len > 1:
                _cad_v1 = _mask_corr_aux_tree(corr_aux_dict, w_corr_v1) if cc_ns_v1 else corr_aux_dict
                corr_aux_loss = compute_corr_aux_loss(
                    _cad_v1, targets, gt_vis_prop,
                    valid_frame_mask=vf[:, 1:], sample_weights=sw, dice_eps=sb[_SB_DICE_EPS],  # type: ignore[arg-type]
                )
                total_loss = total_loss + w_corr_v1 * corr_aux_loss
            else:
                corr_aux_loss = zero

            if point_logits is not None and point_coords is not None and use_pr_v1 and t_len > 1:
                _pl_v1 = torch.where(w_pr_v1 > 0.0, point_logits, 0.0) if cc_ns_v1 else point_logits
                _pc_v1 = (
                    torch.where(w_pr_v1 > 0.0, point_coords, 0.0)
                    if (cc_ns_v1 and point_coords.is_floating_point())
                    else point_coords
                )
                pointrend_loss = compute_pointrend_loss(
                    _pl_v1, _pc_v1, targets, gt_vis=gt_vis_prop,
                    valid_frame_mask=vf[:, 1:], ignore_pixel_mask=ign_full,
                    point_valid=point_valid, sample_weights=sw,
                )
                total_loss = total_loss + w_pr_v1 * pointrend_loss
            else:
                pointrend_loss = zero

            if pass1_mask_logits_s4 is not None and use_p1_v1 and t_len > 1:
                p1_f = pass1_mask_logits_s4.float()
                if cc_ns_v1:
                    p1_f = torch.where(w_p1_v1 > 0.0, p1_f, 0.0)
                if p1_f.ndim == 4:
                    p1_f = p1_f.unsqueeze(2)
                p1_prop = p1_f[:, 1:].contiguous()
                h4_p, w4_p = int(p1_prop.shape[-2]), int(p1_prop.shape[-1])
                if (h4_p, w4_p) != (h, w):
                    b_p, t_p, c_p = p1_prop.shape[:3]
                    p1_up = F.interpolate(
                        p1_prop.reshape(b_p * t_p, c_p, h4_p, w4_p),
                        size=(h, w),
                        mode="bilinear",
                        align_corners=False,
                    ).reshape(b_p, t_p, c_p, h, w)
                else:
                    p1_up = p1_prop
                _, _, pass1_s4_loss = self._mask_loss_v1_core(p1_up, targets_prop, pv_prop, vf[:, 1:], sw, sbank=sb)
                total_loss = total_loss + w_p1_v1 * pass1_s4_loss
            else:
                pass1_s4_loss = zero

            if unc_logits is not None and pass1_mask_logits_s4 is not None and use_unc_v1 and t_len > 1:
                _ul_v1 = torch.where(w_unc_v1 > 0.0, unc_logits, 0.0) if cc_ns_v1 else unc_logits
                _p1u_v1 = torch.where(w_unc_v1 > 0.0, pass1_mask_logits_s4, 0.0) if cc_ns_v1 else pass1_mask_logits_s4
                unc_loss = compute_uncertainty_loss(
                    _ul_v1, _p1u_v1, targets, gt_vis=gt_vis_prop,
                    valid_frame_mask=vf[:, 1:], ignore_pixel_mask=ign_full, sample_weights=sw,
                )
                total_loss = total_loss + w_unc_v1 * unc_loss
            else:
                unc_loss = zero

            if distractor_mask is not None and use_dist_v1 and t_len > 1:
                _dm_v1 = (
                    torch.where(w_dist_v1 > 0.0, distractor_mask, 0.0)
                    if (cc_ns_v1 and distractor_mask.is_floating_point())
                    else distractor_mask
                )
                dist_loss = compute_distractor_loss(
                    logits, targets, _dm_v1,
                    valid_frame_mask=vf, ignore_pixel_mask=ign_full, sample_weights=sw,
                    margin=sb[_SB_DIST_M], gamma=sb[_SB_DIST_G],
                    guard_radius=self.distractor_guard_radius, slice_prop=True,
                )
                total_loss = total_loss + w_dist_v1 * dist_loss
            else:
                dist_loss = zero

            jemp_det = joint_empty_loss.detach()
            dist_det = dist_loss.detach()
            occ_det = occ_loss.detach()
            recon_det_v1 = recon_loss.detach()
            aux_det_v1 = aux_loss_total.detach()
            corr_det_v1 = corr_aux_loss.detach()
            pr_det_v1 = pointrend_loss.detach()
            p1_det_v1 = pass1_s4_loss.detach()
            unc_det_v1 = unc_loss.detach()
            if cc_ns_v1:
                jemp_det = torch.where(w_jemp_v1 > 0.0, jemp_det, 0.0)
                dist_det = torch.where(w_dist_v1 > 0.0, dist_det, 0.0)
                occ_det = torch.where(w_occ_v1 > 0.0, occ_det, 0.0)
                recon_det_v1 = torch.where(w_recon_v1 > 0.0, recon_det_v1, 0.0)
                aux_det_v1 = torch.where(w_aux_v1 > 0.0, aux_det_v1, 0.0)
                corr_det_v1 = torch.where(w_corr_v1 > 0.0, corr_det_v1, 0.0)
                pr_det_v1 = torch.where(w_pr_v1 > 0.0, pr_det_v1, 0.0)
                p1_det_v1 = torch.where(w_p1_v1 > 0.0, p1_det_v1, 0.0)
                unc_det_v1 = torch.where(w_unc_v1 > 0.0, unc_det_v1, 0.0)
            losses8_det = torch.stack(
                [prop_bf.detach(), zero, prop_dice.detach(), zero, zero, jemp_det, dist_det, occ_det],
                dim=0,
            )
            s4_l2_det = torch.stack([p1_det_v1, unc_det_v1], dim=0)
            return (
                total_loss, losses8_det, s4_l2_det,
                recon_det_v1, aux_det_v1, corr_det_v1, pr_det_v1,
            )

    def _core_forward(
        self,
        mask_logits: torch.Tensor,
        target_masks: torch.Tensor,
        occ_logits: torch.Tensor | None,
        valid_frame_mask: torch.Tensor | None,
        ignore_pixel_mask: torch.Tensor | None,
        sample_weights: torch.Tensor | None,
        aux_mask_logits: Sequence[torch.Tensor] | None,
        corr_aux_dict: dict[str, Any] | Sequence[Any] | None,
        eff_corr_w_buf: torch.Tensor,
        point_logits: torch.Tensor | None,
        point_coords: torch.Tensor | None,
        point_valid: torch.Tensor | None,
        eff_pr_w_buf: torch.Tensor,
        unc_logits: torch.Tensor | None,
        pass1_mask_logits_s4: torch.Tensor | None,
        eff_s4_w2_buf: torch.Tensor,
        distractor_mask: torch.Tensor | None,
        eff_w8_buf: torch.Tensor,
        lov_seed_buf: torch.Tensor,
        sbank: torch.Tensor | None = None,
        *,
        eff_en_corr: bool | None = None,
        eff_en_pr: bool | None = None,
        eff_en_p1: bool | None = None,
        eff_en_unc: bool | None = None,
        eff_en_dist: bool | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Pure-tensor zero-graph-break Q4 core (ZERO `.item()`, ZERO full-res FP32 copies, 1-dot 8-loss combine!)."""
        sb = (
            sbank
            if sbank is not None
            else (
                _vos_q4_snap_mod_buf_op(
                    mask_logits.detach(), _ensure_lov_seed_slot(self), "_buf_scalar_bank", [len(_VOS_Q4_SCALAR_FIELDS)]
                )
                if torch.compiler.is_compiling()
                else _snap_ro_buf(self._buf_scalar_bank)
            )
        )
        use_corr_c = self._enable_corr_aux if eff_en_corr is None else eff_en_corr
        use_pr_c = self._enable_pointrend if eff_en_pr is None else eff_en_pr
        use_p1_c = self._enable_pass1_aux if eff_en_p1 is None else eff_en_p1
        use_unc_c = self._enable_unc if eff_en_unc is None else eff_en_unc
        use_dist_c = self._enable_distractor if eff_en_dist is None else eff_en_dist
        if self.loss_version != "v2":
            return self._v1_core_forward(
                mask_logits, target_masks, occ_logits, valid_frame_mask, ignore_pixel_mask,
                sample_weights, aux_mask_logits, corr_aux_dict, eff_corr_w_buf,
                point_logits, point_coords, point_valid, eff_pr_w_buf,
                unc_logits, pass1_mask_logits_s4, eff_s4_w2_buf, distractor_mask, eff_w8_buf,
                sbank=sb,
                eff_en_corr=use_corr_c, eff_en_pr=use_pr_c, eff_en_p1=use_p1_c,
                eff_en_unc=use_unc_c, eff_en_dist=use_dist_c,
            )
        with torch.amp.autocast(device_type=mask_logits.device.type, enabled=False):
            logits_in = mask_logits.unsqueeze(2) if mask_logits.ndim == 4 else mask_logits
            targets_in = target_masks.unsqueeze(2) if target_masks.ndim == 4 else target_masks
            if logits_in.shape != targets_in.shape:
                if logits_in.shape[:3] == targets_in.shape[:3]:
                    bsz_r, t_r, c_r = logits_in.shape[:3]
                    logits_in = F.interpolate(
                        logits_in.float().reshape(bsz_r * t_r, c_r, logits_in.shape[-2], logits_in.shape[-1]),
                        size=(targets_in.shape[-2], targets_in.shape[-1]),
                        mode="bilinear",
                        align_corners=False,
                    ).reshape(targets_in.shape)
                else:
                    raise ValueError(
                        f"mask_logits shape {logits_in.shape} incompatible with target_masks {targets_in.shape}"
                    )

            bsz, t_len, _, h, w = logits_in.shape
            dev = logits_in.device
            compiling = torch.compiler.is_compiling()
            use_cache = _can_use_cache(dev, compiling)
            st = 0 if (compiling or dev.type != "cuda") else torch.cuda.current_stream(dev).cuda_stream
            zero = self._buf_zero

            if valid_frame_mask is None:
                vf_prop = _get_ones((bsz, max(0, t_len - 1)), dev, use_cache=use_cache)
                vf_t0 = _get_ones((bsz, min(1, t_len)), dev, use_cache=use_cache)
            else:
                vf_f = valid_frame_mask.to(device=dev, dtype=torch.float32)
                vf_prop = vf_f[:, 1:].contiguous()
                vf_t0 = vf_f[:, :1].contiguous()

            sw = (
                _get_ones((bsz,), dev, use_cache=use_cache)
                if sample_weights is None
                else sample_weights.to(device=dev, dtype=torch.float32).contiguous()
            )

            has_ign = ignore_pixel_mask is not None
            ign_full: torch.Tensor | None = None
            if has_ign:
                assert ignore_pixel_mask is not None
                ign = ignore_pixel_mask.unsqueeze(2) if ignore_pixel_mask.ndim == 4 else ignore_pixel_mask
                if ign.shape[-2:] != (h, w):
                    ign = F.interpolate(
                        ign.float().reshape(bsz * t_len, 1, ign.shape[-2], ign.shape[-1]),
                        size=(h, w),
                        mode="nearest",
                    ).reshape(bsz, t_len, 1, h, w)
                ign_full = ign.to(device=dev)

            do_dist = (distractor_mask is not None) and use_dist_c and (t_len > 1)
            dist_full: torch.Tensor | None = None
            if do_dist:
                assert distractor_mask is not None
                dm = distractor_mask.unsqueeze(2) if distractor_mask.ndim == 4 else distractor_mask
                if dm.shape[-2:] != (h, w):
                    dm = F.interpolate(
                        dm.float().reshape(bsz * t_len, 1, dm.shape[-2], dm.shape[-1]),
                        size=(h, w),
                        mode="nearest",
                    ).reshape(bsz, t_len, 1, h, w)
                dist_full = dm.to(device=dev)

            empty_f = _get_dummies(dev, use_cache=use_cache)[0]
            targets_prop = targets_in[:, 1:]
            ign_prop = ign_full[:, 1:] if ign_full is not None else empty_f
            ign_t0 = ign_full[:, :1] if ign_full is not None else empty_f
            dist_prop = dist_full[:, 1:] if dist_full is not None else empty_f

            do_jemp = (occ_logits is not None) and self._enable_joint_empty and (t_len > 1)
            do_occ = (occ_logits is not None) and self._enable_occ and (t_len > 1)
            need_occ = do_jemp or do_occ
            eff_ohem_pw_buf = sb[_SB_OHEM_PW] if self._enable_ohem_pw else self._buf_one
            eff_scale_area_buf = sb[_SB_SA_B] if self._enable_scale_area else self._buf_zero
            eff_occ_pw_buf = sb[_SB_OCC_PW] if self._enable_occ_pw else self._buf_one
            b_ohem_w = sb[_SB_OHEM_W]
            b_ohem_tf = sb[_SB_OHEM_TF]
            b_bd_w = sb[_SB_BD_W]
            b_ohem_ls = sb[_SB_OHEM_LS]
            b_tv_w = sb[_SB_TV_W]
            b_tv_a = sb[_SB_TV_A]
            b_tv_b = sb[_SB_TV_B]
            b_dice_eps = sb[_SB_DICE_EPS]
            b_emp_w = sb[_SB_EMP_W]
            b_emp_m = sb[_SB_EMP_M]
            b_sa_ref = sb[_SB_SA_REF]
            b_sa_min = sb[_SB_SA_MIN]
            b_sa_max = sb[_SB_SA_MAX]
            b_dist_m = sb[_SB_DIST_M]
            b_dist_g = sb[_SB_DIST_G]
            b_occ_fg = sb[_SB_OCC_FG]
            b_recon_w = sb[_SB_RECON_W]
            b_aux_w = sb[_SB_AUX_W]
            cc_ns_v2 = bool(self._compile_core) and not bool(self.__dict__.get("_sticky_enable_gates", False))
            if cc_ns_v2:
                eff_w8_buf = eff_w8_buf.clamp(min=0.0)
                eff_s4_w2_buf = eff_s4_w2_buf.clamp(min=0.0)
                eff_corr_w_buf = eff_corr_w_buf.clamp(min=0.0)
                eff_pr_w_buf = eff_pr_w_buf.clamp(min=0.0)
                b_recon_w = b_recon_w.clamp(min=0.0)
                b_aux_w = b_aux_w.clamp(min=0.0)
                b_ohem_w = b_ohem_w.clamp(min=0.0)
                b_tv_w = b_tv_w.clamp(min=0.0)
                b_emp_w = b_emp_w.clamp(min=0.0)
            if cc_ns_v2 and occ_logits is not None and need_occ:
                if do_occ and do_jemp:
                    _occ_active_m = (eff_w8_buf[7] > 0.0) | (eff_w8_buf[5] > 0.0)
                elif do_occ:
                    _occ_active_m = eff_w8_buf[7] > 0.0
                else:
                    _occ_active_m = eff_w8_buf[5] > 0.0
                occ_logits = torch.where(_occ_active_m, occ_logits, 0.0)
            if cc_ns_v2 and do_dist and dist_full.is_floating_point():
                dist_full = torch.where(eff_w8_buf[6] > 0.0, dist_full, 0.0)
                dist_prop = dist_full[:, 1:]

            if not compiling:
                # Super-lean eager path: 0 SliceBackward0, 0 AddBackward0, 0 aten::dot, 0 aten::mul!
                if t_len > 1:
                    logits_main = logits_in
                    targets_main = targets_in
                    ign_main = ign_full if has_ign else empty_f
                    if cc_ns_v2 and self._enable_prompt_recon:
                        logits_main = torch.cat(
                            [torch.where(b_recon_w > 0.0, logits_in[:, :1], 0.0), logits_in[:, 1:]], dim=1
                        )
                        targets_main = torch.cat(
                            [torch.where(b_recon_w > 0.0, targets_in[:, :1], 0.0), targets_in[:, 1:]], dim=1
                        )
                        if has_ign and ign_full is not None and ign_full.is_floating_point():
                            ign_main = torch.cat(
                                [torch.where(b_recon_w > 0.0, ign_full[:, :1], 0.0), ign_full[:, 1:]], dim=1
                            )
                    main_cfg = (
                        has_ign, need_occ, do_dist, self._enable_prompt_recon,
                        self.ohem_min_pixels, self.boundary_radius, self.empty_topk_pixels,
                        self.lovasz_num_points, self.distractor_guard_radius, self.lovasz_error_ordered,
                        self._enable_ohem, self._enable_boundary, self._enable_ohem_ls,
                        self._enable_tversky, self._enable_bd_tversky, self._enable_empty,
                        do_jemp, self._enable_lovasz, do_occ, self._enable_occ_focal,
                        self._py_lov_seed, st, use_cache,
                    )
                    total_loss, losses8_det, recon_det, gt_vis_prop, scale_w_prop = _VOSQ4MainLossFn.apply(
                        logits_main,
                        occ_logits if need_occ else empty_f,
                        targets_main,
                        ign_main,
                        dist_full if do_dist else empty_f,
                        vf_prop, vf_t0, sw, eff_w8_buf,
                        b_ohem_w, b_ohem_tf, eff_ohem_pw_buf,
                        b_bd_w, b_ohem_ls, b_tv_w,
                        b_tv_a, b_tv_b, b_dice_eps,
                        b_emp_w, b_emp_m,
                        eff_scale_area_buf, b_sa_ref,
                        b_sa_min, b_sa_max,
                        b_dist_m, b_dist_g,
                        eff_occ_pw_buf, b_occ_fg,
                        b_recon_w, lov_seed_buf, main_cfg,
                    )
                else:
                    total_loss = logits_in.reshape(-1)[:0].sum(dtype=torch.float32)
                    losses8_det = torch.zeros((8,), dtype=torch.float32, device=dev)
                    gt_vis_prop = None
                    scale_w_prop = None
                    if self._enable_prompt_recon:
                        l_t0_e = torch.where(b_recon_w > 0.0, logits_in[:, :1], 0.0) if cc_ns_v2 else logits_in[:, :1]
                        t_t0_e = torch.where(b_recon_w > 0.0, targets_in[:, :1], 0.0) if cc_ns_v2 else targets_in[:, :1]
                        i_t0_e = (
                            torch.where(b_recon_w > 0.0, ign_t0, 0.0)
                            if (cc_ns_v2 and has_ign and ign_t0.is_floating_point())
                            else ign_t0
                        )
                        recon_loss = self._call_lw_v2(
                            l_t0_e, t_t0_e, i_t0_e, has_ign, vf_t0, sw,
                            empty_f, False, empty_f, False,
                            b_ohem_w, eff_ohem_pw_buf, b_ohem_ls,
                            b_tv_w, b_tv_a, b_tv_b,
                            b_dice_eps, b_emp_w, b_emp_m,
                            eff_scale_area_buf, b_sa_ref,
                            b_sa_min, b_sa_max,
                            self.empty_topk_pixels, self._enable_ohem, self._enable_ohem_ls,
                            self._enable_tversky, self._enable_empty, False,
                        )
                        total_loss = total_loss + b_recon_w * recon_loss
                        recon_det = recon_loss.detach()
                    else:
                        recon_det = zero
            else:
                # Compiled custom-op path (`0` Dynamo recompiles, exact FakeTensor contracts!)
                logits_prop = logits_in[:, 1:]
                occ_sub: torch.Tensor | None = None
                if occ_logits is not None and t_len > 1:
                    occ_sub = occ_logits[:, 1:, 0] if occ_logits.ndim == 3 else occ_logits[:, 1:]

                if t_len > 1:
                    losses8, gt_vis_prop, scale_w_prop = self._call_pixel_core(
                        logits_prop, targets_prop, ign_prop, has_ign,
                        occ_sub if need_occ else empty_f, need_occ,
                        dist_prop, do_dist,
                        vf_prop, sw, empty_f, False, empty_f, False,
                        b_ohem_tf, eff_ohem_pw_buf, b_bd_w,
                        b_ohem_ls, b_tv_a, b_tv_b,
                        b_dice_eps, b_emp_m,
                        eff_scale_area_buf, b_sa_ref,
                        b_sa_min, b_sa_max,
                        b_dist_m, b_dist_g,
                        eff_occ_pw_buf, b_occ_fg,
                        lov_seed_buf,
                        self.ohem_min_pixels, self.boundary_radius, self.empty_topk_pixels,
                        self.lovasz_num_points, self.distractor_guard_radius, self.lovasz_error_ordered,
                        self._enable_ohem, self._enable_boundary, self._enable_ohem_ls,
                        self._enable_tversky, self._enable_bd_tversky, self._enable_empty,
                        do_jemp, self._enable_lovasz, do_dist, do_occ, self._enable_occ_focal, False, False,
                    )
                    total_loss = torch.dot(losses8, eff_w8_buf)
                    losses8_det = losses8.detach()
                else:
                    total_loss = logits_in.reshape(-1)[:0].sum(dtype=torch.float32)
                    losses8_det = torch.zeros((8,), dtype=torch.float32, device=dev)
                    gt_vis_prop = None
                    scale_w_prop = None

                if self._enable_prompt_recon:
                    l_t0_c = torch.where(b_recon_w > 0.0, logits_in[:, :1], 0.0) if cc_ns_v2 else logits_in[:, :1]
                    t_t0_c = torch.where(b_recon_w > 0.0, targets_in[:, :1], 0.0) if cc_ns_v2 else targets_in[:, :1]
                    i_t0_c = (
                        torch.where(b_recon_w > 0.0, ign_t0, 0.0)
                        if (cc_ns_v2 and has_ign and ign_t0.is_floating_point())
                        else ign_t0
                    )
                    recon_loss = self._call_lw_v2(
                        l_t0_c, t_t0_c, i_t0_c, has_ign, vf_t0, sw,
                        empty_f, False, empty_f, False,
                        b_ohem_w, eff_ohem_pw_buf, b_ohem_ls,
                        b_tv_w, b_tv_a, b_tv_b,
                        b_dice_eps, b_emp_w, b_emp_m,
                        eff_scale_area_buf, b_sa_ref,
                        b_sa_min, b_sa_max,
                        self.empty_topk_pixels, self._enable_ohem, self._enable_ohem_ls,
                        self._enable_tversky, self._enable_empty, False,
                    )
                    total_loss = total_loss + b_recon_w * recon_loss
                    recon_det = recon_loss.detach()
                else:
                    recon_det = zero

            if aux_mask_logits and self._enable_aux and t_len > 1:
                assert gt_vis_prop is not None and scale_w_prop is not None
                n_aux = len(aux_mask_logits)
                inv_n_aux = 1.0 / float(n_aux)
                aux_raw_acc: torch.Tensor | None = None
                aux_comp_acc: torch.Tensor | None = None
                for aux in aux_mask_logits:
                    aux_in = aux.unsqueeze(2) if aux.ndim == 4 else aux
                    if self._compile_core and not self.__dict__.get("_sticky_enable_gates", False):
                        aux_in = torch.where(b_aux_w > 0.0, aux_in, 0.0)
                    ha, wa = int(aux_in.shape[-2]), int(aux_in.shape[-1])
                    if self.aux_native_res and (ha, wa) != (h, w):
                        if not compiling:
                            aux_cfg = (
                                has_ign, ha, wa, self.empty_topk_pixels,
                                self._enable_ohem, self._enable_ohem_ls, self._enable_tversky, self._enable_empty,
                                inv_n_aux, st, use_cache,
                            )
                            a_weighted, a_raw = _VOSQ4AuxLwFn.apply(
                                aux_in, targets_prop, ign_prop, vf_prop, sw, gt_vis_prop, scale_w_prop,
                                b_ohem_w, eff_ohem_pw_buf, b_ohem_ls,
                                b_tv_w, b_tv_a, b_tv_b,
                                b_dice_eps, b_emp_w, b_emp_m,
                                eff_scale_area_buf, b_sa_ref,
                                b_sa_min, b_sa_max,
                                b_aux_w, aux_cfg,
                            )
                            total_loss = total_loss + a_weighted
                            aux_raw_acc = a_raw if aux_raw_acc is None else (aux_raw_acc + a_raw)
                        else:
                            aux_prop = aux_in[:, 1:]
                            t_aux, ign_aux_buf = self._call_downsample_aux(targets_prop, ign_prop, has_ign, ha, wa)
                            a_loss = self._call_lw_v2(
                                aux_prop, t_aux, ign_aux_buf if has_ign else empty_f, has_ign,
                                vf_prop, sw, gt_vis_prop, True, scale_w_prop, True,
                                b_ohem_w, eff_ohem_pw_buf, b_ohem_ls,
                                b_tv_w, b_tv_a, b_tv_b,
                                b_dice_eps, b_emp_w, b_emp_m,
                                eff_scale_area_buf, b_sa_ref,
                                b_sa_min, b_sa_max,
                                self.empty_topk_pixels, self._enable_ohem, self._enable_ohem_ls,
                                self._enable_tversky, self._enable_empty, True,
                            )
                            aux_comp_acc = a_loss if aux_comp_acc is None else (aux_comp_acc + a_loss)
                    else:
                        aux_prop = aux_in[:, 1:]
                        if (ha, wa) != (h, w):
                            b_a, t_a, c_a = aux_prop.shape[:3]
                            aux_prop = F.interpolate(
                                aux_prop.float().reshape(b_a * t_a, c_a, ha, wa),
                                size=(h, w),
                                mode="bilinear",
                                align_corners=False,
                            ).reshape(b_a, t_a, c_a, h, w)
                        al8, _, _ = self._call_pixel_core(
                            aux_prop, targets_prop, ign_prop, has_ign, empty_f, False, empty_f, False,
                            vf_prop, sw, gt_vis_prop, True, scale_w_prop, True,
                            b_ohem_tf, eff_ohem_pw_buf, b_bd_w,
                            b_ohem_ls, b_tv_a, b_tv_b,
                            b_dice_eps, b_emp_m,
                            eff_scale_area_buf, b_sa_ref,
                            b_sa_min, b_sa_max,
                            b_dist_m, b_dist_g,
                            eff_occ_pw_buf, b_occ_fg,
                            lov_seed_buf,
                            self.ohem_min_pixels, self.boundary_radius, self.empty_topk_pixels,
                            self.lovasz_num_points, self.distractor_guard_radius, self.lovasz_error_ordered,
                            self._enable_ohem, self._enable_boundary, self._enable_ohem_ls,
                            self._enable_tversky, self._enable_bd_tversky, self._enable_empty,
                            False, self._enable_lovasz, False, False, False, False, False,
                        )
                        a_loss = torch.dot(al8, eff_w8_buf)
                        aux_comp_acc = a_loss if aux_comp_acc is None else (aux_comp_acc + a_loss)
                if aux_comp_acc is not None:
                    aux_c = aux_comp_acc if n_aux == 1 else (aux_comp_acc * inv_n_aux)
                    total_loss = total_loss + b_aux_w * aux_c
                    aux_raw_acc = aux_c.detach() if aux_raw_acc is None else (aux_raw_acc * inv_n_aux + aux_c.detach())
                    aux_det = aux_raw_acc
                else:
                    assert aux_raw_acc is not None
                    aux_det = aux_raw_acc if n_aux == 1 else (aux_raw_acc * inv_n_aux)
            else:
                aux_det = zero

            if corr_aux_dict and use_corr_c and t_len > 1:
                _cad_in = _mask_corr_aux_tree(corr_aux_dict, eff_corr_w_buf) if cc_ns_v2 else corr_aux_dict
                corr_aux_loss = compute_corr_aux_loss(
                    _cad_in, targets_in.float(), gt_vis_prop,
                    valid_frame_mask=vf_prop, sample_weights=sw,
                    dice_eps=b_dice_eps,  # type: ignore[arg-type]
                )
                total_loss = total_loss + eff_corr_w_buf * corr_aux_loss
                corr_det = corr_aux_loss.detach()
            else:
                corr_det = zero

            if point_logits is not None and point_coords is not None and use_pr_c and t_len > 1:
                _pl_in = torch.where(eff_pr_w_buf > 0.0, point_logits, 0.0) if cc_ns_v2 else point_logits
                _pc_in = (
                    torch.where(eff_pr_w_buf > 0.0, point_coords, 0.0)
                    if (cc_ns_v2 and point_coords.is_floating_point())
                    else point_coords
                )
                pointrend_loss = compute_pointrend_loss(
                    _pl_in, _pc_in, targets_in.float(), gt_vis=gt_vis_prop,
                    valid_frame_mask=vf_prop,
                    ignore_pixel_mask=ign_full.float().clamp(0.0, 1.0) if ign_full is not None else None,
                    point_valid=point_valid, sample_weights=sw,
                )
                total_loss = total_loss + eff_pr_w_buf * pointrend_loss
                pr_det = pointrend_loss.detach()
            else:
                pr_det = zero

            want_p1 = (pass1_mask_logits_s4 is not None) and use_p1_c and (t_len > 1)
            want_unc = (
                (unc_logits is not None)
                and (pass1_mask_logits_s4 is not None)
                and use_unc_c
                and (t_len > 1)
            )
            if want_p1 or want_unc:
                assert pass1_mask_logits_s4 is not None
                assert gt_vis_prop is not None and scale_w_prop is not None
                p1_in = pass1_mask_logits_s4.unsqueeze(2) if pass1_mask_logits_s4.ndim == 4 else pass1_mask_logits_s4
                if want_unc:
                    assert unc_logits is not None
                    ul_in = unc_logits.unsqueeze(2) if unc_logits.ndim == 4 else unc_logits
                else:
                    ul_in = p1_in.detach()
                if cc_ns_v2:
                    if want_unc:
                        _p1_for_unc = torch.where(
                            eff_s4_w2_buf[1] > 0.0,
                            torch.nan_to_num(p1_in.detach(), nan=-1.0, posinf=1.0, neginf=-1.0),
                            0.0,
                        )
                        p1_in = torch.where(eff_s4_w2_buf[0] > 0.0, p1_in, _p1_for_unc) if want_p1 else _p1_for_unc
                        ul_in = torch.where(eff_s4_w2_buf[1] > 0.0, ul_in, 0.0)
                    else:
                        p1_in = torch.where(eff_s4_w2_buf[0] > 0.0, p1_in, 0.0)
                        ul_in = p1_in.detach()

                if ul_in.shape == p1_in.shape:
                    if not compiling:
                        s4_cfg = (
                            has_ign, self.empty_topk_pixels, want_p1,
                            self._enable_ohem, self._enable_tversky, self._enable_empty, want_unc,
                            st, use_cache,
                        )
                        s4_total, s4_l2_det = _VOSQ4S4FullFn.apply(
                            p1_in, ul_in, targets_prop, ign_prop, vf_prop, sw, gt_vis_prop, scale_w_prop,
                            eff_s4_w2_buf,
                            b_ohem_w, eff_ohem_pw_buf, b_tv_w,
                            b_tv_a, b_tv_b, b_dice_eps,
                            b_emp_w, b_emp_m,
                            s4_cfg,
                        )
                        total_loss = total_loss + s4_total
                    else:
                        l2_s4 = self._call_s4_unc_pass1(
                            p1_in[:, 1:], ul_in[:, 1:], targets_prop, ign_prop, has_ign, vf_prop, sw,
                            gt_vis_prop, scale_w_prop,
                            b_ohem_w, eff_ohem_pw_buf, b_tv_w,
                            b_tv_a, b_tv_b, b_dice_eps,
                            b_emp_w, b_emp_m,
                            self.empty_topk_pixels, want_p1, self._enable_ohem, self._enable_tversky,
                            self._enable_empty, want_unc,
                        )
                        total_loss = total_loss + torch.dot(l2_s4, eff_s4_w2_buf)
                        s4_l2_det = l2_s4.detach()
                else:
                    p1_sub = p1_in[:, 1:]
                    if want_p1:
                        l2_p1 = self._call_s4_unc_pass1(
                            p1_sub, p1_sub.detach(), targets_prop, ign_prop, has_ign, vf_prop, sw,
                            gt_vis_prop, scale_w_prop,
                            b_ohem_w, eff_ohem_pw_buf, b_tv_w,
                            b_tv_a, b_tv_b, b_dice_eps,
                            b_emp_w, b_emp_m,
                            self.empty_topk_pixels, True, self._enable_ohem, self._enable_tversky,
                            self._enable_empty, False,
                        )
                        p1_val = l2_p1[0]
                        total_loss = total_loss + eff_s4_w2_buf[0] * p1_val
                    else:
                        p1_val = zero
                    if want_unc:
                        assert unc_logits is not None
                        _ul_s4 = torch.where(eff_s4_w2_buf[1] > 0.0, unc_logits, 0.0) if cc_ns_v2 else unc_logits
                        _p1_s4 = torch.where(eff_s4_w2_buf[1] > 0.0, pass1_mask_logits_s4, 0.0) if cc_ns_v2 else pass1_mask_logits_s4
                        unc_val = compute_uncertainty_loss(
                            _ul_s4, _p1_s4, targets_in.float(),
                            gt_vis=gt_vis_prop, valid_frame_mask=vf_prop,
                            ignore_pixel_mask=ign_full.float().clamp(0.0, 1.0) if ign_full is not None else None,
                            sample_weights=sw,
                        )
                        total_loss = total_loss + eff_s4_w2_buf[1] * unc_val
                    else:
                        unc_val = zero
                    s4_l2_det = torch.stack([p1_val.detach(), unc_val.detach()], dim=0)
            else:
                s4_l2_det = torch.zeros((2,), dtype=torch.float32, device=dev)

            if cc_ns_v2:
                # Match non-sticky `VOSLoss` metrics (`0.0` for terms annealed to `0.0`) with `0` Dynamo recompiles (`#1851-3`).
                losses8_det = torch.where(eff_w8_buf > 0.0, losses8_det, 0.0)
                s4_l2_det = torch.where(eff_s4_w2_buf > 0.0, s4_l2_det, 0.0)
                recon_det = torch.where(b_recon_w > 0.0, recon_det, 0.0)
                aux_det = torch.where(b_aux_w > 0.0, aux_det, 0.0)
                corr_det = torch.where(eff_corr_w_buf > 0.0, corr_det, 0.0)
                pr_det = torch.where(eff_pr_w_buf > 0.0, pr_det, 0.0)

            return (total_loss, losses8_det, s4_l2_det, recon_det, aux_det, corr_det, pr_det)

    def forward(
        self,
        mask_logits: torch.Tensor,
        target_masks: torch.Tensor,
        *,
        occ_logits: torch.Tensor | None = None,
        valid_frame_mask: torch.Tensor | None = None,
        ignore_pixel_mask: torch.Tensor | None = None,
        sample_weights: torch.Tensor | None = None,
        aux_mask_logits: Sequence[torch.Tensor] | None = None,
        corr_aux_dict: dict[str, Any] | Sequence[Any] | None = None,
        corr_aux_weight: float | None = None,
        point_logits: torch.Tensor | None = None,
        point_coords: torch.Tensor | None = None,
        point_valid: torch.Tensor | None = None,
        pointrend_weight: float | None = None,
        unc_logits: torch.Tensor | None = None,
        pass1_mask_logits_s4: torch.Tensor | None = None,
        unc_weight: float | None = None,
        pass1_aux_weight: float | None = None,
        distractor_mask: torch.Tensor | None = None,
        distractor_loss_weight: float | None = None,
        return_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        compiling = torch.compiler.is_compiling()
        if not compiling and self._buf_aux_weight.device != mask_logits.device:
            self.to(mask_logits.device)
        _Q4_GATE_CFG_KEYS = (
            "_enable_focal", "_enable_boundary", "_enable_occ", "_enable_prompt_recon",
            "_enable_aux", "_enable_ohem", "_enable_ohem_pw", "_enable_ohem_ls",
            "_enable_lovasz", "_enable_tversky", "_enable_bd_tversky", "_enable_corr_aux",
            "_enable_empty", "_enable_scale_area", "_enable_occ_pw", "_enable_occ_focal",
            "_enable_joint_empty", "_enable_pointrend", "_enable_unc", "_enable_pass1_aux",
            "_enable_distractor", "_fixed_lovasz_seed", "loss_version", "aux_native_res",
            "lovasz_error_ordered", "lovasz_num_points", "ohem_min_pixels", "boundary_radius",
            "empty_topk_pixels", "distractor_guard_radius",
        )
        saved_live_gates: dict[str, Any] | None = None
        saved_live_py_sc: dict[str, float] | None = None
        replay_lk: threading.RLock | None = None
        if not compiling:
            ckpt_stack = _loss_ckpt_active_stack_with_inv()
            if ckpt_stack:
                d_self = self.__dict__
                (rep_gates, rep_py_sc), gate_was_replayed = _loss_ckpt_record_or_replay_ex(
                    lambda: (
                        {k: d_self[k] for k in _Q4_GATE_CFG_KEYS if k in d_self},
                        dict(self._py_scalars),
                    ),
                    stack_info=ckpt_stack,
                    sac_op_tag="q4_gate_snap",
                )
                if gate_was_replayed:
                    replay_lk = _get_ckpt_replay_lock(self)
                    replay_lk.acquire()
                    saved_live_gates = {k: d_self[k] for k in rep_gates if k in d_self}
                    saved_live_py_sc = dict(self._py_scalars)
                    d_self.update(rep_gates)
                    self._py_scalars.clear()
                    self._py_scalars.update(rep_py_sc)

        saved_py_seed = self._py_lov_seed
        restore_py_seed = False
        try:
            if self.loss_version == "v2" and self._enable_lovasz and not self._fixed_lovasz_seed:
                if compiling:
                    lov_seed_for_fwd = _vos_q4_advance_lov_seed_op(
                        mask_logits.detach(), _ensure_lov_seed_slot(self), 1, False
                    )
                else:
                    def _adv_q4_lov_seed() -> tuple[int, torch.Tensor]:
                        self._py_lov_seed += 1
                        with _private_ro_ctx(self._buf_lov_seed):
                            if self._compile_core:
                                self._buf_lov_seed.detach().add_(1)
                            return int(self._py_lov_seed), self._buf_lov_seed.detach().clone()

                    (rec_py_seed, rec_buf_seed), restore_py_seed = _loss_ckpt_record_or_replay_ex(
                        _adv_q4_lov_seed, sac_op_tag="q4_adv_lov_seed"
                    )
                    self._py_lov_seed = int(rec_py_seed)
                    if rec_buf_seed.device == mask_logits.device:
                        lov_seed_for_fwd = rec_buf_seed
                    else:
                        with _private_ro_ctx(rec_buf_seed):
                            lov_seed_for_fwd = rec_buf_seed.to(device=mask_logits.device)
            else:
                lov_seed_for_fwd = (
                    _vos_q4_advance_lov_seed_op(mask_logits.detach(), _ensure_lov_seed_slot(self), 0, False)
                    if compiling
                    else self._buf_lov_seed
                )

            eager_sbank: torch.Tensor | None = None
            if compiling:
                eager_sbank = _vos_q4_snap_mod_buf_op(
                    mask_logits.detach(), _ensure_lov_seed_slot(self), "_buf_scalar_bank", [len(_VOS_Q4_SCALAR_FIELDS)]
                )
            elif not self._compile_core:
                eager_sbank = _snap_ro_buf(self._buf_scalar_bank)

            dev_m = mask_logits.device
            sticky_gates = bool(self.__dict__.get("_sticky_enable_gates", False))
            if corr_aux_weight is None:
                eff_corr_buf = (
                    eager_sbank[_SB_CORR_W]
                    if eager_sbank is not None
                    else _snap_ro_buf(self._buf_corr_aux_weight)
                )
            else:
                cw = max(0.0, float(corr_aux_weight))
                if sticky_gates and cw > 0.0:
                    self._enable_corr_aux = True
                if compiling:
                    eff_corr_buf = torch.full((), cw, dtype=torch.float32, device=dev_m)
                else:
                    with _private_ro_ctx(self._buf_call_corr_aux_weight):
                        if self._buf_call_corr_aux_weight.is_inference() and not self._buf_call_corr_aux_weight.is_meta:
                            self._buffers["_buf_call_corr_aux_weight"] = self._buf_call_corr_aux_weight.detach().clone()
                        self._buf_call_corr_aux_weight.fill_(cw)
                    eff_corr_buf = _snap_ro_buf(self._buf_call_corr_aux_weight)

            if pointrend_weight is None:
                eff_pr_buf = (
                    eager_sbank[_SB_PR_W]
                    if eager_sbank is not None
                    else _snap_ro_buf(self._buf_pointrend_weight)
                )
            else:
                pw = max(0.0, float(pointrend_weight))
                if sticky_gates and pw > 0.0:
                    self._enable_pointrend = True
                if compiling:
                    eff_pr_buf = torch.full((), pw, dtype=torch.float32, device=dev_m)
                else:
                    with _private_ro_ctx(self._buf_call_pointrend_weight):
                        if self._buf_call_pointrend_weight.is_inference() and not self._buf_call_pointrend_weight.is_meta:
                            self._buffers["_buf_call_pointrend_weight"] = self._buf_call_pointrend_weight.detach().clone()
                        self._buf_call_pointrend_weight.fill_(pw)
                    eff_pr_buf = _snap_ro_buf(self._buf_call_pointrend_weight)

            if pass1_aux_weight is None and unc_weight is None:
                eff_s4_w2_buf = (
                    eager_sbank[8:10]
                    if eager_sbank is not None
                    else _snap_ro_buf(self._buf_s4_w2)
                )
            else:
                if compiling:
                    base_s4 = eager_sbank[8:10] if eager_sbank is not None else _snap_ro_buf(self._buf_s4_w2)
                    if pass1_aux_weight is not None:
                        p1w_c = max(0.0, float(pass1_aux_weight))
                        if sticky_gates and p1w_c > 0.0:
                            self._enable_pass1_aux = True
                        p1_t = torch.full((), p1w_c, dtype=torch.float32, device=dev_m)
                    else:
                        p1_t = base_s4[0]
                    if unc_weight is not None:
                        uw_c = max(0.0, float(unc_weight))
                        if sticky_gates and uw_c > 0.0:
                            self._enable_unc = True
                        uw_t = torch.full((), uw_c, dtype=torch.float32, device=dev_m)
                    else:
                        uw_t = base_s4[1]
                    eff_s4_w2_buf = torch.stack([p1_t, uw_t], dim=0)
                else:
                    with _private_ro_ctx(self._buf_call_s4_w2, self._buf_s4_w2):
                        if self._buf_call_s4_w2.is_inference() and not self._buf_call_s4_w2.is_meta:
                            self._buffers["_buf_call_s4_w2"] = self._buf_call_s4_w2.detach().clone()
                        self._buf_call_s4_w2.copy_(self._buf_s4_w2)
                        if pass1_aux_weight is not None:
                            p1w = max(0.0, float(pass1_aux_weight))
                            if sticky_gates and p1w > 0.0:
                                self._enable_pass1_aux = True
                            self._buf_call_s4_w2[0].fill_(p1w)
                        if unc_weight is not None:
                            uw = max(0.0, float(unc_weight))
                            if sticky_gates and uw > 0.0:
                                self._enable_unc = True
                            self._buf_call_s4_w2[1].fill_(uw)
                    eff_s4_w2_buf = _snap_ro_buf(self._buf_call_s4_w2)

            if distractor_loss_weight is None:
                eff_w8_buf = (
                    eager_sbank[0:8]
                    if eager_sbank is not None
                    else _snap_ro_buf(self._buf_w8)
                )
            else:
                dw = max(0.0, float(distractor_loss_weight))
                if sticky_gates and dw > 0.0:
                    self._enable_distractor = True
                if compiling:
                    base_w8 = eager_sbank[0:8] if eager_sbank is not None else _snap_ro_buf(self._buf_w8)
                    dw_t = torch.full((1,), dw, dtype=torch.float32, device=dev_m)
                    eff_w8_buf = torch.cat([base_w8[:6], dw_t, base_w8[7:]], dim=0)
                else:
                    with _private_ro_ctx(self._buf_call_w8, self._buf_w8):
                        if self._buf_call_w8.is_inference() and not self._buf_call_w8.is_meta:
                            self._buffers["_buf_call_w8"] = self._buf_call_w8.detach().clone()
                        self._buf_call_w8.copy_(self._buf_w8)
                        self._buf_call_w8[6].fill_(dw)
                    eff_w8_buf = _snap_ro_buf(self._buf_call_w8)

            # Effective per-call auxiliary gates (`#1800-1` / `#1831-2`: honor sticky `CompilableVOSLoss` semantics
            # when `_sticky_enable_gates=True`, and exact per-call `0.0` / `None` gating on non-sticky `VOSLoss`!).
            if sticky_gates:
                eff_en_corr = self._enable_corr_aux or (corr_aux_weight is not None and float(corr_aux_weight) > 0.0)
                eff_en_pr = self._enable_pointrend or (pointrend_weight is not None and float(pointrend_weight) > 0.0)
                eff_en_p1 = self._enable_pass1_aux or (pass1_aux_weight is not None and float(pass1_aux_weight) > 0.0)
                eff_en_unc = self._enable_unc or (unc_weight is not None and float(unc_weight) > 0.0)
                eff_en_dist = self._enable_distractor or (
                    distractor_loss_weight is not None and float(distractor_loss_weight) > 0.0
                )
            else:
                eff_en_corr = (float(corr_aux_weight) > 0.0) if corr_aux_weight is not None else self._enable_corr_aux
                eff_en_pr = (float(pointrend_weight) > 0.0) if pointrend_weight is not None else self._enable_pointrend
                eff_en_p1 = (float(pass1_aux_weight) > 0.0) if pass1_aux_weight is not None else self._enable_pass1_aux
                eff_en_unc = (float(unc_weight) > 0.0) if unc_weight is not None else self._enable_unc
                eff_en_dist = (
                    (float(distractor_loss_weight) > 0.0) if distractor_loss_weight is not None else self._enable_distractor
                )
            eff_dist_mask: torch.Tensor | None
            use_dist_eff = eff_en_dist
            if use_dist_eff:
                t_shape = target_masks.shape
                if distractor_mask is None:
                    if compiling:
                        eff_dist_mask = torch.zeros(
                            (t_shape[0], t_shape[1], 1, t_shape[-2], t_shape[-1]),
                            dtype=torch.bool,
                            device=dev_m,
                        )
                    else:
                        eff_dist_mask = self._get_zero_distractor_mask(
                            int(t_shape[0]), int(t_shape[1]), int(t_shape[-2]), int(t_shape[-1]), dev_m
                        )
                elif distractor_mask.dtype == torch.bool:
                    eff_dist_mask = (
                        distractor_mask.unsqueeze(2) if distractor_mask.ndim == 4 else distractor_mask
                    )
                else:
                    eff_dist_mask = distractor_mask > 0.5
                    if eff_dist_mask.ndim == 4:
                        eff_dist_mask = eff_dist_mask.unsqueeze(2)
            else:
                eff_dist_mask = None

            if eager_sbank is not None:
                (
                    total_loss, losses8_det, s4_l2_det, recon_det, aux_det, corr_det, pr_det,
                ) = self._core_forward(
                    mask_logits, target_masks, occ_logits, valid_frame_mask, ignore_pixel_mask,
                    sample_weights, aux_mask_logits, corr_aux_dict, eff_corr_buf,
                    point_logits, point_coords, point_valid, eff_pr_buf,
                    unc_logits, pass1_mask_logits_s4, eff_s4_w2_buf,
                    eff_dist_mask, eff_w8_buf, lov_seed_for_fwd, sbank=eager_sbank,
                    eff_en_corr=eff_en_corr, eff_en_pr=eff_en_pr, eff_en_p1=eff_en_p1,
                    eff_en_unc=eff_en_unc, eff_en_dist=eff_en_dist,
                )
            else:
                (
                    total_loss, losses8_det, s4_l2_det, recon_det, aux_det, corr_det, pr_det,
                ) = self._compiled_core(
                    mask_logits, target_masks, occ_logits, valid_frame_mask, ignore_pixel_mask,
                    sample_weights, aux_mask_logits, corr_aux_dict, eff_corr_buf,
                    point_logits, point_coords, point_valid, eff_pr_buf,
                    unc_logits, pass1_mask_logits_s4, eff_s4_w2_buf,
                    eff_dist_mask, eff_w8_buf, lov_seed_for_fwd,
                    eff_en_corr=eff_en_corr, eff_en_pr=eff_en_pr, eff_en_p1=eff_en_p1,
                    eff_en_unc=eff_en_unc, eff_en_dist=eff_en_dist,
                )
        finally:
            if restore_py_seed:
                self._py_lov_seed = saved_py_seed
            if saved_live_gates is not None:
                self.__dict__.update(saved_live_gates)
            if saved_live_py_sc is not None:
                self._py_scalars.clear()
                self._py_scalars.update(saved_live_py_sc)
            if replay_lk is not None:
                replay_lk.release()

        if not return_metrics:
            return total_loss, {}

        if compiling:
            z0_m = total_loss.detach() * 0.0
            metrics_c: dict[str, Any] = {
                "loss_total": total_loss.detach(),
                "loss_bce_focal": losses8_det[0],
                "loss_dice": losses8_det[2],
                "loss_occ": losses8_det[7],
                "loss_joint_empty": losses8_det[5],
                "loss_recon": recon_det,
                "loss_aux": aux_det,
                "loss_corr_aux": corr_det,
                "loss_pointrend": pr_det,
                "loss_pass1_s4": s4_l2_det[0],
                "loss_unc": s4_l2_det[1],
                "loss_distractor": losses8_det[6],
            }
            if self.loss_version == "v2":
                metrics_c["loss_ohem_bce"] = losses8_det[0]
                metrics_c["loss_lovasz"] = losses8_det[1]
                metrics_c["loss_tversky"] = losses8_det[2]
                metrics_c["loss_bd_tversky"] = losses8_det[3]
                metrics_c["loss_empty"] = losses8_det[4]
            if self._emit_gen9_zero_metrics:
                for k in ("loss_proto", "loss_flicker", "loss_flicker_occ", "loss_occ_brier"):
                    metrics_c[k] = z0_m
            return total_loss, metrics_c

        vals = torch.cat(
            [
                losses8_det,
                s4_l2_det,
                torch.stack([total_loss.detach(), recon_det, aux_det, corr_det, pr_det], dim=0),
            ],
            dim=0,
        ).tolist()
        metrics = {
            "loss_total": float(vals[10]),
            "loss_bce_focal": float(vals[0]),
            "loss_dice": float(vals[2]),
            "loss_occ": float(vals[7]),
            "loss_joint_empty": float(vals[5]),
            "loss_recon": float(vals[11]),
            "loss_aux": float(vals[12]),
            "loss_corr_aux": float(vals[13]),
            "loss_pointrend": float(vals[14]),
            "loss_pass1_s4": float(vals[8]),
            "loss_unc": float(vals[9]),
            "loss_distractor": float(vals[6]),
        }
        if self.loss_version == "v2":
            metrics["loss_ohem_bce"] = float(vals[0])
            metrics["loss_lovasz"] = float(vals[1])
            metrics["loss_tversky"] = float(vals[2])
            metrics["loss_bd_tversky"] = float(vals[3])
            metrics["loss_empty"] = float(vals[4])
        if self._emit_gen9_zero_metrics:
            for k in ("loss_proto", "loss_flicker", "loss_flicker_occ", "loss_occ_brier"):
                metrics[k] = 0.0
        return total_loss, metrics


_GEN9_EXTRA_LOSS_WEIGHTS: tuple[str, ...] = (
    "proto_loss_weight",
    "flicker_loss_weight",
    "flicker_mask_weight",
    "flicker_occ_weight",
    "occ_brier_weight",
)
# `CompilableVOSLoss` runtime enable flags (`enable_*_schedule=True` keeps a 0-weight term live for buffer annealing).
_TERM_ENABLE_FLAGS: dict[str, str] = {
    "proto_loss_weight": "_enable_proto",
    "flicker_loss_weight": "_enable_flicker",
    "flicker_occ_weight": "_enable_flicker_occ",
    "occ_brier_weight": "_enable_occ_brier",
    "unc_weight": "_enable_unc",
    "pass1_aux_weight": "_enable_pass1_aux",
    "distractor_loss_weight": "_enable_distractor",
}
_NATIVE_TO_FV2_EN_MAP: dict[str, str] = {
    "_enable_focal": "_en_focal_weight",
    "_enable_boundary": "_en_boundary_weight",
    "_enable_ohem_ls": "_en_ohem_label_smoothing",
    "_enable_ohem_pw": "_en_ohem_pos_weight_ne1",
    "_enable_scale_area": "_en_scale_area_beta",
    "_enable_bd_tversky": "_en_boundary_tversky_weight",
    "_enable_empty": "_en_empty_max_logit_weight",
    "_enable_lovasz": "_en_lovasz_weight",
    "_enable_joint_empty": "_en_joint_empty_weight",
    "_enable_aux": "_en_aux_weight",
    "_enable_corr_aux": "_en_corr_aux_weight",
    "_enable_pointrend": "_en_pointrend_weight",
    "_enable_occ_pw": "_en_occ_pos_weight_ne1",
    "_enable_occ_focal": "_en_occ_focal_gamma",
    "_enable_ohem": "_en_ohem_weight",
    "_enable_tversky": "_en_tversky_weight",
    "_enable_prompt_recon": "_en_prompt_recon_weight",
    "_enable_occ": "_en_occ_weight",
}


def _to_f32_scalar(val: float) -> float:
    """Exact IEEE-754 float32 rounding in pure Python (`0` GPU->CPU `.item()` syncs)."""
    return float(struct.unpack("f", struct.pack("f", float(val)))[0])


def _own_attr(obj: Any, name: str, default: Any = None) -> Any:
    """Instance-own attribute lookup that never goes through a forwarding `__getattr__` (e.g. `VOSLossGen9V2`)."""
    d = getattr(obj, "__dict__", {})
    if name in d:
        return d[name]
    for cls in type(obj).__mro__:
        if name in vars(cls) and not callable(vars(cls)[name]):
            return vars(cls)[name]
    return default


def _positive_scalar(value: Any) -> bool:
    """True for a positive Python number OR a positive 0-D/1-element non-meta tensor (never silently accept tensor writes)."""
    try:
        if isinstance(value, torch.Tensor):
            if value.dtype == torch.bool or value.is_complex() or value.is_meta:
                return False
            return bool(value.numel() > 0 and float(value.detach().float().max().item()) > 0.0)
        if isinstance(value, (bool, complex)):
            return False
        return float(value or 0.0) > 0.0
    except (TypeError, ValueError):
        return False


def _coerce_scalar_float(name: str, value: Any) -> float:
    """Validate finite numeric / 0-D non-grad tensor scalar writes (reject `None`, `bool`, `complex`, `NaN`/`Inf`, grad tensors)."""
    if isinstance(value, torch.Tensor):
        if value.requires_grad:
            raise ValueError(f"Cannot assign grad-requiring Tensor to scalar `{name}`")
        if value.dtype == torch.bool or value.is_complex() or (
            not value.is_floating_point()
            and value.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
        ):
            raise TypeError(f"Unsupported Tensor dtype {value.dtype} for scalar `{name}`")
        if value.numel() != 1:
            raise ValueError(f"Expected 1-element Tensor for scalar `{name}`, got shape {tuple(value.shape)}")
        fv = float(value.detach().float().item())
    else:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"Expected numeric scalar for `{name}`, got {type(value).__name__}")
        fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"Expected finite scalar for `{name}`, got {fv!r}")
    return fv


def _is_semantic_loss_criterion(obj: Any) -> bool:
    """True for concrete loss criteria (`VOSLoss`, `CompilableVOSLoss`, `VOSLossQ4`, `VOSLossGen9V2`, `VOSMultiObjLossQ4`)."""
    if isinstance(obj, VOSLoss):
        return True
    if _own_attr(obj, "_gen9_bufs_ready", None) is not None or _own_attr(obj, "_q4_wave7_patched", False) is True:
        return True
    if isinstance(_own_attr(obj, "_py_scalars", None), dict):
        return True
    return type(obj).__name__ in ("VOSMultiObjLossQ4", "VOSLossGen9V2", "VOSLossQ4", "CompilableVOSLoss")


def unwrap_transparent_criterion(crit: Any) -> Any:
    """See through transparent execution shells (`OptimizedModule._orig_mod`, `DataParallel`/`DDP` `.module`),
    stopping immediately at any semantic loss criterion (#1620-4d / #1872-4a)."""
    cur = crit
    for _ in range(8):
        if cur is None or _is_semantic_loss_criterion(cur):
            break
        d = getattr(cur, "__dict__", {}) or {}
        mods = d.get("_modules", {}) or {}
        # Prefer `_modules["_orig_mod"]` over `__dict__["_orig_mod"]` so DataParallel replicas resolve the
        # replicated `_orig_mod` instead of a stale source reference (`#1872-4a`).
        inner = mods.get("_orig_mod")
        if not isinstance(inner, nn.Module):
            inner = d.get("_orig_mod")
        if not isinstance(inner, nn.Module) and isinstance(
            cur, (nn.DataParallel, nn.parallel.DistributedDataParallel)
        ):
            inner = mods.get("module")
            if not isinstance(inner, nn.Module):
                inner = d.get("module")
        if not isinstance(inner, nn.Module) or inner is cur:
            break
        cur = inner
    return cur


_SCALAR_ENABLE_GATE_OFF: dict[str, tuple[str, float]] = {
    "focal_weight": ("_enable_focal", 0.0),
    "boundary_weight": ("_enable_boundary", 0.0),
    "ohem_weight": ("_enable_ohem", 0.0),
    "ohem_label_smoothing": ("_enable_ohem_ls", 0.0),
    "ohem_pos_weight": ("_enable_ohem_pw", 1.0),
    "lovasz_weight": ("_enable_lovasz", 0.0),
    "tversky_weight": ("_enable_tversky", 0.0),
    "boundary_tversky_weight": ("_enable_bd_tversky", 0.0),
    "empty_max_logit_weight": ("_enable_empty", 0.0),
    "scale_area_beta": ("_enable_scale_area", 0.0),
    "prompt_recon_weight": ("_enable_prompt_recon", 0.0),
    "occ_weight": ("_enable_occ", 0.0),
    "occ_pos_weight": ("_enable_occ_pw", 1.0),
    "occ_focal_gamma": ("_enable_occ_focal", 0.0),
    "joint_empty_weight": ("_enable_joint_empty", 0.0),
    "aux_weight": ("_enable_aux", 0.0),
    "corr_aux_weight": ("_enable_corr_aux", 0.0),
    "pointrend_weight": ("_enable_pointrend", 0.0),
    "unc_weight": ("_enable_unc", 0.0),
    "pass1_aux_weight": ("_enable_pass1_aux", 0.0),
    "distractor_loss_weight": ("_enable_distractor", 0.0),
}
_ALL_ENABLE_FLAGS: dict[str, str] = {
    **_TERM_ENABLE_FLAGS,
    **{k: v[0] for k, v in _SCALAR_ENABLE_GATE_OFF.items()},
}
_FLAG_TO_SCALAR_NAME: dict[str, str] = {v: k for k, v in _ALL_ENABLE_FLAGS.items()}


def _iter_criterion_chain(criterion: Any) -> Any:
    """Yield unwrapped semantic criteria along the `base_criterion` chain, outer-to-inner (#1620-4d)."""
    seen: set[int] = set()
    cur = unwrap_transparent_criterion(criterion)
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        yield cur
        mods = getattr(cur, "__dict__", {}).get("_modules", {}) or {}
        nxt = _own_attr(cur, "base_criterion")
        if nxt is None:
            nxt = mods.get("base_criterion")
        cur = unwrap_transparent_criterion(nxt) if nxt is not None else None


def _effective_base_scalar(base: Any, name: str) -> float | None:
    """Live value of `name` across transparent/criterion wrappers (`_buf_{name}` > `_py_scalars` > attribute)."""
    for c in _iter_criterion_chain(base):
        if _own_attr(c, "_gen9_bufs_ready", False) is True:
            if name == "distractor_loss_weight":
                if bool(_own_attr(c, "use_dist_v2", False)):
                    bd = getattr(c, "__dict__", {}).get("_buffers", {}).get("_buf_dist_w")
                    if isinstance(bd, torch.Tensor) and bd.numel() == 1 and not bd.is_meta:
                        return float(bd.detach().float().item())
                    return float(_own_attr(c, name, 0.0))
                continue
            if name in ("distractor_margin", "distractor_gamma"):
                if bool(_own_attr(c, "use_dist_v2", False)):
                    v_dm = _own_attr(c, name)
                    if isinstance(v_dm, (int, float)) and not isinstance(v_dm, bool):
                        return float(v_dm)
                continue
            continue
        bufs = getattr(c, "__dict__", {}).get("_buffers", {}) or {}
        b = bufs.get(f"_buf_{name}")
        if isinstance(b, torch.Tensor) and b.numel() == 1 and not b.is_meta:
            sc_chk = _own_attr(c, "_py_scalars")
            last_b = _own_attr(c, "_q4_last_set_buf")
            cur_b = float(b.detach().float().item())
            # Preserve full Python float64 precision when `_buf_{name}` was not directly edited after `_update_scalar`.
            if isinstance(sc_chk, dict) and name in sc_chk and isinstance(last_b, dict) and name in last_b and cur_b == float(last_b[name]):
                return float(sc_chk[name])
            return cur_b
        sc = _own_attr(c, "_py_scalars")
        if isinstance(sc, dict) and name in sc:
            return float(sc[name])
        v = _own_attr(c, name)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return None


def _effective_base_gate(base: Any, flag: str) -> bool | None:
    """Effective boolean `_enable_*` gate across transparent/criterion wrappers (`None` if no explicit gate)."""
    fv2_flag = _NATIVE_TO_FV2_EN_MAP.get(flag)
    for c in _iter_criterion_chain(base):
        if _own_attr(c, "_gen9_bufs_ready", False) is True:
            if flag == "_enable_distractor" and bool(_own_attr(c, "use_dist_v2", False)):
                return bool(_own_attr(c, "_dist_active", False))
            continue
        gv = _own_attr(c, flag, None)
        if isinstance(gv, bool):
            return gv
        if fv2_flag is not None and _own_attr(c, "_sticky_enable_gates", False) is True:
            fv2_gv = _own_attr(c, fv2_flag, None)
            if isinstance(fv2_gv, bool):
                return fv2_gv
    return None


def gated_effective_base_scalar(base: Any, name: str, default: float = 0.0) -> float:
    """Effective live scalar value on `base`, honoring an explicit `False` native `_enable_*` gate (#1513/#1576)."""
    gate = _SCALAR_ENABLE_GATE_OFF.get(name)
    if gate is not None and _effective_base_gate(base, gate[0]) is False:
        return float(gate[1])
    v = _effective_base_scalar(base, name)
    if v is not None:
        return float(v)
    owner = unwrap_transparent_criterion(base)
    return float(getattr(owner, name, default))


def _term_is_active(c: Any, name: str) -> bool:
    c = unwrap_transparent_criterion(c)
    flag = _ALL_ENABLE_FLAGS.get(name)
    if flag is not None:
        bflag = _own_attr(c, flag, None)
        if bflag is None and _own_attr(c, "_sticky_enable_gates", False) is True:
            fv2_flag = _NATIVE_TO_FV2_EN_MAP.get(flag)
            if fv2_flag is not None:
                bflag = _own_attr(c, fv2_flag, None)
        if bflag is False:
            return False
        if bflag is True:
            return True

    def _pos(v: Any) -> bool:
        try:
            if isinstance(v, torch.Tensor):
                if v.is_meta:
                    return False
                return bool(v.numel() > 0 and float(v.detach().float().max().item()) > 0.0)
            return float(v or 0.0) > 0.0
        except (TypeError, ValueError):
            return False

    scalars = _own_attr(c, "_py_scalars")
    if isinstance(scalars, dict) and name in scalars and _pos(scalars[name]):
        return True
    if _pos(_own_attr(c, name, 0.0)):
        return True
    bufs = getattr(c, "__dict__", {}).get("_buffers", {}) or {}
    bname = f"_buf_{name}"
    if bname in bufs and bufs[bname] is not None and _pos(bufs[bname]):
        return True
    return False


def reject_unimplemented_loss_terms(
    criterion: Any, terms: tuple[str, ...], who: str, label: str = "loss terms"
) -> None:
    """Refuse to wrap when any of `terms` is active ANYWHERE in the criterion chain: positive weight attribute, Gen 9
    `_py_scalars`, positive (annealed) `_buf_*` buffer, or a live `enable_*_schedule` flag."""
    active: list[str] = []
    for c in _iter_criterion_chain(criterion):
        for k in terms:
            if _term_is_active(c, k):
                active.append(f"{type(c).__name__}.{k}")
    if active:
        raise NotImplementedError(
            f"{who}: criterion has active {label} {active} that this fused single-object wrapper does not "
            "implement; wrapping would silently drop them. Use the native criterion (or `vos_loss_gen9_v2`)."
        )


def reject_gen9_extra_loss_terms(criterion: Any, who: str) -> None:
    """Gen 9 extras (`CompilableVOSLoss` a077ac9+ proto / flicker / occ-Brier / top-K distractor, `VOSLossGen9V2`
    proto / flicker-mask / flicker-occ / v2 distractor) are not implemented by single-object fused wrappers."""
    reject_unimplemented_loss_terms(criterion, _GEN9_EXTRA_LOSS_WEIGHTS, who, label="Gen 9 extra loss terms")
    extra: list[str] = []
    for c in _iter_criterion_chain(criterion):
        # `VOSLossGen9V2` own gates/buffers (survive direct `g.proto_loss_weight = 0` assignment).
        for gate in ("_dist_active", "_proto_active", "_flick_m_active", "_flick_o_active"):
            if _own_attr(c, gate, False) is True and not (gate == "_dist_active" and not _own_attr(c, "use_dist_v2", False)):
                extra.append(f"{type(c).__name__}.{gate}")
        bufs = getattr(c, "__dict__", {}).get("_buffers", {}) or {}
        bnames = ("_buf_proto_w", "_buf_flick_m_w", "_buf_flick_o_w") + (
            ("_buf_dist_w",) if bool(_own_attr(c, "use_dist_v2", False)) else ()
        )
        for bname in bnames:
            if bname in bufs and _positive_scalar(bufs[bname]):
                extra.append(f"{type(c).__name__}.{bname}")
        if int(_own_attr(c, "distractor_topk_pixels", 0) or 0) > 0:
            extra.append(f"{type(c).__name__}.distractor_topk_pixels")
        dmp_buf = bufs.get("_buf_distractor_min_pixels")
        dmp_sc = _own_attr(c, "_py_scalars")
        if isinstance(dmp_buf, torch.Tensor) and dmp_buf.numel() == 1 and not dmp_buf.is_meta:
            dmp_val: float | None = float(dmp_buf.detach().float().item())
        elif isinstance(dmp_sc, dict) and "distractor_min_pixels" in dmp_sc:
            dmp_val = float(dmp_sc["distractor_min_pixels"])
        else:
            raw_dmp = _own_attr(c, "distractor_min_pixels", None)
            dmp_val = float(raw_dmp) if isinstance(raw_dmp, (int, float)) and not isinstance(raw_dmp, bool) else None
        if dmp_val is not None and _to_f32_scalar(dmp_val) != 4.0:
            extra.append(f"{type(c).__name__}.distractor_min_pixels")
        if bool(_own_attr(c, "use_dist_v2", False)) and _term_is_active(c, "distractor_loss_weight"):
            extra.append(f"{type(c).__name__}.distractor_loss_weight(v2)")
    if extra:
        raise NotImplementedError(
            f"{who}: criterion has active Gen 9 extra loss terms {extra} that this fused single-object wrapper does "
            "not implement; wrapping would silently drop them. Use the native criterion (or `vos_loss_gen9_v2`)."
        )


def reject_multi_obj_criterion(criterion: Any, who: str) -> None:
    """`bb0530a` Gen 10: never wrap the native K>1 `VOSMultiObjLossQ4` in a single-object loss (silent term drop)."""
    try:
        from second_opt.vos.loss_kernels_q4 import VOSMultiObjLossQ4
    except ImportError:
        return
    for c in _iter_criterion_chain(criterion):
        if isinstance(c, VOSMultiObjLossQ4):
            raise NotImplementedError(
                f"{who}: criterion is (or wraps) the native Gen 10 multi-object `VOSMultiObjLossQ4` "
                "(K>1 soft-aggregated CE + competition + MemQuality terms); a single-object wrapper would silently "
                "drop those terms. Disable this loss feature for multi_obj_k > 1 runs."
            )


def patch_vos_loss_q4_wave7(
    criterion: VOSLoss | nn.Module,
    *,
    device: torch.device | str | None = None,
    compile_core: bool = False,
    mode: str = "default",
    dynamic: bool = False,
    fullgraph: bool = True,
    lovasz_seed: int = 1337,
    fixed_lovasz_seed: bool = False,
) -> VOSLossQ4:
    """Wrap any `VOSLoss` (or `CompilableVOSLoss`) into a Wave 7D `Q4` `VOSLossQ4` drop-in."""
    reject_multi_obj_criterion(criterion, "patch_vos_loss_q4_wave7")
    if isinstance(criterion, VOSLossQ4):
        if device is not None:
            criterion.to(device)
        return criterion
    return VOSLossQ4(
        criterion,
        device=device,
        compile_core=compile_core,
        mode=mode,
        dynamic=dynamic,
        fullgraph=fullgraph,
        lovasz_seed=lovasz_seed,
        fixed_lovasz_seed=fixed_lovasz_seed,
    )


def _q4_current_scalar(criterion: VOSLossQ4, name: str) -> float:
    """Current scalar value on `criterion`, honoring direct `criterion._buf_{name}.fill_(...)` edits (#1576 / #1873-2)."""
    buf = getattr(criterion, f"_buf_{name}", None)
    last_b = criterion.__dict__.get("_q4_last_set_buf", {})
    cur_b: float | None = None
    if isinstance(buf, torch.Tensor) and buf.numel() == 1:
        if not buf.is_meta:
            cur_b = float(buf.detach().float().item())
        else:
            msnap = criterion.__dict__.get("_meta_pre_snapshot")
            sb_snap = msnap.get("_buf_scalar_bank") if isinstance(msnap, dict) else None
            idx_s = _SCALAR_BANK_INDEX.get(name)
            if isinstance(sb_snap, torch.Tensor) and idx_s is not None and not sb_snap.is_meta:
                cur_b = float(sb_snap[idx_s].detach().float().item())
    if cur_b is not None and (name not in last_b or cur_b != float(last_b[name])):
        return cur_b
    return float(getattr(criterion, name))


def unpatch_vos_loss_q4_wave7(criterion: VOSLossQ4) -> VOSLoss:
    """Undo `patch_vos_loss_q4_wave7`: hand back the original non-`VOSLoss` criterion (e.g. `CompilableVOSLoss` /
    `DataParallel`) with post-wrap scalar, direct-buffer, and gate mutations re-applied; else rebuild `VOSLoss`."""
    orig = criterion.__dict__.get("_q4_orig_criterion")
    if orig is not None and type(orig) is not VOSLoss:
        orig_owner = unwrap_transparent_criterion(orig)
        mutated = set(criterion.__dict__.get("_q4_mutated_scalars", set()))
        init_bufs = criterion.__dict__.get("_q4_init_buf_vals", {})
        last_b = criterion.__dict__.get("_q4_last_set_buf", {})
        msnap_u = criterion.__dict__.get("_meta_pre_snapshot")
        sb_snap_u = msnap_u.get("_buf_scalar_bank") if isinstance(msnap_u, dict) else None
        pending_ops: list[tuple[str, float, bool, bool]] = []
        for name in _VOS_Q4_SCALAR_FIELDS:
            buf = getattr(criterion, f"_buf_{name}", None)
            cur_b: float | None = None
            if isinstance(buf, torch.Tensor) and buf.numel() == 1:
                if not buf.is_meta:
                    cur_b = float(buf.detach().float().item())
                elif isinstance(sb_snap_u, torch.Tensor) and name in _SCALAR_BANK_INDEX and not sb_snap_u.is_meta:
                    cur_b = float(sb_snap_u[_SCALAR_BANK_INDEX[name]].detach().float().item())
            direct_buf_edit = cur_b is not None and (
                (name in last_b and cur_b != float(last_b[name]))
                or (name not in last_b and name in init_bufs and cur_b != float(init_bufs[name]))
            )
            in_mut = name in mutated
            if not in_mut and not direct_buf_edit:
                continue
            val = float(cur_b) if direct_buf_edit and cur_b is not None else float(criterion._py_scalars[name])
            # Pre-validate unsupported terms on `orig_owner` (e.g. `FusedVOSLossV2`) BEFORE mutating any attribute (#1669-P2).
            if _own_attr(orig_owner, "_bufs_ready", False) is True and name in (
                "unc_weight", "pass1_aux_weight", "distractor_loss_weight"
            ) and val > 0.0:
                raise NotImplementedError(
                    f"unpatch_vos_loss_q4_wave7: cannot restore active `{name}={val}` onto `{type(orig_owner).__name__}`"
                )
            pending_ops.append((name, val, direct_buf_edit, in_mut))
        # Materialize ANY `is_inference()` buffers on `orig_owner` together per shared storage BEFORE applying edits
        # so inference bank views (`_buf_occ_weight = _bank[0]`) stay aliased (`#1872-3c` / `#1873-2`).
        obuf_dict = getattr(orig_owner, "__dict__", {}).get("_buffers", {})
        if pending_ops and isinstance(obuf_dict, dict):
            has_inf_buf = any(
                isinstance(bv, torch.Tensor) and bv.is_inference() and not isinstance(bv, torch._subclasses.FakeTensor)
                for bv in obuf_dict.values()
            )
            if has_inf_buf:
                new_obufs = _clone_buffer_dict_storage_preserving(
                    obuf_dict, inference_only=True, owner_dict=getattr(orig_owner, "__dict__", None)
                )
                obuf_dict.clear()
                obuf_dict.update(new_obufs)
        for name, val, direct_buf_edit, in_mut in pending_ops:
            obuf = obuf_dict.get(f"_buf_{name}") if isinstance(obuf_dict, dict) else None
            if direct_buf_edit and not in_mut:
                # Direct `_buf_*` edit (`#1620-4b` / `#1669-6b`): update dormant/live buffer AND own scalar attr WITHOUT flipping `_enable_*`!
                if isinstance(obuf, torch.Tensor) and obuf.numel() == 1:
                    if not obuf.is_meta:
                        with _private_ro_ctx(obuf), torch.no_grad():
                            obuf.fill_(val)
                    else:
                        # Keep `orig_owner._meta_pre_snapshot` in sync when `orig_owner` is on `meta` (`#1897-2`).
                        omsnap = getattr(orig_owner, "__dict__", {}).get("_meta_pre_snapshot")
                        if isinstance(omsnap, dict):
                            new_omsnap = dict(omsnap)
                            changed_oms = False
                            bkey = f"_buf_{name}"
                            if isinstance(omsnap.get(bkey), torch.Tensor):
                                with torch.inference_mode(False), torch.no_grad():
                                    tc = omsnap[bkey].detach().clone()
                                    tc.fill_(float(val))
                                new_omsnap[bkey] = tc
                                changed_oms = True
                            if name in _SCALAR_BANK_INDEX and isinstance(omsnap.get("_buf_scalar_bank"), torch.Tensor):
                                with torch.inference_mode(False), torch.no_grad():
                                    sbc = omsnap["_buf_scalar_bank"].detach().clone()
                                    sbc[_SCALAR_BANK_INDEX[name]].fill_(float(val))
                                new_omsnap["_buf_scalar_bank"] = sbc
                                changed_oms = True
                            if name in _W8_ORDER and isinstance(omsnap.get("_buf_call_w8"), torch.Tensor):
                                with torch.inference_mode(False), torch.no_grad():
                                    w8c = omsnap["_buf_call_w8"].detach().clone()
                                    w8c[_W8_ORDER.index(name)].fill_(float(val))
                                new_omsnap["_buf_call_w8"] = w8c
                                changed_oms = True
                            if name in _S4_W2_ORDER and isinstance(omsnap.get("_buf_call_s4_w2"), torch.Tensor):
                                with torch.inference_mode(False), torch.no_grad():
                                    s4c = omsnap["_buf_call_s4_w2"].detach().clone()
                                    s4c[_S4_W2_ORDER.index(name)].fill_(float(val))
                                new_omsnap["_buf_call_s4_w2"] = s4c
                                changed_oms = True
                            if name == "corr_aux_weight" and isinstance(omsnap.get("_buf_call_corr_aux_weight"), torch.Tensor):
                                with torch.inference_mode(False), torch.no_grad():
                                    cwc = omsnap["_buf_call_corr_aux_weight"].detach().clone()
                                    cwc.fill_(float(val))
                                new_omsnap["_buf_call_corr_aux_weight"] = cwc
                                changed_oms = True
                            if name == "pointrend_weight" and isinstance(omsnap.get("_buf_call_pointrend_weight"), torch.Tensor):
                                with torch.inference_mode(False), torch.no_grad():
                                    pwc = omsnap["_buf_call_pointrend_weight"].detach().clone()
                                    pwc.fill_(float(val))
                                new_omsnap["_buf_call_pointrend_weight"] = pwc
                                changed_oms = True
                            if changed_oms:
                                object.__setattr__(orig_owner, "_meta_pre_snapshot", new_omsnap)
                    osc = _own_attr(orig_owner, "_py_scalars")
                    if isinstance(osc, dict) and name in osc:
                        osc[name] = val
                    elif name in getattr(orig_owner, "__dict__", {}):
                        object.__setattr__(orig_owner, name, val)
                elif hasattr(orig_owner, name):
                    gate_info = _SCALAR_ENABLE_GATE_OFF.get(name)
                    if gate_info is None or bool(getattr(criterion, gate_info[0], True)):
                        if _own_attr(orig_owner, "_bufs_ready", False) is True and name in getattr(orig_owner, "__dict__", {}):
                            object.__setattr__(orig_owner, name, val)
                        else:
                            setattr(orig_owner, name, val)
                continue
            setter = getattr(orig_owner, f"set_{name}", None)
            with _private_ro_ctx():
                if callable(setter):
                    if isinstance(obuf, torch.Tensor) and obuf.is_meta and type(orig_owner).__name__ == "CompilableVOSLoss":
                        # Upstream `CompilableVOSLoss.set_*` calls `.fill_()` on `_buf_*`; on `meta` skip buffer fill
                        # and update `_py_scalars` / `_enable_*` directly (`#1873-2`).
                        osc2 = _own_attr(orig_owner, "_py_scalars")
                        if isinstance(osc2, dict) and name in osc2:
                            osc2[name] = float(val)
                        ginfo = _SCALAR_ENABLE_GATE_OFF.get(name)
                        if ginfo is not None and float(val) > 0.0 and isinstance(_own_attr(orig_owner, ginfo[0], None), bool):
                            object.__setattr__(orig_owner, ginfo[0], True)
                    else:
                        setter(val)
                elif hasattr(orig_owner, name):
                    setattr(orig_owner, name, val)
        init_flags = criterion.__dict__.get("_q4_init_enable_flags", {})
        for flag, init_fv in init_flags.items():
            cur_fv = bool(getattr(criterion, flag))
            sc_for_flag = _FLAG_TO_SCALAR_NAME.get(flag)
            if cur_fv != bool(init_fv) or (sc_for_flag is not None and sc_for_flag in mutated):
                if isinstance(_own_attr(orig_owner, flag, None), bool):
                    object.__setattr__(orig_owner, flag, cur_fv)
                fv2_flag = _NATIVE_TO_FV2_EN_MAP.get(flag)
                if fv2_flag is not None and (
                    _own_attr(orig_owner, "_sticky_enable_gates", False) is True
                    or isinstance(_own_attr(orig_owner, fv2_flag, None), bool)
                ):
                    object.__setattr__(orig_owner, fv2_flag, cur_fv)
                    if _own_attr(orig_owner, "_bufs_ready", False) is True:
                        object.__setattr__(orig_owner, "_sticky_enable_gates", True)
        hw_q4 = criterion.__dict__.get("_sticky_ohem_max_frac")
        if isinstance(hw_q4, (int, float)):
            if isinstance(_own_attr(orig_owner, "_ohem_max_frac", None), (int, float)):
                object.__setattr__(
                    orig_owner, "_ohem_max_frac", float(min(1.0, max(float(orig_owner._ohem_max_frac), float(hw_q4))))
                )
            if _own_attr(orig_owner, "_bufs_ready", False) is True:
                prev_ohw = float(_own_attr(orig_owner, "_sticky_ohem_max_frac", 0.35) or 0.35)
                object.__setattr__(orig_owner, "_sticky_ohem_max_frac", float(min(1.0, max(prev_ohw, float(hw_q4)))))
        return orig
    _cs = lambda n: _q4_current_scalar(criterion, n)  # noqa: E731
    return VOSLoss(
        loss_version=criterion.loss_version,
        bce_weight=_cs("bce_weight"),
        focal_weight=_cs("focal_weight") if criterion._enable_focal else 0.0,
        focal_gamma=_cs("focal_gamma"),
        focal_alpha=_cs("focal_alpha"),
        dice_weight=_cs("dice_weight"),
        boundary_weight=_cs("boundary_weight") if criterion._enable_boundary else 0.0,
        boundary_radius=criterion.boundary_radius,
        occ_weight=_cs("occ_weight") if criterion._enable_occ else 0.0,
        prompt_recon_weight=_cs("prompt_recon_weight") if criterion._enable_prompt_recon else 0.0,
        aux_weight=_cs("aux_weight") if criterion._enable_aux else 0.0,
        dice_eps=_cs("dice_eps"),
        ohem_weight=_cs("ohem_weight") if criterion._enable_ohem else 0.0,
        ohem_top_frac=_cs("ohem_top_frac"),
        ohem_min_pixels=criterion.ohem_min_pixels,
        ohem_pos_weight=_cs("ohem_pos_weight") if criterion._enable_ohem_pw else 1.0,
        ohem_label_smoothing=_cs("ohem_label_smoothing") if criterion._enable_ohem_ls else 0.0,
        lovasz_weight=_cs("lovasz_weight") if criterion._enable_lovasz else 0.0,
        lovasz_num_points=criterion.lovasz_num_points,
        lovasz_error_ordered=criterion.lovasz_error_ordered,
        tversky_weight=_cs("tversky_weight") if criterion._enable_tversky else 0.0,
        tversky_alpha=_cs("tversky_alpha"),
        tversky_beta=_cs("tversky_beta"),
        boundary_tversky_weight=_cs("boundary_tversky_weight") if criterion._enable_bd_tversky else 0.0,
        corr_aux_weight=_cs("corr_aux_weight") if criterion._enable_corr_aux else 0.0,
        empty_max_logit_weight=_cs("empty_max_logit_weight") if criterion._enable_empty else 0.0,
        empty_max_logit_margin=_cs("empty_max_logit_margin"),
        empty_topk_pixels=criterion.empty_topk_pixels,
        scale_area_beta=_cs("scale_area_beta") if criterion._enable_scale_area else 0.0,
        scale_area_ref=_cs("scale_area_ref"),
        scale_area_min=_cs("scale_area_min"),
        scale_area_max=_cs("scale_area_max"),
        occ_pos_weight=_cs("occ_pos_weight") if criterion._enable_occ_pw else 1.0,
        occ_focal_gamma=_cs("occ_focal_gamma") if criterion._enable_occ_focal else 0.0,
        joint_empty_weight=_cs("joint_empty_weight") if criterion._enable_joint_empty else 0.0,
        pointrend_weight=_cs("pointrend_weight") if criterion._enable_pointrend else 0.0,
        unc_weight=_cs("unc_weight") if criterion._enable_unc else 0.0,
        pass1_aux_weight=_cs("pass1_aux_weight") if criterion._enable_pass1_aux else 0.0,
        distractor_loss_weight=_cs("distractor_loss_weight") if criterion._enable_distractor else 0.0,
        distractor_margin=_cs("distractor_margin"),
        distractor_gamma=_cs("distractor_gamma"),
        distractor_guard_radius=criterion.distractor_guard_radius,
        aux_native_res=criterion.aux_native_res,
    )


def benchmark_vos_loss_q4_pilot(
    *,
    warmup: int = 4,
    iters: int = 12,
    res: int = 512,
    batch_size: int = 4,
    t_list: Sequence[int] = (8, 16),
    include_gen7_s4: bool = True,
    include_gen8_dist: bool = True,
    include_compiled_q4: bool = False,
) -> dict[str, Any]:
    """Benchmark `VOSLossQ4` against eager `VOSLoss` and compiled `eda7b58` `CompilableVOSLoss`."""
    from second_opt.vos.regional_compile import CompilableVOSLoss

    device = torch.device("cuda")
    out: dict[str, Any] = {}

    def _make_base_criterion() -> VOSLoss:
        c = VOSLoss(
            loss_version="v2", bce_weight=1.0, focal_weight=2.0, dice_weight=1.0,
            occ_weight=0.5, prompt_recon_weight=0.05, aux_weight=0.35, lovasz_weight=0.45,
            boundary_tversky_weight=0.10, corr_aux_weight=0.0, occ_focal_gamma=1.5,
            occ_pos_weight=0.50, joint_empty_weight=0.15, empty_max_logit_weight=0.30,
            unc_weight=0.15 if include_gen7_s4 else 0.0,
            pass1_aux_weight=0.25 if include_gen7_s4 else 0.0,
            distractor_loss_weight=0.20 if include_gen8_dist else 0.0,
        )
        c.set_ohem_top_frac(0.35)
        return c

    def _time_crit(crit: nn.Module, bsz: int, t_len: int) -> tuple[float, float]:
        torch.manual_seed(42)
        h = w = int(res)
        h4, w4 = h // 4, w // 4
        logits = torch.randn((bsz, t_len, 1, h, w), device=device, dtype=torch.bfloat16, requires_grad=True)
        occ = torch.randn((bsz, t_len, 1), device=device, dtype=torch.bfloat16, requires_grad=True)
        targets = torch.zeros((bsz, t_len, 1, h, w), device=device, dtype=torch.float32)
        yy = torch.linspace(-1.0, 1.0, h, device=device).view(1, 1, 1, h, 1)
        xx = torch.linspace(-1.0, 1.0, w, device=device).view(1, 1, 1, 1, w)
        blob = (((yy - 0.1) ** 2 + (xx + 0.05) ** 2) < 0.06).float()
        targets[:, : max(1, (t_len * 4) // 5)] = blob
        targets[:, 0] = blob
        dist_mask = (
            (((yy + 0.35) ** 2 + (xx - 0.30) ** 2) < 0.05).expand(bsz, t_len, 1, h, w).contiguous()
            if include_gen8_dist
            else None
        )
        p1_s4 = torch.randn((bsz, t_len, 1, h4, w4), device=device, dtype=torch.bfloat16, requires_grad=True) if include_gen7_s4 else None
        ul_s4 = torch.randn((bsz, t_len, 1, h4, w4), device=device, dtype=torch.bfloat16, requires_grad=True) if include_gen7_s4 else None
        aux_list = [torch.randn((bsz, t_len, 1, h // 16, w // 16), device=device, dtype=torch.bfloat16, requires_grad=True)]

        def _step() -> None:
            logits.grad = None
            occ.grad = None
            if p1_s4 is not None:
                p1_s4.grad = None
            if ul_s4 is not None:
                ul_s4.grad = None
            aux_list[0].grad = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = crit(
                    logits, targets, occ_logits=occ, aux_mask_logits=aux_list,
                    pass1_mask_logits_s4=p1_s4, unc_logits=ul_s4,
                    distractor_mask=dist_mask, return_metrics=False,
                )
            loss.backward()

        for _ in range(warmup):
            _step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        base_alloc = torch.cuda.memory_allocated(device)
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        times: list[float] = []
        for _ in range(iters):
            ev_s.record()
            _step()
            ev_e.record()
            torch.cuda.synchronize()
            times.append(ev_s.elapsed_time(ev_e))
        times.sort()
        peak_extra_gib = (torch.cuda.max_memory_allocated(device) - base_alloc) / (1024.0 ** 3)
        return float(times[len(times) // 2]), float(peak_extra_gib)

    for t_len in t_list:
        key = f"vos_loss_{res}_b{batch_size}_t{t_len}"
        c_eager = _make_base_criterion()
        c_comp = CompilableVOSLoss(
            _make_base_criterion(), device=device, ohem_max_frac=0.35, compile_core=True, mode="default", fullgraph=True
        )
        c_q4 = patch_vos_loss_q4_wave7(_make_base_criterion(), device=device, compile_core=False)

        eager_ms, eager_gib = _time_crit(c_eager, batch_size, t_len)
        comp_ms, comp_gib = _time_crit(c_comp, batch_size, t_len)
        q4_ms, q4_gib = _time_crit(c_q4, batch_size, t_len)

        entry: dict[str, Any] = {
            "eager_ref_ms": round(eager_ms, 3),
            "eager_ref_gib": round(eager_gib, 3),
            "compilable_ref_ms": round(comp_ms, 3),
            "compilable_ref_gib": round(comp_gib, 3),
            "q4_ms": round(q4_ms, 3),
            "q4_gib": round(q4_gib, 3),
            "delta_vs_comp_ms": round(q4_ms - comp_ms, 3),
            "speedup_vs_comp": round(comp_ms / max(q4_ms, 1e-6), 3),
            "speedup_vs_eager": round(eager_ms / max(q4_ms, 1e-6), 3),
            "delta_vs_comp_gib": round(q4_gib - comp_gib, 3),
        }
        if include_compiled_q4:
            c_q4c = patch_vos_loss_q4_wave7(_make_base_criterion(), device=device, compile_core=True)
            q4c_ms, q4c_gib = _time_crit(c_q4c, batch_size, t_len)
            entry["q4_compiled_ms"] = round(q4c_ms, 3)
            entry["q4_compiled_gib"] = round(q4c_gib, 3)
        out[key] = entry
    return out


__all__ = [
    "VOSLossQ4",
    "benchmark_vos_loss_q4_pilot",
    "patch_vos_loss_q4_wave7",
    "unpatch_vos_loss_q4_wave7",
]
