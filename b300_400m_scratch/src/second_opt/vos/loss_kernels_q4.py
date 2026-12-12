"""Gen 9 Native `Q4` Blackwell Fused `VOSLoss` + `s=4` Pass-1/Uncertainty + Gen 9 FP32 Losses.

Drop-in lossless replacement (`VOSLossQ4`, `make_vos_loss_q4`, `clear_vos_q4_caches`) for BOTH eager
`second_opt.vos.metrics.VOSLoss` AND compiled `second_opt.vos.regional_compile.CompilableVOSLoss`,
engineered natively for NVIDIA Blackwell (`sm_103`) & 8× B300 DDP training:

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
   - Uses smooth monotone bijection `t(s) = s / (1 + |s|/16)` into `1024` SMEM bins.
   - Packs `(mono_u32(err)[32] | valid[1] | y[1] | flat_idx[29])` into ONE `int64` tensor
     with bijective coprime-stride collision-free uniform sampling -> `1` sort instead of `2`,
     and race-free **non-atomic** backward scatter directly into native BF16 `d_mask_logits`!
5. **Fused Gen 7 `s=4` `Pass1 + Uncertainty` kernel**:
   - Single GT read (`4x4` block -> `gt_area` + `gt_max` + `ign_max` + `<8px` tiny-object rescue
     + `3x3` halo + `pass1_s4` lightweight BCE/Tversky + `unc_logits` boundary-weighted FocalBCE).
6. **Native Gen 9 FP32 Losses (Zero Full-Res FP32 Copies, Zero Atomics, Zero D2H Syncs):**
   - **`L_dist` v2 Top-`K`** (`distractor_topk_pixels`, `distractor_topk_blend`, parameterized
     `distractor_min_pixels`): fused directly into Q4's 1024-bin deterministic histogram (`0` extra
     launches, bit-exact fallback to `L_dist` v1 when `distractor_topk_pixels == 0`).
   - **`L_proto`** (`proto_loss_weight`, `proto_margin_same`, `proto_margin_anc`): FP32 `s=16`
     prototype-margin contrastive loss on `corr_aux_dict` (`q, k`).
   - **`L_flicker`** (`flicker_loss_weight`, `flicker_occ_weight`): GT-gated static-support
     Charbonnier mask stability (`eps=1e-3`, `2 px` dilated motion-boundary guard `B_move`) in a
     fused zero-atomic Triton fwd+bwd kernel + GT-gated `occ` consistency.
   - **`L_occ_brier`** (`occ_brier_weight`): calibrated FP32 Brier score on `occ_logits`.
7. **Production `walnut` DDP & Compile Hygiene**:
   - Native `second_opt::vos_q4_*` namespace & public `torch.library.Library("second_opt", "IMPL")`
     `AutocastCUDA` registrations (public `torch.library.Library` API only, zero monkey-patching).
   - Sticky pre-enable schedule flags + 0-D GPU scalar buffers (`0` Dynamo recompiles across annealing).
   - LRU-bounded `_SCRATCH_CACHE` (`<= 48` entries) + `clear_vos_q4_caches()` + strict non-aliasing.
   - Single packed `.tolist()` sync when `return_metrics=True` (`0` syncs when `return_metrics=False`).
   - Every Triton kernel strictly `SMEM <= 99 KB` (`<= 24 KB` actual).
"""

from __future__ import annotations

from collections import OrderedDict
import math
from typing import Any, Sequence
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F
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
# Constants (all kernels strictly SMEM <= 24 KB << 99 KB Blackwell ceiling)
# ---------------------------------------------------------------------------
_NBINS: int = 1024
_NBINS_C = tl.constexpr(1024)
_LOV_SLACK: int = 2048  # > 11 sigma slack for Binomial tie-bucket selection (P(overflow) < 1e-28)

_META_F32_COLS: int = 36
_META_I32_COLS: int = 24
_META_F32_COLS_C = tl.constexpr(36)
_META_I32_COLS_C = tl.constexpr(24)

# Layout of packed float32 `meta [N_frames, 36]`:
#   0: fg_area, 1: valid_cnt, 2: tp, 3: fp, 4: fn, 5: tp_b, 6: fp_b, 7: fn_b,
#   8: full_bce_num, 9: full_bce_den, 10: lov_fg_cnt, 11: lov_bg_cnt,
#  12: gt_vis, 13: scale_w, 14: has_vp, 15: fw, 16: vis_fw, 17: emp_fw,
#  18: dist_area, 19: dist_ell, 20: frame_ohem, 21: alpha_ohem_tie,
#  22: ohem_den, 23: fw_occ, 24: frame_emp, 25: alpha_z_tie,
#  26: frame_jemp, 27: frame_jemp_do, 28: u_thresh_fg, 29: u_thresh_bg,
#  30: k_emp_f32, 31: frame_dist_topk, 32: alpha_dist_tie, 33: dist_topk_den,
#  34..35: unused
#
# Layout of packed int32 `imeta [N_frames, 24]`:
#   0: ohem_b1, 1: ohem_krem1, 2: ohem_use_topk, 3: ohem_tau20,
#   4: z_b1, 5: z_krem1, 6: z_mode (0=skip, 1=full_hw, 2=topk), 7: z_tau20,
#   8: lov_mode (0=skip, 1=take_all, 2=sample), 9: lov_b1_fg, 10: lov_b1_bg,
#  11: lov_write_cnt, 12: k_ohem_eff, 13: k_emp_eff,
#  14: dist_b1, 15: dist_krem1, 16: dist_use_topk, 17: dist_tau20, 18..23: unused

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
    "distractor_topk_blend",
    "distractor_min_pixels",
    "proto_loss_weight",
    "proto_margin_same",
    "proto_margin_anc",
    "flicker_loss_weight",
    "flicker_occ_weight",
    "occ_brier_weight",
)

# Public AutocastCUDA registration library (public torch.library API only)
_SECOND_OPT_Q4_AUTOCAST_LIB = torch.library.Library("second_opt", "IMPL")

# Cached per-device 1-element dummy tensors, ones, and strictly ephemeral stream-scoped LRU scratch
_DUMMY_CACHE: dict[tuple[str, int | None], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_ONES_CACHE: dict[tuple[tuple[int, ...], str, int | None], torch.Tensor] = {}
_SCRATCH_CACHE: OrderedDict[tuple[str, tuple[int, ...], int | None, int, torch.dtype], torch.Tensor] = OrderedDict()
_LIVE_Q4_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
_MAX_CACHE_ENTRIES: int = 64
_MAX_SCRATCH_ENTRIES: int = 48
_MAX_CK_CACHE_ENTRIES: int = 2048


def clear_vos_q4_caches() -> None:
    """Release all ephemeral Q4 CUDA scratch, dummy, ones, and zero-distractor buffers (call before eval/stage shifts)."""
    _SCRATCH_CACHE.clear()
    _DUMMY_CACHE.clear()
    _ONES_CACHE.clear()
    for inst in list(_LIVE_Q4_INSTANCES):
        zc = getattr(inst, "_zero_distractor_cache", None)
        if isinstance(zc, dict):
            zc.clear()


def _can_use_cache(device: torch.device, compiling: bool) -> bool:
    """Guard module-global tensor caches against `torch.compile`, `FakeTensorMode`, and CUDA Graph capture!"""
    if compiling or (torch.utils._python_dispatch._get_current_dispatch_mode() is not None):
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
        with torch.inference_mode(False):  # G18-C: never cache an inference tensor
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
        with torch.inference_mode(False):  # G18-C: never cache an inference tensor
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
    """Strictly ephemeral non-saved CUDA scratch buffer (LRU-bounded <= 48 entries; NEVER saved in `ctx.saved_tensors`!)."""
    if not use_cache:
        return torch.zeros(shape, dtype=dtype, device=device) if zero else torch.empty(shape, dtype=dtype, device=device)
    key = (tag, shape, device.index, stream, dtype)
    buf = _SCRATCH_CACHE.get(key)
    if buf is not None:
        _SCRATCH_CACHE.move_to_end(key)
    else:
        with torch.inference_mode(False):  # G18-C: never cache an inference tensor
            buf = torch.empty(shape, dtype=dtype, device=device)
        while len(_SCRATCH_CACHE) >= _MAX_SCRATCH_ENTRIES:
            _SCRATCH_CACHE.popitem(last=False)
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
    ign_ptr,
    vpack_ptr,
    H,
    W,
    T_sub,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    stride_ib,
    stride_it,
    stride_ih,
    stride_iw,
    HAS_IGN: tl.constexpr,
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
    ib_base = ign_ptr + b * stride_ib + t * stride_it

    dil = tl.full((BH, BW), -1.0e20, dtype=tl.float32)
    ero = tl.full((BH, BW), 1.0e20, dtype=tl.float32)
    gdil = tl.zeros((BH, BW), dtype=tl.int32)
    for dr in tl.static_range(-RADIUS, RADIUS + 1):
        nh = oh + dr
        nok = ((nh >= 0) & (nh < H))[:, None] & ow_ok[None, :]
        if HAS_IGN:
            iv = tl.load(ib_base + nh[:, None] * stride_ih + ow[None, :] * stride_iw, mask=nok, other=1.0).to(tl.float32)
            iv_ok = (tl.abs(iv) <= 3.4028234663852886e38) & (iv < 1.0)
            nb_raw = tl.load(tb + nh[:, None] * stride_th + ow[None, :] * stride_tw, mask=nok & iv_ok, other=0.0).to(tl.float32)
        else:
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
    ign_ptr,
    vguard_u8_ptr,
    H,
    W,
    T_sub,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    stride_ib,
    stride_it,
    stride_ih,
    stride_iw,
    HAS_IGN: tl.constexpr,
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
    ib_base = ign_ptr + b * stride_ib + t * stride_it
    gdil = tl.zeros((BH, BW), dtype=tl.int32)
    for dr in tl.static_range(-RADIUS, RADIUS + 1):
        nh = oh + dr
        nok = ((nh >= 0) & (nh < H))[:, None] & ow_ok[None, :]
        if HAS_IGN:
            iv = tl.load(ib_base + nh[:, None] * stride_ih + ow[None, :] * stride_iw, mask=nok, other=1.0).to(tl.float32)
            iv_ok = (tl.abs(iv) <= 3.4028234663852886e38) & (iv < 1.0)
            nb = tl.load(tb + nh[:, None] * stride_th + ow[None, :] * stride_tw, mask=nok & iv_ok, other=0.0).to(tl.float32)
        else:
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
    ow_out = ow_base + tl.arange(0, N_W_OUT)
    m_out = ow_out < WA
    out_off = pf * (HA * WA) + oh_a * WA + ow_out

    if HAS_IGN:
        ib_ptr = ign_ptr + b * stride_ib + t * stride_it
        iv_raw = tl.load(ib_ptr + rh[:, None] * stride_ih + rw[None, :] * stride_iw, mask=m2d, other=0.0).to(tl.float32)
        iv_fin = tl.abs(iv_raw) <= 3.4028234663852886e38
        iv = tl.where(iv_fin, tl.minimum(tl.maximum(iv_raw, 0.0), 1.0), 1.0)
        yv = tl.load(tb + rh[:, None] * stride_th + rw[None, :] * stride_tw, mask=m2d & (iv < 1.0), other=0.0).to(tl.float32)
        i_col = tl.max(iv, axis=0)
        i_grp = tl.reshape(i_col, (N_W_OUT, KW))
        i_max = tl.max(i_grp, axis=1)
        tl.store(i_out_ptr + out_off, i_max, mask=m_out)
    else:
        yv = tl.load(tb + rh[:, None] * stride_th + rw[None, :] * stride_tw, mask=m2d, other=0.0).to(tl.float32)

    y_col = tl.sum(yv, axis=0)
    y_grp = tl.reshape(y_col, (N_W_OUT, KW))
    inv_area: tl.constexpr = 1.0 / (KH * KW)
    y_mean = tl.sum(y_grp, axis=1) * inv_area
    tl.store(t_out_ptr + out_off, y_mean, mask=m_out)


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
    vf_f = tl.load(vf_ptr + pf)
    if HAS_IGN:
        ign = tl.load(
            ign_ptr + b * stride_ib + t * stride_it + oh[:, None] * stride_ih + ow[None, :] * stride_iw,
            mask=ib,
            other=1.0,
        ).to(tl.float32)
        ign_fin = (ign == ign) & (ign < 3.4e38) & (ign > -3.4e38)
        ign_c = tl.where(ign_fin, tl.minimum(tl.maximum(ign, 0.0), 1.0), 1.0)
        pv = tl.where(ib, (1.0 - ign_c) * vf_f, 0.0)
        fg_s = tl.sum(tl.where(ib & (pv > 0.0), y * pv, 0.0))
    else:
        fg_s = tl.sum(tl.where(ib & (vf_f > 0.0), y, 0.0))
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
    DO_DIST_TOPK: tl.constexpr,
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

    vf_f = tl.load(vf_ptr + pf)
    if HAS_IGN:
        ign = tl.load(
            ign_ptr + b * stride_ib + t * stride_it + oh[:, None] * stride_ih + ow[None, :] * stride_iw,
            mask=ib,
            other=1.0,
        ).to(tl.float32)
        ign_fin = (ign == ign) & (ign < 3.4e38) & (ign > -3.4e38)
        ign_c = tl.where(ign_fin, tl.minimum(tl.maximum(ign, 0.0), 1.0), 1.0)
        v_pix = tl.where(ib, 1.0 - ign_c, 0.0)
        pv = v_pix * vf_f
        pv_eff = tl.where(ib, pv, 0.0)
        is_valid = ib & (pv > 0.5)
        pix_act = ib & (pv_eff > 0.0)
    else:
        v_pix = tl.where(ib, 1.0, 0.0)
        pv_eff = v_pix
        is_valid = ib
        pix_act = ib & (vf_f > 0.0)
    z = tl.where(pix_act, z, 0.0)
    y = tl.where(pix_act, y, 0.0)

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

    bins = tl.arange(0, _NBINS_C)
    N_ELEM: tl.constexpr = BH * BW
    plane_stride = N_frames * _NBINS_C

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
        if DO_DIST_TOPK:
            dist_ok = (dc > 0.5) & (ell_d == ell_d) & (ell_d < 3.0e38)
            if tl.sum(dist_ok.to(tl.int32)) > 0:
                u_d = _q4_nonneg_f2u32(tl.where(dist_ok, ell_d, 0.0))
                b1_d = tl.minimum((u_d >> 21).to(tl.int32), _NBINS_C - 1)
                pk_d = tl.reshape(b1_d | tl.where(dist_ok, 1024, 0), (N_ELEM,))
                h_d = tl.histogram(pk_d & 1023, _NBINS_C, mask=(pk_d & 1024) != 0)
                tl.atomic_add(hist1_all_ptr + 4 * plane_stride + pf * _NBINS_C + bins, h_d, mask=h_d > 0)
    else:
        tl.store(ts + 12, 0.0)
        tl.store(ts + 13, 0.0)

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
    dist_topk_k_ptr,
    dist_topk_blend_ptr,
    dist_min_px_ptr,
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
    DO_DIST_TOPK: tl.constexpr,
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

    # Gen 9 L_dist v2 Top-K L1 (skipped when DO_DIST_TOPK=False or N_d <= k_dist!)
    if DO_DIST and DO_DIST_TOPK:
        min_px = tl.maximum(tl.load(dist_min_px_ptr), 1.0)
        k_dist = tl.load(dist_topk_k_ptr).to(tl.int32)
        d_blend = tl.load(dist_topk_blend_ptr)
        h_d = tl.load(hist1_all_ptr + 4 * plane_stride + f * _NBINS_C + rev_bins)
        tot_d = tl.sum(h_d)
        use_d_topk = (k_dist > 0) & (d_blend > 0.0) & (s12 >= min_px) & (tot_d > k_dist) & (fw > 0.0)
        if use_d_topk:
            cs_d = tl.cumsum(h_d, axis=0)
            br_d = tl.minimum(tl.min(tl.where(cs_d >= k_dist, bins, _NBINS_C), axis=0), _NBINS_C - 1)
            b1_d = (_NBINS_C - 1) - br_d
            ab_d = tl.sum(tl.where(bins < br_d, h_d, 0))
            kr_d = tl.maximum(k_dist - ab_d, 0)
            tl.store(i_base + 14, b1_d)
            tl.store(i_base + 15, kr_d)
            tl.store(i_base + 16, 1)
            tl.store(m_base + 33, k_dist.to(tl.float32))
        else:
            tl.store(i_base + 14, 0)
            tl.store(i_base + 15, 0)
            tl.store(i_base + 16, 0)
            tl.store(m_base + 33, tl.maximum(s12, min_px))
    else:
        tl.store(i_base + 14, 0)
        tl.store(i_base + 15, 0)
        tl.store(i_base + 16, 0)
        tl.store(m_base + 33, 1.0)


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
    dist_clean_u8_ptr,
    dist_raw_ptr,
    occ_sub_ptr,
    meta_ptr,
    imeta_ptr,
    tile_ohem_above_ptr,  # [N_frames, N_TILES, 2] fp32
    tile_emp_above_ptr,   # [N_frames, N_TILES, 3] fp32 (sp, jsp, jdo)
    tile_dist_above_ptr,  # [N_frames, N_TILES] fp32
    hist2_all_ptr,        # [4 or 5, N_frames, 1024] int32 packed: 0=ohem_b0, 1=ohem_b1, 2=z_v, 3=z_inv, 4=dist
    lov_key64_ptr,        # [N_frames, K_cap] int64
    pos_w_ptr,
    bd_w_ptr,
    ls_ptr,
    emp_margin_ptr,
    dist_margin_ptr,
    dist_gamma_ptr,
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
    stride_db,
    stride_dt,
    stride_dh,
    stride_dw,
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
    DO_DIST_TOPK: tl.constexpr,
    DIST_R0: tl.constexpr,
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
    use_dist_topk = tl.load(i_base + 16) if DO_DIST_TOPK else 0

    if (use_ohem_topk == 0) & (z_mode == 0) & (lov_mode == 0) & (use_dist_topk == 0):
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

    vf_f = tl.load(vf_ptr + pf)
    if HAS_IGN:
        ign = tl.load(
            ign_ptr + b * stride_ib + t * stride_it + oh[:, None] * stride_ih + ow[None, :] * stride_iw,
            mask=ib,
            other=1.0,
        ).to(tl.float32)
        ign_fin = (ign == ign) & (ign < 3.4e38) & (ign > -3.4e38)
        ign_c = tl.where(ign_fin, tl.minimum(tl.maximum(ign, 0.0), 1.0), 1.0)
        v_pix = tl.where(ib, 1.0 - ign_c, 0.0)
        pv = v_pix * vf_f
        pv_eff = tl.where(ib, pv, 0.0)
        is_valid = ib & (pv > 0.5)
        pix_act = ib & (pv_eff > 0.0)
    else:
        v_pix = tl.where(ib, 1.0, 0.0)
        pv_eff = v_pix
        is_valid = ib
        pix_act = ib & (vf_f > 0.0)
    z = tl.where(pix_act, z, 0.0)
    y = tl.where(pix_act, y, 0.0)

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

    # 4. Gen 9 L_dist v2 Top-K L2 (SMEM tl.histogram -> ZERO atomics on non-sibling tiles!)
    if DO_DIST_TOPK and (use_dist_topk != 0):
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
        dist_ok = (dc > 0.5) & (ell_d == ell_d) & (ell_d < 3.0e38)
        u_d = _q4_nonneg_f2u32(tl.where(dist_ok, ell_d, 0.0))
        b1_d = tl.minimum((u_d >> 21).to(tl.int32), _NBINS_C - 1)
        target_b1d = tl.load(i_base + 14)

        d_ab = dist_ok & (b1_d > target_b1d)
        tl.store(tile_dist_above_ptr + pf * N_TILES + tid, tl.sum(tl.where(d_ab, ell_d, 0.0)))

        d_in = dist_ok & (b1_d == target_b1d)
        if tl.sum(d_in.to(tl.int32)) > 0:
            b2_d = ((u_d >> 11) & (_NBINS_C - 1)).to(tl.int32)
            pk_d = tl.reshape(b2_d | tl.where(d_in, 1024, 0), (N_ELEM,))
            hd2 = tl.histogram(pk_d & 1023, _NBINS_C, mask=(pk_d & 1024) != 0)
            tl.atomic_add(hist2_all_ptr + 4 * plane_stride + pf * _NBINS_C + bins, hd2, mask=hd2 > 0)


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
    tile_dist_above_ptr,
    hist2_all_ptr,
    occ_sub_ptr,
    bd_w_ptr,
    emp_margin_ptr,
    dist_min_px_ptr,
    N_frames,
    N_TILES,
    DO_OHEM: tl.constexpr,
    NEED_OHEM_BAND: tl.constexpr,
    DO_Z: tl.constexpr,
    DO_JOINT_EMPTY: tl.constexpr,
    DO_DIST_TOPK: tl.constexpr,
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

    # 3. Gen 9 L_dist v2 Top-K L2 Resolve (exact 20-bit midpoint -> 12 mantissa bits!)
    if DO_DIST_TOPK:
        if tl.load(i_base + 16) == 0:
            d_area = tl.load(m_base + 18)
            d_ell = tl.load(m_base + 19)
            min_px = tl.maximum(tl.load(dist_min_px_ptr), 1.0)
            tl.store(m_base + 31, d_ell / tl.maximum(d_area, min_px))
            tl.store(m_base + 32, 1.0)
            tl.store(i_base + 17, 0)
        else:
            ab_d = 0.0
            td_row = tile_dist_above_ptr + f * N_TILES
            for start in range(0, N_TILES, BLOCK_T):
                offs = start + tl.arange(0, BLOCK_T)
                m = offs < N_TILES
                ab_d += tl.sum(tl.load(td_row + offs, mask=m, other=0.0))

            b1d = tl.load(i_base + 14)
            krem1_d = tl.load(i_base + 15)
            off = f * _NBINS_C + rev_bins
            hd2 = tl.load(hist2_all_ptr + 4 * plane_stride + off)

            u_mid = (((b1d.to(tl.uint32) << 10) | rev_bins.to(tl.uint32)) << 11) | 1024
            s_mid = tl.where(b1d >= 4, u_mid.to(tl.float32, bitcast=True), 0.0).to(tl.float64)
            h_num = hd2.to(tl.float64) * s_mid

            cs_d = tl.cumsum(hd2, axis=0)
            br_d = tl.minimum(tl.min(tl.where((cs_d >= krem1_d) & (krem1_d > 0), bins, _NBINS_C), axis=0), _NBINS_C - 1)
            b2_d = (_NBINS_C - 1) - br_d

            ab2_c = tl.sum(tl.where(bins < br_d, hd2, 0))
            ab2_n = tl.sum(tl.where(bins < br_d, h_num, 0.0))
            tie_c = tl.sum(tl.where(bins == br_d, hd2, 0))
            tie_n = tl.sum(tl.where(bins == br_d, h_num, 0.0))

            krem2_d = tl.maximum(krem1_d - ab2_c, 0)
            alpha_d = tl.where(tie_c > 0, krem2_d.to(tl.float64) / tie_c.to(tl.float64), 0.0)
            alpha_d = tl.minimum(tl.maximum(alpha_d, 0.0), 1.0)

            tot_d = (ab_d.to(tl.float64) + ab2_n + alpha_d * tie_n).to(tl.float32)
            k_d_f = tl.maximum(tl.load(m_base + 33), 1.0)
            tl.store(m_base + 31, tot_d / k_d_f)
            tl.store(m_base + 32, alpha_d.to(tl.float32))
            tl.store(i_base + 17, (b1d << 10) | b2_d)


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
    dist_min_px_ptr,
    dist_topk_k_ptr,
    dist_topk_blend_ptr,
    N_frames,
    DO_OHEM: tl.constexpr,
    DO_LOVASZ: tl.constexpr,
    DO_TVERSKY: tl.constexpr,
    DO_BD_TVERSKY: tl.constexpr,
    DO_EMPTY: tl.constexpr,
    DO_JOINT_EMPTY: tl.constexpr,
    DO_DIST: tl.constexpr,
    DO_DIST_TOPK: tl.constexpr,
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
            l_ohem = tl.sum(tl.where(m & (fw > 0.0), f_ohem * fw, 0.0)) / fw_sum * any_valid
        else:
            l_ohem = 0.0

        if DO_LOVASZ:
            f_lov = tl.load(frame_lov_ptr + offs, mask=m, other=0.0)
            l_lov = tl.sum(tl.where(m & (vis_fw > 0.0), f_lov * vis_fw, 0.0)) / vis_sum * any_vis
        else:
            l_lov = 0.0

        if DO_TVERSKY:
            tp = tl.load(base + 2, mask=m, other=0.0)
            fp = tl.load(base + 3, mask=m, other=0.0)
            fn = tl.load(base + 4, mask=m, other=0.0)
            f_tv = 1.0 - (tp + d_eps) / (tp + tv_a * fp + tv_b * fn + d_eps)
            l_tv = tl.sum(tl.where(m & (vis_fw > 0.0), f_tv * vis_fw, 0.0)) / vis_sum * any_vis
        else:
            l_tv = 0.0

        if DO_BD_TVERSKY:
            tp_b = tl.load(base + 5, mask=m, other=0.0)
            fp_b = tl.load(base + 6, mask=m, other=0.0)
            fn_b = tl.load(base + 7, mask=m, other=0.0)
            f_bdtv = 1.0 - (tp_b + d_eps) / (tp_b + tv_a * fp_b + tv_b * fn_b + d_eps)
            l_bdtv = tl.sum(tl.where(m & (vis_fw > 0.0), f_bdtv * vis_fw, 0.0)) / vis_sum * any_vis
        else:
            l_bdtv = 0.0

        if DO_EMPTY:
            f_emp = tl.load(base + 24, mask=m, other=0.0)
            l_emp = tl.sum(tl.where(m & (emp_fw > 0.0), f_emp * emp_fw, 0.0)) / fw_sum * any_emp
        else:
            l_emp = 0.0

        if DO_JOINT_EMPTY:
            f_jemp = tl.load(base + 26, mask=m, other=0.0)
            l_jemp = tl.sum(tl.where(m & (emp_fw > 0.0), f_jemp * emp_fw, 0.0)) / fw_sum * any_emp
        else:
            l_jemp = 0.0

        if DO_DIST:
            min_px = tl.maximum(tl.load(dist_min_px_ptr), 1.0)
            d_area = tl.load(base + 18, mask=m, other=0.0)
            d_ell = tl.load(base + 19, mask=m, other=0.0)
            has_d = tl.where(d_area >= min_px, 1.0, 0.0)
            f_dist_all = d_ell / tl.maximum(d_area, min_px)
            if DO_DIST_TOPK:
                k_dist_v = tl.load(dist_topk_k_ptr).to(tl.int32)
                d_blend = tl.minimum(tl.maximum(tl.load(dist_topk_blend_ptr), 0.0), 1.0)
                f_dist_tk = tl.load(base + 31, mask=m, other=0.0)
                f_dist = tl.where(
                    (k_dist_v > 0) & (d_blend > 0.0),
                    (1.0 - d_blend) * f_dist_all + d_blend * f_dist_tk,
                    f_dist_all,
                )
            else:
                f_dist = f_dist_all
            l_dist = tl.sum(tl.where(m & (fw > 0.0) & (has_d > 0.0), f_dist * has_d * fw, 0.0)) / fw_sum * any_valid
        else:
            l_dist = 0.0

        if DO_OCC:
            fw_occ = tl.load(base + 23, mask=m, other=0.0)
            m_occ = m & (fw_occ > 0.0)
            o_f = tl.load(occ_sub_ptr + offs, mask=m_occ, other=0.0)
            gv = tl.load(base + 12, mask=m_occ, other=0.0)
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
            l_occ = tl.sum(tl.where(m_occ, bce_o * fw_occ, 0.0)) / tl.maximum(fw_occ_raw, 1.0) * tl.where(fw_occ_raw > 0.0, 1.0, 0.0)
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
                num_ohem += tl.sum(tl.where(m & (fw > 0.0), f_ohem * fw, 0.0))
            if DO_LOVASZ:
                f_lov = tl.load(frame_lov_ptr + offs, mask=m, other=0.0)
                num_lov += tl.sum(tl.where(m & (vis_fw > 0.0), f_lov * vis_fw, 0.0))
            if DO_TVERSKY:
                tp = tl.load(base + 2, mask=m, other=0.0)
                fp = tl.load(base + 3, mask=m, other=0.0)
                fn = tl.load(base + 4, mask=m, other=0.0)
                f_tv = 1.0 - (tp + d_eps) / (tp + tv_a * fp + tv_b * fn + d_eps)
                num_tv += tl.sum(tl.where(m & (vis_fw > 0.0), f_tv * vis_fw, 0.0))
            if DO_BD_TVERSKY:
                tp_b = tl.load(base + 5, mask=m, other=0.0)
                fp_b = tl.load(base + 6, mask=m, other=0.0)
                fn_b = tl.load(base + 7, mask=m, other=0.0)
                f_bdtv = 1.0 - (tp_b + d_eps) / (tp_b + tv_a * fp_b + tv_b * fn_b + d_eps)
                num_bdtv += tl.sum(tl.where(m & (vis_fw > 0.0), f_bdtv * vis_fw, 0.0))
            if DO_EMPTY:
                f_emp = tl.load(base + 24, mask=m, other=0.0)
                num_emp += tl.sum(tl.where(m & (emp_fw > 0.0), f_emp * emp_fw, 0.0))
            if DO_JOINT_EMPTY:
                f_jemp = tl.load(base + 26, mask=m, other=0.0)
                num_jemp += tl.sum(tl.where(m & (emp_fw > 0.0), f_jemp * emp_fw, 0.0))
            if DO_DIST:
                min_px = tl.maximum(tl.load(dist_min_px_ptr), 1.0)
                d_area = tl.load(base + 18, mask=m, other=0.0)
                d_ell = tl.load(base + 19, mask=m, other=0.0)
                has_d = tl.where(d_area >= min_px, 1.0, 0.0)
                f_dist_all = d_ell / tl.maximum(d_area, min_px)
                if DO_DIST_TOPK:
                    k_dist_v = tl.load(dist_topk_k_ptr).to(tl.int32)
                    d_blend = tl.minimum(tl.maximum(tl.load(dist_topk_blend_ptr), 0.0), 1.0)
                    f_dist_tk = tl.load(base + 31, mask=m, other=0.0)
                    f_dist = tl.where(
                        (k_dist_v > 0) & (d_blend > 0.0),
                        (1.0 - d_blend) * f_dist_all + d_blend * f_dist_tk,
                        f_dist_all,
                    )
                else:
                    f_dist = f_dist_all
                num_dist += tl.sum(tl.where(m & (fw > 0.0) & (has_d > 0.0), f_dist * has_d * fw, 0.0))
            if DO_OCC:
                fw_occ = tl.load(base + 23, mask=m, other=0.0)
                m_occ = m & (fw_occ > 0.0)
                o_f = tl.load(occ_sub_ptr + offs, mask=m_occ, other=0.0)
                gv = tl.load(base + 12, mask=m_occ, other=0.0)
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
                num_occ += tl.sum(tl.where(m_occ, bce_o * fw_occ, 0.0))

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
    imeta_ptr,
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
    dist_min_px_ptr,
    dist_topk_k_ptr,
    dist_topk_blend_ptr,
    N_frames,
    T_sub,
    DO_OHEM: tl.constexpr,
    DO_LOVASZ: tl.constexpr,
    DO_TVERSKY: tl.constexpr,
    DO_BD_TVERSKY: tl.constexpr,
    DO_EMPTY: tl.constexpr,
    DO_JOINT_EMPTY: tl.constexpr,
    DO_DIST: tl.constexpr,
    DO_DIST_TOPK: tl.constexpr,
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

    if not MULTI_PASS_F:
        offs = tl.arange(0, BLOCK_F)
        m = offs < N_frames
        base = meta_ptr + offs * _META_F32_COLS_C
        cb = coeffs_out_ptr + offs * 12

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
            c_ohem = tl.where(m & (fw > 0.0) & (any_valid > 0.0), g_ohem * (fw / fw_sum) / ohem_den, 0.0)
        else:
            c_ohem = z0
        tl.store(cb + 0, c_ohem, mask=m)

        if DO_TVERSKY:
            tv_a = tl.load(tv_alpha_ptr)
            tv_b = tl.load(tv_beta_ptr)
            d_eps = tl.load(dice_eps_ptr)
            g_tv_s = (g_base * tl.load(eff_w8_ptr + 2)) if USE_W8_SCALE else tl.load(grad_losses8_ptr + 2)
            vis_ok = m & (vis_fw > 0.0) & (any_vis > 0.0)
            g_tv = tl.where(vis_ok, g_tv_s * (vis_fw / vis_sum), 0.0)
            tp = tl.load(base + 2, mask=vis_ok, other=0.0)
            fp = tl.load(base + 3, mask=vis_ok, other=0.0)
            fn = tl.load(base + 4, mask=vis_ok, other=0.0)
            num = tp + d_eps
            den = tp + tv_a * fp + tv_b * fn + d_eps
            inv_d2 = tl.where(vis_ok, g_tv / (den * den), 0.0)
            inv_nz = inv_d2 != 0.0
            tl.store(cb + 1, tl.where(inv_nz, -(den - num) * inv_d2, 0.0), mask=m)
            tl.store(cb + 2, tl.where(inv_nz, tv_a * num * inv_d2, 0.0), mask=m)
            tl.store(cb + 3, tl.where(inv_nz, -tv_b * num * inv_d2, 0.0), mask=m)
        else:
            tl.store(cb + 1, z0, mask=m)
            tl.store(cb + 2, z0, mask=m)
            tl.store(cb + 3, z0, mask=m)

        if DO_BD_TVERSKY:
            tv_a_b = tl.load(tv_alpha_ptr)
            tv_b_b = tl.load(tv_beta_ptr)
            d_eps_b = tl.load(dice_eps_ptr)
            g_bdtv_s = (g_base * tl.load(eff_w8_ptr + 3)) if USE_W8_SCALE else tl.load(grad_losses8_ptr + 3)
            vis_ok_b = m & (vis_fw > 0.0) & (any_vis > 0.0)
            g_bdtv = tl.where(vis_ok_b, g_bdtv_s * (vis_fw / vis_sum), 0.0)
            tp_b = tl.load(base + 5, mask=vis_ok_b, other=0.0)
            fp_b = tl.load(base + 6, mask=vis_ok_b, other=0.0)
            fn_b = tl.load(base + 7, mask=vis_ok_b, other=0.0)
            num_b = tp_b + d_eps_b
            den_b = tp_b + tv_a_b * fp_b + tv_b_b * fn_b + d_eps_b
            inv_db2 = tl.where(vis_ok_b, g_bdtv / (den_b * den_b), 0.0)
            inv_bnz = inv_db2 != 0.0
            tl.store(cb + 4, tl.where(inv_bnz, -(den_b - num_b) * inv_db2, 0.0), mask=m)
            tl.store(cb + 5, tl.where(inv_bnz, tv_a_b * num_b * inv_db2, 0.0), mask=m)
            tl.store(cb + 6, tl.where(inv_bnz, -tv_b_b * num_b * inv_db2, 0.0), mask=m)
        else:
            tl.store(cb + 4, z0, mask=m)
            tl.store(cb + 5, z0, mask=m)
            tl.store(cb + 6, z0, mask=m)

        k_emp_f = tl.maximum(tl.load(base + 30, mask=m, other=1.0), 1.0)
        if DO_EMPTY:
            g_emp = (g_base * tl.load(eff_w8_ptr + 4)) if USE_W8_SCALE else tl.load(grad_losses8_ptr + 4)
            c_emp = tl.where(m & (emp_fw > 0.0) & (any_emp > 0.0), g_emp * (emp_fw / fw_sum) / k_emp_f, 0.0)
        else:
            c_emp = z0
        tl.store(cb + 7, c_emp, mask=m)

        if DO_JOINT_EMPTY:
            g_jemp = (g_base * tl.load(eff_w8_ptr + 5)) if USE_W8_SCALE else tl.load(grad_losses8_ptr + 5)
            emp_ok = m & (emp_fw > 0.0)
            j_scale = tl.where(emp_ok & (any_emp > 0.0), g_jemp * (emp_fw / fw_sum), 0.0)
            c_jemp = j_scale / k_emp_f
            f_do = tl.load(base + 27, mask=emp_ok, other=0.0)
            d_occ = tl.where(emp_ok, j_scale * f_do, 0.0)
        else:
            c_jemp = z0
            d_occ = z0
        tl.store(cb + 8, c_jemp, mask=m)

        if DO_OCC:
            g_occ = (g_base * tl.load(eff_w8_ptr + 7)) if USE_W8_SCALE else tl.load(grad_losses8_ptr + 7)
            fw_occ = tl.load(base + 23, mask=m, other=0.0)
            m_occ = m & (fw_occ > 0.0)
            o_f = tl.load(occ_sub_ptr + offs, mask=m_occ, other=0.0)
            gv = tl.load(base + 12, mask=m_occ, other=0.0)
            fw_occ_raw = tl.sum(fw_occ)
            occ_scale = tl.where(
                m_occ & (fw_occ_raw > 0.0),
                g_occ * (fw_occ / tl.maximum(fw_occ_raw, 1.0)),
                0.0,
            )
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
            d_occ = d_occ + tl.where(m_occ, occ_scale * d_occ_term, 0.0)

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
            c_lov = tl.where(m & (vis_fw > 0.0) & (any_vis > 0.0), g_lov * (vis_fw / vis_sum), 0.0)
        else:
            c_lov = z0
        tl.store(cb + 9, c_lov, mask=m)

        if DO_DIST:
            g_dist = (g_base * tl.load(eff_w8_ptr + 6)) if USE_W8_SCALE else tl.load(grad_losses8_ptr + 6)
            min_px = tl.maximum(tl.load(dist_min_px_ptr), 1.0)
            d_area = tl.load(base + 18, mask=m, other=0.0)
            has_d = tl.where(d_area >= min_px, 1.0, 0.0)
            dist_ok = m & (fw > 0.0) & (has_d > 0.0) & (any_valid > 0.0)
            base_c = tl.where(dist_ok, g_dist * (fw / fw_sum), 0.0)
            inv_area = 1.0 / tl.maximum(d_area, min_px)
            if DO_DIST_TOPK:
                k_dist_v = tl.load(dist_topk_k_ptr).to(tl.int32)
                d_blend = tl.minimum(tl.maximum(tl.load(dist_topk_blend_ptr), 0.0), 1.0)
                use_tk = (
                    dist_ok
                    & (k_dist_v > 0)
                    & (d_blend > 0.0)
                    & (tl.load(imeta_ptr + offs * _META_I32_COLS_C + 16, mask=m, other=0) != 0)
                )
                k_d_f = tl.maximum(tl.load(base + 33, mask=m, other=1.0), 1.0)
                c_dist = tl.where(use_tk, base_c * (1.0 - d_blend) * inv_area, tl.where(dist_ok, base_c * inv_area, 0.0))
                c_dist_tk = tl.where(use_tk, base_c * d_blend / k_d_f, 0.0)
            else:
                c_dist = tl.where(dist_ok, base_c * inv_area, 0.0)
                c_dist_tk = z0
        else:
            c_dist = z0
            c_dist_tk = z0
        tl.store(cb + 10, c_dist, mask=m)
        tl.store(cb + 11, c_dist_tk, mask=m)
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

        tv_a = tl.load(tv_alpha_ptr)
        tv_b = tl.load(tv_beta_ptr)
        d_eps = tl.load(dice_eps_ptr)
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
            cb = coeffs_out_ptr + offs * 12

            fw = tl.load(base + 15, mask=m, other=0.0)
            vis_fw = tl.load(base + 16, mask=m, other=0.0)
            emp_fw = tl.load(base + 17, mask=m, other=0.0)

            if DO_OHEM:
                ohem_den = tl.maximum(tl.load(base + 22, mask=m, other=1.0), 1.0)
                c_ohem = tl.where(m & (fw > 0.0) & (any_valid > 0.0), g_ohem * (fw / fw_sum) / ohem_den, 0.0)
            else:
                c_ohem = z0
            tl.store(cb + 0, c_ohem, mask=m)

            if DO_TVERSKY:
                vis_ok = m & (vis_fw > 0.0) & (any_vis > 0.0)
                g_tv = tl.where(vis_ok, g_tv_s * (vis_fw / vis_sum), 0.0)
                tp = tl.load(base + 2, mask=vis_ok, other=0.0)
                fp = tl.load(base + 3, mask=vis_ok, other=0.0)
                fn = tl.load(base + 4, mask=vis_ok, other=0.0)
                num = tp + d_eps
                den = tp + tv_a * fp + tv_b * fn + d_eps
                inv_d2 = tl.where(vis_ok, g_tv / (den * den), 0.0)
                inv_nz = inv_d2 != 0.0
                tl.store(cb + 1, tl.where(inv_nz, -(den - num) * inv_d2, 0.0), mask=m)
                tl.store(cb + 2, tl.where(inv_nz, tv_a * num * inv_d2, 0.0), mask=m)
                tl.store(cb + 3, tl.where(inv_nz, -tv_b * num * inv_d2, 0.0), mask=m)
            else:
                tl.store(cb + 1, z0, mask=m)
                tl.store(cb + 2, z0, mask=m)
                tl.store(cb + 3, z0, mask=m)

            if DO_BD_TVERSKY:
                vis_ok_b = m & (vis_fw > 0.0) & (any_vis > 0.0)
                g_bdtv = tl.where(vis_ok_b, g_bdtv_s * (vis_fw / vis_sum), 0.0)
                tp_b = tl.load(base + 5, mask=vis_ok_b, other=0.0)
                fp_b = tl.load(base + 6, mask=vis_ok_b, other=0.0)
                fn_b = tl.load(base + 7, mask=vis_ok_b, other=0.0)
                num_b = tp_b + d_eps
                den_b = tp_b + tv_a * fp_b + tv_b * fn_b + d_eps
                inv_db2 = tl.where(vis_ok_b, g_bdtv / (den_b * den_b), 0.0)
                inv_bnz = inv_db2 != 0.0
                tl.store(cb + 4, tl.where(inv_bnz, -(den_b - num_b) * inv_db2, 0.0), mask=m)
                tl.store(cb + 5, tl.where(inv_bnz, tv_a * num_b * inv_db2, 0.0), mask=m)
                tl.store(cb + 6, tl.where(inv_bnz, -tv_b * num_b * inv_db2, 0.0), mask=m)
            else:
                tl.store(cb + 4, z0, mask=m)
                tl.store(cb + 5, z0, mask=m)
                tl.store(cb + 6, z0, mask=m)

            k_emp_f = tl.maximum(tl.load(base + 30, mask=m, other=1.0), 1.0)
            if DO_EMPTY:
                c_emp = tl.where(m & (emp_fw > 0.0) & (any_emp > 0.0), g_emp * (emp_fw / fw_sum) / k_emp_f, 0.0)
            else:
                c_emp = z0
            tl.store(cb + 7, c_emp, mask=m)

            if DO_JOINT_EMPTY:
                emp_ok = m & (emp_fw > 0.0)
                j_scale = tl.where(emp_ok & (any_emp > 0.0), g_jemp * (emp_fw / fw_sum), 0.0)
                c_jemp = j_scale / k_emp_f
                f_do = tl.load(base + 27, mask=emp_ok, other=0.0)
                d_occ = tl.where(emp_ok, j_scale * f_do, 0.0)
            else:
                c_jemp = z0
                d_occ = z0
            tl.store(cb + 8, c_jemp, mask=m)

            if DO_OCC:
                fw_occ = tl.load(base + 23, mask=m, other=0.0)
                m_occ = m & (fw_occ > 0.0)
                o_f = tl.load(occ_sub_ptr + offs, mask=m_occ, other=0.0)
                gv = tl.load(base + 12, mask=m_occ, other=0.0)
                occ_scale = tl.where(m_occ & (any_occ > 0.0), g_occ * (fw_occ / fw_occ_sum), 0.0)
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
                d_occ = d_occ + tl.where(m_occ, occ_scale * d_occ_term, 0.0)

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
                c_lov = tl.where(m & (vis_fw > 0.0) & (any_vis > 0.0), g_lov * (vis_fw / vis_sum), 0.0)
            else:
                c_lov = z0
            tl.store(cb + 9, c_lov, mask=m)

            if DO_DIST:
                min_px = tl.maximum(tl.load(dist_min_px_ptr), 1.0)
                d_area = tl.load(base + 18, mask=m, other=0.0)
                has_d = tl.where(d_area >= min_px, 1.0, 0.0)
                dist_ok = m & (fw > 0.0) & (has_d > 0.0) & (any_valid > 0.0)
                base_c = tl.where(dist_ok, g_dist * (fw / fw_sum), 0.0)
                inv_area = 1.0 / tl.maximum(d_area, min_px)
                if DO_DIST_TOPK:
                    k_dist_v = tl.load(dist_topk_k_ptr).to(tl.int32)
                    d_blend = tl.minimum(tl.maximum(tl.load(dist_topk_blend_ptr), 0.0), 1.0)
                    use_tk = (
                        dist_ok
                        & (k_dist_v > 0)
                        & (d_blend > 0.0)
                        & (tl.load(imeta_ptr + offs * _META_I32_COLS_C + 16, mask=m, other=0) != 0)
                    )
                    k_d_f = tl.maximum(tl.load(base + 33, mask=m, other=1.0), 1.0)
                    c_dist = tl.where(use_tk, base_c * (1.0 - d_blend) * inv_area, tl.where(dist_ok, base_c * inv_area, 0.0))
                    c_dist_tk = tl.where(use_tk, base_c * d_blend / k_d_f, 0.0)
                else:
                    c_dist = tl.where(dist_ok, base_c * inv_area, 0.0)
                    c_dist_tk = z0
            else:
                c_dist = z0
                c_dist_tk = z0
            tl.store(cb + 10, c_dist, mask=m)
            tl.store(cb + 11, c_dist_tk, mask=m)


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
    DO_DIST_TOPK: tl.constexpr,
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

    vf_f = tl.load(vf_ptr + pf)
    if HAS_IGN:
        ign = tl.load(
            ign_ptr + b * stride_ib + t * stride_it + oh[:, None] * stride_ih + ow[None, :] * stride_iw,
            mask=ib,
            other=1.0,
        ).to(tl.float32)
        ign_fin = (ign == ign) & (ign < 3.4e38) & (ign > -3.4e38)
        ign_c = tl.where(ign_fin, tl.minimum(tl.maximum(ign, 0.0), 1.0), 1.0)
        v_pix = tl.where(ib, 1.0 - ign_c, 0.0)
        pv = v_pix * vf_f
        pv_eff = tl.where(ib, pv, 0.0)
        is_valid = ib & (pv > 0.5)
        pix_act = ib & (pv_eff > 0.0)
    else:
        v_pix = tl.where(ib, 1.0, 0.0)
        pv_eff = v_pix
        is_valid = ib
        pix_act = ib & (vf_f > 0.0)
    z = tl.where(pix_act, z, 0.0)
    y = tl.where(pix_act, y, 0.0)

    if HAS_BAND:
        band = tl.load(band_u8_ptr + pf * (H * W) + flat_idx, mask=ib, other=0).to(tl.float32) * (1.0 / 255.0)
    else:
        band = tl.zeros((BH, BW), dtype=tl.float32)

    p = tl.sigmoid(z)
    dz = tl.zeros((BH, BW), dtype=tl.float32)
    cb = coeffs_ptr + pf * 12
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
            if (tl.abs(c_tp) + tl.abs(c_fp) + tl.abs(c_fn)) > 0.0:
                if HAS_IGN:
                    dp += c_tp * (y * pv_eff * pv_eff) + c_fp * ((1.0 - y) * pv_eff) + c_fn * (y * pv_eff)
                else:
                    dp += (c_tp + c_fn) * y + c_fp * (1.0 - y)
        if NEED_BD_TVERSKY:
            c_tp_b = tl.load(cb + 4)
            c_fp_b = tl.load(cb + 5)
            c_fn_b = tl.load(cb + 6)
            if (tl.abs(c_tp_b) + tl.abs(c_fp_b) + tl.abs(c_fn_b)) > 0.0:
                dp += (band * pv_eff) * ((c_tp_b + c_fn_b) * y + c_fp_b * (1.0 - y))
        dz += tl.where((pv_eff > 0.0) & (dp != 0.0), (p * (1.0 - p)) * dp, 0.0)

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
        c_dist_tk = tl.load(cb + 11) if DO_DIST_TOPK else 0.0
        if (c_dist != 0.0) | (c_dist_tk != 0.0):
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
            if DO_DIST_TOPK and (c_dist_tk != 0.0):
                ell_d = p_g * sp_d
                dist_ok = (dc > 0.5) & (ell_d == ell_d) & (ell_d < 3.0e38)
                u20_d = (_q4_nonneg_f2u32(tl.where(dist_ok, ell_d, 0.0)) >> 11).to(tl.int32)
                tau20_d = tl.load(i_base + 17)
                alpha_d = tl.load(m_base + 32)
                sel_d = tl.where(
                    dist_ok,
                    tl.where(u20_d > tau20_d, 1.0, tl.where(u20_d == tau20_d, alpha_d, 0.0)),
                    0.0,
                )
                w_dist = c_dist * dc + c_dist_tk * sel_d
            else:
                w_dist = c_dist * dc
            dz += w_dist * (p_g * (dist_g * (1.0 - p) * sp_d + tl.sigmoid(z + dist_m)))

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
    c_lov = tl.load(coeffs_ptr + pf * 12 + 9)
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

    vf_f = tl.load(vf_ptr + pf)
    if HAS_IGN:
        ign = tl.load(
            ign_ptr + b * stride_ib + t * stride_it + oh[:, None] * stride_ih + ow[None, :] * stride_iw,
            mask=ib,
            other=1.0,
        ).to(tl.float32)
        ign_fin = (ign == ign) & (ign < 3.4e38) & (ign > -3.4e38)
        ign_c = tl.where(ign_fin, tl.minimum(tl.maximum(ign, 0.0), 1.0), 1.0)
        v_pix = tl.where(ib, 1.0 - ign_c, 0.0)
        pv = v_pix * vf_f
        pv_eff = tl.where(ib, pv, 0.0)
        is_valid = ib & (pv > 0.5)
        pix_act = ib & (pv_eff > 0.0)
    else:
        v_pix = tl.where(ib, 1.0, 0.0)
        pv_eff = v_pix
        is_valid = ib
        pix_act = ib & (vf_f > 0.0)
    z = tl.where(pix_act, z, 0.0)
    y = tl.where(pix_act, y, 0.0)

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
            l_bce = tl.where(any_valid > 0.0, tl.sum(tl.where(m & (fw > 0.0), (b_num / b_den) * fw, 0.0)) / fw_sum, 0.0)
            total += ow * l_bce
            tl.store(cb + 0, tl.where(m & (fw > 0.0) & (any_valid > 0.0), (ext_w * ow) * (fw / fw_sum) / b_den, 0.0), mask=m)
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
            l_tv = tl.where(any_vis > 0.0, tl.sum(tl.where(m & (vis_fw > 0.0), (1.0 - num / den) * vis_fw, 0.0)) / vis_sum, 0.0)
            total += tw * l_tv
            inv_d2 = tl.where(m & (vis_fw > 0.0) & (any_vis > 0.0), ((ext_w * tw) * (vis_fw / vis_sum)) / (den * den), 0.0)
            inv_nz = inv_d2 != 0.0
            tl.store(cb + 1, tl.where(inv_nz, -(den - num) * inv_d2, 0.0), mask=m)
            tl.store(cb + 2, tl.where(inv_nz, tv_a * num * inv_d2, 0.0), mask=m)
            tl.store(cb + 3, tl.where(inv_nz, -tv_b * num * inv_d2, 0.0), mask=m)
        else:
            tl.store(cb + 1, z0, mask=m)
            tl.store(cb + 2, z0, mask=m)
            tl.store(cb + 3, z0, mask=m)

        if DO_EMPTY:
            ew = tl.load(emp_w_ptr)
            f_emp = tl.load(mb + 9, mask=m, other=0.0)
            k_emp_f = tl.maximum(tl.load(mb + 12, mask=m, other=1.0), 1.0)
            l_emp = tl.where(any_emp > 0.0, tl.sum(tl.where(m & (emp_fw > 0.0), f_emp * emp_fw, 0.0)) / fw_sum, 0.0)
            total += ew * l_emp
            tl.store(cb + 4, tl.where(m & (emp_fw > 0.0) & (any_emp > 0.0), (ext_w * ew) * (emp_fw / fw_sum) / k_emp_f, 0.0), mask=m)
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
                num_bce += tl.sum(tl.where(m & (fw > 0.0), (b_num / b_den) * fw, 0.0))
                tl.store(cb + 0, tl.where(m & (fw > 0.0) & (any_valid > 0.0), (ext_w * ow) * (fw / fw_sum) / b_den, 0.0), mask=m)
            else:
                tl.store(cb + 0, z0, mask=m)

            if DO_TVERSKY:
                tp = tl.load(mb + 0, mask=m, other=0.0)
                fp = tl.load(mb + 1, mask=m, other=0.0)
                fn = tl.load(mb + 2, mask=m, other=0.0)
                num = tp + d_eps
                den = tp + tv_a * fp + tv_b * fn + d_eps
                num_tv += tl.sum(tl.where(m & (vis_fw > 0.0), (1.0 - num / den) * vis_fw, 0.0))
                inv_d2 = tl.where(m & (vis_fw > 0.0) & (any_vis > 0.0), ((ext_w * tw) * (vis_fw / vis_sum)) / (den * den), 0.0)
                inv_nz = inv_d2 != 0.0
                tl.store(cb + 1, tl.where(inv_nz, -(den - num) * inv_d2, 0.0), mask=m)
                tl.store(cb + 2, tl.where(inv_nz, tv_a * num * inv_d2, 0.0), mask=m)
                tl.store(cb + 3, tl.where(inv_nz, -tv_b * num * inv_d2, 0.0), mask=m)
            else:
                tl.store(cb + 1, z0, mask=m)
                tl.store(cb + 2, z0, mask=m)
                tl.store(cb + 3, z0, mask=m)

            if DO_EMPTY:
                f_emp = tl.load(mb + 9, mask=m, other=0.0)
                k_emp_f = tl.maximum(tl.load(mb + 12, mask=m, other=1.0), 1.0)
                num_emp += tl.sum(tl.where(m & (emp_fw > 0.0), f_emp * emp_fw, 0.0))
                tl.store(cb + 4, tl.where(m & (emp_fw > 0.0) & (any_emp > 0.0), (ext_w * ew) * (emp_fw / fw_sum) / k_emp_f, 0.0), mask=m)
            else:
                tl.store(cb + 4, z0, mask=m)

            tl.store(cb + 5, gt_vis, mask=m)

        total = 0.0
        if DO_OHEM:
            total += ow * tl.where(any_valid > 0.0, num_bce / fw_sum, 0.0)
        if DO_TVERSKY:
            total += tw * tl.where(any_vis > 0.0, num_tv / vis_sum, 0.0)
        if DO_EMPTY:
            total += ew * tl.where(any_emp > 0.0, num_emp / fw_sum, 0.0)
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
    vf_f = tl.load(vf_ptr + pf)
    if HAS_IGN:
        ign = tl.load(
            ign_ptr + b * stride_ib + t * stride_it + oh[:, None] * stride_ih + ow[None, :] * stride_iw,
            mask=inb,
            other=1.0,
        ).to(tl.float32)
        ign_fin = (ign == ign) & (ign < 3.4e38) & (ign > -3.4e38)
        ign_c = tl.where(ign_fin, tl.minimum(tl.maximum(ign, 0.0), 1.0), 1.0)
        pv = (1.0 - ign_c) * vf_f
        pv_eff = tl.where(inb, pv, 0.0)
        is_valid = inb & (pv > 0.5)
        pix_act = inb & (pv_eff > 0.0)
    else:
        pv_eff = tl.where(inb, 1.0, 0.0)
        is_valid = inb
        pix_act = inb & (vf_f > 0.0)
    z = tl.where(pix_act, z, 0.0)
    y = tl.where(pix_act, y, 0.0)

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
        if (tl.abs(c_tp) + tl.abs(c_fp) + tl.abs(c_fn)) > 0.0:
            if HAS_IGN:
                dp = c_tp * (y * pv_eff * pv_eff) + c_fp * ((1.0 - y) * pv_eff) + c_fn * (y * pv_eff)
            else:
                dp = (c_tp + c_fn) * y + c_fp * (1.0 - y)
            dz += tl.where((pv_eff > 0.0) & (dp != 0.0), (p * (1.0 - p)) * dp, 0.0)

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
            if HAS_IGN:
                iv_raw = tl.load(ib_ptr + ih[:, None] * stride_ih + iw[None, :] * stride_iw, mask=inb, other=1.0).to(tl.float32)
                iv = tl.where(tl.abs(iv_raw) <= 3.4028234663852886e38, tl.minimum(tl.maximum(iv_raw, 0.0), 1.0), 1.0)
                imax = tl.maximum(imax, iv)
                yv = tl.load(tb + ih[:, None] * stride_th + iw[None, :] * stride_tw, mask=inb & (iv < 1.0), other=0.0).to(tl.float32)
            else:
                yv = tl.load(tb + ih[:, None] * stride_th + iw[None, :] * stride_tw, mask=inb, other=0.0).to(tl.float32)
            acc += yv
            gmax = tl.maximum(gmax, yv)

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

    vf_f = tl.load(vf_ptr + pf)
    if HAS_IGN:
        ign4_raw = tl.load(ign_s4_ptr + base4 + flat4, mask=inb, other=1.0).to(tl.float32)
        ign4 = tl.where(tl.abs(ign4_raw) <= 3.4028234663852886e38, tl.minimum(tl.maximum(ign4_raw, 0.0), 1.0), 1.0)
        pv_unc = tl.where(inb, (1.0 - ign4) * vf_f, 0.0)
        pv_p1 = pv_unc
        is_valid_p1 = inb & (pv_p1 > 0.5)
    else:
        pv_unc = tl.where(inb, vf_f, 0.0)
        pv_p1 = pv_unc
        is_valid_p1 = inb & (pv_p1 > 0.5)

    tid = py * tl.num_programs(0) + px
    ts = tile_s4_stats_ptr + (pf * N_TILES4 + tid) * 9

    if DO_PASS1:
        p1_act = inb & (pv_p1 > 0.0)
        p1_s = tl.where(p1_act, p1, 0.0)
        y_a = tl.load(gt_area_ptr + base4 + flat4, mask=p1_act, other=0.0)
        p = tl.sigmoid(p1_s)
        if HAS_IGN:
            p_m = tl.where(p1_act, p * pv_p1, 0.0)
            t_m = tl.where(p1_act, y_a * pv_p1, 0.0)
            tl.store(ts + 0, tl.sum(p_m * t_m))
            tl.store(ts + 1, tl.sum(p_m * (1.0 - y_a)))
            tl.store(ts + 2, tl.sum((1.0 - p) * t_m))
        else:
            tl.store(ts + 0, tl.sum(tl.where(p1_act, p * y_a, 0.0)))
            tl.store(ts + 1, tl.sum(tl.where(p1_act, p * (1.0 - y_a), 0.0)))
            tl.store(ts + 2, tl.sum(tl.where(p1_act, (1.0 - p) * y_a, 0.0)))
        pos_w = tl.load(pos_w_ptr)
        bce = tl.where(p1_act, _q4_bce_pw(p1_s, y_a, pos_w) * pv_p1, 0.0)
        tl.store(ts + 3, tl.sum(bce))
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
        unc_act = inb & (pv_unc > 0.0)
        ul = tl.load(
            ul_ptr + b * stride_ulb + t * stride_ult + oh[:, None] * stride_ulh + ow[None, :] * stride_ulw,
            mask=unc_act,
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

        tl.store(ts + 6, tl.sum(tl.where(unc_act, focal * pix_w, 0.0)))
        tl.store(ts + 7, tl.sum(tl.where(unc_act, pix_w, 0.0)))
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
                tot_p1 += ow * tl.where(any_v > 0.0, tl.sum(tl.where(m & (fw > 0.0), (bn / bd) * fw, 0.0)) / fw_sum, 0.0)
                tl.store(cb + 0, tl.where(m & (fw > 0.0) & (any_v > 0.0), (w_p1_ext * ow) * (fw / fw_sum) / bd, 0.0), mask=m)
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
                tot_p1 += tw * tl.where(any_vis > 0.0, tl.sum(tl.where(m & (vis_fw > 0.0), (1.0 - num / den) * vis_fw, 0.0)) / vis_sum, 0.0)
                inv_d2 = tl.where(m & (vis_fw > 0.0) & (any_vis > 0.0), ((w_p1_ext * tw) * (vis_fw / vis_sum)) / (den * den), 0.0)
                inv_nz = inv_d2 != 0.0
                tl.store(cb + 1, tl.where(inv_nz, -(den - num) * inv_d2, 0.0), mask=m)
                tl.store(cb + 2, tl.where(inv_nz, tva * num * inv_d2, 0.0), mask=m)
                tl.store(cb + 3, tl.where(inv_nz, -tvb * num * inv_d2, 0.0), mask=m)
            else:
                tl.store(cb + 1, z0, mask=m)
                tl.store(cb + 2, z0, mask=m)
                tl.store(cb + 3, z0, mask=m)

            if DO_P1_EMPTY:
                ew = tl.load(emp_w_ptr)
                f_emp = tl.load(mb + 8, mask=m, other=0.0)
                k_ef = tl.maximum(tl.load(mb + 11, mask=m, other=1.0), 1.0)
                tot_p1 += ew * tl.where(any_emp > 0.0, tl.sum(tl.where(m & (emp_fw > 0.0), f_emp * emp_fw, 0.0)) / fw_sum, 0.0)
                tl.store(cb + 4, tl.where(m & (emp_fw > 0.0) & (any_emp > 0.0), (w_p1_ext * ew) * (emp_fw / fw_sum) / k_ef, 0.0), mask=m)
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
            loss_u = tl.where(any_vu > 0.0, tl.sum(tl.where(m & (vis_u > 0.0), (u_num / u_den) * vis_u, 0.0)) / vu_sum, 0.0)
            tl.store(cb + 5, tl.where(m & (vis_u > 0.0) & (any_vu > 0.0), w_unc_ext * (vis_u / vu_sum) / u_den, 0.0), mask=m)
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
                    num_p1_ohem += tl.sum(tl.where(m & (fw > 0.0), (bn / bd) * fw, 0.0))
                    tl.store(cb + 0, tl.where(m & (fw > 0.0) & (any_v > 0.0), (w_p1_ext * ow) * (fw / fw_sum) / bd, 0.0), mask=m)
                else:
                    tl.store(cb + 0, z0, mask=m)

                if DO_P1_TV:
                    tp = tl.load(mb + 0, mask=m, other=0.0)
                    fp = tl.load(mb + 1, mask=m, other=0.0)
                    fn = tl.load(mb + 2, mask=m, other=0.0)
                    num = tp + deps
                    den = tp + tva * fp + tvb * fn + deps
                    num_p1_tv += tl.sum(tl.where(m & (vis_fw > 0.0), (1.0 - num / den) * vis_fw, 0.0))
                    inv_d2 = tl.where(m & (vis_fw > 0.0) & (any_vis > 0.0), ((w_p1_ext * tw) * (vis_fw / vis_sum)) / (den * den), 0.0)
                    inv_nz = inv_d2 != 0.0
                    tl.store(cb + 1, tl.where(inv_nz, -(den - num) * inv_d2, 0.0), mask=m)
                    tl.store(cb + 2, tl.where(inv_nz, tva * num * inv_d2, 0.0), mask=m)
                    tl.store(cb + 3, tl.where(inv_nz, -tvb * num * inv_d2, 0.0), mask=m)
                else:
                    tl.store(cb + 1, z0, mask=m)
                    tl.store(cb + 2, z0, mask=m)
                    tl.store(cb + 3, z0, mask=m)

                if DO_P1_EMPTY:
                    f_emp = tl.load(mb + 8, mask=m, other=0.0)
                    k_ef = tl.maximum(tl.load(mb + 11, mask=m, other=1.0), 1.0)
                    num_p1_emp += tl.sum(tl.where(m & (emp_fw > 0.0), f_emp * emp_fw, 0.0))
                    tl.store(cb + 4, tl.where(m & (emp_fw > 0.0) & (any_emp > 0.0), (w_p1_ext * ew) * (emp_fw / fw_sum) / k_ef, 0.0), mask=m)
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
                num_u += tl.sum(tl.where(m & (vis_u > 0.0), (u_num / u_den) * vis_u, 0.0))
                tl.store(cb + 5, tl.where(m & (vis_u > 0.0) & (any_vu > 0.0), w_unc_ext * (vis_u / vu_sum) / u_den, 0.0), mask=m)
            else:
                tl.store(cb + 5, z0, mask=m)

        tot_p1 = 0.0
        if DO_PASS1:
            if DO_P1_OHEM:
                tot_p1 += ow * tl.where(any_v > 0.0, num_p1_ohem / fw_sum, 0.0)
            if DO_P1_TV:
                tot_p1 += tw * tl.where(any_vis > 0.0, num_p1_tv / vis_sum, 0.0)
            if DO_P1_EMPTY:
                tot_p1 += ew * tl.where(any_emp > 0.0, num_p1_emp / fw_sum, 0.0)
        loss_u = tl.where(any_vu > 0.0, num_u / vu_sum, 0.0) if DO_UNC else 0.0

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

    vf_f = tl.load(vf_ptr + pf)
    if HAS_IGN:
        ign4_raw = tl.load(ign_s4_ptr + base4 + flat4, mask=inb, other=1.0).to(tl.float32)
        ign4 = tl.where(tl.abs(ign4_raw) <= 3.4028234663852886e38, tl.minimum(tl.maximum(ign4_raw, 0.0), 1.0), 1.0)
        pv_unc = tl.where(inb, (1.0 - ign4) * vf_f, 0.0)
    else:
        pv_unc = tl.where(inb, vf_f, 0.0)

    pix_act = inb & (pv_unc > 0.0)
    p1 = tl.load(
        p1_ptr + b * stride_p1b + t * stride_p1t + oh[:, None] * stride_p1h + ow[None, :] * stride_p1w,
        mask=pix_act,
        other=0.0,
    ).to(tl.float32)

    cb = s4_coeffs_ptr + pf * 6

    if DO_PASS1:
        g_p1 = tl.load(grad_losses2_ptr + 0)
        y_a = tl.load(gt_area_ptr + base4 + flat4, mask=pix_act, other=0.0)
        p = tl.sigmoid(p1)
        dp1 = tl.zeros((BH4, BW4), dtype=tl.float32)
        if DO_P1_OHEM:
            c_bce_raw = tl.load(cb + 0)
            c_bce = tl.where((c_bce_raw != 0.0) & (g_p1 != 0.0), c_bce_raw * g_p1, 0.0)
            if (c_bce == c_bce) & (c_bce != 0.0):
                pos_w = tl.load(pos_w_ptr)
                dp1 += tl.where(pix_act, (c_bce * pv_unc) * _q4_bce_pw_grad(p, y_a, pos_w), 0.0)
        if DO_P1_TV:
            c_tp_raw = tl.load(cb + 1)
            c_fp_raw = tl.load(cb + 2)
            c_fn_raw = tl.load(cb + 3)
            c_tp = tl.where(g_p1 != 0.0, c_tp_raw * g_p1, 0.0)
            c_fp = tl.where(g_p1 != 0.0, c_fp_raw * g_p1, 0.0)
            c_fn = tl.where(g_p1 != 0.0, c_fn_raw * g_p1, 0.0)
            if (tl.abs(c_tp) + tl.abs(c_fp) + tl.abs(c_fn)) > 0.0:
                if HAS_IGN:
                    dp = c_tp * (y_a * pv_unc * pv_unc) + c_fp * ((1.0 - y_a) * pv_unc) + c_fn * (y_a * pv_unc)
                else:
                    dp = (c_tp + c_fn) * y_a + c_fp * (1.0 - y_a)
                dp1 += tl.where(pix_act & (dp != 0.0), (p * (1.0 - p)) * dp, 0.0)
        if DO_P1_EMPTY:
            ib_p = s4_imeta_ptr + pf * 4
            zm = tl.load(ib_p + 2)
            c_emp_raw = tl.load(cb + 4)
            c_emp = tl.where((c_emp_raw != 0.0) & (g_p1 != 0.0), c_emp_raw * g_p1, 0.0)
            if (zm != 0) & (c_emp == c_emp) & (c_emp != 0.0):
                z_ok = inb & (pv_unc > 0.5) & (p1 == p1)
                if zm == 1:
                    sel_z = tl.where(z_ok, 1.0, 0.0)
                else:
                    z_m = tl.where(z_ok, p1, -1.0e4)
                    uz20 = (_q4_f2mono(z_m) >> 12).to(tl.int32)
                    tau20 = tl.load(ib_p + 3)
                    alpha_z = tl.load(s4_meta_ptr + pf * 18 + 9)
                    sel_z = tl.where(z_ok, tl.where(uz20 > tau20, 1.0, tl.where(uz20 == tau20, alpha_z, 0.0)), 0.0)
                emp_m = tl.load(emp_margin_ptr)
                dp1 += tl.where(z_ok, (c_emp * sel_z) * tl.sigmoid(p1 + emp_m), 0.0)
        tl.store(d_p1_out_ptr + b * stride_dpb + t * stride_dpt + flat4, dp1.to(d_p1_out_ptr.dtype.element_ty), mask=inb)

    if DO_UNC:
        g_u = tl.load(grad_losses2_ptr + 0) if SCALAR_GRAD else tl.load(grad_losses2_ptr + 1)
        c_u_raw = tl.load(cb + 5)
        c_u = tl.where((c_u_raw != 0.0) & (g_u != 0.0), c_u_raw * g_u, 0.0)
        if (c_u != c_u) | (c_u == 0.0):
            tl.store(d_ul_out_ptr + b * stride_dub + t * stride_dut + flat4, tl.zeros((BH4, BW4), dtype=d_ul_out_ptr.dtype.element_ty), mask=inb)
        else:
            ul = tl.load(
                ul_ptr + b * stride_ulb + t * stride_ult + oh[:, None] * stride_ulh + ow[None, :] * stride_ulw,
                mask=pix_act,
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
            dul = tl.where(pix_act, (c_u * pix_w) * d_focal, 0.0)
            tl.store(d_ul_out_ptr + b * stride_dub + t * stride_dut + flat4, dul.to(d_ul_out_ptr.dtype.element_ty), mask=inb)


# ---------------------------------------------------------------------------
# Kernel Family 4: Gen 9 GT-Gated Static-Support Charbonnier Flicker Loss
#                  (2 px Dilated Motion Guard B_move, Zero Atomics, Zero FP32 Full-Res!)
# ---------------------------------------------------------------------------
_FLICKER_EPS: float = 1.0e-3
_FLICKER_EPS_SQ_C = tl.constexpr(1.0e-6)
_FLICKER_EPS_C = tl.constexpr(1.0e-3)
_FLICKER_GUARD_RADIUS: int = 2


@triton.jit
def _q4_flicker_bmove_vert_kernel(
    targets_ptr,
    ign_ptr,
    vmove_u8_ptr,
    H,
    W,
    P_sub,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    stride_ib,
    stride_it,
    stride_ih,
    stride_iw,
    HAS_IGN: tl.constexpr,
    RADIUS: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pp = tl.program_id(2)
    b = pp // P_sub
    t0 = pp - b * P_sub
    t1 = t0 + 1
    oh = py * BH + tl.arange(0, BH)
    ow = px * BW + tl.arange(0, BW)
    ow_ok = (ow >= 0) & (ow < W)
    ib = (oh < H)[:, None] & ow_ok[None, :]
    tb0 = targets_ptr + b * stride_tb + t0 * stride_tt
    tb1 = targets_ptr + b * stride_tb + t1 * stride_tt
    ib0 = ign_ptr + b * stride_ib + t0 * stride_it
    ib1 = ign_ptr + b * stride_ib + t1 * stride_it

    vmove = tl.zeros((BH, BW), dtype=tl.int32)
    for dr in tl.static_range(-RADIUS, RADIUS + 1):
        nh = oh + dr
        nok = ((nh >= 0) & (nh < H))[:, None] & ow_ok[None, :]
        if HAS_IGN:
            i0 = tl.load(ib0 + nh[:, None] * stride_ih + ow[None, :] * stride_iw, mask=nok, other=1.0).to(tl.float32)
            i1 = tl.load(ib1 + nh[:, None] * stride_ih + ow[None, :] * stride_iw, mask=nok, other=1.0).to(tl.float32)
            nok_eff = nok & (tl.abs(i0) <= 3.4028234663852886e38) & (i0 < 1.0) & (tl.abs(i1) <= 3.4028234663852886e38) & (i1 < 1.0)
        else:
            nok_eff = nok
        y0 = tl.load(tb0 + nh[:, None] * stride_th + ow[None, :] * stride_tw, mask=nok_eff, other=0.0).to(tl.float32)
        y1 = tl.load(tb1 + nh[:, None] * stride_th + ow[None, :] * stride_tw, mask=nok_eff, other=0.0).to(tl.float32)
        vmove = tl.where(nok_eff & (tl.abs(y1 - y0) > 0.5), 1, vmove)
    tl.store(vmove_u8_ptr + pp * (H * W) + oh[:, None] * W + ow[None, :], vmove.to(tl.uint8), mask=ib)


@triton.jit
def _q4_flicker_horiz_fwd_tile_kernel(
    logits_ptr,
    vmove_u8_ptr,
    ign_ptr,
    vf_ptr,
    sw_ptr,
    bmove_u8_out_ptr,
    tile_stats_ptr,    # [N_pairs, N_TILES, 2] fp32 (charb_sum, m_static_sum)
    H,
    W,
    P_sub,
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
    RADIUS: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pp = tl.program_id(2)
    b = pp // P_sub
    t0 = pp - b * P_sub
    t1 = t0 + 1
    t_prop = P_sub + 1
    oh = py * BH + tl.arange(0, BH)
    ow = px * BW + tl.arange(0, BW)
    oh_ok = (oh >= 0) & (oh < H)
    ib = oh_ok[:, None] & (ow < W)[None, :]
    flat_idx = oh[:, None] * W + ow[None, :]

    vb = vmove_u8_ptr + pp * (H * W)
    hmove = tl.zeros((BH, BW), dtype=tl.int32)
    for dc in tl.static_range(-RADIUS, RADIUS + 1):
        nw = ow + dc
        nok = oh_ok[:, None] & ((nw >= 0) & (nw < W))[None, :]
        vm = tl.load(vb + oh[:, None] * W + nw[None, :], mask=nok, other=0).to(tl.int32)
        hmove = tl.where(nok, hmove | vm, hmove)

    tl.store(bmove_u8_out_ptr + pp * (H * W) + flat_idx, hmove.to(tl.uint8), mask=ib)

    vf0 = tl.load(vf_ptr + b * t_prop + t0)
    vf1 = tl.load(vf_ptr + b * t_prop + t1)
    sw_b = tl.load(sw_ptr + b)
    pair_act = (vf0 > 0.0) & (vf1 > 0.0) & (sw_b > 0.0)

    if HAS_IGN:
        ib0 = ign_ptr + b * stride_ib + t0 * stride_it
        ib1 = ign_ptr + b * stride_ib + t1 * stride_it
        i0_raw = tl.load(ib0 + oh[:, None] * stride_ih + ow[None, :] * stride_iw, mask=ib, other=1.0).to(tl.float32)
        i1_raw = tl.load(ib1 + oh[:, None] * stride_ih + ow[None, :] * stride_iw, mask=ib, other=1.0).to(tl.float32)
        i0 = tl.where(tl.abs(i0_raw) <= 3.4028234663852886e38, tl.minimum(tl.maximum(i0_raw, 0.0), 1.0), 1.0)
        i1 = tl.where(tl.abs(i1_raw) <= 3.4028234663852886e38, tl.minimum(tl.maximum(i1_raw, 0.0), 1.0), 1.0)
        v0 = 1.0 - i0
        v1 = 1.0 - i1
        v_pair = v0 * v1
    else:
        v_pair = 1.0

    m_static = tl.where(ib & (hmove == 0) & pair_act, v_pair, 0.0)
    pix_act = m_static > 0.0
    lb0 = logits_ptr + b * stride_lb + t0 * stride_lt
    lb1 = logits_ptr + b * stride_lb + t1 * stride_lt
    z0 = tl.load(lb0 + oh[:, None] * stride_lh + ow[None, :] * stride_lw, mask=pix_act, other=0.0).to(tl.float32)
    z1 = tl.load(lb1 + oh[:, None] * stride_lh + ow[None, :] * stride_lw, mask=pix_act, other=0.0).to(tl.float32)
    diff = tl.sigmoid(z1) - tl.sigmoid(z0)
    charb = tl.where(pix_act, tl.sqrt(diff * diff + _FLICKER_EPS_SQ_C) - _FLICKER_EPS_C, 0.0)

    tid = py * tl.num_programs(0) + px
    ts = tile_stats_ptr + (pp * N_TILES + tid) * 2
    tl.store(ts + 0, tl.sum(tl.where(pix_act, m_static * charb, 0.0)))
    tl.store(ts + 1, tl.sum(m_static))


@triton.jit
def _q4_flicker_pair_reduce_kernel(
    tile_stats_ptr,
    vf_ptr,
    sw_ptr,
    pair_meta_ptr,     # [N_pairs, 3] fp32: (charb_sum, max(m_sum, 1), pw)
    P_sub,
    N_TILES,
    BLOCK_T: tl.constexpr,
):
    pp = tl.program_id(0)
    b = pp // P_sub
    t0 = pp - b * P_sub
    t1 = t0 + 1
    t_prop = P_sub + 1

    s_num = 0.0
    s_den = 0.0
    t_row = tile_stats_ptr + pp * N_TILES * 2
    for start in range(0, N_TILES, BLOCK_T):
        offs = start + tl.arange(0, BLOCK_T)
        m = offs < N_TILES
        p = t_row + offs * 2
        s_num += tl.sum(tl.load(p + 0, mask=m, other=0.0))
        s_den += tl.sum(tl.load(p + 1, mask=m, other=0.0))

    vf0 = tl.load(vf_ptr + b * t_prop + t0)
    vf1 = tl.load(vf_ptr + b * t_prop + t1)
    sw_b = tl.load(sw_ptr + b)
    has_s = tl.where(s_den > 0.0, 1.0, 0.0)
    pw = vf0 * vf1 * has_s * sw_b

    pm = pair_meta_ptr + pp * 3
    tl.store(pm + 0, s_num)
    tl.store(pm + 1, tl.maximum(s_den, 1.0))
    tl.store(pm + 2, pw)


@triton.jit
def _q4_flicker_final_reduce_kernel(
    pair_meta_ptr,
    outer_w_ptr,
    pair_coeffs_out_ptr,
    loss_out_ptr,
    weighted_out_ptr,
    pw_raw_out_ptr,
    N_pairs,
    USE_OUTER_W: tl.constexpr,
    MULTI_PASS_P: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    ext_w = tl.load(outer_w_ptr) if USE_OUTER_W else 1.0
    if not MULTI_PASS_P:
        offs = tl.arange(0, BLOCK_P)
        m = offs < N_pairs
        pm = pair_meta_ptr + offs * 3
        s_num = tl.load(pm + 0, mask=m, other=0.0)
        s_den = tl.maximum(tl.load(pm + 1, mask=m, other=1.0), 1.0)
        pw = tl.load(pm + 2, mask=m, other=0.0)

        pw_raw = tl.sum(pw)
        pw_sum = tl.maximum(pw_raw, 1.0)
        any_pw = tl.where(pw_raw > 0.0, 1.0, 0.0)

        loss = tl.where(any_pw > 0.0, tl.sum(tl.where(m & (pw > 0.0), (s_num / s_den) * pw, 0.0)) / pw_sum, 0.0)
        coeff = tl.where(m & (pw > 0.0) & (any_pw > 0.0), ext_w * (pw / pw_sum) / s_den, 0.0)
        tl.store(pair_coeffs_out_ptr + offs, coeff, mask=m)
    else:
        pw_raw = 0.0
        for start in range(0, N_pairs, BLOCK_P):
            offs = start + tl.arange(0, BLOCK_P)
            m = offs < N_pairs
            pw_raw += tl.sum(tl.load(pair_meta_ptr + offs * 3 + 2, mask=m, other=0.0))
        pw_sum = tl.maximum(pw_raw, 1.0)
        any_pw = tl.where(pw_raw > 0.0, 1.0, 0.0)
        num_acc = 0.0
        for start in range(0, N_pairs, BLOCK_P):
            offs = start + tl.arange(0, BLOCK_P)
            m = offs < N_pairs
            pm = pair_meta_ptr + offs * 3
            s_num = tl.load(pm + 0, mask=m, other=0.0)
            s_den = tl.maximum(tl.load(pm + 1, mask=m, other=1.0), 1.0)
            pw = tl.load(pm + 2, mask=m, other=0.0)
            num_acc += tl.sum(tl.where(m & (pw > 0.0), (s_num / s_den) * pw, 0.0))
            coeff = tl.where(m & (pw > 0.0) & (any_pw > 0.0), ext_w * (pw / pw_sum) / s_den, 0.0)
            tl.store(pair_coeffs_out_ptr + offs, coeff, mask=m)
        loss = tl.where(any_pw > 0.0, num_acc / pw_sum, 0.0)

    tl.store(loss_out_ptr, loss)
    tl.store(pw_raw_out_ptr, pw_raw)
    if USE_OUTER_W:
        tl.store(weighted_out_ptr, ext_w * loss)


@triton.jit
def _q4_flicker_mask_bwd_kernel(
    logits_ptr,
    bmove_u8_ptr,
    ign_ptr,
    pair_coeffs_ptr,
    grad_out_ptr,
    d_logits_out_ptr,
    H,
    W,
    T_prop,
    stride_lb,
    stride_lt,
    stride_lh,
    stride_lw,
    stride_ib,
    stride_it,
    stride_ih,
    stride_iw,
    stride_dlb,
    stride_dlt,
    stride_dlh,
    stride_dlw,
    HAS_IGN: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pf = tl.program_id(2)
    b = pf // T_prop
    t = pf - b * T_prop
    p_sub = T_prop - 1

    oh = py * BH + tl.arange(0, BH)
    ow = px * BW + tl.arange(0, BW)
    ib = (oh < H)[:, None] & (ow < W)[None, :]
    flat_idx = oh[:, None] * W + ow[None, :]

    lb_b = logits_ptr + b * stride_lb
    if HAS_IGN:
        ib_b = ign_ptr + b * stride_ib
        ign_t_raw = tl.load(ib_b + t * stride_it + oh[:, None] * stride_ih + ow[None, :] * stride_iw, mask=ib, other=1.0).to(tl.float32)
        ign_t = tl.where(tl.abs(ign_t_raw) <= 3.4028234663852886e38, tl.minimum(tl.maximum(ign_t_raw, 0.0), 1.0), 1.0)
        v_t = tl.where(ib, 1.0 - ign_t, 0.0)
    else:
        v_t = tl.where(ib, 1.0, 0.0)

    g_out = tl.load(grad_out_ptr)
    dz = tl.zeros((BH, BW), dtype=tl.float32)

    if t > 0:
        pp_prev = b * p_sub + (t - 1)
        c_prev = tl.load(pair_coeffs_ptr + pp_prev) * g_out
        if c_prev != 0.0:
            bm = tl.load(bmove_u8_ptr + pp_prev * (H * W) + flat_idx, mask=ib, other=1)
            if HAS_IGN:
                ign_p_raw = tl.load(
                    ib_b + (t - 1) * stride_it + oh[:, None] * stride_ih + ow[None, :] * stride_iw,
                    mask=ib,
                    other=1.0,
                ).to(tl.float32)
                ign_p = tl.where(tl.abs(ign_p_raw) <= 3.4028234663852886e38, tl.minimum(tl.maximum(ign_p_raw, 0.0), 1.0), 1.0)
                v_p = tl.where(ib, 1.0 - ign_p, 0.0)
            else:
                v_p = 1.0
            m_s = tl.where(ib & (bm == 0), v_t * v_p, 0.0)
            act_p = m_s > 0.0
            z_t_p = tl.load(lb_b + t * stride_lt + oh[:, None] * stride_lh + ow[None, :] * stride_lw, mask=act_p, other=0.0).to(tl.float32)
            z_p = tl.load(
                lb_b + (t - 1) * stride_lt + oh[:, None] * stride_lh + ow[None, :] * stride_lw,
                mask=act_p,
                other=0.0,
            ).to(tl.float32)
            p_t_p = tl.sigmoid(z_t_p)
            diff = p_t_p - tl.sigmoid(z_p)
            dz += tl.where(act_p, (c_prev * m_s) * (diff / tl.sqrt(diff * diff + _FLICKER_EPS_SQ_C)) * (p_t_p * (1.0 - p_t_p)), 0.0)

    if t < p_sub:
        pp_next = b * p_sub + t
        c_next = tl.load(pair_coeffs_ptr + pp_next) * g_out
        if c_next != 0.0:
            bm = tl.load(bmove_u8_ptr + pp_next * (H * W) + flat_idx, mask=ib, other=1)
            if HAS_IGN:
                ign_n_raw = tl.load(
                    ib_b + (t + 1) * stride_it + oh[:, None] * stride_ih + ow[None, :] * stride_iw,
                    mask=ib,
                    other=1.0,
                ).to(tl.float32)
                ign_n = tl.where(tl.abs(ign_n_raw) <= 3.4028234663852886e38, tl.minimum(tl.maximum(ign_n_raw, 0.0), 1.0), 1.0)
                v_n = tl.where(ib, 1.0 - ign_n, 0.0)
            else:
                v_n = 1.0
            m_s = tl.where(ib & (bm == 0), v_t * v_n, 0.0)
            act_n = m_s > 0.0
            z_t_n = tl.load(lb_b + t * stride_lt + oh[:, None] * stride_lh + ow[None, :] * stride_lw, mask=act_n, other=0.0).to(tl.float32)
            z_n = tl.load(
                lb_b + (t + 1) * stride_lt + oh[:, None] * stride_lh + ow[None, :] * stride_lw,
                mask=act_n,
                other=0.0,
            ).to(tl.float32)
            p_t_n = tl.sigmoid(z_t_n)
            diff = tl.sigmoid(z_n) - p_t_n
            dz -= tl.where(act_n, (c_next * m_s) * (diff / tl.sqrt(diff * diff + _FLICKER_EPS_SQ_C)) * (p_t_n * (1.0 - p_t_n)), 0.0)

    tl.store(
        d_logits_out_ptr + b * stride_dlb + t * stride_dlt + oh[:, None] * stride_dlh + ow[None, :] * stride_dlw,
        dz.to(d_logits_out_ptr.dtype.element_ty),
        mask=ib,
    )


# ---------------------------------------------------------------------------
# Kernel Family 5: Gen 9 Prototype-Margin Contrastive Loss (`L_proto`, 0 Atomics!)
# ---------------------------------------------------------------------------
@triton.jit
def _q4_proto_prep_masks_kernel(
    y_area_ptr,
    ign_low_ptr,
    d_area_ptr,
    y_s16_out_ptr,
    neg_s16_out_ptr,
    HP,
    WP,
    N,
    cell_area,
    HAS_IGN: tl.constexpr,
    HAS_DIST: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Single-CTA per-frame exact `s=16` mask prep: tiny-obj rescue + 1-cell 3x3 BG guard + sibling neg."""
    pf = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    m = offs < N
    r = offs // WP
    c = offs - r * WP
    base = pf * N

    if HAS_IGN:
        ig_raw = tl.load(ign_low_ptr + base + offs, mask=m, other=0.0).to(tl.float32)
        ig = tl.where(tl.abs(ig_raw) <= 3.4028234663852886e38, tl.minimum(tl.maximum(ig_raw, 0.0), 1.0), 1.0)
        v = tl.where(m, 1.0 - ig, 0.0)
        ya = tl.load(y_area_ptr + base + offs, mask=m & (v > 0.0), other=0.0).to(tl.float32)
    else:
        v = tl.where(m, 1.0, 0.0)
        ya = tl.load(y_area_ptr + base + offs, mask=m, other=0.0).to(tl.float32)

    y_sum_raw = tl.sum(tl.where(m, ya, 0.0))
    y_full_sum = y_sum_raw * cell_area
    thresh = 0.5 / tl.maximum(1.0, cell_area)
    use_rescue_y = (y_sum_raw < 0.25) & (y_full_sum >= 4.0)
    ys = tl.where(m & (v > 0.0), tl.where(use_rescue_y & (ya > thresh), tl.maximum(ya, 1.0), ya) * v, 0.0)
    tl.store(y_s16_out_ptr + base + offs, ys, mask=m)

    # Exact 3x3 dilation of (ys > 0.05) directly from L1-resident y_area/ign_low
    dil = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for dr in tl.static_range(-1, 2):
        nr = r + dr
        r_ok = (nr >= 0) & (nr < HP)
        for dc in tl.static_range(-1, 2):
            nc = c + dc
            nok = m & r_ok & (nc >= 0) & (nc < WP)
            nidx = nr * WP + nc
            if HAS_IGN:
                ig_n_raw = tl.load(ign_low_ptr + base + nidx, mask=nok, other=0.0).to(tl.float32)
                ig_n = tl.where(tl.abs(ig_n_raw) <= 3.4028234663852886e38, tl.minimum(tl.maximum(ig_n_raw, 0.0), 1.0), 1.0)
                v_n = 1.0 - ig_n
                ya_n = tl.load(y_area_ptr + base + nidx, mask=nok & (v_n > 0.0), other=0.0).to(tl.float32)
            else:
                v_n = 1.0
                ya_n = tl.load(y_area_ptr + base + nidx, mask=nok, other=0.0).to(tl.float32)
            ys_n = tl.where(nok & (v_n > 0.0), tl.where(use_rescue_y & (ya_n > thresh), tl.maximum(ya_n, 1.0), ya_n) * v_n, 0.0)
            dil = tl.where(nok & (ys_n > 0.05), 1, dil)

    bg_guard = tl.where(m & (dil == 0), v, 0.0)
    bg_strict = tl.where(m & (ys <= 0.05), v, 0.0)
    bg = tl.where(tl.sum(bg_guard) > 0.5, bg_guard, bg_strict)

    if HAS_DIST:
        da = tl.load(d_area_ptr + base + offs, mask=m & (v > 0.0), other=0.0).to(tl.float32)
        d_sum_raw = tl.sum(tl.where(m, da, 0.0))
        d_full_sum = d_sum_raw * cell_area
        use_rescue_d = (d_sum_raw < 0.25) & (d_full_sum >= 4.0)
        ds = tl.where(use_rescue_d & (da > thresh), tl.maximum(da, 1.0), da)
        ds = tl.where(m & (ys < 0.25) & (v > 0.0), ds * v, 0.0)
        neg = tl.where(tl.sum(ds) > 0.05, ds, bg)
    else:
        neg = bg

    tl.store(neg_s16_out_ptr + base + offs, neg, mask=m)


@triton.jit
def _q4_proto_pool_fwd_kernel(
    q_prop_ptr,
    k_t0_ptr,
    y_t0_ptr,
    y_prop_ptr,
    neg_prop_ptr,
    fw_ptr,
    k_act_ptr,
    q_tgt_u_ptr,
    q_neg_u_ptr,
    k_tgt_u_ptr,
    q_meta_ptr,
    k_meta_ptr,
    B,
    T_prop,
    N,
    C,
    stride_qb,
    stride_qt,
    stride_qn,
    stride_qc,
    stride_kb,
    stride_kn,
    stride_kc,
    BLOCK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Fused L2-normalized token pooling for `k_t0` (`pid < B`) and `q_prop` (`pid >= B`) in 1 launch."""
    pid = tl.program_id(0)
    offs_c = tl.arange(0, BLOCK_C)
    mc = offs_c < C

    if pid < B:
        b = pid
        batch_act = tl.load(k_act_ptr + b) > 0.0
        acc_k = tl.zeros((BLOCK_C,), dtype=tl.float32)
        ysum = 0.0
        kb_ptr = k_t0_ptr + b * stride_kb
        yb_ptr = y_t0_ptr + b * N
        for start in range(0, N, BLOCK_N):
            offs_n = start + tl.arange(0, BLOCK_N)
            mn = offs_n < N
            yt = tl.load(yb_ptr + offs_n, mask=mn, other=0.0).to(tl.float32)
            row_k = mn & (yt > 0.0) & batch_act
            m2 = row_k[:, None] & mc[None, :]
            kv = tl.load(kb_ptr + offs_n[:, None] * stride_kn + offs_c[None, :] * stride_kc, mask=m2, other=0.0).to(tl.float32)
            s2 = tl.sum(kv * kv, axis=1)
            ku = kv * tl.rsqrt(tl.maximum(s2, 1.0e-12))[:, None]
            acc_k += tl.sum(tl.where(row_k[:, None], yt[:, None] * ku, 0.0), axis=0)
            ysum += tl.sum(tl.where(row_k, yt, 0.0))
        ks2 = tl.sum(tl.where(mc, acc_k * acc_k, 0.0))
        kinv = tl.rsqrt(tl.maximum(ks2, 1.0e-12))
        tl.store(k_tgt_u_ptr + b * C + offs_c, acc_k * kinv, mask=mc)
        km = k_meta_ptr + b * 3
        tl.store(km + 0, kinv)
        tl.store(km + 1, tl.where(ks2 <= 1.0e-12, 1.0, 0.0))
        tl.store(km + 2, tl.where(ysum > 0.05, 1.0, 0.0))
    else:
        pf = pid - B
        b = pf // T_prop
        t = pf - b * T_prop
        frame_act = tl.load(fw_ptr + pf) > 0.0
        acc_fg = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_ng = tl.zeros((BLOCK_C,), dtype=tl.float32)
        fg_sum = 0.0
        ng_sum = 0.0
        qb_ptr = q_prop_ptr + b * stride_qb + t * stride_qt
        yp_ptr = y_prop_ptr + pf * N
        np_ptr = neg_prop_ptr + pf * N
        for start in range(0, N, BLOCK_N):
            offs_n = start + tl.arange(0, BLOCK_N)
            mn = offs_n < N
            yp = tl.load(yp_ptr + offs_n, mask=mn, other=0.0).to(tl.float32)
            np = tl.load(np_ptr + offs_n, mask=mn, other=0.0).to(tl.float32)
            row_q = mn & ((yp > 0.0) | (np > 0.0)) & frame_act
            m2 = row_q[:, None] & mc[None, :]
            qv = tl.load(qb_ptr + offs_n[:, None] * stride_qn + offs_c[None, :] * stride_qc, mask=m2, other=0.0).to(tl.float32)
            s2 = tl.sum(qv * qv, axis=1)
            qu = qv * tl.rsqrt(tl.maximum(s2, 1.0e-12))[:, None]
            acc_fg += tl.sum(tl.where(row_q[:, None], yp[:, None] * qu, 0.0), axis=0)
            acc_ng += tl.sum(tl.where(row_q[:, None], np[:, None] * qu, 0.0), axis=0)
            fg_sum += tl.sum(tl.where(row_q, yp, 0.0))
            ng_sum += tl.sum(tl.where(row_q, np, 0.0))
        fgs2 = tl.sum(tl.where(mc, acc_fg * acc_fg, 0.0))
        fginv = tl.rsqrt(tl.maximum(fgs2, 1.0e-12))
        ngs2 = tl.sum(tl.where(mc, acc_ng * acc_ng, 0.0))
        nginv = tl.rsqrt(tl.maximum(ngs2, 1.0e-12))
        tl.store(q_tgt_u_ptr + pf * C + offs_c, acc_fg * fginv, mask=mc)
        tl.store(q_neg_u_ptr + pf * C + offs_c, acc_ng * nginv, mask=mc)
        qm = q_meta_ptr + pf * 6
        tl.store(qm + 0, fginv)
        tl.store(qm + 1, tl.where(fgs2 <= 1.0e-12, 1.0, 0.0))
        tl.store(qm + 2, nginv)
        tl.store(qm + 3, tl.where(ngs2 <= 1.0e-12, 1.0, 0.0))
        tl.store(qm + 4, tl.where(fg_sum > 0.05, 1.0, 0.0))
        tl.store(qm + 5, tl.where(ng_sum > 0.05, 1.0, 0.0))


@triton.jit
def _q4_proto_reduce_fwd_kernel(
    q_tgt_u_ptr,
    q_neg_u_ptr,
    k_tgt_u_ptr,
    q_meta_ptr,
    k_meta_ptr,
    vf_ptr,
    sw_ptr,
    m_same_ptr,
    m_anc_ptr,
    outer_w_ptr,
    outer_scale,
    g_q_tgt_out_ptr,
    g_q_neg_out_ptr,
    g_k_tgt_out_ptr,
    loss_out_ptr,
    weighted_out_ptr,
    B,
    T_prop,
    C,
    USE_OUTER_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Single-CTA exact prototype-margin loss + pre-Jacobian prototype gradients (`0` atomics!)."""
    offs_c = tl.arange(0, BLOCK_C)
    mc = offs_c < C
    m_same = tl.load(m_same_ptr)
    m_anc = tl.load(m_anc_ptr)
    ext_w = (tl.load(outer_w_ptr) * outer_scale) if USE_OUTER_W else 1.0

    fw_raw = 0.0
    for b in range(0, B):
        sw_b = tl.load(sw_ptr + b)
        for t in range(0, T_prop):
            fw_raw += tl.load(vf_ptr + b * T_prop + t) * sw_b
    fw_sum = tl.maximum(fw_raw, 1.0)
    any_v = tl.where(fw_raw > 0.0, 1.0, 0.0)
    inv_fw = any_v / fw_sum

    loss_num = 0.0
    for b in range(0, B):
        sw_b = tl.load(sw_ptr + b)
        ku = tl.load(k_tgt_u_ptr + b * C + offs_c, mask=mc, other=0.0)
        km = k_meta_ptr + b * 3
        kinv = tl.load(km + 0)
        kclamp = tl.load(km + 1)
        has_anc = tl.load(km + 2)
        dk_u = tl.zeros((BLOCK_C,), dtype=tl.float32)

        for t in range(0, T_prop):
            pf = b * T_prop + t
            fw = tl.load(vf_ptr + pf) * sw_b
            qfg = tl.load(q_tgt_u_ptr + pf * C + offs_c, mask=mc, other=0.0)
            qng = tl.load(q_neg_u_ptr + pf * C + offs_c, mask=mc, other=0.0)
            qm = q_meta_ptr + pf * 6
            fginv = tl.load(qm + 0)
            fgclamp = tl.load(qm + 1)
            nginv = tl.load(qm + 2)
            ngclamp = tl.load(qm + 3)
            has_fg = tl.load(qm + 4)
            has_neg = tl.load(qm + 5)

            cos_same = tl.sum(tl.where(mc, qfg * qng, 0.0))
            cos_anc = tl.sum(tl.where(mc, ku * qng, 0.0))
            r_same = tl.maximum(cos_same - m_same, 0.0)
            r_anc = tl.maximum(cos_anc - m_anc, 0.0)
            m_fg = has_fg * has_neg
            m_ac = has_anc * has_neg
            loss_num += fw * (0.5 * m_fg * r_same * r_same + 0.5 * m_ac * r_anc * r_anc)

            sc = fw * inv_fw * ext_w
            s_same = sc * m_fg * r_same
            s_anc = sc * m_ac * r_anc

            d_qfg_u = s_same * qng
            dot_fg = tl.sum(tl.where(mc, d_qfg_u * qfg, 0.0))
            g_qfg = tl.where(fgclamp > 0.5, d_qfg_u * fginv, (d_qfg_u - dot_fg * qfg) * fginv)
            tl.store(g_q_tgt_out_ptr + pf * C + offs_c, g_qfg, mask=mc)

            d_qng_u = s_same * qfg + s_anc * ku
            dot_ng = tl.sum(tl.where(mc, d_qng_u * qng, 0.0))
            g_qng = tl.where(ngclamp > 0.5, d_qng_u * nginv, (d_qng_u - dot_ng * qng) * nginv)
            tl.store(g_q_neg_out_ptr + pf * C + offs_c, g_qng, mask=mc)

            dk_u += s_anc * qng

        dot_k = tl.sum(tl.where(mc, dk_u * ku, 0.0))
        g_k = tl.where(kclamp > 0.5, dk_u * kinv, (dk_u - dot_k * ku) * kinv)
        tl.store(g_k_tgt_out_ptr + b * C + offs_c, g_k, mask=mc)

    loss = loss_num * inv_fw
    tl.store(loss_out_ptr, loss)
    if USE_OUTER_W:
        tl.store(weighted_out_ptr, ext_w * loss)


@triton.jit
def _q4_proto_bwd_kernel(
    q_prop_ptr,
    k_t0_ptr,
    y_t0_ptr,
    y_prop_ptr,
    neg_prop_ptr,
    g_q_tgt_ptr,
    g_q_neg_ptr,
    g_k_tgt_ptr,
    grad_out_ptr,
    d_q_out_ptr,
    d_k_out_ptr,
    B,
    T_prop,
    N,
    C,
    stride_qb,
    stride_qt,
    stride_qn,
    stride_qc,
    stride_kb,
    stride_kn,
    stride_kc,
    stride_dqb,
    stride_dqt,
    stride_dqn,
    stride_dqc,
    stride_dkb,
    stride_dkn,
    stride_dkc,
    DO_Q_GRAD: tl.constexpr,
    DO_K_GRAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Single-launch zero-atomic backward writing `d_k` (`pid_y < B`) and `d_q` (`pid_y >= B`)."""
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)
    offs_n = pid_x * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_c = tl.arange(0, BLOCK_C)
    mn = offs_n < N
    mc = offs_c < C
    m2 = mn[:, None] & mc[None, :]
    g_out = tl.load(grad_out_ptr)

    if pid_y < B:
        if DO_K_GRAD:
            b = pid_y
            yt = tl.load(y_t0_ptr + b * N + offs_n, mask=mn, other=0.0).to(tl.float32)
            gk = tl.load(g_k_tgt_ptr + b * C + offs_c, mask=mc, other=0.0) * g_out
            gk_nz = tl.sum(tl.where(mc, tl.abs(gk), 0.0)) > 0.0
            row_k = mn & (yt > 0.0) & gk_nz
            m2_k = row_k[:, None] & mc[None, :]
            kv = tl.load(k_t0_ptr + b * stride_kb + offs_n[:, None] * stride_kn + offs_c[None, :] * stride_kc, mask=m2_k, other=0.0).to(tl.float32)
            s2 = tl.sum(kv * kv, axis=1)
            r = tl.rsqrt(tl.maximum(s2, 1.0e-12))
            ku = kv * r[:, None]
            g_ku = yt[:, None] * gk[None, :]
            dot = tl.sum(g_ku * ku, axis=1)
            dk_raw = tl.where((s2 <= 1.0e-12)[:, None], g_ku * r[:, None], (g_ku - dot[:, None] * ku) * r[:, None])
            dk = tl.where(row_k[:, None], dk_raw, 0.0)
            tl.store(
                d_k_out_ptr + b * stride_dkb + offs_n[:, None] * stride_dkn + offs_c[None, :] * stride_dkc,
                dk.to(d_k_out_ptr.dtype.element_ty),
                mask=m2,
            )
    else:
        if DO_Q_GRAD:
            pf = pid_y - B
            b = pf // T_prop
            t = pf - b * T_prop
            yp = tl.load(y_prop_ptr + pf * N + offs_n, mask=mn, other=0.0).to(tl.float32)
            np = tl.load(neg_prop_ptr + pf * N + offs_n, mask=mn, other=0.0).to(tl.float32)
            g_fg = tl.load(g_q_tgt_ptr + pf * C + offs_c, mask=mc, other=0.0) * g_out
            g_ng = tl.load(g_q_neg_ptr + pf * C + offs_c, mask=mc, other=0.0) * g_out
            fg_nz = tl.sum(tl.where(mc, tl.abs(g_fg), 0.0)) > 0.0
            ng_nz = tl.sum(tl.where(mc, tl.abs(g_ng), 0.0)) > 0.0
            row_q = mn & (((yp > 0.0) & fg_nz) | ((np > 0.0) & ng_nz))
            m2_q = row_q[:, None] & mc[None, :]
            qv = tl.load(q_prop_ptr + b * stride_qb + t * stride_qt + offs_n[:, None] * stride_qn + offs_c[None, :] * stride_qc, mask=m2_q, other=0.0).to(tl.float32)
            s2 = tl.sum(qv * qv, axis=1)
            r = tl.rsqrt(tl.maximum(s2, 1.0e-12))
            qu = qv * r[:, None]
            g_qu = yp[:, None] * g_fg[None, :] + np[:, None] * g_ng[None, :]
            dot = tl.sum(g_qu * qu, axis=1)
            dq_raw = tl.where((s2 <= 1.0e-12)[:, None], g_qu * r[:, None], (g_qu - dot[:, None] * qu) * r[:, None])
            dq = tl.where(row_q[:, None], dq_raw, 0.0)
            tl.store(
                d_q_out_ptr + b * stride_dqb + t * stride_dqt + offs_n[:, None] * stride_dqn + offs_c[None, :] * stride_dqc,
                dq.to(d_q_out_ptr.dtype.element_ty),
                mask=m2,
            )


# ---------------------------------------------------------------------------
# Kernel Family 6: Fused Gen 9 `L_flicker_occ + L_occ_brier` (1-CTA Fwd+Bwd!)
# ---------------------------------------------------------------------------
@triton.jit
def _q4_occ_aux_fwd_kernel(
    occ_sub_ptr,
    gv_ptr,
    vf_ptr,
    sw_ptr,
    fl_occ_w_ptr,
    brier_w_ptr,
    losses2_out_ptr,
    weighted_out_ptr,
    d_unit_out_ptr,   # [2, N_frames] fp32: row 0 = d_fl_occ / d_occ, row 1 = d_brier / d_occ
    N_frames,
    T_prop,
    stride_ob,
    stride_ot,
    DO_FL_OCC: tl.constexpr,
    DO_BRIER: tl.constexpr,
    USE_OUTER_W: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_F)
    m = offs < N_frames
    b = offs // T_prop
    t = offs - b * T_prop

    gv = tl.load(gv_ptr + offs, mask=m, other=0.0)
    vf = tl.load(vf_ptr + offs, mask=m, other=0.0)
    sw_v = tl.load(sw_ptr + b, mask=m, other=0.0)
    f_act = m & (vf > 0.0) & (sw_v > 0.0)

    if DO_BRIER:
        o_b = tl.load(occ_sub_ptr + b * stride_ob + t * stride_ot, mask=f_act, other=0.0).to(tl.float32)
        p_b = tl.sigmoid(o_b)
        dp_do_b = p_b * (1.0 - p_b)
        fw = tl.where(f_act, vf * sw_v, 0.0)
        fw_raw = tl.sum(fw)
        fw_sum = tl.maximum(fw_raw, 1.0)
        any_fw = tl.where(fw_raw > 0.0, 1.0, 0.0)
        diff_b = p_b - gv
        loss_b = tl.where(any_fw > 0.0, tl.sum(tl.where(f_act, fw * diff_b * diff_b, 0.0)) / fw_sum, 0.0)
        d_br = tl.where(f_act & (any_fw > 0.0), (2.0 * fw / fw_sum) * diff_b * dp_do_b, 0.0)
    else:
        loss_b = 0.0
        d_br = tl.zeros((BLOCK_F,), dtype=tl.float32)

    if DO_FL_OCC and (T_prop > 1):
        has_prev = m & (t > 0)
        gv_prev = tl.load(gv_ptr + offs - 1, mask=has_prev, other=0.0)
        vf_prev = tl.load(vf_ptr + offs - 1, mask=has_prev, other=0.0)
        act_prev = has_prev & f_act & (vf_prev > 0.0)
        pw_prev = tl.where(act_prev, vf * vf_prev * sw_v, 0.0)
        pw_raw = tl.sum(pw_prev)
        pw_sum = tl.maximum(pw_raw, 1.0)
        any_pw = tl.where(pw_raw > 0.0, 1.0, 0.0)
        same_prev_b = act_prev & (gv == gv_prev)
        o_cur_p = tl.load(occ_sub_ptr + b * stride_ob + t * stride_ot, mask=same_prev_b, other=0.0).to(tl.float32)
        o_prev = tl.load(occ_sub_ptr + b * stride_ob + (t - 1) * stride_ot, mask=same_prev_b, other=0.0).to(tl.float32)
        p_cur_p = tl.sigmoid(o_cur_p)
        dp_prev = tl.where(same_prev_b, p_cur_p - tl.sigmoid(o_prev), 0.0)
        loss_fl = tl.where(any_pw > 0.0, tl.sum(tl.where(same_prev_b, pw_prev * dp_prev * dp_prev, 0.0)) / pw_sum, 0.0)
        d_fl_prev = tl.where(same_prev_b & (any_pw > 0.0), (2.0 * pw_prev / pw_sum) * dp_prev * (p_cur_p * (1.0 - p_cur_p)), 0.0)

        has_next = m & (t < (T_prop - 1))
        gv_next = tl.load(gv_ptr + offs + 1, mask=has_next, other=0.0)
        vf_next = tl.load(vf_ptr + offs + 1, mask=has_next, other=0.0)
        act_next = has_next & f_act & (vf_next > 0.0)
        pw_next = tl.where(act_next, vf * vf_next * sw_v, 0.0)
        same_next_b = act_next & (gv_next == gv)
        o_cur_n = tl.load(occ_sub_ptr + b * stride_ob + t * stride_ot, mask=same_next_b, other=0.0).to(tl.float32)
        o_next = tl.load(occ_sub_ptr + b * stride_ob + (t + 1) * stride_ot, mask=same_next_b, other=0.0).to(tl.float32)
        p_cur_n = tl.sigmoid(o_cur_n)
        dp_next = tl.where(same_next_b, tl.sigmoid(o_next) - p_cur_n, 0.0)
        d_fl_next = tl.where(same_next_b & (any_pw > 0.0), (2.0 * pw_next / pw_sum) * dp_next * (p_cur_n * (1.0 - p_cur_n)), 0.0)
        d_fl = tl.where(f_act, d_fl_prev - d_fl_next, 0.0)
    else:
        loss_fl = 0.0
        d_fl = tl.zeros((BLOCK_F,), dtype=tl.float32)

    tl.store(losses2_out_ptr + 0, loss_fl)
    tl.store(losses2_out_ptr + 1, loss_b)
    tl.store(d_unit_out_ptr + offs, d_fl, mask=m)
    tl.store(d_unit_out_ptr + N_frames + offs, d_br, mask=m)
    if USE_OUTER_W:
        w_fl = tl.load(fl_occ_w_ptr) if DO_FL_OCC else 0.0
        w_br = tl.load(brier_w_ptr) if DO_BRIER else 0.0
        tl.store(weighted_out_ptr, w_fl * loss_fl + w_br * loss_b)


@triton.jit
def _q4_occ_aux_bwd_kernel(
    d_unit_ptr,
    grad_in_ptr,
    fl_occ_w_ptr,
    brier_w_ptr,
    d_occ_out_ptr,
    N_frames,
    T_prop,
    stride_dob,
    stride_dot,
    SCALAR_GRAD: tl.constexpr,
    WRITE_FULL_OCC: tl.constexpr,
    DO_FL_OCC: tl.constexpr,
    DO_BRIER: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_F)
    m = offs < N_frames
    b = offs // T_prop
    t = offs - b * T_prop
    if SCALAR_GRAD:
        g_tot = tl.load(grad_in_ptr)
        g0 = (g_tot * tl.load(fl_occ_w_ptr)) if DO_FL_OCC else 0.0
        g1 = (g_tot * tl.load(brier_w_ptr)) if DO_BRIER else 0.0
    else:
        g0 = tl.load(grad_in_ptr + 0) if DO_FL_OCC else 0.0
        g1 = tl.load(grad_in_ptr + 1) if DO_BRIER else 0.0

    d_fl = tl.load(d_unit_ptr + offs, mask=m, other=0.0) if DO_FL_OCC else 0.0
    d_br = tl.load(d_unit_ptr + N_frames + offs, mask=m, other=0.0) if DO_BRIER else 0.0
    do = g0 * d_fl + g1 * d_br
    if WRITE_FULL_OCC:
        tl.store(d_occ_out_ptr + b * stride_dob + (t + 1) * stride_dot, do.to(d_occ_out_ptr.dtype.element_ty), mask=m)
        m_t0 = m & (t == 0)
        tl.store(d_occ_out_ptr + b * stride_dob, tl.zeros((BLOCK_F,), dtype=tl.float32).to(d_occ_out_ptr.dtype.element_ty), mask=m_t0)
    else:
        tl.store(d_occ_out_ptr + b * stride_dob + t * stride_dot, do.to(d_occ_out_ptr.dtype.element_ty), mask=m)


# ---------------------------------------------------------------------------
# Gen 9 FP32 Loss Helpers & PyTorch Reference Fallbacks
# (100% FP32, Zero `.item()`, `torch.compile(fullgraph=True)` Clean!)
# ---------------------------------------------------------------------------
def _safe_l2_normalize(x: torch.Tensor, dim: int = -1, eps_sq: float = 1.0e-12) -> torch.Tensor:
    """Zero-NaN-grad L2 normalization (safe even when `x == 0` on empty/masked frames!)."""
    return x / torch.sqrt((x * x).sum(dim=dim, keepdim=True).clamp(min=eps_sq))


def compute_distractor_v2_loss(
    mask_logits: torch.Tensor,
    target_masks: torch.Tensor,
    distractor_mask: torch.Tensor,
    *,
    valid_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    margin: float | torch.Tensor = 0.5,
    gamma: float | torch.Tensor = 1.0,
    guard_radius: int = 2,
    min_pixels: float | torch.Tensor = 4.0,
    topk_pixels: int | torch.Tensor = 0,
    topk_blend: float | torch.Tensor = 0.5,
    slice_prop: bool = True,
) -> torch.Tensor:
    """Gen 9 FP32 reference for `L_dist` v2: `(1 - blend) * mean_all + blend * mean_topK` on clean sibling pixels."""
    with torch.amp.autocast(device_type=mask_logits.device.type, enabled=False):
        z = mask_logits.float()
        y = target_masks.float()
        s = distractor_mask.float()
        if z.ndim == 4:
            z = z.unsqueeze(2)
        if y.ndim == 4:
            y = y.unsqueeze(2)
        if s.ndim == 4:
            s = s.unsqueeze(2)

        bsz, t_full, _, h, w = z.shape
        zero = z.reshape(-1)[:0].sum()
        if slice_prop:
            if t_full <= 1:
                return zero
            z = z[:, 1:].contiguous()
            y = y[:, 1:].contiguous()
            s = s[:, 1:].contiguous()
        t_sub = int(z.shape[1])
        if t_sub == 0:
            return zero

        dev = z.device
        if y.shape[-2:] != (h, w):
            y = F.interpolate(y.reshape(bsz * t_sub, 1, y.shape[-2], y.shape[-1]), size=(h, w), mode="nearest").reshape(bsz, t_sub, 1, h, w)
        if s.shape[-2:] != (h, w):
            s = F.interpolate(s.reshape(bsz * t_sub, 1, s.shape[-2], s.shape[-1]), size=(h, w), mode="nearest").reshape(bsz, t_sub, 1, h, w)

        if valid_frame_mask is None:
            vf = torch.ones((bsz, t_sub), dtype=torch.float32, device=dev)
        else:
            vf_in = valid_frame_mask.to(device=dev, dtype=torch.float32)
            vf_raw = vf_in[:, 1:] if (slice_prop and vf_in.shape[1] == t_full) else vf_in[:, :t_sub]
            vf = torch.where(torch.isfinite(vf_raw), vf_raw.clamp(0.0, 1.0), torch.zeros_like(vf_raw))

        if sample_weights is None:
            sw = torch.ones((bsz,), dtype=torch.float32, device=dev)
        else:
            sw_raw = sample_weights.to(device=dev, dtype=torch.float32)
            sw = torch.where(torch.isfinite(sw_raw) & (sw_raw > 0.0), sw_raw, torch.zeros_like(sw_raw))

        with torch.no_grad():
            frame_act = (vf > 0.0) & (sw.view(bsz, 1) > 0.0)
            if ignore_pixel_mask is not None:
                ign = ignore_pixel_mask.to(device=dev, dtype=torch.float32)
                if ign.ndim == 4:
                    ign = ign.unsqueeze(2)
                ign = torch.where(torch.isfinite(ign), ign.clamp(0.0, 1.0), torch.ones_like(ign))
                if slice_prop and ign.shape[1] == t_full:
                    ign = ign[:, 1:]
                elif ign.shape[1] > t_sub:
                    ign = ign[:, :t_sub]
                if ign.shape[-2:] != (h, w):
                    ign = F.interpolate(ign.reshape(bsz * t_sub, 1, ign.shape[-2], ign.shape[-1]), size=(h, w), mode="nearest").reshape(bsz, t_sub, 1, h, w)
                v_pix: torch.Tensor | None = 1.0 - ign
                pix_valid = frame_act.view(bsz, t_sub, 1, 1, 1) & (ign < 1.0)
                has_vp = (v_pix.sum(dim=(2, 3, 4)) > 0.0).float() * vf
            else:
                v_pix = None
                pix_valid = frame_act.view(bsz, t_sub, 1, 1, 1)
                has_vp = vf

            y_act = torch.where(pix_valid, y, torch.zeros_like(y))
            s_act = torch.where(pix_valid, s, torch.zeros_like(s))
            r = max(0, int(guard_radius))
            if r > 0:
                y_guard = F.max_pool2d(
                    (y_act > 0.5).float().reshape(bsz * t_sub, 1, h, w),
                    kernel_size=2 * r + 1,
                    stride=1,
                    padding=r,
                ).reshape(bsz, t_sub, 1, h, w)
            else:
                y_guard = (y_act > 0.5).float()

            d_clean = (s_act > 0.5).float() * (1.0 - y_guard)
            if v_pix is not None:
                d_clean = d_clean * v_pix

            d_area = d_clean.sum(dim=(2, 3, 4))
            min_px = float(min_pixels.item()) if isinstance(min_pixels, torch.Tensor) else float(min_pixels)
            min_px = max(1.0, min_px)
            has_d = (d_area >= min_px).float()
            fw = has_vp * sw.view(bsz, 1)
            fw_d_act = (fw * has_d) > 0.0
            pix_dist_act = (d_clean > 0.0) & fw_d_act.view(bsz, t_sub, 1, 1, 1)

        z_safe = torch.where(pix_dist_act, z, torch.zeros_like(z))
        g_val = float(gamma.item()) if isinstance(gamma, torch.Tensor) else float(gamma)
        p_g = torch.exp(-g_val * F.softplus(-z_safe)) if g_val > 0.0 else torch.ones_like(z_safe)
        ell_pix = p_g * F.softplus(z_safe + margin)
        frame_all = torch.where(pix_dist_act, d_clean * ell_pix, torch.zeros_like(ell_pix)).sum(dim=(2, 3, 4)) / d_area.clamp(min=min_px)

        k_cfg = int(topk_pixels.item()) if isinstance(topk_pixels, torch.Tensor) else int(topk_pixels)
        blend = float(topk_blend.item()) if isinstance(topk_blend, torch.Tensor) else float(topk_blend)
        blend = max(0.0, min(1.0, blend))

        if k_cfg > 0 and blend > 0.0:
            n_fr = bsz * t_sub
            hw = h * w
            k_eff = min(k_cfg, hw)
            d_ok = d_clean.reshape(n_fr, hw) > 0.5
            n_d = d_ok.sum(dim=-1)
            masked_ell = ell_pix.reshape(n_fr, hw).masked_fill(~d_ok, -1.0)
            top_vals = torch.topk(masked_ell, k=k_eff, dim=-1, largest=True, sorted=False).values
            top_sum = top_vals.clamp(min=0.0).sum(dim=-1)
            use_tk = n_d > k_eff
            frame_tk = torch.where(
                use_tk,
                top_sum / float(max(1, k_eff)),
                frame_all.reshape(n_fr),
            ).reshape(bsz, t_sub)
            frame_dist = (1.0 - blend) * frame_all + blend * frame_tk
        else:
            frame_dist = frame_all

        w_raw = fw.sum()
        w_tot = w_raw.clamp(min=1.0)
        any_v = (w_raw > 0.0).float()
        num = torch.where(fw_d_act, frame_dist * has_d * fw, torch.zeros_like(frame_dist)).sum()
        return torch.where(any_v > 0.0, num / w_tot, zero)


def compute_proto_margin_loss(
    corr_aux_dict: dict[str, Any] | Sequence[Any] | None,
    target_masks: torch.Tensor,
    *,
    distractor_mask: torch.Tensor | None = None,
    valid_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    margin_same: float | torch.Tensor = 0.25,
    margin_anc: float | torch.Tensor = 0.20,
    downsample_fn: Any | None = None,
) -> torch.Tensor:
    """Gen 9 FP32 `L_proto`: `s=16` (`32x32`) target-vs-BG/hard-sibling prototype-margin contrastive loss.

    Operates on `corr_aux_dict` entries exposing `(q, k)` (`(B, T, N, C)` or `(B, T, Hp, Wp, C)` and
    `k` `(B, [1|T,] N, C)` or `(B, [1|T,] Hp, Wp, C)`):
      - Same-frame FG vs negative (hard sibling if present, else clean BG) margin `margin_same` (`0.25`)
      - `t=0` anchor FG vs frame negative (hard sibling if present, else clean BG) margin `margin_anc` (`0.20`)
    100% FP32, zero `.item()`, zero NaN grad on empty frames, `torch.compile(fullgraph=True)` clean,
    normalized by `max(sum(vf_prop * sw), 1.0)`.
    """
    with torch.amp.autocast(device_type=target_masks.device.type, enabled=False):
        targets = target_masks.unsqueeze(2) if target_masks.ndim == 4 else target_masks
        bsz, t_len, _, h, w = targets.shape
        dev = targets.device
        zero = torch.zeros((), dtype=torch.float32, device=dev)
        if not corr_aux_dict or t_len <= 1:
            return zero

        stages: list[dict[str, Any]] = []
        if isinstance(corr_aux_dict, dict):
            if ("q" in corr_aux_dict) or ("k" in corr_aux_dict):
                stages.append(corr_aux_dict)
            else:
                for val in corr_aux_dict.values():
                    if isinstance(val, dict) and (val.get("q") is not None) and (val.get("k") is not None):
                        stages.append(val)
        elif isinstance(corr_aux_dict, (list, tuple)):
            for val in corr_aux_dict:
                if isinstance(val, dict) and (val.get("q") is not None) and (val.get("k") is not None):
                    stages.append(val)

        valid_stages = [st for st in stages if (st.get("q") is not None) and (st.get("k") is not None)]
        if not valid_stages:
            return zero

        t_prop = t_len - 1
        if valid_frame_mask is None:
            vf_prop = torch.ones((bsz, t_prop), dtype=torch.float32, device=dev)
        else:
            vf_f = valid_frame_mask.to(device=dev, dtype=torch.float32)
            vf_prop = vf_f[:, 1:] if vf_f.shape[1] == t_len else vf_f[:, :t_prop]

        sw = (
            torch.ones((bsz,), dtype=torch.float32, device=dev)
            if sample_weights is None
            else sample_weights.to(device=dev, dtype=torch.float32)
        )
        fw = vf_prop * sw.view(bsz, 1)
        fw_raw = fw.sum()
        fw_sum = fw_raw.clamp(min=1.0)
        any_v = (fw_raw > 0.0).float()

        ign_5d: torch.Tensor | None = None
        if ignore_pixel_mask is not None:
            ign_5d = ignore_pixel_mask.unsqueeze(2) if ignore_pixel_mask.ndim == 4 else ignore_pixel_mask
            ign_5d = ign_5d.to(device=dev, dtype=torch.float32)
            ign_5d = torch.where(torch.isfinite(ign_5d), ign_5d.clamp(0.0, 1.0), torch.ones_like(ign_5d))
            if ign_5d.shape[-2:] != (h, w):
                ign_5d = F.interpolate(
                    ign_5d.reshape(bsz * t_len, 1, ign_5d.shape[-2], ign_5d.shape[-1]),
                    size=(h, w),
                    mode="nearest",
                ).reshape(bsz, t_len, 1, h, w)

        dist_5d: torch.Tensor | None = None
        if distractor_mask is not None:
            dist_5d = distractor_mask.unsqueeze(2) if distractor_mask.ndim == 4 else distractor_mask
            if dist_5d.shape[-2:] != (h, w):
                dist_5d = F.interpolate(
                    dist_5d.float().reshape(bsz * t_len, 1, dist_5d.shape[-2], dist_5d.shape[-1]),
                    size=(h, w),
                    mode="nearest",
                ).reshape(bsz, t_len, 1, h, w)

        mask_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        empty_f = torch.zeros((1,), dtype=torch.float32, device=dev)

        def _get_masks_s16(hp: int, wp: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            key = (hp, wp)
            cached = mask_cache.get(key)
            if cached is not None:
                return cached
            with torch.no_grad():
                n_tok = hp * wp
                cell_area = float(max(1, h * w)) / float(max(1, n_tok))
                has_ign_local = ign_5d is not None
                t_clean = (
                    torch.where(ign_5d < 1.0, targets.float(), torch.zeros_like(targets, dtype=torch.float32))
                    if has_ign_local and ign_5d is not None
                    else targets
                )
                if downsample_fn is not None:
                    y_area_5d, ign_s16_5d = downsample_fn(
                        t_clean, ign_5d if has_ign_local else empty_f, has_ign_local, hp, wp
                    )
                    y_area = y_area_5d.reshape(bsz * t_len, 1, hp, wp)
                    v_s16 = (1.0 - ign_s16_5d.clamp(0.0, 1.0)).reshape(bsz * t_len, 1, hp, wp) if has_ign_local else None
                else:
                    t_2d = t_clean.float().reshape(bsz * t_len, 1, h, w)
                    y_area = F.interpolate(t_2d, size=(hp, wp), mode="area")
                    if has_ign_local:
                        assert ign_5d is not None
                        i_2d = ign_5d.float().clamp(0.0, 1.0).reshape(bsz * t_len, 1, h, w)
                        if h >= hp and w >= wp and h % hp == 0 and w % wp == 0:
                            i_low = F.max_pool2d(i_2d, kernel_size=(h // hp, w // wp), stride=(h // hp, w // wp))
                        else:
                            i_low = F.adaptive_max_pool2d(i_2d, output_size=(hp, wp))
                        v_s16 = 1.0 - i_low.clamp(0.0, 1.0)
                    else:
                        v_s16 = None

                if v_s16 is not None:
                    y_area = torch.where(v_s16 > 0.0, y_area, torch.zeros_like(y_area))
                # Tiny-object (<64 px) rescue without extra full-res reads: area > 0.5/cell_area iff any pixel > 0.5!
                y_full_sum = y_area.sum(dim=(-2, -1), keepdim=True) * cell_area
                y_any_cell = (y_area > (0.5 / max(1.0, cell_area))).float()
                y_s16_4d = torch.where(
                    y_area.sum(dim=(-2, -1), keepdim=True) >= 0.25,
                    y_area,
                    torch.where(y_full_sum >= 4.0, torch.maximum(y_area, y_any_cell), y_area),
                )
                if v_s16 is not None:
                    y_s16_4d = torch.where(v_s16 > 0.0, y_s16_4d * v_s16, torch.zeros_like(y_s16_4d))

                # 1-cell dilated BG guard at s=16 (falls back to strict y <= 0.05 if frame nearly full FG)
                y_dil1 = F.max_pool2d((y_s16_4d > 0.05).float(), kernel_size=3, stride=1, padding=1)
                bg_guard = 1.0 - y_dil1
                bg_strict = (y_s16_4d <= 0.05).float()
                if v_s16 is not None:
                    bg_guard = bg_guard * v_s16
                    bg_strict = bg_strict * v_s16
                bg_4d = torch.where(bg_guard.sum(dim=(-2, -1), keepdim=True) > 0.5, bg_guard, bg_strict)

                y_s16 = y_s16_4d.reshape(bsz, t_len, n_tok)
                y_t0 = y_s16[:, 0]      # (B, N)
                y_prop = y_s16[:, 1:]   # (B, T-1, N)
                bg_prop = bg_4d.reshape(bsz, t_len, n_tok)[:, 1:]

                if dist_5d is not None:
                    d_src_clean = (
                        torch.where(ign_5d < 1.0, dist_5d.float(), torch.zeros_like(dist_5d, dtype=torch.float32))
                        if has_ign_local and ign_5d is not None
                        else (dist_5d.view(torch.uint8) if dist_5d.dtype is torch.bool else dist_5d)
                    )
                    if downsample_fn is not None:
                        d_area_5d, _ = downsample_fn(d_src_clean, empty_f, False, hp, wp)
                        d_area = d_area_5d.reshape(bsz * t_len, 1, hp, wp)
                    else:
                        d_area = F.interpolate(d_src_clean.float().reshape(bsz * t_len, 1, h, w), size=(hp, wp), mode="area")
                    if v_s16 is not None:
                        d_area = torch.where(v_s16 > 0.0, d_area, torch.zeros_like(d_area))
                    d_full_sum = d_area.sum(dim=(-2, -1), keepdim=True) * cell_area
                    d_any_cell = (d_area > (0.5 / max(1.0, cell_area))).float()
                    d_s16_4d = torch.where(
                        d_area.sum(dim=(-2, -1), keepdim=True) >= 0.25,
                        d_area,
                        torch.where(d_full_sum >= 4.0, torch.maximum(d_area, d_any_cell), d_area),
                    )
                    d_s16_4d = d_s16_4d * (y_s16_4d < 0.25).float()
                    if v_s16 is not None:
                        d_s16_4d = torch.where(v_s16 > 0.0, d_s16_4d * v_s16, torch.zeros_like(d_s16_4d))
                    d_prop = d_s16_4d.reshape(bsz, t_len, n_tok)[:, 1:]
                    has_sib = d_prop.sum(dim=-1, keepdim=True) > 0.05
                    neg_prop = torch.where(has_sib, d_prop, bg_prop)
                else:
                    neg_prop = bg_prop

                res = (y_t0, y_prop, neg_prop)
                mask_cache[key] = res
                return res

        stage_losses: list[torch.Tensor] = []
        for st in valid_stages:
            q_raw = st["q"]
            k_raw = st["k"]
            hw_hint = st.get("hw")

            q_f = q_raw.float()
            k_f = k_raw.float()
            hp = wp = 0
            if hw_hint is not None:
                hp, wp = int(hw_hint[0]), int(hw_hint[1])

            if q_f.ndim == 5:
                if hp == 0:
                    hp, wp = int(q_f.shape[2]), int(q_f.shape[3])
                q_f = q_f.reshape(q_f.shape[0], q_f.shape[1], int(q_f.shape[2]) * int(q_f.shape[3]), int(q_f.shape[4]))
            elif q_f.ndim != 4:
                continue

            if q_f.shape[1] == t_len:
                q_prop = q_f[:, 1:]
            elif q_f.shape[1] == t_prop:
                q_prop = q_f
            else:
                continue

            n_tok = int(q_prop.shape[2])
            if hp == 0:
                side = int(round(math.sqrt(n_tok)))
                if side * side != n_tok:
                    continue
                hp, wp = side, side

            if k_f.ndim == 5:
                k_t0 = k_f[:, 0].reshape(bsz, int(k_f.shape[2]) * int(k_f.shape[3]), int(k_f.shape[4]))
            elif k_f.ndim == 4:
                if k_f.shape[1] in (1, t_len) and k_f.shape[2] == n_tok:
                    k_t0 = k_f[:, 0]
                elif int(k_f.shape[1]) * int(k_f.shape[2]) == n_tok:
                    k_t0 = k_f.reshape(bsz, n_tok, int(k_f.shape[3]))
                else:
                    continue
            elif k_f.ndim == 3:
                k_t0 = k_f
            else:
                continue

            y_t0, y_prop, neg_prop = _get_masks_s16(hp, wp)
            frame_act = fw > 0.0
            batch_act = frame_act.any(dim=1)
            q_tok_act = frame_act.unsqueeze(-1) & ((y_prop > 0.0) | (neg_prop > 0.0))
            k_tok_act = batch_act.unsqueeze(-1) & (y_t0 > 0.0)
            q_safe = torch.where(q_tok_act.unsqueeze(-1), q_prop, torch.zeros_like(q_prop))
            k_safe = torch.where(k_tok_act.unsqueeze(-1), k_t0, torch.zeros_like(k_t0))

            q_u = _safe_l2_normalize(q_safe, dim=-1)
            k_u = _safe_l2_normalize(k_safe, dim=-1)

            y_t0_m = torch.where(batch_act.unsqueeze(-1), y_t0, torch.zeros_like(y_t0))
            y_prop_m = torch.where(frame_act.unsqueeze(-1), y_prop, torch.zeros_like(y_prop))
            neg_prop_m = torch.where(frame_act.unsqueeze(-1), neg_prop, torch.zeros_like(neg_prop))

            k_tgt_sum = torch.einsum("bn,bnc->bc", y_t0_m, k_u)
            q_tgt_sum = torch.einsum("btn,btnc->btc", y_prop_m, q_u)
            q_neg_sum = torch.einsum("btn,btnc->btc", neg_prop_m, q_u)

            k_tgt = _safe_l2_normalize(k_tgt_sum, dim=-1)    # (B, C)
            q_tgt = _safe_l2_normalize(q_tgt_sum, dim=-1)    # (B, T-1, C)
            q_neg = _safe_l2_normalize(q_neg_sum, dim=-1)    # (B, T-1, C)

            has_anc = (y_t0_m.sum(dim=-1) > 0.05).float().unsqueeze(1)  # (B, 1)
            has_fg = (y_prop_m.sum(dim=-1) > 0.05).float()              # (B, T-1)
            has_neg = (neg_prop_m.sum(dim=-1) > 0.05).float()           # (B, T-1)

            cos_same = (q_tgt * q_neg).sum(dim=-1)                    # (B, T-1)
            cos_anc = (k_tgt.unsqueeze(1) * q_neg).sum(dim=-1)        # (B, T-1)

            l_same = F.relu(cos_same - margin_same).square()
            l_anc = F.relu(cos_anc - margin_anc).square()

            frame_proto = 0.5 * (has_fg * has_neg) * l_same + 0.5 * (has_anc * has_neg) * l_anc
            stage_losses.append(torch.where(any_v > 0.0, torch.where(frame_act, frame_proto * fw, torch.zeros_like(frame_proto)).sum() / fw_sum, zero))

        if not stage_losses:
            return zero
        return sum(stage_losses) / float(len(stage_losses))


def compute_flicker_loss(
    mask_logits: torch.Tensor,
    target_masks: torch.Tensor,
    *,
    occ_logits: torch.Tensor | None = None,
    gt_vis_prop: torch.Tensor | None = None,
    valid_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    guard_radius: int = _FLICKER_GUARD_RADIUS,
    eps: float = _FLICKER_EPS,
    slice_prop: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gen 9 FP32 reference `(loss_flicker_mask, loss_flicker_occ)`:
      - Mask: GT-gated static-support Charbonnier (`eps=1e-3`, `2 px` dilated `B_move` guard -> 0 grad on moving edges!)
      - Occ: GT-gated visibility-agreement squared probability consistency `1[gv_t == gv_{t-1}] * (p_t - p_{t-1})^2`
    """
    with torch.amp.autocast(device_type=mask_logits.device.type, enabled=False):
        z = mask_logits.float()
        y = target_masks.float()
        if z.ndim == 4:
            z = z.unsqueeze(2)
        if y.ndim == 4:
            y = y.unsqueeze(2)
        bsz, t_full, _, h, w = z.shape
        dev = z.device
        zero = z.reshape(-1)[:0].sum()

        if slice_prop:
            if t_full <= 2:
                return zero, zero
            z = z[:, 1:].contiguous()
            y = y[:, 1:].contiguous()
        t_prop = int(z.shape[1])
        if t_prop <= 1:
            return zero, zero

        p_sub = t_prop - 1
        if valid_frame_mask is None:
            vf = torch.ones((bsz, t_prop), dtype=torch.float32, device=dev)
        else:
            vf_in = valid_frame_mask.to(device=dev, dtype=torch.float32)
            vf_raw = vf_in[:, 1:] if (slice_prop and vf_in.shape[1] == t_full) else vf_in[:, :t_prop]
            vf = torch.where(torch.isfinite(vf_raw), vf_raw.clamp(0.0, 1.0), torch.zeros_like(vf_raw))

        if sample_weights is None:
            sw = torch.ones((bsz,), dtype=torch.float32, device=dev)
        else:
            sw_raw = sample_weights.to(device=dev, dtype=torch.float32)
            sw = torch.where(torch.isfinite(sw_raw) & (sw_raw > 0.0), sw_raw, torch.zeros_like(sw_raw))

        with torch.no_grad():
            pair_act = (vf[:, 1:] > 0.0) & (vf[:, :-1] > 0.0) & (sw.view(bsz, 1) > 0.0)
            if ignore_pixel_mask is not None:
                ign = ignore_pixel_mask.to(device=dev, dtype=torch.float32)
                if ign.ndim == 4:
                    ign = ign.unsqueeze(2)
                ign = torch.where(torch.isfinite(ign), ign.clamp(0.0, 1.0), torch.ones_like(ign))
                if slice_prop and ign.shape[1] == t_full:
                    ign = ign[:, 1:]
                elif ign.shape[1] > t_prop:
                    ign = ign[:, :t_prop]
                if ign.shape[-2:] != (h, w):
                    ign = F.interpolate(
                        ign.reshape(bsz * t_prop, 1, ign.shape[-2], ign.shape[-1]),
                        size=(h, w),
                        mode="nearest",
                    ).reshape(bsz, t_prop, 1, h, w)
                v_pix: torch.Tensor | None = 1.0 - ign
                diff_valid = pair_act.view(bsz, p_sub, 1, 1, 1) & (ign[:, :-1] < 1.0) & (ign[:, 1:] < 1.0)
            else:
                v_pix = None
                diff_valid = pair_act.view(bsz, p_sub, 1, 1, 1)
            y0_s = torch.where(diff_valid, y[:, :-1], torch.zeros_like(y[:, :-1]))
            y1_s = torch.where(diff_valid, y[:, 1:], torch.zeros_like(y[:, 1:]))
            diff_gt = torch.where(diff_valid, (torch.abs(y1_s - y0_s) > 0.5).float(), torch.zeros_like(y0_s))
            r = max(0, int(guard_radius))
            if r > 0:
                b_move = F.max_pool2d(
                    diff_gt.reshape(bsz * p_sub, 1, h, w),
                    kernel_size=2 * r + 1,
                    stride=1,
                    padding=r,
                ).reshape(bsz, p_sub, 1, h, w)
            else:
                b_move = diff_gt
            m_static = (1.0 - b_move).clamp(0.0, 1.0)
            if v_pix is not None:
                m_static = m_static * v_pix[:, 1:] * v_pix[:, :-1]
            m_static = torch.where(pair_act.view(bsz, p_sub, 1, 1, 1), m_static, torch.zeros_like(m_static))
            m_sum = m_static.sum(dim=(2, 3, 4))
            has_static = (m_sum > 0.0).float()
            pix_pair_act = (m_static > 0.0) & pair_act.view(bsz, p_sub, 1, 1, 1)

        z0_safe = torch.where(pix_pair_act, z[:, :-1], torch.zeros_like(z[:, :-1]))
        z1_safe = torch.where(pix_pair_act, z[:, 1:], torch.zeros_like(z[:, 1:]))
        dp = torch.sigmoid(z1_safe) - torch.sigmoid(z0_safe)
        charb = torch.where(pix_pair_act, torch.sqrt(dp * dp + float(eps) * float(eps)) - float(eps), torch.zeros_like(dp))
        pair_loss = torch.where(pix_pair_act, m_static * charb, torch.zeros_like(charb)).sum(dim=(2, 3, 4)) / m_sum.clamp(min=1.0)
        pw = vf[:, 1:] * vf[:, :-1] * has_static * sw.view(bsz, 1)
        pw_raw = pw.sum()
        loss_mask = torch.where(
            pw_raw > 0.0,
            torch.where(pw > 0.0, pair_loss * pw, torch.zeros_like(pair_loss)).sum() / pw_raw.clamp(min=1.0),
            zero,
        )

        if occ_logits is not None:
            o_f = occ_logits.float()
            if o_f.ndim == 3:
                o_f = o_f[:, :, 0]
            occ_sub = o_f[:, 1:] if (slice_prop and o_f.shape[1] == t_full) else o_f[:, :t_prop]
            if gt_vis_prop is None:
                y_vis = torch.where((vf > 0.0).view(bsz, t_prop, 1, 1, 1), y, torch.zeros_like(y))
                if ignore_pixel_mask is not None:
                    gv = torch.where(v_pix > 0.0, y_vis * v_pix, torch.zeros_like(y_vis)).sum(dim=(2, 3, 4)) > 0.5
                else:
                    gv = y_vis.sum(dim=(2, 3, 4)) > 0.5
                gv_f = gv.float()
            else:
                gv_f = gt_vis_prop.to(device=dev, dtype=torch.float32)
                if slice_prop and gv_f.shape[1] == t_full:
                    gv_f = gv_f[:, 1:]
            pw_o = vf[:, 1:] * vf[:, :-1] * sw.view(bsz, 1)
            pw_o_same = (pw_o > 0.0) & (gv_f[:, 1:] == gv_f[:, :-1])
            o0_safe = torch.where(pw_o_same, occ_sub[:, :-1], torch.zeros_like(occ_sub[:, :-1]))
            o1_safe = torch.where(pw_o_same, occ_sub[:, 1:], torch.zeros_like(occ_sub[:, 1:]))
            dp_o = torch.where(pw_o_same, torch.sigmoid(o1_safe) - torch.sigmoid(o0_safe), torch.zeros_like(pw_o))
            pw_o_raw = pw_o.sum()
            loss_occ = torch.where(
                pw_o_raw > 0.0,
                torch.where(pw_o_same, pw_o * dp_o.square(), torch.zeros_like(dp_o)).sum() / pw_o_raw.clamp(min=1.0),
                zero,
            )
        else:
            loss_occ = zero

        return loss_mask, loss_occ


def compute_occ_brier_loss(
    occ_sub: torch.Tensor,
    gt_vis_prop: torch.Tensor,
    valid_frame_mask: torch.Tensor,
    sample_weights: torch.Tensor,
) -> torch.Tensor:
    """Gen 9 calibrated FP32 Brier score `(sigma(occ_sub) - gt_vis_prop)^2` weighted by valid frames."""
    with torch.amp.autocast(device_type=occ_sub.device.type, enabled=False):
        vf_raw = valid_frame_mask.float()
        vf = torch.where(torch.isfinite(vf_raw), vf_raw.clamp(0.0, 1.0), torch.zeros_like(vf_raw))
        sw_raw = sample_weights.float()
        sw = torch.where(torch.isfinite(sw_raw) & (sw_raw > 0.0), sw_raw, torch.zeros_like(sw_raw))
        fw = vf * sw.view(occ_sub.shape[0], 1)
        f_act = fw > 0.0
        o_safe = torch.where(f_act, occ_sub.float(), torch.zeros_like(occ_sub, dtype=torch.float32))
        p_occ = torch.sigmoid(o_safe)
        brier = (p_occ - gt_vis_prop.float()).square()
        fw_raw = fw.sum()
        zero = occ_sub.reshape(-1)[:0].sum().float()
        return torch.where(
            fw_raw > 0.0,
            torch.where(f_act, brier * fw, torch.zeros_like(brier)).sum() / fw_raw.clamp(min=1.0),
            zero,
        )


def _ref_flicker_mask_fwd(
    logits_prop: torch.Tensor,
    targets_prop: torch.Tensor,
    ign_prop: torch.Tensor,
    has_ign: bool,
    vf_prop: torch.Tensor,
    sw: torch.Tensor,
    guard_radius: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, t_prop, _, h, w = logits_prop.shape
    dev = logits_prop.device
    p_sub = max(0, t_prop - 1)
    n_pairs = bsz * p_sub
    if n_pairs == 0:
        z0 = torch.zeros((), dtype=torch.float32, device=dev)
        return (
            z0,
            torch.zeros((1,), dtype=torch.uint8, device=dev),
            torch.zeros((1,), dtype=torch.float32, device=dev),
            z0.clone(),
        )
    z = logits_prop.detach().float()
    y = targets_prop.detach().float()
    vf_raw = vf_prop.detach().float()
    vf = torch.where(torch.isfinite(vf_raw), vf_raw.clamp(0.0, 1.0), torch.zeros_like(vf_raw))
    sw_raw = sw.detach().float()
    sw_s = torch.where(torch.isfinite(sw_raw) & (sw_raw > 0.0), sw_raw, torch.zeros_like(sw_raw))
    pair_act = (vf[:, 1:] > 0.0) & (vf[:, :-1] > 0.0) & (sw_s.view(bsz, 1) > 0.0)
    if has_ign:
        ign_raw = ign_prop.detach().float()
        ign_c = torch.where(torch.isfinite(ign_raw), ign_raw.clamp(0.0, 1.0), torch.ones_like(ign_raw))
        v_pix: torch.Tensor | None = 1.0 - ign_c
        diff_valid = pair_act.view(bsz, p_sub, 1, 1, 1) & (ign_c[:, :-1] < 1.0) & (ign_c[:, 1:] < 1.0)
    else:
        v_pix = None
        diff_valid = pair_act.view(bsz, p_sub, 1, 1, 1)
    y0_s = torch.where(diff_valid, y[:, :-1], torch.zeros_like(y[:, :-1]))
    y1_s = torch.where(diff_valid, y[:, 1:], torch.zeros_like(y[:, 1:]))
    diff_gt = torch.where(diff_valid, (torch.abs(y1_s - y0_s) > 0.5).float(), torch.zeros_like(y0_s))
    r = max(0, int(guard_radius))
    if r > 0:
        b_move = F.max_pool2d(
            diff_gt.reshape(n_pairs, 1, h, w), kernel_size=2 * r + 1, stride=1, padding=r
        ).reshape(bsz, p_sub, 1, h, w)
    else:
        b_move = diff_gt
    bmove_u8 = (b_move > 0.5).reshape(n_pairs, h, w).to(torch.uint8).contiguous()
    m_static = (b_move <= 0.5).float()
    if v_pix is not None:
        m_static = m_static * v_pix[:, 1:] * v_pix[:, :-1]
    m_static = torch.where(pair_act.view(bsz, p_sub, 1, 1, 1), m_static, torch.zeros_like(m_static))
    m_sum = m_static.sum(dim=(2, 3, 4))
    has_s = (m_sum > 0.0).float()
    pix_pair_act = (m_static > 0.0) & pair_act.view(bsz, p_sub, 1, 1, 1)
    z0_s = torch.where(pix_pair_act, z[:, :-1], torch.zeros_like(z[:, :-1]))
    z1_s = torch.where(pix_pair_act, z[:, 1:], torch.zeros_like(z[:, 1:]))
    dp = torch.sigmoid(z1_s) - torch.sigmoid(z0_s)
    charb = torch.where(pix_pair_act, torch.sqrt(dp * dp + _FLICKER_EPS * _FLICKER_EPS) - _FLICKER_EPS, torch.zeros_like(dp))
    pair_loss = torch.where(pix_pair_act, m_static * charb, torch.zeros_like(charb)).sum(dim=(2, 3, 4)) / m_sum.clamp(min=1.0)
    pw = vf[:, 1:] * vf[:, :-1] * has_s * sw_s.view(bsz, 1)
    pw_raw = pw.sum()
    pw_sum = pw_raw.clamp(min=1.0)
    any_pw = (pw_raw > 0.0).float()
    loss = torch.where(
        any_pw > 0.0,
        torch.where(pw > 0.0, pair_loss * pw, torch.zeros_like(pair_loss)).sum() / pw_sum,
        torch.zeros((), dtype=torch.float32, device=dev),
    ).clone(memory_format=torch.contiguous_format)
    pair_coeffs = torch.where(
        (pw > 0.0) & (any_pw > 0.0),
        (pw / pw_sum) / m_sum.clamp(min=1.0),
        torch.zeros_like(pw),
    ).reshape(n_pairs).contiguous()
    return loss, bmove_u8, pair_coeffs, pw_raw.detach().reshape(()).clone(memory_format=torch.contiguous_format)


def _ref_flicker_mask_bwd(
    grad_loss: torch.Tensor,
    logits_prop: torch.Tensor,
    bmove_u8: torch.Tensor,
    ign_prop: torch.Tensor,
    has_ign: bool,
    pair_coeffs: torch.Tensor,
) -> torch.Tensor:
    bsz, t_prop, _, h, w = logits_prop.shape
    dev = logits_prop.device
    p_sub = max(0, t_prop - 1)
    if bsz * p_sub == 0:
        return torch.zeros(logits_prop.shape, dtype=logits_prop.dtype, device=dev)
    g = grad_loss.detach().float()
    z = logits_prop.detach().float()
    m_static = (bmove_u8.reshape(bsz, p_sub, 1, h, w) == 0).float()
    if has_ign:
        ign_raw = ign_prop.detach().float()
        ign_c = torch.where(torch.isfinite(ign_raw), ign_raw.clamp(0.0, 1.0), torch.ones_like(ign_raw))
        v_pix = 1.0 - ign_c
        m_static = m_static * v_pix[:, 1:] * v_pix[:, :-1]
    pc_5d = pair_coeffs.detach().float().reshape(bsz, p_sub, 1, 1, 1) * g
    pair_live = (pc_5d != 0.0) & (m_static > 0.0)
    z0_s = torch.where(pair_live, z[:, :-1], torch.zeros_like(z[:, :-1]))
    z1_s = torch.where(pair_live, z[:, 1:], torch.zeros_like(z[:, 1:]))
    p0 = torch.sigmoid(z0_s)
    p1 = torch.sigmoid(z1_s)
    dp = p1 - p0
    d_charb = dp / torch.sqrt(dp * dp + _FLICKER_EPS * _FLICKER_EPS)
    c_p = torch.where(pair_live, pc_5d * m_static * d_charb, torch.zeros_like(dp))
    d_z = torch.zeros_like(z)
    d_z[:, 1:] = d_z[:, 1:] + c_p * (p1 * (1.0 - p1))
    d_z[:, :-1] = d_z[:, :-1] - c_p * (p0 * (1.0 - p0))
    return d_z.to(dtype=logits_prop.dtype).clone(memory_format=torch.contiguous_format)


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
    dist_min_px_buf: torch.Tensor,
    dist_topk_k_buf: torch.Tensor,
    dist_topk_blend_buf: torch.Tensor,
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
    do_dist_topk: bool,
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
    logits_raw = logits_sub.float()
    targets_raw = targets_sub.float()
    hw = h * w
    n_frames = bsz * t_sub
    vf_act = (vf_sub > 0.0) & (sw.view(bsz, 1) > 0.0)

    if has_ign:
        ign_raw = ign_sub.float()
        ign_f = torch.where(torch.isfinite(ign_raw), ign_raw.clamp(0.0, 1.0), torch.ones_like(ign_raw))
        pv = (1.0 - ign_f) * vf_sub.view(bsz, t_sub, 1, 1, 1)
        pix_act = (ign_f < 1.0) & vf_act.view(bsz, t_sub, 1, 1, 1)
        logits_f = torch.where(pix_act, logits_raw, torch.zeros_like(logits_raw))
        targets_f = torch.where(pix_act, targets_raw, torch.zeros_like(targets_raw))
        valid_count = pv.sum(dim=(2, 3, 4))
        has_vp = (valid_count > 0.0).float() * vf_sub
        fg_area = (targets_f * pv).sum(dim=(2, 3, 4))
    else:
        ign_f = None
        pv = None
        pix_act = vf_act.view(bsz, t_sub, 1, 1, 1).expand_as(logits_raw)
        logits_f = torch.where(pix_act, logits_raw, torch.zeros_like(logits_raw))
        targets_f = torch.where(pix_act, targets_raw, torch.zeros_like(targets_raw))
        valid_count = torch.full((bsz, t_sub), float(hw), dtype=torch.float32, device=dev)
        has_vp = vf_sub
        fg_area = targets_f.sum(dim=(2, 3, 4))

    gt_vis = gt_vis_ov.reshape(bsz, t_sub).float() if has_gv_ov else (fg_area > 0.5).float()
    if has_sw_ov:
        scale_w = scale_w_ov.reshape(bsz, t_sub).float()
    else:
        sb_t = scale_beta_buf.detach().float()
        s_min_t = scale_min_buf.detach().float()
        s_ref_t = scale_ref_buf.detach().float()
        s_max_t = scale_max_buf.detach().float()
        af = torch.maximum(fg_area / valid_count.clamp(min=1.0), s_min_t)
        sw_raw = torch.exp(sb_t * torch.log((s_ref_t / af).clamp(min=1.0e-12)))
        scale_w = torch.where(sb_t > 0.0, torch.minimum(torch.maximum(sw_raw, torch.ones_like(sw_raw)), s_max_t), torch.ones_like(fg_area))

    fw = has_vp * sw.view(bsz, 1)
    fw_sum = fw.sum().clamp(min=1.0)
    any_valid = (fw.sum() > 0.0).float()
    vis_fw = fw * gt_vis * scale_w
    vis_fw_sum = vis_fw.sum().clamp(min=1.0)
    any_vis = (vis_fw.sum() > 0.0).float()
    emp_fw = fw * (1.0 - gt_vis)
    any_emp = (emp_fw.sum() > 0.0).float()

    zero = logits_f.reshape(-1)[:0].sum()
    need_ohem_band = (
        (not lightweight)
        and do_ohem
        and enable_boundary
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
        if use_ohem_ls and (not is_soft_targets):
            eps_ls_t = ls_buf.detach().float()
            t_bce = torch.where(
                (eps_ls_t > 0.0) & (gt_vis.view(bsz, t_sub, 1, 1, 1) > 0.5),
                targets_f * (1.0 - eps_ls_t) + 0.5 * eps_ls_t,
                targets_f,
            )
        else:
            t_bce = targets_f
        bce_raw = F.binary_cross_entropy_with_logits(logits_f, t_bce, reduction="none", pos_weight=pos_w_buf)
        if need_ohem_band and band is not None:
            b_mult = 1.0 + bd_w_buf * band
            pix_w = b_mult if pv is None else (pv * b_mult)
        else:
            pix_w = pv
        if lightweight:
            use_all_ohem = True
            k_ohem = hw
        else:
            frac = float(ohem_top_frac_buf.item())
            k_ohem = min(hw, max(ohem_min_pixels, int(round(hw * frac))))
            use_all_ohem = (k_ohem >= hw) or (frac >= 1.0)
        if use_all_ohem:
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
        l_ohem = torch.where(fw > 0.0, f_ohem * fw, torch.zeros_like(f_ohem)).sum() / fw_sum * any_valid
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
        l_lov = torch.where(vis_fw > 0.0, f_lov * vis_fw, torch.zeros_like(f_lov)).sum() / vis_fw_sum * any_vis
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
        l_tv = torch.where(vis_fw > 0.0, f_tv * vis_fw, torch.zeros_like(f_tv)).sum() / vis_fw_sum * any_vis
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
        l_bdtv = torch.where(vis_fw > 0.0, f_btv * vis_fw, torch.zeros_like(f_btv)).sum() / vis_fw_sum * any_vis
    else:
        l_bdtv = zero

    do_jemp_eff = do_joint_empty and has_occ
    if do_empty or do_jemp_eff:
        k_emp = min(max(1, empty_topk_pixels), hw)
        emp_m = emp_margin_buf.detach().float()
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
        emp_act = emp_fw > 0.0
        l_emp = (
            torch.where(
                emp_act,
                F.softplus(top_z + emp_m).mean(dim=-1).reshape(bsz, t_sub) * emp_fw,
                torch.zeros_like(emp_fw),
            ).sum()
            / fw_sum
            * any_emp
            if do_empty
            else zero
        )
        if do_jemp_eff:
            occ_je = torch.where(emp_act, occ_sub.reshape(bsz, t_sub).float(), torch.zeros_like(emp_fw))
            top_z_je = torch.where(emp_act.reshape(n_frames, 1), top_z, torch.zeros_like(top_z))
            l_jemp = compute_joint_empty_from_top_z(
                top_z_je, top_v, occ_je, emp_fw, fw_sum, any_emp, margin=emp_m
            )
        else:
            l_jemp = zero
    else:
        l_emp = zero
        l_jemp = zero

    if do_dist and has_dist:
        l_dist = compute_distractor_v2_loss(
            logits_f,
            targets_f,
            dist_sub.float(),
            valid_frame_mask=vf_sub,
            ignore_pixel_mask=ign_f if has_ign else None,
            sample_weights=sw,
            margin=dist_margin_buf,
            gamma=dist_gamma_buf,
            guard_radius=dist_guard_radius,
            min_pixels=dist_min_px_buf,
            topk_pixels=dist_topk_k_buf if do_dist_topk else 0,
            topk_blend=dist_topk_blend_buf,
            slice_prop=False,
        )
    else:
        l_dist = zero

    if do_occ and has_occ:
        fw_occ = vf_sub * sw.view(bsz, 1)
        occ_act = fw_occ > 0.0
        occ_f = torch.where(occ_act, occ_sub.reshape(bsz, t_sub).float(), torch.zeros_like(fw_occ))
        bce_o = F.binary_cross_entropy_with_logits(occ_f, gt_vis, reduction="none", pos_weight=occ_pw_buf.float())
        if do_occ_focal:
            fg_t = occ_fg_buf.detach().float()
            po = torch.sigmoid(occ_f)
            pt = po * gt_vis + (1.0 - po) * (1.0 - gt_vis)
            qt = (1.0 - pt).clamp(min=0.0)
            q_pow = torch.where(qt > 0.0, qt.clamp(min=1.0e-30).pow(fg_t), torch.zeros_like(qt))
            bce_o = torch.where(fg_t > 0.0, q_pow * bce_o, bce_o)
        fw_occ_raw = fw_occ.sum()
        l_occ = (
            torch.where(occ_act, bce_o * fw_occ, torch.zeros_like(bce_o)).sum()
            / fw_occ_raw.clamp(min=1.0)
            * (fw_occ_raw > 0.0).float()
        )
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
    dist_min_px_buf: torch.Tensor,
    dist_topk_k_buf: torch.Tensor,
    dist_topk_blend_buf: torch.Tensor,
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
    do_dist_topk: bool,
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

    logits_raw = logits_sub.detach().float()
    targets_raw = targets_sub.detach().float()
    g7 = grad_losses8.detach().float()
    hw = h * w
    n_frames = bsz * t_sub
    vf_act = (vf_sub > 0.0) & (sw.view(bsz, 1) > 0.0)

    if has_ign:
        ign_raw = ign_sub.detach().float()
        ign_f = torch.where(torch.isfinite(ign_raw), ign_raw.clamp(0.0, 1.0), torch.ones_like(ign_raw))
        v_pix = 1.0 - ign_f
        pv: torch.Tensor | None = v_pix * vf_sub.view(bsz, t_sub, 1, 1, 1)
        pix_act = (ign_f < 1.0) & vf_act.view(bsz, t_sub, 1, 1, 1)
        logits_f = torch.where(pix_act, logits_raw, torch.zeros_like(logits_raw))
        targets_f = torch.where(pix_act, targets_raw, torch.zeros_like(targets_raw))
        valid_count = pv.sum(dim=(2, 3, 4))
        has_vp = (valid_count > 0.0).float() * vf_sub
        fg_area = (targets_f * pv).sum(dim=(2, 3, 4))
    else:
        v_pix = None
        pv = None
        pix_act = vf_act.view(bsz, t_sub, 1, 1, 1).expand_as(logits_raw)
        logits_f = torch.where(pix_act, logits_raw, torch.zeros_like(logits_raw))
        targets_f = torch.where(pix_act, targets_raw, torch.zeros_like(targets_raw))
        valid_count = torch.full((bsz, t_sub), float(hw), dtype=torch.float32, device=dev)
        has_vp = vf_sub
        fg_area = targets_f.sum(dim=(2, 3, 4))

    gt_vis = gt_vis_ov.reshape(bsz, t_sub).float() if has_gv_ov else (fg_area > 0.5).float()
    if has_sw_ov:
        scale_w = scale_w_ov.reshape(bsz, t_sub).float()
    else:
        sb_t = scale_beta_buf.detach().float()
        s_min_t = scale_min_buf.detach().float()
        s_ref_t = scale_ref_buf.detach().float()
        s_max_t = scale_max_buf.detach().float()
        af = torch.maximum(fg_area / valid_count.clamp(min=1.0), s_min_t)
        sw_raw = torch.exp(sb_t * torch.log((s_ref_t / af).clamp(min=1.0e-12)))
        scale_w = torch.where(sb_t > 0.0, torch.minimum(torch.maximum(sw_raw, torch.ones_like(sw_raw)), s_max_t), torch.ones_like(fg_area))

    fw = has_vp * sw.view(bsz, 1)
    fw_sum = fw.sum().clamp(min=1.0)
    any_valid = (fw.sum() > 0.0).float()
    vis_fw = fw * gt_vis * scale_w
    vis_fw_sum = vis_fw.sum().clamp(min=1.0)
    any_vis = (vis_fw.sum() > 0.0).float()
    emp_fw = fw * (1.0 - gt_vis)
    any_emp = (emp_fw.sum() > 0.0).float()

    need_ohem_band = (
        (not lightweight)
        and do_ohem
        and enable_boundary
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
    if do_ohem:
        if use_ohem_ls and (not is_soft_targets):
            eps_ls_t = ls_buf.detach().float()
            t_bce = torch.where(
                (eps_ls_t > 0.0) & (gt_vis.view(bsz, t_sub, 1, 1, 1) > 0.5),
                targets_f * (1.0 - eps_ls_t) + 0.5 * eps_ls_t,
                targets_f,
            )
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
        if lightweight:
            use_all_ohem = True
            k_ohem = hw
        else:
            frac = float(ohem_top_frac_buf.item())
            k_ohem = min(hw, max(ohem_min_pixels, int(round(hw * frac))))
            use_all_ohem = (k_ohem >= hw) or (frac >= 1.0)
        fw_sc = (g7[0] * fw / fw_sum * any_valid).view(bsz, t_sub, 1, 1, 1)
        if use_all_ohem:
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
    if do_tversky:
        vis_act = (vis_fw > 0.0).view(bsz, t_sub, 1, 1, 1) & pix_act
        probs_v = torch.where(vis_act, probs, torch.zeros_like(probs))
        t_v = torch.where(vis_act, targets_f, torch.zeros_like(targets_f))
        if pv is None:
            tp = (probs_v * t_v).sum(dim=(2, 3, 4))
            fp = (probs_v * (1.0 - t_v)).sum(dim=(2, 3, 4))
            fn = ((1.0 - probs_v) * t_v).sum(dim=(2, 3, 4))
        else:
            pm = probs_v * pv
            tm = t_v * pv
            tp = (pm * tm).sum(dim=(2, 3, 4))
            fp = (pm * (1.0 - t_v)).sum(dim=(2, 3, 4))
            fn = ((1.0 - probs_v) * tm).sum(dim=(2, 3, 4))
        num = tp + d_eps
        den = tp + tv_a * fp + tv_b * fn + d_eps
        inv_d2 = (g7[2] * vis_fw / vis_fw_sum * any_vis / (den * den)).view(bsz, t_sub, 1, 1, 1)
        c_tp = -(den - num).view(bsz, t_sub, 1, 1, 1) * inv_d2
        c_fp = tv_a * num.view(bsz, t_sub, 1, 1, 1) * inv_d2
        c_fn = -tv_b * num.view(bsz, t_sub, 1, 1, 1) * inv_d2
        if pv is None:
            dp = (c_tp + c_fn) * t_v + c_fp * (1.0 - t_v)
        else:
            dp = c_tp * (t_v * pv * pv) + c_fp * ((1.0 - t_v) * pv) + c_fn * (t_v * pv)
        d_logits = d_logits + torch.where(vis_act, probs_v * (1.0 - probs_v) * dp, torch.zeros_like(d_logits))

    if need_bd_tv and band is not None:
        vis_act = (vis_fw > 0.0).view(bsz, t_sub, 1, 1, 1) & pix_act
        probs_v = torch.where(vis_act, probs, torch.zeros_like(probs))
        t_v = torch.where(vis_act, targets_f, torch.zeros_like(targets_f))
        bw_t = band if pv is None else (band * pv)
        pb = probs_v * bw_t
        tb = t_v * bw_t
        tp_b = (pb * t_v).sum(dim=(2, 3, 4))
        fp_b = (pb * (1.0 - t_v)).sum(dim=(2, 3, 4))
        fn_b = ((1.0 - probs_v) * tb).sum(dim=(2, 3, 4))
        num_b = tp_b + d_eps
        den_b = tp_b + tv_a * fp_b + tv_b * fn_b + d_eps
        inv_db2 = (g7[3] * vis_fw / vis_fw_sum * any_vis / (den_b * den_b)).view(bsz, t_sub, 1, 1, 1)
        c_tp_b = -(den_b - num_b).view(bsz, t_sub, 1, 1, 1) * inv_db2
        c_fp_b = tv_a * num_b.view(bsz, t_sub, 1, 1, 1) * inv_db2
        c_fn_b = -tv_b * num_b.view(bsz, t_sub, 1, 1, 1) * inv_db2
        dp_b = bw_t * ((c_tp_b + c_fn_b) * t_v + c_fp_b * (1.0 - t_v))
        d_logits = d_logits + torch.where(vis_act, probs_v * (1.0 - probs_v) * dp_b, torch.zeros_like(d_logits))

    # 4. Empty & Joint-Empty
    do_jemp_eff = do_joint_empty and has_occ
    if do_empty or do_jemp_eff:
        k_emp = min(max(1, empty_topk_pixels), hw)
        emp_m = emp_margin_buf.detach().float()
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
        emp_act = (emp_fw > 0.0).view(bsz, t_sub, 1, 1, 1) & pix_act
        if do_empty:
            c_emp = (g7[4] * emp_fw / fw_sum * any_emp / float(k_emp)).view(bsz, t_sub, 1, 1, 1)
            d_logits = d_logits + torch.where(emp_act, (c_emp * sel_z) * torch.sigmoid(logits_f + emp_m), torch.zeros_like(d_logits))
        if do_jemp_eff:
            occ_raw = occ_sub.detach().float().reshape(bsz, t_sub, 1, 1, 1)
            occ_f = torch.where(emp_act, occ_raw, torch.zeros_like(occ_raw))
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
            d_logits = d_logits + torch.where(emp_act, (c_j * sel_z) * (d_lp * torch.sigmoid(-logits_f)), torch.zeros_like(d_logits))
            d_occ_f = torch.where(emp_act, (c_j * sel_z) * (d_lp * torch.sigmoid(-occ_f)), torch.zeros_like(d_logits)).sum(dim=(2, 3, 4))

    # 5. Distractor (v1 + Gen 9 v2 Top-K + parameterized min_pixels)
    if do_dist and has_dist:
        r = max(0, int(dist_guard_radius))
        if r > 0:
            y_guard = F.max_pool2d(
                (targets_f > 0.5).float().reshape(n_frames, 1, h, w),
                kernel_size=2 * r + 1, stride=1, padding=r,
            ).reshape(bsz, t_sub, 1, h, w)
        else:
            y_guard = (targets_f > 0.5).float()
        dist_safe = torch.where(pix_act, dist_sub.detach().float(), torch.zeros_like(logits_f))
        d_clean = (dist_safe > 0.5).float() * (1.0 - y_guard)
        if v_pix is not None:
            d_clean = d_clean * v_pix
            has_vp_d = (v_pix.sum(dim=(2, 3, 4)) > 0.0).float() * vf_sub
        else:
            has_vp_d = vf_sub
        min_px_t = dist_min_px_buf.detach().float().clamp(min=1.0)
        d_area = d_clean.sum(dim=(2, 3, 4))
        has_d = (d_area >= min_px_t).float()
        fw_d = has_vp_d * sw.view(bsz, 1)
        w_tot = fw_d.sum().clamp(min=1.0)
        any_v_d = (fw_d.sum() > 0.0).float()
        base_c = (g7[6] * has_d * fw_d / w_tot * any_v_d)
        dm = dist_margin_buf.detach().float()
        dg = dist_gamma_buf.detach().float()
        p_g = torch.where(dg > 0.0, torch.exp(-dg * F.softplus(-logits_f)), torch.ones_like(logits_f))
        sp_d = F.softplus(logits_f + dm)
        d_ell_dz = p_g * (dg * (1.0 - probs) * sp_d + torch.sigmoid(logits_f + dm))

        k_cfg = int(dist_topk_k_buf.item()) if do_dist_topk else 0
        d_blend = dist_topk_blend_buf.detach().float().clamp(0.0, 1.0)
        if do_dist_topk and k_cfg > 0:
            ell_d = p_g * sp_d
            d_ok = d_clean.reshape(n_frames, hw) > 0.5
            n_d = d_ok.sum(dim=-1)
            k_eff = min(k_cfg, hw)
            use_tk = (n_d > k_eff).reshape(bsz, t_sub) & (d_blend > 0.0)
            masked_ell = ell_d.reshape(n_frames, hw).masked_fill(~d_ok, -1.0)
            idx_d = torch.topk(masked_ell, k=k_eff, dim=-1, largest=True, sorted=False).indices
            sel_d = torch.zeros((n_frames, hw), dtype=torch.float32, device=dev)
            sel_d.scatter_(1, idx_d, 1.0)
            sel_d = sel_d.view(bsz, t_sub, 1, h, w) * (d_clean > 0.5).float()
            c_all = torch.where(
                use_tk,
                base_c * (1.0 - d_blend) / d_area.clamp(min=min_px_t),
                base_c / d_area.clamp(min=min_px_t),
            ).view(bsz, t_sub, 1, 1, 1)
            c_tk = torch.where(
                use_tk,
                base_c * d_blend / float(max(1, k_eff)),
                torch.zeros_like(base_c),
            ).view(bsz, t_sub, 1, 1, 1)
            d_logits = d_logits + torch.where(pix_act, (c_all * d_clean + c_tk * sel_d) * d_ell_dz, torch.zeros_like(d_logits))
        else:
            c_dist = (base_c / d_area.clamp(min=min_px_t)).view(bsz, t_sub, 1, 1, 1)
            d_logits = d_logits + torch.where(pix_act, (c_dist * d_clean) * d_ell_dz, torch.zeros_like(d_logits))

    # 6. Occlusion BCE / Focal
    if do_occ and has_occ:
        occ_act = (vf_sub > 0.0) & (sw.view(bsz, 1) > 0.0)
        occ_raw2 = occ_sub.detach().float().reshape(bsz, t_sub)
        occ_f = torch.where(occ_act, occ_raw2, torch.zeros_like(occ_raw2))
        fw_occ = vf_sub * sw.view(bsz, 1)
        fw_occ_raw = fw_occ.sum()
        occ_scale = g7[7] * (fw_occ / fw_occ_raw.clamp(min=1.0) * (fw_occ_raw > 0.0).float())
        occ_pw = occ_pw_buf.detach().float()
        po = torch.sigmoid(occ_f)
        d_bce = (1.0 + (occ_pw - 1.0) * gt_vis) * po - occ_pw * gt_vis
        if do_occ_focal:
            fg_t = occ_fg_buf.detach().float()
            bce_o = F.binary_cross_entropy_with_logits(occ_f, gt_vis, reduction="none", pos_weight=occ_pw)
            pt = po * gt_vis + (1.0 - po) * (1.0 - gt_vis)
            qt = (1.0 - pt).clamp(min=0.0)
            q_pow = torch.where(qt > 0.0, qt.clamp(min=1.0e-30).pow(fg_t), torch.zeros_like(qt))
            d_focal = q_pow * (d_bce + fg_t * (1.0 - 2.0 * gt_vis) * pt * bce_o)
            d_occ_term = torch.where(fg_t > 0.0, d_focal, d_bce)
        else:
            d_occ_term = d_bce
        d_occ_f = d_occ_f + torch.where(occ_act, occ_scale * d_occ_term, torch.zeros_like(d_occ_f))

    d_logits = torch.where(pix_act, d_logits, torch.zeros_like(d_logits))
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
    """Pure-tensor analytical backward for `compute_uncertainty_loss` (`0` `autograd.grad`, `0` `.item()`!)."""
    bsz, t_sub, _, h4, w4 = ul_sub.shape
    h_full, w_full = int(targets_full_sub.shape[-2]), int(targets_full_sub.shape[-1])
    dev = ul_sub.device
    if bsz * t_sub == 0:
        return torch.zeros(ul_sub.shape, dtype=ul_sub.dtype, device=dev)
    g_u = grad_unc.detach().float()

    n_frames = bsz * t_sub
    t_raw = targets_full_sub.detach().float().reshape(n_frames, 1, h_full, w_full)
    frame_act_2d = ((vf_sub.detach().float() > 0.0) & (sw.detach().float().view(bsz, 1) > 0.0)).reshape(n_frames, 1, 1, 1)
    if has_ign:
        i_raw = ign_full_sub.detach().float()
        i_clean = torch.where(torch.isfinite(i_raw), i_raw.clamp(0.0, 1.0), torch.ones_like(i_raw))
        if i_clean.shape[-2:] == (h_full, w_full):
            i_2d = i_clean.reshape(n_frames, 1, h_full, w_full)
        else:
            i_2d = F.interpolate(
                i_clean.reshape(n_frames, 1, i_clean.shape[-2], i_clean.shape[-1]),
                size=(h_full, w_full),
                mode="nearest",
            )
        t_2d = torch.where((i_2d < 1.0) & frame_act_2d, t_raw, torch.zeros_like(t_raw))
        if i_clean.shape[-2:] == (h4, w4):
            i_s4 = i_clean.reshape(n_frames, 1, h4, w4)
        elif h_full >= h4 and w_full >= w4 and h_full % h4 == 0 and w_full % w4 == 0:
            i_s4 = F.max_pool2d(i_2d, kernel_size=(h_full // h4, w_full // w4), stride=(h_full // h4, w_full // w4))
        else:
            i_s4 = F.adaptive_max_pool2d(i_2d, output_size=(h4, w4))
        pv_u = (1.0 - i_s4.clamp(0.0, 1.0)).reshape(bsz, t_sub, 1, h4, w4)
    else:
        t_2d = torch.where(frame_act_2d, t_raw, torch.zeros_like(t_raw))
        pv_u = torch.ones((bsz, t_sub, 1, h4, w4), dtype=torch.float32, device=dev)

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

    pix_w = (1.0 + 2.0 * band) * pv_u
    w_sum = pix_w.sum(dim=(2, 3, 4))
    vis_fw = (w_sum > 0.0).float() * vf_sub.float() * gt_vis_sub.reshape(bsz, t_sub).float() * sw.view(bsz, 1).float()
    vis_raw = vis_fw.sum()
    vis_sum = vis_raw.clamp(min=1.0)
    any_vis = (vis_raw > 0.0).float()
    c_u = (g_u * (vis_fw / vis_sum * any_vis) / w_sum.clamp(min=1.0)).view(bsz, t_sub, 1, 1, 1)

    pix_live = (pix_w > 0.0) & (vis_fw > 0.0).view(bsz, t_sub, 1, 1, 1)
    ul_f = torch.where(pix_live, ul_sub.detach().float(), torch.zeros_like(ul_sub, dtype=torch.float32))
    pu = torch.sigmoid(ul_f)
    bce_u = F.binary_cross_entropy_with_logits(ul_f, err_t, reduction="none")
    p_t = pu * err_t + (1.0 - pu) * (1.0 - err_t)
    q_t = (1.0 - p_t).clamp(min=0.0)
    alpha_t = 0.25 * err_t + 0.75 * (1.0 - err_t)
    sign = 1.0 - 2.0 * err_t
    pt_bce = torch.where(p_t > 1.0e-30, p_t * bce_u, torch.zeros_like(bce_u))
    d_ul = torch.where(pix_live, (c_u * pix_w) * (alpha_t * sign * (q_t * q_t) * (q_t + 2.0 * pt_bce)), torch.zeros_like(ul_f))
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
            if has_ign:
                i_raw = ign_prop.detach().float().contiguous()
                i_f: torch.Tensor | None = torch.where(torch.isfinite(i_raw), i_raw.clamp(0.0, 1.0), torch.ones_like(i_raw))
                t_f = torch.where(i_f < 1.0, t_f, torch.zeros_like(t_f))
            else:
                i_f = None
            t_low, i_low = VOSLoss._downsample_for_aux(t_f, i_f, ha, wa)
        return (
            t_low.clone(memory_format=torch.contiguous_format),
            i_low.clone(memory_format=torch.contiguous_format)
            if i_low is not None
            else torch.zeros((1,), dtype=torch.float32, device=dev),
        )

    if targets_prop.dtype is torch.bool:
        targets_prop = targets_prop.view(torch.uint8)
    if has_ign and ign_prop.dtype is torch.bool:
        ign_prop = ign_prop.view(torch.uint8)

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
    dist_min_px_buf: torch.Tensor,
    dist_topk_k_buf: torch.Tensor,
    dist_topk_blend_buf: torch.Tensor,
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
    do_dist_topk: bool,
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
    do_dist_topk_eff = bool(do_dist_eff and do_dist_topk and (not lightweight))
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
                dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_k_buf, dist_topk_blend_buf,
                occ_pw_buf, occ_fg_buf,
                ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_r,
                lovasz_error_ordered, do_ohem, enable_boundary, use_ohem_ls, do_tversky, do_bd_tversky,
                do_empty, do_joint_empty, do_lovasz, do_dist_eff, do_dist_topk_eff, do_occ_eff, do_occ_focal,
                is_soft_targets, lightweight,
            )
            if compute_total:
                assert eff_w8_buf is not None and total_out is not None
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
    any_h1 = need_ohem_hist or need_z_hist or need_lov_hist or do_dist_topk_eff

    if trust_bufs:
        ptr_or = (
            logits_sub.data_ptr() | targets_sub.data_ptr() | ign_sub.data_ptr() | dist_sub.data_ptr()
            | vf_c.data_ptr() | sw_c.data_ptr() | occ_c.data_ptr()
        )
        std_bufs = True
    else:
        ptr_or = (
            logits_sub.data_ptr() | targets_sub.data_ptr() | ign_sub.data_ptr() | dist_sub.data_ptr()
            | vf_c.data_ptr() | sw_c.data_ptr() | occ_c.data_ptr() | gv_ov_c.data_ptr() | sw_ov_c.data_ptr()
            | ohem_top_frac_buf.data_ptr() | pos_w_buf.data_ptr() | bd_w_buf.data_ptr() | ls_buf.data_ptr()
            | tv_alpha_buf.data_ptr() | tv_beta_buf.data_ptr() | dice_eps_buf.data_ptr() | emp_margin_buf.data_ptr()
            | scale_beta_buf.data_ptr() | scale_ref_buf.data_ptr() | scale_min_buf.data_ptr() | scale_max_buf.data_ptr()
            | dist_margin_buf.data_ptr() | dist_gamma_buf.data_ptr() | dist_min_px_buf.data_ptr()
            | dist_topk_k_buf.data_ptr() | dist_topk_blend_buf.data_ptr()
            | occ_pw_buf.data_ptr() | occ_fg_buf.data_ptr()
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
            and dist_min_px_buf.dtype is torch.float32
            and dist_topk_k_buf.dtype is torch.int32
            and dist_topk_blend_buf.dtype is torch.float32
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
        | (int(do_dist_topk_eff) << 26)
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
            (targets_sub, ign_sub, vpack, h, w, t_sub, stb, stt, sth, stw, sib, sit, sih, siw),
            lambda: {"HAS_IGN": has_ign, "IS_SOFT": is_soft_targets, "COMPUTE_DIST_GUARD": fuse_dist_in_band, "RADIUS": rad, "BH": BH, "BW": BW},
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
            (targets_sub, ign_sub, vguard, h, w, t_sub, stb, stt, sth, stw, sib, sit, sih, siw),
            lambda: {"HAS_IGN": has_ign, "RADIUS": dist_r, "BH": BH, "BW": BW},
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
        _get_scratch(
            "pc_hist1", (5 if do_dist_topk_eff else 4, n_frames, _NBINS), torch.int32, dev, st, zero=True, use_cache=uc
        )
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
            "DO_DIST": do_dist_eff, "DO_DIST_TOPK": do_dist_topk_eff,
            "DIST_R0": dist_r0, "USE_INT_SEED": use_int_seed, "BH": BH, "BW": BW,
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
            dist_topk_k_buf, dist_topk_blend_buf, dist_min_px_buf,
            hw, t_sub, n_frames, n_tiles, int(ohem_min_pixels), int(empty_topk_pixels), int(lovasz_num_points),
        ),
        lambda: {
            "HAS_IGN": has_ign, "HAS_GT_VIS_OV": has_gv_ov, "HAS_SCALE_W_OV": has_sw_ov,
            "LIGHTWEIGHT": lightweight, "DO_OHEM": do_ohem, "DO_Z": do_z,
            "DO_LOVASZ": do_lovasz, "DO_DIST": do_dist_eff, "DO_DIST_TOPK": do_dist_topk_eff, "BLOCK_T": block_t,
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

    need_pass2 = need_ohem_hist or do_z or do_lov_eff or do_dist_topk_eff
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
        tile_dist_ab = (
            _get_scratch("pc_tile_dist_ab", (n_frames, n_tiles), torch.float32, dev, st, use_cache=uc)
            if do_dist_topk_eff
            else df32
        )
        hist2_all = (
            _get_scratch(
                "pc_hist2", (5 if do_dist_topk_eff else 4, n_frames, _NBINS), torch.int32, dev, st, zero=True, use_cache=uc
            )
            if (need_ohem_hist or need_z_hist or do_dist_topk_eff)
            else di32
        )

        _launch_fast(
            (18, base_k), _q4_pass2_refine_extract_kernel, (gx, gy, n_frames),
            (
                logits_sub, targets_sub, ign_sub, vf_c, band_u8, dist_clean_u8, dist_sub, occ_c, meta, imeta,
                tile_ohem_ab, tile_emp_ab, tile_dist_ab, hist2_all, lov_key64,
                pos_w_buf, bd_w_buf, ls_buf, emp_margin_buf, dist_margin_buf, dist_gamma_buf, lov_seed_buf, seed_i,
                h, w, t_sub, n_frames, n_tiles, k_pair_cap, k_lov_cap,
                slb, slt, slh, slw, stb, stt, sth, stw, sib, sit, sih, siw, sdb, sdt, sdh, sdw,
            ),
            lambda: {
                "HAS_IGN": has_ign, "HAS_BAND": has_band, "NEED_OHEM_BAND": need_ohem_band,
                "IS_SOFT_TARGETS": is_soft_targets, "USE_LABEL_SMOOTH": eff_use_ls,
                "DO_OHEM": need_ohem_hist, "DO_Z": do_z, "DO_JOINT_EMPTY": do_jemp_eff,
                "DO_LOVASZ": do_lov_eff, "LOV_ERROR_ORDERED": lovasz_error_ordered,
                "DO_DIST_TOPK": do_dist_topk_eff, "DIST_R0": dist_r0,
                "USE_INT_SEED": use_int_seed, "BH": BH, "BW": BW,
            },
            8, st, bypass,
        )

        if do_ohem or do_z or do_dist_topk_eff:
            is_fp32_z = logits_sub.dtype not in (torch.bfloat16, torch.float16)
            _launch_fast(
                (19, base_k), _q4_resolve_l2_kernel, (n_frames, 1, 1),
                (
                    meta, imeta, tile_ohem_ab, tile_emp_ab, tile_dist_ab, hist2_all, occ_c,
                    bd_w_buf, emp_margin_buf, dist_min_px_buf, n_frames, n_tiles,
                ),
                lambda: {
                    "DO_OHEM": do_ohem, "NEED_OHEM_BAND": need_ohem_band, "DO_Z": do_z,
                    "DO_JOINT_EMPTY": do_jemp_eff, "DO_DIST_TOPK": do_dist_topk_eff,
                    "HAS_IGN": has_ign, "IS_FP32_Z": is_fp32_z, "BLOCK_T": block_t,
                },
                4, st, bypass,
            )
    elif do_ohem:
        _launch_fast(
            (20, base_k), _q4_resolve_l2_kernel, (n_frames, 1, 1),
            (meta, imeta, df32, df32, df32, di32, occ_c, bd_w_buf, emp_margin_buf, dist_min_px_buf, n_frames, n_tiles),
            lambda: {
                "DO_OHEM": True, "NEED_OHEM_BAND": False, "DO_Z": False,
                "DO_JOINT_EMPTY": False, "DO_DIST_TOPK": False, "HAS_IGN": False,
                "IS_FP32_Z": True, "BLOCK_T": block_t,
            },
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
        (
            meta, frame_lov, occ_c, w8_ptr, losses8, tot_ptr,
            tv_alpha_buf, tv_beta_buf, dice_eps_buf, occ_pw_buf, occ_fg_buf,
            dist_min_px_buf, dist_topk_k_buf, dist_topk_blend_buf, n_frames,
        ),
        lambda: {
            "DO_OHEM": do_ohem, "DO_LOVASZ": do_lov_eff, "DO_TVERSKY": do_tversky,
            "DO_BD_TVERSKY": need_bd_tv, "DO_EMPTY": do_empty, "DO_JOINT_EMPTY": do_jemp_eff,
            "DO_DIST": do_dist_eff, "DO_DIST_TOPK": do_dist_topk_eff,
            "DO_OCC": do_occ_eff, "DO_OCC_FOCAL": do_occ_focal,
            "COMPUTE_TOTAL": compute_total, "MULTI_PASS_F": (n_frames > 1024),
            "BLOCK_F": 256 if (n_frames > 1024) else block_f,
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
    dist_min_px_buf: torch.Tensor,
    dist_topk_k_buf: torch.Tensor,
    dist_topk_blend_buf: torch.Tensor,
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
    do_dist_topk: bool,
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
    do_dist_topk_eff = bool(do_dist_eff and do_dist_topk and (not lightweight))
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
            dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_k_buf, dist_topk_blend_buf,
            occ_pw_buf, occ_fg_buf,
            ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_r,
            lovasz_error_ordered, do_ohem, enable_boundary, use_ohem_ls, do_tversky, do_bd_tversky,
            do_empty, do_joint_empty, do_lovasz, do_dist_eff, do_dist_topk_eff, do_occ_eff, do_occ_focal,
            is_soft_targets, lightweight,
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
        std_bufs = True
    else:
        ptr_or = (
            logits_sub.data_ptr() | targets_sub.data_ptr() | ign_sub.data_ptr() | dist_sub.data_ptr()
            | d_logits.data_ptr() | d_occ.data_ptr() | vf_c.data_ptr() | occ_c.data_ptr() | g8_c.data_ptr() | w8_ptr.data_ptr()
            | meta.data_ptr() | imeta.data_ptr() | band_u8.data_ptr() | lov_idx_sorted.data_ptr()
            | lov_dz_sorted.data_ptr() | dist_clean_u8.data_ptr()
            | pos_w_buf.data_ptr() | bd_w_buf.data_ptr() | ls_buf.data_ptr()
            | tv_alpha_buf.data_ptr() | tv_beta_buf.data_ptr() | dice_eps_buf.data_ptr()
            | emp_margin_buf.data_ptr() | dist_margin_buf.data_ptr() | dist_gamma_buf.data_ptr()
            | dist_min_px_buf.data_ptr() | dist_topk_k_buf.data_ptr() | dist_topk_blend_buf.data_ptr()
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
            and dist_min_px_buf.dtype is torch.float32
            and dist_topk_k_buf.dtype is torch.int32
            and dist_topk_blend_buf.dtype is torch.float32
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
        | (int(do_dist_topk_eff) << 18)
    )
    base_k = (
        dev.index, logits_sub.dtype, targets_sub.dtype, ign_sub.dtype, dist_sub.dtype,
        d_logits.dtype, d_occ.dtype, bsz, t_sub, h, w, k_cap,
        slb, slt, slh, slw, stb, stt, sth, stw, sib, sit, sih, siw, sdb, sdt, sdh, sdw,
        dlb, dlt, dlh, dlw, flags_bits,
    )

    coeffs = _get_scratch("pc_coeffs", (n_frames, 12), torch.float32, dev, st, use_cache=uc)
    _launch_fast(
        (24, base_k), _q4_bwd_prep_scalars_kernel, (1, 1, 1),
        (
            meta, imeta, occ_c, g8_c, w8_ptr, coeffs, d_occ,
            tv_alpha_buf, tv_beta_buf, dice_eps_buf, occ_pw_buf, occ_fg_buf,
            dist_min_px_buf, dist_topk_k_buf, dist_topk_blend_buf, n_frames, t_sub,
        ),
        lambda: {
            "DO_OHEM": do_ohem, "DO_LOVASZ": do_lov_eff, "DO_TVERSKY": do_tversky,
            "DO_BD_TVERSKY": need_bd_tv, "DO_EMPTY": do_empty, "DO_JOINT_EMPTY": do_jemp_eff,
            "DO_DIST": do_dist_eff, "DO_DIST_TOPK": do_dist_topk_eff,
            "DO_OCC": do_occ_eff, "DO_OCC_FOCAL": do_occ_focal,
            "USE_W8_SCALE": use_w8_scale, "WRITE_FULL_OCC": write_full_occ, "WRITE_OCC": write_occ,
            "MULTI_PASS_F": (n_frames > 1024), "BLOCK_F": 256 if (n_frames > 1024) else block_f,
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
            "DO_JOINT_EMPTY": do_jemp_eff, "DO_DIST": do_dist_eff, "DO_DIST_TOPK": do_dist_topk_eff,
            "DIST_R0": dist_r0, "BH": BH, "BW": BW,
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
            zero_i32 = torch.zeros((), dtype=torch.int32, device=dev)
            l8, _, _ = _ref_pixel_core_fwd(
                logits_sub.detach(), targets_sub.detach(), ign_sub.detach(), has_ign,
                dummy_o, False, dummy_o, False, vf_sub.detach(), sw.detach(), gt_vis_ov.detach(), has_gv_ov,
                scale_w_ov.detach(), has_sw_ov,
                one_s, pos_w_buf, zero_s, ls_buf,
                tv_alpha_buf, tv_beta_buf, dice_eps_buf, emp_margin_buf,
                scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
                zero_s, zero_s, one_s, zero_i32, zero_s, one_s, zero_s,
                1, 1, empty_topk_pixels, 1, 0, False,
                do_ohem, False, use_ohem_ls, do_tversky, False, do_empty, False, False, False, False, False, False,
                is_soft_targets, True,
            )
            loss = (ohem_w_buf * l8[0] + tv_w_buf * l8[2] + emp_w_buf * l8[4]).clone(memory_format=torch.contiguous_format)
            if use_outer_w:
                assert outer_w_buf is not None and weighted_out is not None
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
        std_bufs = True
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
        8, st, bypass,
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
        lambda: {"DO_OHEM": do_ohem, "DO_TVERSKY": do_tversky, "DO_EMPTY": do_empty, "USE_OUTER_W": use_outer_w, "MULTI_PASS_F": (n_frames > 1024), "BLOCK_F": 256 if (n_frames > 1024) else block_f},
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
        zero_i32 = torch.zeros((), dtype=torch.int32, device=dev)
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
            zero_s, zero_s, one_s, zero_i32, zero_s, one_s, zero_s,
            1, 1, empty_topk_pixels, 1, 0, False,
            do_ohem, False, use_ohem_ls, do_tversky, False, do_empty, False, False, False, False, False, False, is_soft_targets, True,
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
        std_bufs = True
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
        and ((not has_ign) or (ign_full_sub.shape[-2:] == (h_full, w_full)))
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
                t_raw = targets_full_sub.detach().float().reshape(n_frames, 1, h_full, w_full)
                frame_act_2d = ((vf_sub.detach().float() > 0.0) & (sw.detach().float().view(bsz, 1) > 0.0)).reshape(n_frames, 1, 1, 1)
                if has_ign:
                    i_raw = ign_full_sub.detach().float()
                    i_clean = torch.where(torch.isfinite(i_raw), i_raw.clamp(0.0, 1.0), torch.ones_like(i_raw))
                    if i_clean.shape[-2:] == (h_full, w_full):
                        i_2d = i_clean.reshape(n_frames, 1, h_full, w_full)
                    else:
                        i_2d = F.interpolate(
                            i_clean.reshape(n_frames, 1, i_clean.shape[-2], i_clean.shape[-1]),
                            size=(h_full, w_full),
                            mode="nearest",
                        )
                    t_2d = torch.where((i_2d < 1.0) & frame_act_2d, t_raw, torch.zeros_like(t_raw))
                    if i_clean.shape[-2:] == (h4, w4):
                        i_s4 = i_clean.reshape(n_frames, 1, h4, w4)
                    elif h_full >= h4 and w_full >= w4 and h_full % h4 == 0 and w_full % w4 == 0:
                        i_s4 = F.max_pool2d(i_2d, kernel_size=(h_full // h4, w_full // w4), stride=(h_full // h4, w_full // w4))
                    else:
                        i_s4 = F.adaptive_max_pool2d(i_2d, output_size=(h4, w4))
                    i_s4_5d = i_s4.reshape(bsz, t_sub, 1, h4, w4)
                else:
                    t_2d = torch.where(frame_act_2d, t_raw, torch.zeros_like(t_raw))
                    i_s4_5d = torch.zeros((1,), dtype=torch.float32, device=dev)
                gt_area = F.interpolate(t_2d, size=(h4, w4), mode="area").reshape(bsz, t_sub, 1, h4, w4)

                if do_pass1:
                    dummy_o = torch.zeros((1,), dtype=torch.float32, device=dev)
                    zero_s = torch.zeros((), dtype=torch.float32, device=dev)
                    one_s = torch.ones((), dtype=torch.float32, device=dev)
                    zero_i32 = torch.zeros((), dtype=torch.int32, device=dev)
                    l8, _, _ = _ref_pixel_core_fwd(
                        p1_sub.detach(), gt_area, i_s4_5d, has_ign, dummy_o, False, dummy_o, False,
                        vf_sub.detach(), sw.detach(), gt_vis_sub.detach(), True, scale_w_sub.detach(), True,
                        one_s, pos_w_buf, zero_s, zero_s,
                        tv_alpha_buf, tv_beta_buf, dice_eps_buf, emp_margin_buf,
                        zero_s, one_s, one_s, one_s, zero_s, zero_s, one_s, zero_i32, zero_s, one_s, zero_s,
                        1, 1, empty_topk_pixels, 1, 0, False,
                        do_p1_ohem, False, False, do_p1_tv, False, do_p1_empty, False, False, False, False, False, False, True, True,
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
        std_bufs = True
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
        lambda: {"DO_PASS1": do_pass1, "DO_P1_OHEM": do_p1_ohem, "DO_P1_TV": do_p1_tv, "DO_P1_EMPTY": do_p1_empty, "DO_UNC": do_unc, "COMPUTE_TOTAL": compute_total, "MULTI_PASS_F": (n_frames > 1024), "BLOCK_F": 256 if (n_frames > 1024) else block_f},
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
        and ((not has_ign) or (ign_full_sub.shape[-2:] == (h_full, w_full)))
        and (h_full >= h4)
        and (w_full >= w4)
        and (h_full % h4 == 0)
        and (w_full % w4 == 0)
        and ((h_full // h4) <= 16)
        and ((w_full // w4) <= 16)
    )
    if not can_triton:
        t_raw = targets_full_sub.detach().float().reshape(n_frames, 1, h_full, w_full)
        frame_act_2d = ((vf_sub.detach().float() > 0.0) & (sw.detach().float().view(bsz, 1) > 0.0)).reshape(n_frames, 1, 1, 1)
        if has_ign:
            i_raw = ign_full_sub.detach().float()
            i_clean = torch.where(torch.isfinite(i_raw), i_raw.clamp(0.0, 1.0), torch.ones_like(i_raw))
            if i_clean.shape[-2:] == (h_full, w_full):
                i_2d = i_clean.reshape(n_frames, 1, h_full, w_full)
            else:
                i_2d = F.interpolate(
                    i_clean.reshape(n_frames, 1, i_clean.shape[-2], i_clean.shape[-1]),
                    size=(h_full, w_full),
                    mode="nearest",
                )
            t_2d = torch.where((i_2d < 1.0) & frame_act_2d, t_raw, torch.zeros_like(t_raw))
            if i_clean.shape[-2:] == (h4, w4):
                i_s4 = i_clean.reshape(n_frames, 1, h4, w4)
            elif h_full >= h4 and w_full >= w4 and h_full % h4 == 0 and w_full % w4 == 0:
                i_s4 = F.max_pool2d(i_2d, kernel_size=(h_full // h4, w_full // w4), stride=(h_full // h4, w_full // w4))
            else:
                i_s4 = F.adaptive_max_pool2d(i_2d, output_size=(h4, w4))
            i_s4_5d = i_s4.reshape(bsz, t_sub, 1, h4, w4)
        else:
            t_2d = torch.where(frame_act_2d, t_raw, torch.zeros_like(t_raw))
            i_s4_5d = torch.zeros((1,), dtype=torch.float32, device=dev)
        gt_area = F.interpolate(t_2d, size=(h4, w4), mode="area").reshape(bsz, t_sub, 1, h4, w4)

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
            zero_i32 = torch.zeros((), dtype=torch.int32, device=dev)
            g8 = torch.stack([ohem_w_buf.float() * g0, zero_s, tv_w_buf.float() * g0, zero_s, emp_w_buf.float() * g0, zero_s, zero_s, zero_s], dim=0)
            dp1_r, _ = _ref_pixel_core_bwd(
                g8, p1_sub, gt_area, i_s4_5d, has_ign, dummy_o, False, dummy_o, False,
                vf_sub, sw, gt_vis_sub, True, scale_w_sub, True,
                one_s, pos_w_buf, zero_s, zero_s,
                tv_alpha_buf, tv_beta_buf, dice_eps_buf, emp_margin_buf,
                zero_s, one_s, one_s, one_s, zero_s, zero_s, one_s, zero_i32, zero_s, one_s, zero_s,
                1, 1, empty_topk_pixels, 1, 0, False,
                do_p1_ohem, False, False, do_p1_tv, False, do_p1_empty, False, False, False, False, False, False, True, True,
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
        std_bufs = True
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


def _exec_flicker_mask_fwd(
    logits_prop: torch.Tensor,
    targets_prop: torch.Tensor,
    ign_prop: torch.Tensor,
    has_ign: bool,
    vf_prop: torch.Tensor,
    sw: torch.Tensor,
    guard_radius: int,
    *,
    outer_w_buf: torch.Tensor | None = None,
    weighted_out: torch.Tensor | None = None,
    stream: int = 0,
    use_cache: bool | None = None,
    compiling: bool | None = None,
    trust_bufs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, t_prop, _, h, w = logits_prop.shape
    dev = logits_prop.device
    p_sub = max(0, t_prop - 1)
    n_pairs = bsz * p_sub
    r = max(0, int(guard_radius))
    use_outer_w = (outer_w_buf is not None) and (weighted_out is not None)

    if n_pairs == 0 or (not logits_prop.is_cuda):
        with torch.no_grad():
            loss, bmove_u8, pair_coeffs, pw_raw = _ref_flicker_mask_fwd(
                logits_prop.detach(), targets_prop.detach(), ign_prop.detach(), has_ign,
                vf_prop.detach(), sw.detach(), r,
            )
            if use_outer_w:
                assert outer_w_buf is not None and weighted_out is not None
                ext_w = outer_w_buf.detach().float()
                pair_coeffs = (pair_coeffs * ext_w).contiguous()
                weighted_out.copy_(loss * ext_w)
        return loss, bmove_u8, pair_coeffs, pw_raw

    comp = torch.compiler.is_compiling() if compiling is None else compiling
    uc = _can_use_cache(dev, comp) if use_cache is None else use_cache
    st = stream if stream != 0 else (0 if comp else torch.cuda.current_stream(dev).cuda_stream)
    df32, _, _ = _get_dummies(dev, use_cache=uc)
    BH, BW = 16, 128
    gx, gy = triton.cdiv(w, BW), triton.cdiv(h, BH)
    n_tiles = gx * gy
    block_t = min(1024, _pad_pow2(n_tiles, 16))
    block_p = min(1024, _pad_pow2(n_pairs, 16))

    vf_c = _as_f32_flat_contig(vf_prop, bsz * t_prop)
    sw_c = _as_f32_flat_contig(sw, bsz)
    slb, slt, _, slh, slw = logits_prop.stride()
    stb, stt, _, sth, stw = targets_prop.stride()
    if has_ign:
        sib, sit, _, sih, siw = ign_prop.stride()
    else:
        sib = sit = sih = siw = 0
    ow_ptr = outer_w_buf if use_outer_w else df32
    w_out_ptr = weighted_out if use_outer_w else df32

    if trust_bufs:
        ptr_or = logits_prop.data_ptr() | targets_prop.data_ptr() | ign_prop.data_ptr() | vf_c.data_ptr() | sw_c.data_ptr()
        std_bufs = True
    else:
        ptr_or = (
            logits_prop.data_ptr() | targets_prop.data_ptr() | ign_prop.data_ptr()
            | vf_c.data_ptr() | sw_c.data_ptr() | ow_ptr.data_ptr() | w_out_ptr.data_ptr()
        )
        std_bufs = ow_ptr.dtype is torch.float32
    bypass = comp or _has_triton_hooks() or ((ptr_or & 15) != 0) or (not std_bufs)

    flags_bits = int(has_ign) | (int(use_outer_w) << 1)
    base_k = (
        dev.index, logits_prop.dtype, targets_prop.dtype, ign_prop.dtype,
        bsz, t_prop, h, w, r, slb, slt, slh, slw, stb, stt, sth, stw, sib, sit, sih, siw, flags_bits,
    )

    vmove_u8 = _get_scratch("fl_vmove", (n_pairs, h, w), torch.uint8, dev, st, use_cache=uc)
    _launch_fast(
        (50, base_k), _q4_flicker_bmove_vert_kernel, (gx, gy, n_pairs),
        (targets_prop, ign_prop, vmove_u8, h, w, p_sub, stb, stt, sth, stw, sib, sit, sih, siw),
        lambda: {"HAS_IGN": has_ign, "RADIUS": r, "BH": BH, "BW": BW},
        4, st, bypass,
    )

    bmove_u8 = torch.empty((n_pairs, h, w), dtype=torch.uint8, device=dev, memory_format=torch.contiguous_format)
    tile_stats = _get_scratch("fl_tile_stats", (n_pairs, n_tiles, 2), torch.float32, dev, st, use_cache=uc)
    _launch_fast(
        (51, base_k), _q4_flicker_horiz_fwd_tile_kernel, (gx, gy, n_pairs),
        (
            logits_prop, vmove_u8, ign_prop, vf_c, sw_c, bmove_u8, tile_stats,
            h, w, p_sub, n_tiles, slb, slt, slh, slw, sib, sit, sih, siw,
        ),
        lambda: {"HAS_IGN": has_ign, "RADIUS": r, "BH": BH, "BW": BW},
        4, st, bypass,
    )

    pair_meta = _get_scratch("fl_pair_meta", (n_pairs, 3), torch.float32, dev, st, use_cache=uc)
    _launch_fast(
        (52, base_k), _q4_flicker_pair_reduce_kernel, (n_pairs, 1, 1),
        (tile_stats, vf_c, sw_c, pair_meta, p_sub, n_tiles),
        lambda: {"BLOCK_T": block_t},
        4, st, bypass,
    )

    pair_coeffs = torch.empty((n_pairs,), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format)
    loss_out = torch.empty((), dtype=torch.float32, device=dev)
    pw_raw_out = torch.empty((), dtype=torch.float32, device=dev)
    _launch_fast(
        (53, base_k), _q4_flicker_final_reduce_kernel, (1, 1, 1),
        (pair_meta, ow_ptr, pair_coeffs, loss_out, w_out_ptr, pw_raw_out, n_pairs),
        lambda: {"USE_OUTER_W": use_outer_w, "MULTI_PASS_P": (n_pairs > 1024), "BLOCK_P": block_p},
        4, st, bypass,
    )
    return loss_out, bmove_u8, pair_coeffs, pw_raw_out


def _exec_flicker_mask_bwd(
    grad_loss: torch.Tensor,
    logits_prop: torch.Tensor,
    bmove_u8: torch.Tensor,
    ign_prop: torch.Tensor,
    has_ign: bool,
    pair_coeffs: torch.Tensor,
    *,
    d_logits_out: torch.Tensor | None = None,
    stream: int = 0,
    compiling: bool | None = None,
    trust_bufs: bool = False,
) -> torch.Tensor:
    bsz, t_prop, _, h, w = logits_prop.shape
    dev = logits_prop.device
    p_sub = max(0, t_prop - 1)
    n_pairs = bsz * p_sub
    if n_pairs == 0:
        if d_logits_out is not None:
            d_logits_out.zero_()
            return d_logits_out
        return torch.zeros(logits_prop.shape, dtype=logits_prop.dtype, device=dev)

    if not logits_prop.is_cuda:
        dl_ref = _ref_flicker_mask_bwd(grad_loss, logits_prop, bmove_u8, ign_prop, has_ign, pair_coeffs)
        if d_logits_out is not None:
            d_logits_out.copy_(dl_ref)
            return d_logits_out
        return dl_ref

    comp = torch.compiler.is_compiling() if compiling is None else compiling
    st = stream if stream != 0 else (0 if comp else torch.cuda.current_stream(dev).cuda_stream)
    BH, BW = 16, 128
    gx, gy = triton.cdiv(w, BW), triton.cdiv(h, BH)
    n_frames = bsz * t_prop

    gl_c = grad_loss if (grad_loss.dtype is torch.float32 and grad_loss.is_contiguous()) else grad_loss.contiguous().float()
    d_logits = (
        d_logits_out
        if d_logits_out is not None
        else torch.empty(logits_prop.shape, dtype=logits_prop.dtype, device=dev, memory_format=torch.contiguous_format)
    )
    slb, slt, _, slh, slw = logits_prop.stride()
    dlb, dlt, _, dlh, dlw = d_logits.stride()
    if has_ign:
        sib, sit, _, sih, siw = ign_prop.stride()
    else:
        sib = sit = sih = siw = 0

    if trust_bufs:
        ptr_or = logits_prop.data_ptr() | ign_prop.data_ptr() | gl_c.data_ptr() | d_logits.data_ptr()
    else:
        ptr_or = (
            logits_prop.data_ptr() | bmove_u8.data_ptr() | ign_prop.data_ptr()
            | pair_coeffs.data_ptr() | gl_c.data_ptr() | d_logits.data_ptr()
        )
    bypass = comp or _has_triton_hooks() or ((ptr_or & 15) != 0)
    ck_key = (
        54, dev.index, logits_prop.dtype, ign_prop.dtype, d_logits.dtype,
        bsz, t_prop, h, w, slb, slt, slh, slw, sib, sit, sih, siw, dlb, dlt, dlh, dlw, int(has_ign),
    )
    _launch_fast(
        ck_key, _q4_flicker_mask_bwd_kernel, (gx, gy, n_frames),
        (
            logits_prop, bmove_u8, ign_prop, pair_coeffs, gl_c, d_logits,
            h, w, t_prop, slb, slt, slh, slw, sib, sit, sih, siw, dlb, dlt, dlh, dlw,
        ),
        lambda: {"HAS_IGN": has_ign, "BH": BH, "BW": BW},
        4, st, bypass,
    )
    return d_logits


# ---------------------------------------------------------------------------
# Lean Eager `torch.autograd.Function` Wrappers (Zero `GeneratedBackward` Overhead!)
# ---------------------------------------------------------------------------
class _VOSQ4PixelCoreFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, *args: Any):
        out = _exec_pixel_core_fwd(*args)
        (
            logits_sub, targets_sub, ign_sub, has_ign, occ_sub, has_occ, dist_sub, has_dist, vf_sub, sw,
            gt_vis_ov, has_gv_ov, scale_w_ov, has_sw_ov,
            ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf, tv_alpha_buf, tv_beta_buf,
            dice_eps_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf,
            scale_max_buf, dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_k_buf,
            dist_topk_blend_buf, occ_pw_buf, occ_fg_buf, _lov_seed_buf,
            ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
            lovasz_error_ordered, do_ohem, enable_boundary, use_ohem_ls, do_tversky,
            do_bd_tversky, do_empty, do_joint_empty, do_lovasz, do_dist, do_dist_topk, do_occ, do_occ_focal,
            is_soft_targets, lightweight,
        ) = args
        losses8, gt_vis_2d, scale_w_2d, meta, imeta, band_u8, lov_idx_sorted, lov_dz_sorted, dist_clean_u8 = out
        ctx.save_for_backward(
            logits_sub, targets_sub, ign_sub, occ_sub, dist_sub, vf_sub, sw, gt_vis_ov, scale_w_ov,
            meta, imeta, band_u8, lov_idx_sorted, lov_dz_sorted, dist_clean_u8,
            ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf, tv_alpha_buf, tv_beta_buf,
            dice_eps_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
            dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_k_buf, dist_topk_blend_buf,
            occ_pw_buf, occ_fg_buf,
        )
        ctx.flags = (
            has_ign, has_occ, has_dist, has_gv_ov, has_sw_ov, ohem_min_pixels, boundary_radius,
            empty_topk_pixels, lovasz_num_points, dist_guard_radius, lovasz_error_ordered, do_ohem,
            enable_boundary, use_ohem_ls, do_tversky, do_bd_tversky, do_empty,
            do_joint_empty, do_lovasz, do_dist, do_dist_topk, do_occ, do_occ_focal, is_soft_targets, lightweight,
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
            dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_k_buf, dist_topk_blend_buf,
            occ_pw_buf, occ_fg_buf,
        ) = ctx.saved_tensors
        (
            has_ign, has_occ, has_dist, has_gv_ov, has_sw_ov, ohem_min_pixels, boundary_radius,
            empty_topk_pixels, lovasz_num_points, dist_guard_radius, lovasz_error_ordered, do_ohem,
            enable_boundary, use_ohem_ls, do_tversky, do_bd_tversky, do_empty,
            do_joint_empty, do_lovasz, do_dist, do_dist_topk, do_occ, do_occ_focal, is_soft_targets, lightweight,
        ) = ctx.flags
        d_logits, d_occ = _exec_pixel_core_bwd(
            grad_losses8,
            logits_sub, targets_sub, ign_sub, has_ign, occ_sub, has_occ, dist_sub, has_dist, vf_sub, sw,
            gt_vis_ov, has_gv_ov, scale_w_ov, has_sw_ov,
            meta, imeta, band_u8, lov_idx_sorted, lov_dz_sorted, dist_clean_u8,
            ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf, tv_alpha_buf, tv_beta_buf,
            dice_eps_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
            dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_k_buf, dist_topk_blend_buf,
            occ_pw_buf, occ_fg_buf,
            ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
            lovasz_error_ordered, do_ohem, enable_boundary, use_ohem_ls, do_tversky,
            do_bd_tversky, do_empty, do_joint_empty, do_lovasz, do_dist, do_dist_topk, do_occ, do_occ_focal,
            is_soft_targets, lightweight,
        )
        grads: list[Any] = [None] * 54
        grads[0] = d_logits
        if has_occ and occ_sub.requires_grad:
            grads[4] = d_occ
        return tuple(grads)


class _VOSQ4LwV2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, *args: Any):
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
        dist_min_px_buf: torch.Tensor,
        dist_topk_k_buf: torch.Tensor,
        dist_topk_blend_buf: torch.Tensor,
        occ_pw_buf: torch.Tensor,
        occ_fg_buf: torch.Tensor,
        recon_w_buf: torch.Tensor,
        lov_seed_buf: torch.Tensor,
        cfg: tuple[Any, ...],
    ):
        (
            has_ign, need_occ, do_dist, do_dist_topk, do_prompt_recon,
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

        main_total = torch.empty((), dtype=torch.float32, device=dev)
        losses8, gt_vis_2d, scale_w_2d, meta, imeta, band_u8, lov_idx, lov_dz, dist_clean_u8 = _exec_pixel_core_fwd(
            logits_prop, targets_prop, ign_prop, has_ign, occ_sub, need_occ, dist_prop, do_dist,
            vf_prop, sw, empty_f, False, empty_f, False,
            ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf, tv_alpha_buf, tv_beta_buf,
            dice_eps_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
            dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_k_buf, dist_topk_blend_buf,
            occ_pw_buf, occ_fg_buf, lov_seed_buf,
            ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
            lovasz_error_ordered, do_ohem, enable_boundary, use_ohem_ls, do_tversky, do_bd_tversky,
            do_empty, do_jemp, do_lovasz, do_dist, do_dist_topk, do_occ, do_occ_focal, False, False,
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
            main_total.add_(recon_weighted)
        else:
            recon_raw = empty_f[0]
            lw_meta = lw_imeta = lw_coeffs = empty_f

        ctx.save_for_backward(
            logits_in, occ_in, targets_in, ign_full, dist_full, vf_prop, vf_t0, sw, eff_w8_buf,
            meta, imeta, band_u8, lov_idx, lov_dz, dist_clean_u8,
            lw_meta, lw_imeta, lw_coeffs,
            ohem_w_buf, ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf, tv_w_buf, tv_alpha_buf, tv_beta_buf,
            dice_eps_buf, emp_w_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
            dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_k_buf, dist_topk_blend_buf,
            occ_pw_buf, occ_fg_buf, recon_w_buf,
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
            dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_k_buf, dist_topk_blend_buf,
            occ_pw_buf, occ_fg_buf, recon_w_buf,
        ) = ctx.saved_tensors
        (
            has_ign, need_occ, do_dist, do_dist_topk, do_prompt_recon,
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
                dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_k_buf, dist_topk_blend_buf,
                occ_pw_buf, occ_fg_buf,
                ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
                lovasz_error_ordered, do_ohem if want_dl else False, enable_boundary, use_ohem_ls,
                do_tversky if want_dl else False, do_bd_tversky if want_dl else False,
                do_empty if want_dl else False, do_jemp, do_lovasz if want_dl else False,
                do_dist if want_dl else False, do_dist_topk if want_dl else False, do_occ, do_occ_focal, False, False,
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

        return (d_logits_full, d_occ_full) + (None,) * 32


class _VOSQ4AuxLwFn(torch.autograd.Function):
    """Fused full-tensor eager autograd node for native-res aux supervision (`0` SliceBackward0, `0` mul!)."""

    @staticmethod
    def forward(
        ctx: Any,
        aux_in: torch.Tensor,
        targets_prop: torch.Tensor,
        ign_prop: torch.Tensor,
        ign_native: torch.Tensor,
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
        (
            has_ign, use_src_ign_native, ha, wa, empty_topk_pixels,
            do_ohem, use_ohem_ls, do_tversky, do_empty, outer_scale, stream, use_cache,
        ) = cfg
        dev = aux_in.device
        empty_f = _get_dummies(dev, use_cache=use_cache)[0]
        t_aux, ign_aux_buf = _exec_downsample_aux(targets_prop, ign_prop, has_ign, ha, wa, stream=stream, compiling=False)
        ign_in = ign_native if (has_ign and use_src_ign_native) else (ign_aux_buf if has_ign else empty_f)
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
        (
            has_ign, _use_src_ign_native, _ha, _wa, empty_topk_pixels,
            do_ohem, use_ohem_ls, do_tversky, do_empty, outer_scale, _st, _uc,
        ) = ctx.cfg
        if not aux_in.requires_grad:
            return (None,) * 23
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
        return (d_aux_full,) + (None,) * 22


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


class _VOSQ4FlickerMaskFn(torch.autograd.Function):
    """Fused full-tensor eager autograd node for Gen 9 GT-gated static-support Charbonnier mask flicker (`0` SliceBackward0, `0` atomics!)."""

    @staticmethod
    def forward(
        ctx: Any,
        logits_in: torch.Tensor,
        targets_in: torch.Tensor,
        ign_full: torch.Tensor,
        vf_prop: torch.Tensor,
        sw: torch.Tensor,
        eff_flicker_w_buf: torch.Tensor,
        cfg: tuple[Any, ...],
    ):
        has_ign, guard_radius, stream, use_cache = cfg
        dev = logits_in.device
        empty_f = _get_dummies(dev, use_cache=use_cache)[0]
        ign_prop = ign_full[:, 1:] if has_ign else empty_f
        weighted_out = torch.empty((), dtype=torch.float32, device=dev)
        raw_loss, bmove_u8, pair_coeffs, pw_raw = _exec_flicker_mask_fwd(
            logits_in[:, 1:], targets_in[:, 1:], ign_prop, has_ign, vf_prop, sw, guard_radius,
            outer_w_buf=eff_flicker_w_buf, weighted_out=weighted_out,
            stream=stream, use_cache=use_cache, compiling=False, trust_bufs=True,
        )
        ctx.save_for_backward(logits_in, bmove_u8, ign_full, pair_coeffs)
        ctx.cfg = cfg
        ctx.mark_non_differentiable(raw_loss, pw_raw)
        return weighted_out, raw_loss, pw_raw

    @staticmethod
    def backward(ctx: Any, grad_weighted: torch.Tensor, _g_raw: Any, _g_pw: Any):
        logits_in, bmove_u8, ign_full, pair_coeffs = ctx.saved_tensors
        has_ign, _guard_radius, _st, _uc = ctx.cfg
        if not logits_in.requires_grad:
            return (None,) * 7
        dev = logits_in.device
        uc = _can_use_cache(dev, False)
        st = torch.cuda.current_stream(dev).cuda_stream if logits_in.is_cuda else 0
        empty_f = _get_dummies(dev, use_cache=uc)[0]
        ign_prop = ign_full[:, 1:] if has_ign else empty_f
        d_logits_full = torch.empty(logits_in.shape, dtype=logits_in.dtype, device=dev, memory_format=torch.contiguous_format)
        d_logits_full[:, 0].zero_()
        _exec_flicker_mask_bwd(
            grad_weighted, logits_in[:, 1:], bmove_u8, ign_prop, has_ign, pair_coeffs,
            d_logits_out=d_logits_full[:, 1:], stream=st, compiling=False, trust_bufs=True,
        )
        return (d_logits_full,) + (None,) * 6


def _exec_proto_prep_masks(
    y_area: torch.Tensor,
    ign_low: torch.Tensor,
    has_ign: bool,
    d_area: torch.Tensor,
    has_dist: bool,
    cell_area: float,
    *,
    stream: int = 0,
    compiling: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, t_len, _, hp, wp = y_area.shape
    dev = y_area.device
    n_tok = hp * wp
    n_bt = bsz * t_len
    can_triton = y_area.is_cuda and (n_bt > 0) and (n_tok > 0) and (n_tok <= 4096)
    if not can_triton:
        with torch.no_grad():
            y4 = y_area.detach().float().reshape(n_bt, 1, hp, wp)
            if has_ign:
                ig4_raw = ign_low.detach().float().reshape(n_bt, 1, hp, wp)
                ig4_c = torch.where(torch.isfinite(ig4_raw), ig4_raw.clamp(0.0, 1.0), torch.ones_like(ig4_raw))
                v4: torch.Tensor | None = 1.0 - ig4_c
                y4 = torch.where(v4 > 0.0, y4, torch.zeros_like(y4))
            else:
                v4 = None
            y_full_sum = y4.sum(dim=(-2, -1), keepdim=True) * float(cell_area)
            y_any = (y4 > (0.5 / max(1.0, float(cell_area)))).float()
            ys4 = torch.where(
                y4.sum(dim=(-2, -1), keepdim=True) >= 0.25,
                y4,
                torch.where(y_full_sum >= 4.0, torch.maximum(y4, y_any), y4),
            )
            if v4 is not None:
                ys4 = torch.where(v4 > 0.0, ys4 * v4, torch.zeros_like(ys4))
            ydil = F.max_pool2d((ys4 > 0.05).float(), kernel_size=3, stride=1, padding=1)
            bg_g = 1.0 - ydil
            bg_s = (ys4 <= 0.05).float()
            if v4 is not None:
                bg_g = bg_g * v4
                bg_s = bg_s * v4
            bg4 = torch.where(bg_g.sum(dim=(-2, -1), keepdim=True) > 0.5, bg_g, bg_s)
            if has_dist:
                d4 = d_area.detach().float().reshape(n_bt, 1, hp, wp)
                if v4 is not None:
                    d4 = torch.where(v4 > 0.0, d4, torch.zeros_like(d4))
                d_full_sum = d4.sum(dim=(-2, -1), keepdim=True) * float(cell_area)
                d_any = (d4 > (0.5 / max(1.0, float(cell_area)))).float()
                ds4 = torch.where(
                    d4.sum(dim=(-2, -1), keepdim=True) >= 0.25,
                    d4,
                    torch.where(d_full_sum >= 4.0, torch.maximum(d4, d_any), d4),
                )
                ds4 = ds4 * (ys4 < 0.25).float()
                if v4 is not None:
                    ds4 = torch.where(v4 > 0.0, ds4 * v4, torch.zeros_like(ds4))
                neg4 = torch.where(ds4.sum(dim=(-2, -1), keepdim=True) > 0.05, ds4, bg4)
            else:
                neg4 = bg4
        return (
            ys4.reshape(bsz, t_len, n_tok).contiguous(),
            neg4.reshape(bsz, t_len, n_tok).contiguous(),
        )

    comp = torch.compiler.is_compiling() if compiling is None else compiling
    st = stream if stream != 0 else (0 if comp else torch.cuda.current_stream(dev).cuda_stream)
    ya_c = y_area if (y_area.dtype is torch.float32 and y_area.is_contiguous()) else y_area.contiguous().float()
    ig_c = (
        ign_low
        if (has_ign and ign_low.dtype is torch.float32 and ign_low.is_contiguous())
        else (ign_low.contiguous().float() if has_ign else ya_c)
    )
    da_c = (
        d_area
        if (has_dist and d_area.dtype is torch.float32 and d_area.is_contiguous())
        else (d_area.contiguous().float() if has_dist else ya_c)
    )
    y_out = torch.empty((bsz, t_len, n_tok), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format)
    neg_out = torch.empty((bsz, t_len, n_tok), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format)
    block_n = _pad_pow2(n_tok, 64)
    bypass = comp or _has_triton_hooks() or (((ya_c.data_ptr() | ig_c.data_ptr() | da_c.data_ptr()) & 15) != 0)
    ck_key = (60, dev.index, bsz, t_len, hp, wp, block_n, int(has_ign), int(has_dist))
    _launch_fast(
        ck_key, _q4_proto_prep_masks_kernel, (n_bt, 1, 1),
        (ya_c, ig_c, da_c, y_out, neg_out, hp, wp, n_tok, float(cell_area)),
        lambda: {"HAS_IGN": has_ign, "HAS_DIST": has_dist, "BLOCK_N": block_n},
        4, st, bypass,
    )
    return y_out, neg_out


def _exec_proto_stage_fwd(
    q_prop: torch.Tensor,
    k_t0: torch.Tensor,
    y_t0: torch.Tensor,
    y_prop: torch.Tensor,
    neg_prop: torch.Tensor,
    vf_prop: torch.Tensor,
    sw: torch.Tensor,
    m_same_buf: torch.Tensor,
    m_anc_buf: torch.Tensor,
    *,
    outer_w_buf: torch.Tensor | None = None,
    outer_scale: float = 1.0,
    weighted_out: torch.Tensor | None = None,
    stream: int = 0,
    use_cache: bool | None = None,
    compiling: bool | None = None,
    trust_bufs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, t_prop, n_tok, c_dim = q_prop.shape
    dev = q_prop.device
    n_frames = bsz * t_prop
    use_outer_w = (outer_w_buf is not None) and (weighted_out is not None)
    can_triton = q_prop.is_cuda and (n_frames > 0) and (n_tok > 0) and (c_dim > 0) and (c_dim <= 512)
    if not can_triton:
        with torch.no_grad():
            yt0 = y_t0.detach().float()
            yp = y_prop.detach().float()
            np = neg_prop.detach().float()
            vf_raw = vf_prop.detach().float()
            vf_s = torch.where(torch.isfinite(vf_raw), vf_raw.clamp(0.0, 1.0), torch.zeros_like(vf_raw))
            sw_raw = sw.detach().float()
            sw_s = torch.where(torch.isfinite(sw_raw) & (sw_raw > 0.0), sw_raw, torch.zeros_like(sw_raw))
            fw = vf_s * sw_s.view(bsz, 1)
            frame_act = fw > 0.0
            batch_act = frame_act.any(dim=1)
            q_tok_act = frame_act.unsqueeze(-1) & ((yp > 0.0) | (np > 0.0))
            k_tok_act = batch_act.unsqueeze(-1) & (yt0 > 0.0)
            qf = torch.where(q_tok_act.unsqueeze(-1), q_prop.detach().float(), torch.zeros_like(q_prop, dtype=torch.float32))
            kf = torch.where(k_tok_act.unsqueeze(-1), k_t0.detach().float(), torch.zeros_like(k_t0, dtype=torch.float32))
            qu = _safe_l2_normalize(qf, dim=-1)
            ku = _safe_l2_normalize(kf, dim=-1)
            yt0_m = torch.where(batch_act.unsqueeze(-1), yt0, torch.zeros_like(yt0))
            yp_m = torch.where(frame_act.unsqueeze(-1), yp, torch.zeros_like(yp))
            np_m = torch.where(frame_act.unsqueeze(-1), np, torch.zeros_like(np))
            k_sum = torch.einsum("bn,bnc->bc", yt0_m, ku)
            q_fg_sum = torch.einsum("btn,btnc->btc", yp_m, qu)
            q_ng_sum = torch.einsum("btn,btnc->btc", np_m, qu)
            ks2 = (k_sum * k_sum).sum(dim=-1, keepdim=True)
            kinv = torch.rsqrt(ks2.clamp(min=1.0e-12))
            kt = k_sum * kinv
            fgs2 = (q_fg_sum * q_fg_sum).sum(dim=-1, keepdim=True)
            fginv = torch.rsqrt(fgs2.clamp(min=1.0e-12))
            qfg = q_fg_sum * fginv
            ngs2 = (q_ng_sum * q_ng_sum).sum(dim=-1, keepdim=True)
            nginv = torch.rsqrt(ngs2.clamp(min=1.0e-12))
            qng = q_ng_sum * nginv
            has_anc = (yt0_m.sum(dim=-1) > 0.05).float().unsqueeze(1)
            has_fg = (yp_m.sum(dim=-1) > 0.05).float()
            has_neg = (np_m.sum(dim=-1) > 0.05).float()
            cos_same = (qfg * qng).sum(dim=-1)
            cos_anc = (kt.unsqueeze(1) * qng).sum(dim=-1)
            r_same = F.relu(cos_same - m_same_buf.detach().float())
            r_anc = F.relu(cos_anc - m_anc_buf.detach().float())
            fw_raw = fw.sum()
            fw_sum = fw_raw.clamp(min=1.0)
            any_v = (fw_raw > 0.0).float()
            fp = 0.5 * (has_fg * has_neg) * r_same.square() + 0.5 * (has_anc * has_neg) * r_anc.square()
            loss = torch.where(
                any_v > 0.0,
                torch.where(frame_act, fp * fw, torch.zeros_like(fp)).sum() / fw_sum,
                torch.zeros((), dtype=torch.float32, device=dev),
            ).clone(memory_format=torch.contiguous_format)
            ext_w = (outer_w_buf.detach().float() * float(outer_scale)) if use_outer_w else 1.0
            if use_outer_w:
                assert weighted_out is not None
                weighted_out.copy_(loss * ext_w)
            sc = torch.where(frame_act & (any_v > 0.0), (fw / fw_sum) * ext_w, torch.zeros_like(fw))
            s_same = (sc * has_fg * has_neg * r_same).unsqueeze(-1)
            s_anc = (sc * has_anc * has_neg * r_anc).unsqueeze(-1)
            d_qfg_u = s_same * qng
            g_qfg = torch.where(fgs2 <= 1.0e-12, d_qfg_u * fginv, (d_qfg_u - (d_qfg_u * qfg).sum(dim=-1, keepdim=True) * qfg) * fginv)
            d_qng_u = s_same * qfg + s_anc * kt.unsqueeze(1)
            g_qng = torch.where(ngs2 <= 1.0e-12, d_qng_u * nginv, (d_qng_u - (d_qng_u * qng).sum(dim=-1, keepdim=True) * qng) * nginv)
            d_k_u = (s_anc * qng).sum(dim=1)
            g_k = torch.where(ks2 <= 1.0e-12, d_k_u * kinv, (d_k_u - (d_k_u * kt).sum(dim=-1, keepdim=True) * kt) * kinv)
        return (
            loss,
            g_qfg.reshape(n_frames, c_dim).contiguous(),
            g_qng.reshape(n_frames, c_dim).contiguous(),
            g_k.reshape(bsz, c_dim).contiguous(),
        )

    comp = torch.compiler.is_compiling() if compiling is None else compiling
    uc = _can_use_cache(dev, comp) if use_cache is None else use_cache
    st = stream if stream != 0 else (0 if comp else torch.cuda.current_stream(dev).cuda_stream)
    df32, _, _ = _get_dummies(dev, use_cache=uc)

    yt0_c = _as_f32_flat_contig(y_t0, bsz * n_tok)
    yp_c = _as_f32_flat_contig(y_prop, n_frames * n_tok)
    np_c = _as_f32_flat_contig(neg_prop, n_frames * n_tok)
    vf_c = _as_f32_flat_contig(vf_prop, n_frames)
    sw_c = _as_f32_flat_contig(sw, bsz)
    fw_2d = (vf_c.view(bsz, t_prop) > 0.0) & (sw_c.view(bsz, 1) > 0.0)
    fw_act_c = fw_2d.to(dtype=torch.float32).reshape(n_frames).contiguous()
    k_act_c = fw_2d.any(dim=1).to(dtype=torch.float32).contiguous()
    ow_ptr = outer_w_buf if use_outer_w else df32
    w_out_ptr = weighted_out if use_outer_w else df32

    sqb, sqt, sqn, sqc = q_prop.stride()
    skb, skn, skc = k_t0.stride()
    block_c = _pad_pow2(c_dim, 16)
    block_n = 64 if block_c <= 32 else (32 if block_c <= 128 else 16)

    if trust_bufs:
        ptr_or = q_prop.data_ptr() | k_t0.data_ptr() | yt0_c.data_ptr() | yp_c.data_ptr() | np_c.data_ptr() | fw_act_c.data_ptr() | k_act_c.data_ptr() | vf_c.data_ptr() | sw_c.data_ptr()
        std_bufs = True
    else:
        ptr_or = (
            q_prop.data_ptr() | k_t0.data_ptr() | yt0_c.data_ptr() | yp_c.data_ptr() | np_c.data_ptr()
            | fw_act_c.data_ptr() | k_act_c.data_ptr() | vf_c.data_ptr() | sw_c.data_ptr()
            | m_same_buf.data_ptr() | m_anc_buf.data_ptr() | ow_ptr.data_ptr() | w_out_ptr.data_ptr()
        )
        std_bufs = (m_same_buf.dtype is torch.float32 and m_anc_buf.dtype is torch.float32 and ow_ptr.dtype is torch.float32)
    bypass = comp or _has_triton_hooks() or ((ptr_or & 15) != 0) or (not std_bufs)

    base_k = (
        dev.index, q_prop.dtype, k_t0.dtype, bsz, t_prop, n_tok, c_dim, block_n, block_c,
        sqb, sqt, sqn, sqc, skb, skn, skc, int(use_outer_w),
    )

    q_tgt_u = _get_scratch("pr_q_tgt_u", (n_frames, c_dim), torch.float32, dev, st, use_cache=uc)
    q_neg_u = _get_scratch("pr_q_neg_u", (n_frames, c_dim), torch.float32, dev, st, use_cache=uc)
    k_tgt_u = _get_scratch("pr_k_tgt_u", (bsz, c_dim), torch.float32, dev, st, use_cache=uc)
    q_meta = _get_scratch("pr_q_meta", (n_frames, 6), torch.float32, dev, st, use_cache=uc)
    k_meta = _get_scratch("pr_k_meta", (bsz, 3), torch.float32, dev, st, use_cache=uc)
    _launch_fast(
        (61, base_k), _q4_proto_pool_fwd_kernel, (bsz + n_frames, 1, 1),
        (
            q_prop, k_t0, yt0_c, yp_c, np_c, fw_act_c, k_act_c, q_tgt_u, q_neg_u, k_tgt_u, q_meta, k_meta,
            bsz, t_prop, n_tok, c_dim, sqb, sqt, sqn, sqc, skb, skn, skc,
        ),
        lambda: {"BLOCK_N": block_n, "BLOCK_C": block_c},
        4, st, bypass,
    )

    g_q_tgt = torch.empty((n_frames, c_dim), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format)
    g_q_neg = torch.empty((n_frames, c_dim), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format)
    g_k_tgt = torch.empty((bsz, c_dim), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format)
    loss_out = torch.empty((), dtype=torch.float32, device=dev)
    _launch_fast(
        (62, base_k), _q4_proto_reduce_fwd_kernel, (1, 1, 1),
        (
            q_tgt_u, q_neg_u, k_tgt_u, q_meta, k_meta, vf_c, sw_c, m_same_buf, m_anc_buf,
            ow_ptr, float(outer_scale), g_q_tgt, g_q_neg, g_k_tgt, loss_out, w_out_ptr,
            bsz, t_prop, c_dim,
        ),
        lambda: {"USE_OUTER_W": use_outer_w, "BLOCK_C": block_c},
        4, st, bypass,
    )
    return loss_out, g_q_tgt, g_q_neg, g_k_tgt


def _exec_proto_stage_bwd(
    grad_loss: torch.Tensor,
    q_prop: torch.Tensor,
    k_t0: torch.Tensor,
    y_t0: torch.Tensor,
    y_prop: torch.Tensor,
    neg_prop: torch.Tensor,
    g_q_tgt: torch.Tensor,
    g_q_neg: torch.Tensor,
    g_k_tgt: torch.Tensor,
    *,
    do_q_grad: bool = True,
    do_k_grad: bool = True,
    d_q_out: torch.Tensor | None = None,
    d_k_out: torch.Tensor | None = None,
    stream: int = 0,
    compiling: bool | None = None,
    trust_bufs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, t_prop, n_tok, c_dim = q_prop.shape
    dev = q_prop.device
    n_frames = bsz * t_prop
    can_triton = q_prop.is_cuda and (n_frames > 0) and (n_tok > 0) and (c_dim > 0) and (c_dim <= 512)
    if not can_triton:
        g_s = grad_loss.detach().float()
        if do_q_grad:
            g_qu = (
                y_prop.detach().float().unsqueeze(-1) * (g_q_tgt.detach().float().reshape(bsz, t_prop, 1, c_dim) * g_s)
                + neg_prop.detach().float().unsqueeze(-1) * (g_q_neg.detach().float().reshape(bsz, t_prop, 1, c_dim) * g_s)
            )
            q_live = g_qu.abs().sum(dim=-1, keepdim=True) > 0.0
            qf = torch.where(q_live, q_prop.detach().float(), torch.zeros_like(q_prop, dtype=torch.float32))
            s2 = (qf * qf).sum(dim=-1, keepdim=True)
            r = torch.rsqrt(s2.clamp(min=1.0e-12))
            qu = qf * r
            dq_raw = torch.where(s2 <= 1.0e-12, g_qu * r, (g_qu - (g_qu * qu).sum(dim=-1, keepdim=True) * qu) * r)
            dq_ref = torch.where(q_live, dq_raw, torch.zeros_like(dq_raw)).to(q_prop.dtype)
            if d_q_out is not None:
                d_q_out.copy_(dq_ref)
                dq = d_q_out
            else:
                dq = dq_ref.contiguous()
        else:
            dq = d_q_out if d_q_out is not None else torch.zeros(q_prop.shape, dtype=q_prop.dtype, device=dev)
        if do_k_grad:
            g_ku = y_t0.detach().float().unsqueeze(-1) * (g_k_tgt.detach().float().reshape(bsz, 1, c_dim) * g_s)
            k_live = g_ku.abs().sum(dim=-1, keepdim=True) > 0.0
            kf = torch.where(k_live, k_t0.detach().float(), torch.zeros_like(k_t0, dtype=torch.float32))
            s2 = (kf * kf).sum(dim=-1, keepdim=True)
            r = torch.rsqrt(s2.clamp(min=1.0e-12))
            ku = kf * r
            dk_raw = torch.where(s2 <= 1.0e-12, g_ku * r, (g_ku - (g_ku * ku).sum(dim=-1, keepdim=True) * ku) * r)
            dk_ref = torch.where(k_live, dk_raw, torch.zeros_like(dk_raw)).to(k_t0.dtype)
            if d_k_out is not None:
                d_k_out.copy_(dk_ref)
                dk = d_k_out
            else:
                dk = dk_ref.contiguous()
        else:
            dk = d_k_out if d_k_out is not None else torch.zeros(k_t0.shape, dtype=k_t0.dtype, device=dev)
        return dq, dk

    comp = torch.compiler.is_compiling() if compiling is None else compiling
    st = stream if stream != 0 else (0 if comp else torch.cuda.current_stream(dev).cuda_stream)
    yt0_c = _as_f32_flat_contig(y_t0, bsz * n_tok)
    yp_c = _as_f32_flat_contig(y_prop, n_frames * n_tok)
    np_c = _as_f32_flat_contig(neg_prop, n_frames * n_tok)
    gl_c = grad_loss if (grad_loss.dtype is torch.float32 and grad_loss.is_contiguous()) else grad_loss.contiguous().float()
    d_q = (
        d_q_out
        if d_q_out is not None
        else (
            torch.empty(q_prop.shape, dtype=q_prop.dtype, device=dev, memory_format=torch.contiguous_format)
            if do_q_grad
            else torch.zeros(q_prop.shape, dtype=q_prop.dtype, device=dev)
        )
    )
    d_k = (
        d_k_out
        if d_k_out is not None
        else (
            torch.empty(k_t0.shape, dtype=k_t0.dtype, device=dev, memory_format=torch.contiguous_format)
            if do_k_grad
            else torch.zeros(k_t0.shape, dtype=k_t0.dtype, device=dev)
        )
    )
    sqb, sqt, sqn, sqc = q_prop.stride()
    skb, skn, skc = k_t0.stride()
    dqb, dqt, dqn, dqc = d_q.stride()
    dkb, dkn, dkc = d_k.stride()
    block_c = _pad_pow2(c_dim, 16)
    block_n = 64 if block_c <= 32 else (32 if block_c <= 128 else 16)
    if trust_bufs:
        ptr_or = q_prop.data_ptr() | k_t0.data_ptr() | d_q.data_ptr() | d_k.data_ptr() | gl_c.data_ptr()
    else:
        ptr_or = (
            q_prop.data_ptr() | k_t0.data_ptr() | yt0_c.data_ptr() | yp_c.data_ptr() | np_c.data_ptr()
            | g_q_tgt.data_ptr() | g_q_neg.data_ptr() | g_k_tgt.data_ptr() | gl_c.data_ptr()
            | d_q.data_ptr() | d_k.data_ptr()
        )
    bypass = comp or _has_triton_hooks() or ((ptr_or & 15) != 0)
    ck_key = (
        63, dev.index, q_prop.dtype, k_t0.dtype, d_q.dtype, d_k.dtype,
        bsz, t_prop, n_tok, c_dim, block_n, block_c,
        sqb, sqt, sqn, sqc, skb, skn, skc, dqb, dqt, dqn, dqc, dkb, dkn, dkc,
        int(do_q_grad), int(do_k_grad),
    )
    _launch_fast(
        ck_key, _q4_proto_bwd_kernel, (triton.cdiv(n_tok, block_n), bsz + n_frames, 1),
        (
            q_prop, k_t0, yt0_c, yp_c, np_c, g_q_tgt, g_q_neg, g_k_tgt, gl_c, d_q, d_k,
            bsz, t_prop, n_tok, c_dim, sqb, sqt, sqn, sqc, skb, skn, skc, dqb, dqt, dqn, dqc, dkb, dkn, dkc,
        ),
        lambda: {"DO_Q_GRAD": do_q_grad, "DO_K_GRAD": do_k_grad, "BLOCK_N": block_n, "BLOCK_C": block_c},
        4, st, bypass,
    )
    return d_q, d_k


class _VOSQ4ProtoStageFn(torch.autograd.Function):
    """Fused full-tensor eager autograd node for 1 `L_proto` stage (`0` SliceBackward0, `0` atomics!)."""

    @staticmethod
    def forward(
        ctx: Any,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        y_t0: torch.Tensor,
        y_prop: torch.Tensor,
        neg_prop: torch.Tensor,
        vf_prop: torch.Tensor,
        sw: torch.Tensor,
        m_same_buf: torch.Tensor,
        m_anc_buf: torch.Tensor,
        outer_w_buf: torch.Tensor,
        cfg: tuple[Any, ...],
    ):
        t_len, n_tok, outer_scale, stream, use_cache = cfg
        bsz = int(y_t0.shape[0])
        t_prop = t_len - 1
        c_dim = int(q_raw.shape[-1])
        q_4d = q_raw.reshape(bsz, int(q_raw.shape[1]), n_tok, c_dim) if q_raw.ndim == 5 else q_raw
        q_sliced = int(q_4d.shape[1]) == t_len
        q_prop = q_4d[:, 1:] if q_sliced else q_4d
        if not (q_prop.stride(-2) == c_dim and q_prop.stride(-1) == 1):
            q_prop = q_prop.contiguous()

        if k_raw.ndim == 5:
            k_t0 = k_raw[:, 0].reshape(bsz, n_tok, c_dim)
            k_mode = 5
        elif k_raw.ndim == 4:
            if int(k_raw.shape[1]) in (1, t_len) and int(k_raw.shape[2]) == n_tok:
                k_t0 = k_raw[:, 0]
                k_mode = 41
            else:
                k_t0 = k_raw.reshape(bsz, n_tok, c_dim)
                k_mode = 40
        else:
            k_t0 = k_raw
            k_mode = 3
        if not (k_t0.stride(-2) == c_dim and k_t0.stride(-1) == 1):
            k_t0 = k_t0.contiguous()

        dev = q_raw.device
        weighted_out = torch.empty((), dtype=torch.float32, device=dev)
        raw_loss, g_q_tgt, g_q_neg, g_k_tgt = _exec_proto_stage_fwd(
            q_prop, k_t0, y_t0, y_prop, neg_prop, vf_prop, sw, m_same_buf, m_anc_buf,
            outer_w_buf=outer_w_buf, outer_scale=outer_scale, weighted_out=weighted_out,
            stream=stream, use_cache=use_cache, compiling=False, trust_bufs=True,
        )
        ctx.save_for_backward(q_prop, k_t0, y_t0, y_prop, neg_prop, g_q_tgt, g_q_neg, g_k_tgt)
        ctx.meta_info = (q_raw.shape, k_raw.shape, q_raw.requires_grad, k_raw.requires_grad, q_sliced, k_mode, n_tok, c_dim)
        ctx.mark_non_differentiable(raw_loss)
        return weighted_out, raw_loss

    @staticmethod
    def backward(ctx: Any, grad_weighted: torch.Tensor, _g_raw: Any):
        q_prop, k_t0, y_t0, y_prop, neg_prop, g_q_tgt, g_q_neg, g_k_tgt = ctx.saved_tensors
        q_shape, k_shape, want_q, want_k, q_sliced, k_mode, n_tok, c_dim = ctx.meta_info
        if not (want_q or want_k):
            return (None,) * 11
        dev = q_prop.device
        st = torch.cuda.current_stream(dev).cuda_stream if q_prop.is_cuda else 0
        bsz = int(y_t0.shape[0])
        if want_q:
            dq_full = torch.empty(q_shape, dtype=q_prop.dtype, device=dev, memory_format=torch.contiguous_format)
            if q_sliced:
                dq_full[:, 0].zero_()
                dq_view = dq_full[:, 1:].reshape(bsz, int(q_prop.shape[1]), n_tok, c_dim)
            else:
                dq_view = dq_full.reshape(bsz, int(q_prop.shape[1]), n_tok, c_dim)
        else:
            dq_full = None
            dq_view = None
        if want_k:
            dk_full = torch.empty(k_shape, dtype=k_t0.dtype, device=dev, memory_format=torch.contiguous_format)
            if k_mode in (5, 41):
                if int(k_shape[1]) > 1:
                    dk_full[:, 1:].zero_()
                dk_view = dk_full[:, 0].reshape(bsz, n_tok, c_dim)
            else:
                dk_view = dk_full.reshape(bsz, n_tok, c_dim)
        else:
            dk_full = None
            dk_view = None

        _exec_proto_stage_bwd(
            grad_weighted, q_prop, k_t0, y_t0, y_prop, neg_prop, g_q_tgt, g_q_neg, g_k_tgt,
            do_q_grad=want_q, do_k_grad=want_k, d_q_out=dq_view, d_k_out=dk_view,
            stream=st, compiling=False, trust_bufs=True,
        )
        return (dq_full, dk_full) + (None,) * 9


def _exec_occ_aux_fwd(
    occ_sub: torch.Tensor,
    gt_vis_prop: torch.Tensor,
    vf_prop: torch.Tensor,
    sw: torch.Tensor,
    do_fl_occ: bool,
    do_brier: bool,
    *,
    fl_occ_w_buf: torch.Tensor | None = None,
    brier_w_buf: torch.Tensor | None = None,
    weighted_out: torch.Tensor | None = None,
    stream: int = 0,
    use_cache: bool | None = None,
    compiling: bool | None = None,
    trust_bufs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, t_prop = int(occ_sub.shape[0]), int(occ_sub.shape[1])
    dev = occ_sub.device
    n_frames = bsz * t_prop
    use_outer_w = (weighted_out is not None) and (fl_occ_w_buf is not None) and (brier_w_buf is not None)
    can_triton = occ_sub.is_cuda and (n_frames > 0) and (n_frames <= 1024)
    if not can_triton:
        with torch.no_grad():
            gv = gt_vis_prop.detach().float()
            vf_raw = vf_prop.detach().float()
            vf = torch.where(torch.isfinite(vf_raw), vf_raw.clamp(0.0, 1.0), torch.zeros_like(vf_raw))
            sw_raw = sw.detach().float()
            sw_v = torch.where(torch.isfinite(sw_raw) & (sw_raw > 0.0), sw_raw, torch.zeros_like(sw_raw)).view(bsz, 1)
            fw = vf * sw_v
            f_act = fw > 0.0
            o_f = torch.where(f_act, occ_sub.detach().float(), torch.zeros_like(occ_sub, dtype=torch.float32))
            p = torch.sigmoid(o_f)
            dp_do = p * (1.0 - p)
            zero = torch.zeros((), dtype=torch.float32, device=dev)
            if do_brier and n_frames > 0:
                fw_raw = fw.sum()
                fw_sum = fw_raw.clamp(min=1.0)
                any_fw = (fw_raw > 0.0).float()
                diff_b = p - gv
                loss_b = torch.where(
                    any_fw > 0.0,
                    torch.where(f_act, fw * diff_b.square(), torch.zeros_like(diff_b)).sum() / fw_sum,
                    zero,
                )
                d_br = torch.where(
                    f_act & (any_fw > 0.0),
                    (2.0 * fw / fw_sum) * diff_b * dp_do,
                    torch.zeros_like(diff_b),
                )
            else:
                loss_b = zero
                d_br = torch.zeros((bsz, t_prop), dtype=torch.float32, device=dev)
            if do_fl_occ and t_prop > 1 and n_frames > 0:
                pw = vf[:, 1:] * vf[:, :-1] * sw_v
                p_act = pw > 0.0
                pw_raw = pw.sum()
                pw_sum = pw_raw.clamp(min=1.0)
                any_pw = (pw_raw > 0.0).float()
                pair_same_act = p_act & (gv[:, 1:] == gv[:, :-1])
                occ_raw = occ_sub.detach().float()
                o0_fl = torch.where(pair_same_act, occ_raw[:, :-1], torch.zeros_like(pw))
                o1_fl = torch.where(pair_same_act, occ_raw[:, 1:], torch.zeros_like(pw))
                p0_fl = torch.sigmoid(o0_fl)
                p1_fl = torch.sigmoid(o1_fl)
                dp = torch.where(pair_same_act, p1_fl - p0_fl, torch.zeros_like(pw))
                loss_fl = torch.where(
                    any_pw > 0.0,
                    torch.where(pair_same_act, pw * dp.square(), torch.zeros_like(dp)).sum() / pw_sum,
                    zero,
                )
                c = torch.where(
                    pair_same_act & (any_pw > 0.0),
                    (2.0 * pw / pw_sum) * dp,
                    torch.zeros_like(dp),
                )
                d_fl = torch.zeros_like(p)
                d_fl[:, 1:] = d_fl[:, 1:] + torch.where(pair_same_act, c * p1_fl * (1.0 - p1_fl), torch.zeros_like(c))
                d_fl[:, :-1] = d_fl[:, :-1] - torch.where(pair_same_act, c * p0_fl * (1.0 - p0_fl), torch.zeros_like(c))
            else:
                loss_fl = zero
                d_fl = torch.zeros((bsz, t_prop), dtype=torch.float32, device=dev)
            l2 = torch.stack([loss_fl, loss_b], dim=0).contiguous()
            d_unit = torch.stack([d_fl.reshape(n_frames), d_br.reshape(n_frames)], dim=0).contiguous()
            if use_outer_w:
                assert fl_occ_w_buf is not None and brier_w_buf is not None and weighted_out is not None
                weighted_out.copy_(
                    (fl_occ_w_buf.detach().float() * loss_fl if do_fl_occ else zero)
                    + (brier_w_buf.detach().float() * loss_b if do_brier else zero)
                )
        return l2, d_unit

    comp = torch.compiler.is_compiling() if compiling is None else compiling
    uc = _can_use_cache(dev, comp) if use_cache is None else use_cache
    st = stream if stream != 0 else (0 if comp else torch.cuda.current_stream(dev).cuda_stream)
    df32, _, _ = _get_dummies(dev, use_cache=uc)
    gv_c = _as_f32_flat_contig(gt_vis_prop, n_frames)
    vf_c = _as_f32_flat_contig(vf_prop, n_frames)
    sw_c = _as_f32_flat_contig(sw, bsz)
    sob, sot = occ_sub.stride(0), occ_sub.stride(1)
    fw_ptr = fl_occ_w_buf if use_outer_w else df32
    bw_ptr = brier_w_buf if use_outer_w else df32
    w_out_ptr = weighted_out if use_outer_w else df32
    block_f = _pad_pow2(n_frames, 16)

    if trust_bufs:
        ptr_or = occ_sub.data_ptr() | gv_c.data_ptr() | vf_c.data_ptr() | sw_c.data_ptr()
    else:
        ptr_or = occ_sub.data_ptr() | gv_c.data_ptr() | vf_c.data_ptr() | sw_c.data_ptr() | fw_ptr.data_ptr() | bw_ptr.data_ptr() | w_out_ptr.data_ptr()
    bypass = comp or _has_triton_hooks() or ((ptr_or & 15) != 0)
    ck_key = (
        64, dev.index, occ_sub.dtype, bsz, t_prop, sob, sot, block_f,
        int(do_fl_occ), int(do_brier), int(use_outer_w),
    )
    losses2 = torch.empty((2,), dtype=torch.float32, device=dev)
    d_unit = torch.empty((2, n_frames), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format)
    _launch_fast(
        ck_key, _q4_occ_aux_fwd_kernel, (1, 1, 1),
        (occ_sub, gv_c, vf_c, sw_c, fw_ptr, bw_ptr, losses2, w_out_ptr, d_unit, n_frames, t_prop, sob, sot),
        lambda: {"DO_FL_OCC": do_fl_occ, "DO_BRIER": do_brier, "USE_OUTER_W": use_outer_w, "BLOCK_F": block_f},
        4, st, bypass,
    )
    return losses2, d_unit


def _exec_occ_aux_bwd(
    grad_in: torch.Tensor,
    occ_sub: torch.Tensor,
    d_unit: torch.Tensor,
    do_fl_occ: bool,
    do_brier: bool,
    *,
    fl_occ_w_buf: torch.Tensor | None = None,
    brier_w_buf: torch.Tensor | None = None,
    d_occ_out: torch.Tensor | None = None,
    write_full_occ: bool = False,
    scalar_grad: bool = False,
    stream: int = 0,
    compiling: bool | None = None,
    trust_bufs: bool = False,
) -> torch.Tensor:
    bsz, t_prop = int(occ_sub.shape[0]), int(occ_sub.shape[1])
    dev = occ_sub.device
    n_frames = bsz * t_prop
    can_triton = occ_sub.is_cuda and (n_frames > 0) and (n_frames <= 1024)
    if not can_triton:
        if scalar_grad:
            assert fl_occ_w_buf is not None and brier_w_buf is not None
            g_tot = grad_in.detach().float()
            g0 = g_tot * fl_occ_w_buf.detach().float() if do_fl_occ else 0.0
            g1 = g_tot * brier_w_buf.detach().float() if do_brier else 0.0
        else:
            g0 = grad_in[0].detach().float() if do_fl_occ else 0.0
            g1 = grad_in[1].detach().float() if do_brier else 0.0
        do = (g0 * d_unit[0] + g1 * d_unit[1]).reshape(bsz, t_prop).to(occ_sub.dtype)
        if d_occ_out is not None:
            if write_full_occ:
                d_occ_out[:, 0].zero_()
                if d_occ_out.ndim == 3:
                    d_occ_out[:, 1:, 0].copy_(do)
                else:
                    d_occ_out[:, 1:].copy_(do)
            else:
                d_occ_out.copy_(do)
            return d_occ_out
        return do.contiguous()

    comp = torch.compiler.is_compiling() if compiling is None else compiling
    st = stream if stream != 0 else (0 if comp else torch.cuda.current_stream(dev).cuda_stream)
    df32, _, _ = _get_dummies(dev, use_cache=_can_use_cache(dev, comp))
    g_c = grad_in if (grad_in.dtype is torch.float32 and grad_in.is_contiguous()) else grad_in.contiguous().float()
    d_occ = (
        d_occ_out
        if d_occ_out is not None
        else torch.empty(occ_sub.shape, dtype=occ_sub.dtype, device=dev, memory_format=torch.contiguous_format)
    )
    sdob, sdot = d_occ.stride(0), d_occ.stride(1)
    fw_ptr = fl_occ_w_buf if scalar_grad else df32
    bw_ptr = brier_w_buf if scalar_grad else df32
    block_f = _pad_pow2(n_frames, 16)
    if trust_bufs:
        ptr_or = d_unit.data_ptr() | g_c.data_ptr() | d_occ.data_ptr()
    else:
        ptr_or = d_unit.data_ptr() | g_c.data_ptr() | d_occ.data_ptr() | fw_ptr.data_ptr() | bw_ptr.data_ptr()
    bypass = comp or _has_triton_hooks() or ((ptr_or & 15) != 0)
    ck_key = (
        65, dev.index, d_occ.dtype, bsz, t_prop, sdob, sdot, block_f,
        int(scalar_grad), int(write_full_occ), int(do_fl_occ), int(do_brier),
    )
    _launch_fast(
        ck_key, _q4_occ_aux_bwd_kernel, (1, 1, 1),
        (d_unit, g_c, fw_ptr, bw_ptr, d_occ, n_frames, t_prop, sdob, sdot),
        lambda: {
            "SCALAR_GRAD": scalar_grad, "WRITE_FULL_OCC": write_full_occ,
            "DO_FL_OCC": do_fl_occ, "DO_BRIER": do_brier, "BLOCK_F": block_f,
        },
        4, st, bypass,
    )
    return d_occ


class _VOSQ4OccAuxFn(torch.autograd.Function):
    """Fused full-tensor eager autograd node for `L_flicker_occ + L_occ_brier` (`0` SliceBackward0, 1-CTA!)."""

    @staticmethod
    def forward(
        ctx: Any,
        occ_in: torch.Tensor,
        gt_vis_prop: torch.Tensor,
        vf_prop: torch.Tensor,
        sw: torch.Tensor,
        fl_occ_w_buf: torch.Tensor,
        brier_w_buf: torch.Tensor,
        cfg: tuple[Any, ...],
    ):
        do_fl_occ, do_brier, stream, use_cache = cfg
        dev = occ_in.device
        occ_sub = occ_in[:, 1:, 0] if occ_in.ndim == 3 else occ_in[:, 1:]
        weighted_out = torch.empty((), dtype=torch.float32, device=dev)
        losses2, d_unit = _exec_occ_aux_fwd(
            occ_sub, gt_vis_prop, vf_prop, sw, do_fl_occ, do_brier,
            fl_occ_w_buf=fl_occ_w_buf, brier_w_buf=brier_w_buf, weighted_out=weighted_out,
            stream=stream, use_cache=use_cache, compiling=False, trust_bufs=True,
        )
        ctx.save_for_backward(occ_in, d_unit, fl_occ_w_buf, brier_w_buf)
        ctx.cfg = cfg
        ctx.mark_non_differentiable(losses2)
        return weighted_out, losses2

    @staticmethod
    def backward(ctx: Any, grad_weighted: torch.Tensor, _gl2: Any):
        occ_in, d_unit, fl_occ_w_buf, brier_w_buf = ctx.saved_tensors
        do_fl_occ, do_brier, _st, _uc = ctx.cfg
        if not occ_in.requires_grad:
            return (None,) * 7
        dev = occ_in.device
        st = torch.cuda.current_stream(dev).cuda_stream if occ_in.is_cuda else 0
        occ_sub = occ_in[:, 1:, 0] if occ_in.ndim == 3 else occ_in[:, 1:]
        d_occ_full = torch.empty(occ_in.shape, dtype=occ_in.dtype, device=dev, memory_format=torch.contiguous_format)
        _exec_occ_aux_bwd(
            grad_weighted, occ_sub, d_unit, do_fl_occ, do_brier,
            fl_occ_w_buf=fl_occ_w_buf, brier_w_buf=brier_w_buf,
            d_occ_out=d_occ_full, write_full_occ=True, scalar_grad=True,
            stream=st, compiling=False, trust_bufs=True,
        )
        return (d_occ_full,) + (None,) * 6


# ---------------------------------------------------------------------------
# Custom Ops (`second_opt::vos_q4_*` — Public Library `AutocastCUDA`, Contiguous Fake!)
# ---------------------------------------------------------------------------
@torch.library.custom_op("second_opt::vos_q4_downsample_aux", mutates_args=())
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


@torch.library.custom_op("second_opt::vos_q4_pixel_core_fwd", mutates_args=())
def _vos_q4_pixel_core_fwd_op(
    logits_sub: torch.Tensor, targets_sub: torch.Tensor, ign_sub: torch.Tensor, has_ign: bool,
    occ_sub: torch.Tensor, has_occ: bool, dist_sub: torch.Tensor, has_dist: bool, vf_sub: torch.Tensor, sw: torch.Tensor,
    gt_vis_ov: torch.Tensor, has_gv_ov: bool, scale_w_ov: torch.Tensor, has_sw_ov: bool,
    ohem_top_frac_buf: torch.Tensor, pos_w_buf: torch.Tensor, bd_w_buf: torch.Tensor, ls_buf: torch.Tensor,
    tv_alpha_buf: torch.Tensor, tv_beta_buf: torch.Tensor, dice_eps_buf: torch.Tensor, emp_margin_buf: torch.Tensor,
    scale_beta_buf: torch.Tensor, scale_ref_buf: torch.Tensor, scale_min_buf: torch.Tensor, scale_max_buf: torch.Tensor,
    dist_margin_buf: torch.Tensor, dist_gamma_buf: torch.Tensor, dist_min_px_buf: torch.Tensor,
    dist_topk_k_buf: torch.Tensor, dist_topk_blend_buf: torch.Tensor, occ_pw_buf: torch.Tensor, occ_fg_buf: torch.Tensor,
    lov_seed_buf: torch.Tensor,
    ohem_min_pixels: int, boundary_radius: int, empty_topk_pixels: int, lovasz_num_points: int, dist_guard_radius: int,
    lovasz_error_ordered: bool, do_ohem: bool, enable_boundary: bool, use_ohem_ls: bool,
    do_tversky: bool, do_bd_tversky: bool, do_empty: bool, do_joint_empty: bool,
    do_lovasz: bool, do_dist: bool, do_dist_topk: bool, do_occ: bool, do_occ_focal: bool,
    is_soft_targets: bool, lightweight: bool,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    return _exec_pixel_core_fwd(
        logits_sub, targets_sub, ign_sub, has_ign, occ_sub, has_occ, dist_sub, has_dist, vf_sub, sw,
        gt_vis_ov, has_gv_ov, scale_w_ov, has_sw_ov,
        ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf, tv_alpha_buf, tv_beta_buf,
        dice_eps_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf,
        scale_max_buf, dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_k_buf,
        dist_topk_blend_buf, occ_pw_buf, occ_fg_buf, lov_seed_buf,
        ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
        lovasz_error_ordered, do_ohem, enable_boundary, use_ohem_ls, do_tversky,
        do_bd_tversky, do_empty, do_joint_empty, do_lovasz, do_dist, do_dist_topk, do_occ, do_occ_focal,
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
    dist_margin_buf: torch.Tensor, dist_gamma_buf: torch.Tensor, dist_min_px_buf: torch.Tensor,
    dist_topk_k_buf: torch.Tensor, dist_topk_blend_buf: torch.Tensor, occ_pw_buf: torch.Tensor, occ_fg_buf: torch.Tensor,
    lov_seed_buf: torch.Tensor,
    ohem_min_pixels: int, boundary_radius: int, empty_topk_pixels: int, lovasz_num_points: int, dist_guard_radius: int,
    lovasz_error_ordered: bool, do_ohem: bool, enable_boundary: bool, use_ohem_ls: bool,
    do_tversky: bool, do_bd_tversky: bool, do_empty: bool, do_joint_empty: bool,
    do_lovasz: bool, do_dist: bool, do_dist_topk: bool, do_occ: bool, do_occ_focal: bool,
    is_soft_targets: bool, lightweight: bool,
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


@torch.library.custom_op("second_opt::vos_q4_pixel_core_bwd", mutates_args=())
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
    dist_margin_buf: torch.Tensor, dist_gamma_buf: torch.Tensor, dist_min_px_buf: torch.Tensor,
    dist_topk_k_buf: torch.Tensor, dist_topk_blend_buf: torch.Tensor, occ_pw_buf: torch.Tensor, occ_fg_buf: torch.Tensor,
    ohem_min_pixels: int, boundary_radius: int, empty_topk_pixels: int, lovasz_num_points: int, dist_guard_radius: int,
    lovasz_error_ordered: bool, do_ohem: bool, enable_boundary: bool, use_ohem_ls: bool,
    do_tversky: bool, do_bd_tversky: bool, do_empty: bool, do_joint_empty: bool,
    do_lovasz: bool, do_dist: bool, do_dist_topk: bool, do_occ: bool, do_occ_focal: bool,
    is_soft_targets: bool, lightweight: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _exec_pixel_core_bwd(
        grad_losses8, logits_sub, targets_sub, ign_sub, has_ign, occ_sub, has_occ, dist_sub, has_dist,
        vf_sub, sw, gt_vis_ov, has_gv_ov, scale_w_ov, has_sw_ov,
        meta, imeta, band_u8, lov_idx_sorted, lov_dz_sorted, dist_clean_u8,
        ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf, tv_alpha_buf, tv_beta_buf,
        dice_eps_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
        dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_k_buf, dist_topk_blend_buf,
        occ_pw_buf, occ_fg_buf,
        ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
        lovasz_error_ordered, do_ohem, enable_boundary, use_ohem_ls, do_tversky,
        do_bd_tversky, do_empty, do_joint_empty, do_lovasz, do_dist, do_dist_topk, do_occ, do_occ_focal,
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
        scale_max_buf, dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_k_buf,
        dist_topk_blend_buf, occ_pw_buf, occ_fg_buf, _lov_seed_buf,
        ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
        lovasz_error_ordered, do_ohem, enable_boundary, use_ohem_ls, do_tversky,
        do_bd_tversky, do_empty, do_joint_empty, do_lovasz, do_dist, do_dist_topk, do_occ, do_occ_focal,
        is_soft_targets, lightweight,
    ) = inputs
    _, _, _, meta, imeta, band_u8, lov_idx_sorted, lov_dz_sorted, dist_clean_u8 = output
    ctx.save_for_backward(
        logits_sub, targets_sub, ign_sub, occ_sub, dist_sub, vf_sub, sw, gt_vis_ov, scale_w_ov,
        meta, imeta, band_u8, lov_idx_sorted, lov_dz_sorted, dist_clean_u8,
        ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf, tv_alpha_buf, tv_beta_buf,
        dice_eps_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
        dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_k_buf, dist_topk_blend_buf,
        occ_pw_buf, occ_fg_buf,
    )
    ctx.flags = (
        has_ign, has_occ, has_dist, has_gv_ov, has_sw_ov, ohem_min_pixels, boundary_radius,
        empty_topk_pixels, lovasz_num_points, dist_guard_radius, lovasz_error_ordered, do_ohem,
        enable_boundary, use_ohem_ls, do_tversky, do_bd_tversky, do_empty,
        do_joint_empty, do_lovasz, do_dist, do_dist_topk, do_occ, do_occ_focal, is_soft_targets, lightweight,
    )


def _vos_q4_pixel_core_backward(ctx: Any, grad_losses8: torch.Tensor, *unused: Any):
    (
        logits_sub, targets_sub, ign_sub, occ_sub, dist_sub, vf_sub, sw, gt_vis_ov, scale_w_ov,
        meta, imeta, band_u8, lov_idx_sorted, lov_dz_sorted, dist_clean_u8,
        ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf, tv_alpha_buf, tv_beta_buf,
        dice_eps_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
        dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_k_buf, dist_topk_blend_buf,
        occ_pw_buf, occ_fg_buf,
    ) = ctx.saved_tensors
    (
        has_ign, has_occ, has_dist, has_gv_ov, has_sw_ov, ohem_min_pixels, boundary_radius,
        empty_topk_pixels, lovasz_num_points, dist_guard_radius, lovasz_error_ordered, do_ohem,
        enable_boundary, use_ohem_ls, do_tversky, do_bd_tversky, do_empty,
        do_joint_empty, do_lovasz, do_dist, do_dist_topk, do_occ, do_occ_focal, is_soft_targets, lightweight,
    ) = ctx.flags
    d_logits, d_occ = _vos_q4_pixel_core_bwd_op(
        grad_losses8, logits_sub, targets_sub, ign_sub, has_ign, occ_sub, has_occ, dist_sub, has_dist,
        vf_sub, sw, gt_vis_ov, has_gv_ov, scale_w_ov, has_sw_ov,
        meta, imeta, band_u8, lov_idx_sorted, lov_dz_sorted, dist_clean_u8,
        ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf, tv_alpha_buf, tv_beta_buf,
        dice_eps_buf, emp_margin_buf, scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
        dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_k_buf, dist_topk_blend_buf,
        occ_pw_buf, occ_fg_buf,
        ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
        lovasz_error_ordered, do_ohem, enable_boundary, use_ohem_ls, do_tversky,
        do_bd_tversky, do_empty, do_joint_empty, do_lovasz, do_dist, do_dist_topk, do_occ, do_occ_focal,
        is_soft_targets, lightweight,
    )
    grads: list[Any] = [None] * 54
    grads[0] = d_logits
    if has_occ and occ_sub.requires_grad:
        grads[4] = d_occ
    return tuple(grads)


_vos_q4_pixel_core_fwd_op.register_autograd(
    _vos_q4_pixel_core_backward, setup_context=_vos_q4_pixel_core_setup_ctx
)


@torch.library.custom_op("second_opt::vos_q4_lw_v2_fwd", mutates_args=())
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


@torch.library.custom_op("second_opt::vos_q4_lw_v2_bwd", mutates_args=())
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


@torch.library.custom_op("second_opt::vos_q4_s4_unc_pass1_fwd", mutates_args=())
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


@torch.library.custom_op("second_opt::vos_q4_s4_unc_pass1_bwd", mutates_args=())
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


@torch.library.custom_op("second_opt::vos_q4_flicker_mask_fwd", mutates_args=())
def _vos_q4_flicker_mask_fwd_op(
    logits_prop: torch.Tensor,
    targets_prop: torch.Tensor,
    ign_prop: torch.Tensor,
    has_ign: bool,
    vf_prop: torch.Tensor,
    sw: torch.Tensor,
    guard_radius: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _exec_flicker_mask_fwd(logits_prop, targets_prop, ign_prop, has_ign, vf_prop, sw, guard_radius)


@_vos_q4_flicker_mask_fwd_op.register_fake
def _vos_q4_flicker_mask_fwd_fake(
    logits_prop: torch.Tensor,
    targets_prop: torch.Tensor,
    ign_prop: torch.Tensor,
    has_ign: bool,
    vf_prop: torch.Tensor,
    sw: torch.Tensor,
    guard_radius: int,
):
    bsz, t_prop, _, h, w = logits_prop.shape
    dev = logits_prop.device
    n_pairs = bsz * max(0, t_prop - 1)
    if n_pairs == 0:
        return (
            torch.empty((), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
            torch.empty((1,), dtype=torch.uint8, device=dev, memory_format=torch.contiguous_format),
            torch.empty((1,), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
            torch.empty((), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        )
    return (
        torch.empty((), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_pairs, h, w), dtype=torch.uint8, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_pairs,), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
    )


@torch.library.custom_op("second_opt::vos_q4_flicker_mask_bwd", mutates_args=())
def _vos_q4_flicker_mask_bwd_op(
    grad_loss: torch.Tensor,
    logits_prop: torch.Tensor,
    bmove_u8: torch.Tensor,
    ign_prop: torch.Tensor,
    has_ign: bool,
    pair_coeffs: torch.Tensor,
) -> torch.Tensor:
    return _exec_flicker_mask_bwd(grad_loss, logits_prop, bmove_u8, ign_prop, has_ign, pair_coeffs)


@_vos_q4_flicker_mask_bwd_op.register_fake
def _vos_q4_flicker_mask_bwd_fake(grad_loss: torch.Tensor, logits_prop: torch.Tensor, *args: Any):
    return torch.empty(logits_prop.shape, dtype=logits_prop.dtype, device=logits_prop.device, memory_format=torch.contiguous_format)


def _vos_q4_flicker_mask_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, ...]) -> None:
    logits_prop, _targets_prop, ign_prop, has_ign, _vf_prop, _sw, _guard_radius = inputs
    _, bmove_u8, pair_coeffs, _pw_raw = output
    ctx.save_for_backward(logits_prop, bmove_u8, ign_prop, pair_coeffs)
    ctx.has_ign = bool(has_ign)


def _vos_q4_flicker_mask_backward(ctx: Any, grad_loss: torch.Tensor, *unused: Any):
    logits_prop, bmove_u8, ign_prop, pair_coeffs = ctx.saved_tensors
    d_logits = _vos_q4_flicker_mask_bwd_op(grad_loss, logits_prop, bmove_u8, ign_prop, ctx.has_ign, pair_coeffs)
    return (d_logits, None, None, None, None, None, None)


_vos_q4_flicker_mask_fwd_op.register_autograd(
    _vos_q4_flicker_mask_backward, setup_context=_vos_q4_flicker_mask_setup_ctx
)


@torch.library.custom_op("second_opt::vos_q4_proto_prep_masks", mutates_args=())
def _vos_q4_proto_prep_masks_op(
    y_area: torch.Tensor,
    ign_low: torch.Tensor,
    has_ign: bool,
    d_area: torch.Tensor,
    has_dist: bool,
    cell_area: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _exec_proto_prep_masks(y_area, ign_low, has_ign, d_area, has_dist, cell_area)


@_vos_q4_proto_prep_masks_op.register_fake
def _vos_q4_proto_prep_masks_fake(
    y_area: torch.Tensor,
    ign_low: torch.Tensor,
    has_ign: bool,
    d_area: torch.Tensor,
    has_dist: bool,
    cell_area: float,
):
    bsz, t_len, _, hp, wp = y_area.shape
    dev = y_area.device
    return (
        torch.empty((bsz, t_len, hp * wp), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((bsz, t_len, hp * wp), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
    )


@torch.library.custom_op("second_opt::vos_q4_proto_stage_fwd", mutates_args=())
def _vos_q4_proto_stage_fwd_op(
    q_prop: torch.Tensor,
    k_t0: torch.Tensor,
    y_t0: torch.Tensor,
    y_prop: torch.Tensor,
    neg_prop: torch.Tensor,
    vf_prop: torch.Tensor,
    sw: torch.Tensor,
    m_same_buf: torch.Tensor,
    m_anc_buf: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _exec_proto_stage_fwd(q_prop, k_t0, y_t0, y_prop, neg_prop, vf_prop, sw, m_same_buf, m_anc_buf)


@_vos_q4_proto_stage_fwd_op.register_fake
def _vos_q4_proto_stage_fwd_fake(q_prop: torch.Tensor, *args: Any):
    bsz, t_prop, _, c_dim = q_prop.shape
    dev = q_prop.device
    return (
        torch.empty((), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((bsz * t_prop, c_dim), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((bsz * t_prop, c_dim), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((bsz, c_dim), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
    )


@torch.library.custom_op("second_opt::vos_q4_proto_stage_bwd", mutates_args=())
def _vos_q4_proto_stage_bwd_op(
    grad_loss: torch.Tensor,
    q_prop: torch.Tensor,
    k_t0: torch.Tensor,
    y_t0: torch.Tensor,
    y_prop: torch.Tensor,
    neg_prop: torch.Tensor,
    g_q_tgt: torch.Tensor,
    g_q_neg: torch.Tensor,
    g_k_tgt: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _exec_proto_stage_bwd(grad_loss, q_prop, k_t0, y_t0, y_prop, neg_prop, g_q_tgt, g_q_neg, g_k_tgt)


@_vos_q4_proto_stage_bwd_op.register_fake
def _vos_q4_proto_stage_bwd_fake(grad_loss: torch.Tensor, q_prop: torch.Tensor, k_t0: torch.Tensor, *args: Any):
    return (
        torch.empty(q_prop.shape, dtype=q_prop.dtype, device=q_prop.device, memory_format=torch.contiguous_format),
        torch.empty(k_t0.shape, dtype=k_t0.dtype, device=k_t0.device, memory_format=torch.contiguous_format),
    )


def _vos_q4_proto_stage_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, ...]) -> None:
    q_prop, k_t0, y_t0, y_prop, neg_prop, _vf_prop, _sw, _m_same, _m_anc = inputs
    _, g_q_tgt, g_q_neg, g_k_tgt = output
    ctx.save_for_backward(q_prop, k_t0, y_t0, y_prop, neg_prop, g_q_tgt, g_q_neg, g_k_tgt)


def _vos_q4_proto_stage_backward(ctx: Any, grad_loss: torch.Tensor, *unused: Any):
    q_prop, k_t0, y_t0, y_prop, neg_prop, g_q_tgt, g_q_neg, g_k_tgt = ctx.saved_tensors
    dq, dk = _vos_q4_proto_stage_bwd_op(grad_loss, q_prop, k_t0, y_t0, y_prop, neg_prop, g_q_tgt, g_q_neg, g_k_tgt)
    return (dq, dk, None, None, None, None, None, None, None)


_vos_q4_proto_stage_fwd_op.register_autograd(
    _vos_q4_proto_stage_backward, setup_context=_vos_q4_proto_stage_setup_ctx
)


@torch.library.custom_op("second_opt::vos_q4_occ_aux_fwd", mutates_args=())
def _vos_q4_occ_aux_fwd_op(
    occ_sub: torch.Tensor,
    gt_vis_prop: torch.Tensor,
    vf_prop: torch.Tensor,
    sw: torch.Tensor,
    do_fl_occ: bool,
    do_brier: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _exec_occ_aux_fwd(occ_sub, gt_vis_prop, vf_prop, sw, do_fl_occ, do_brier)


@_vos_q4_occ_aux_fwd_op.register_fake
def _vos_q4_occ_aux_fwd_fake(occ_sub: torch.Tensor, *args: Any):
    bsz, t_prop = int(occ_sub.shape[0]), int(occ_sub.shape[1])
    dev = occ_sub.device
    return (
        torch.empty((2,), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((2, bsz * t_prop), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
    )


@torch.library.custom_op("second_opt::vos_q4_occ_aux_bwd", mutates_args=())
def _vos_q4_occ_aux_bwd_op(
    grad_losses2: torch.Tensor,
    occ_sub: torch.Tensor,
    d_unit: torch.Tensor,
    do_fl_occ: bool,
    do_brier: bool,
) -> torch.Tensor:
    return _exec_occ_aux_bwd(grad_losses2, occ_sub, d_unit, do_fl_occ, do_brier)


@_vos_q4_occ_aux_bwd_op.register_fake
def _vos_q4_occ_aux_bwd_fake(grad_losses2: torch.Tensor, occ_sub: torch.Tensor, *args: Any):
    return torch.empty(occ_sub.shape, dtype=occ_sub.dtype, device=occ_sub.device, memory_format=torch.contiguous_format)


def _vos_q4_occ_aux_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, ...]) -> None:
    occ_sub, _gv, _vf, _sw, do_fl_occ, do_brier = inputs
    _, d_unit = output
    ctx.save_for_backward(occ_sub, d_unit)
    ctx.flags = (bool(do_fl_occ), bool(do_brier))


def _vos_q4_occ_aux_backward(ctx: Any, grad_losses2: torch.Tensor, *unused: Any):
    occ_sub, d_unit = ctx.saved_tensors
    do_fl_occ, do_brier = ctx.flags
    d_occ = _vos_q4_occ_aux_bwd_op(grad_losses2, occ_sub, d_unit, do_fl_occ, do_brier)
    return (d_occ, None, None, None, None, None)


_vos_q4_occ_aux_fwd_op.register_autograd(
    _vos_q4_occ_aux_backward, setup_context=_vos_q4_occ_aux_setup_ctx
)


# ---------------------------------------------------------------------------
# Public `torch.library.Library` `AutocastCUDA` Registration (0 private internals!)
# ---------------------------------------------------------------------------
def _register_q4_autocast_passthrough(op_name: str, op_fn: Any) -> None:
    def _autocast_impl(*args: Any, **kwargs: Any) -> Any:
        with torch.amp.autocast("cuda", enabled=False):
            return op_fn(*args, **kwargs)

    _SECOND_OPT_Q4_AUTOCAST_LIB.impl(op_name, _autocast_impl, "AutocastCUDA")


_register_q4_autocast_passthrough("vos_q4_downsample_aux", _vos_q4_downsample_aux_op)
_register_q4_autocast_passthrough("vos_q4_pixel_core_fwd", _vos_q4_pixel_core_fwd_op)
_register_q4_autocast_passthrough("vos_q4_pixel_core_bwd", _vos_q4_pixel_core_bwd_op)
_register_q4_autocast_passthrough("vos_q4_lw_v2_fwd", _vos_q4_lw_v2_fwd_op)
_register_q4_autocast_passthrough("vos_q4_lw_v2_bwd", _vos_q4_lw_v2_bwd_op)
_register_q4_autocast_passthrough("vos_q4_s4_unc_pass1_fwd", _vos_q4_s4_unc_pass1_fwd_op)
_register_q4_autocast_passthrough("vos_q4_s4_unc_pass1_bwd", _vos_q4_s4_unc_pass1_bwd_op)
_register_q4_autocast_passthrough("vos_q4_flicker_mask_fwd", _vos_q4_flicker_mask_fwd_op)
_register_q4_autocast_passthrough("vos_q4_flicker_mask_bwd", _vos_q4_flicker_mask_bwd_op)
_register_q4_autocast_passthrough("vos_q4_proto_prep_masks", _vos_q4_proto_prep_masks_op)
_register_q4_autocast_passthrough("vos_q4_proto_stage_fwd", _vos_q4_proto_stage_fwd_op)
_register_q4_autocast_passthrough("vos_q4_proto_stage_bwd", _vos_q4_proto_stage_bwd_op)
_register_q4_autocast_passthrough("vos_q4_occ_aux_fwd", _vos_q4_occ_aux_fwd_op)
_register_q4_autocast_passthrough("vos_q4_occ_aux_bwd", _vos_q4_occ_aux_bwd_op)


# ---------------------------------------------------------------------------
# Drop-In `VOSLossQ4` Module (100% `VOSLoss` + `CompilableVOSLoss` + Gen 9 Compatible!)
# ---------------------------------------------------------------------------
_W8_INDEX: dict[str, int] = {
    "ohem_weight": 0,
    "lovasz_weight": 1,
    "tversky_weight": 2,
    "boundary_tversky_weight": 3,
    "empty_max_logit_weight": 4,
    "joint_empty_weight": 5,
    "distractor_loss_weight": 6,
    "occ_weight": 7,
}
_S4_W2_INDEX: dict[str, int] = {
    "pass1_aux_weight": 0,
    "unc_weight": 1,
}
_Q4_SCALAR_DEFAULTS: dict[str, float] = {
    "distractor_margin": 0.5,
    "distractor_gamma": 1.0,
    "distractor_topk_blend": 0.5,
    "distractor_min_pixels": 4.0,
    "proto_loss_weight": 0.0,
    "proto_margin_same": 0.25,
    "proto_margin_anc": 0.20,
    "flicker_loss_weight": 0.0,
    "flicker_occ_weight": 0.0,
    "occ_brier_weight": 0.0,
}


class VOSLossQ4(nn.Module):
    """Gen 9 Blackwell Fused `VOSLoss` drop-in replacement (`0` recompiles, `0.0` determinism, 100% FP32 accuracy)."""

    def __init__(
        self,
        base: VOSLoss | nn.Module,
        *,
        device: torch.device | str | None = None,
        compile_core: bool = False,
        mode: str = "default",
        dynamic: bool = False,
        fullgraph: bool = True,
        ohem_max_frac: float | None = None,
        lovasz_seed: int = 1337,
        fixed_lovasz_seed: bool = False,
        enable_distractor_schedule: bool = False,
        enable_proto_schedule: bool = False,
        enable_flicker_schedule: bool = False,
        enable_occ_brier_schedule: bool = False,
        distractor_topk_pixels: int | None = None,
        distractor_topk_blend: float | None = None,
        distractor_min_pixels: float | None = None,
        proto_loss_weight: float | None = None,
        proto_margin_same: float | None = None,
        proto_margin_anc: float | None = None,
        flicker_loss_weight: float | None = None,
        flicker_occ_weight: float | None = None,
        occ_brier_weight: float | None = None,
    ) -> None:
        super().__init__()
        dev = torch.device(device) if device is not None else torch.device("cpu")

        object.__setattr__(self, "_py_scalars", {})
        object.__setattr__(self, "_buffers_ready", False)
        object.__setattr__(self, "_base_v1", base if str(getattr(base, "loss_version", "v2")).lower() == "v1" else None)

        self.loss_version: str = str(getattr(base, "loss_version", "v2")).strip().lower()
        self.boundary_radius: int = int(getattr(base, "boundary_radius", 2))
        self.ohem_min_pixels: int = int(getattr(base, "ohem_min_pixels", 4096))
        self.ohem_max_frac: float | None = None if ohem_max_frac is None else float(ohem_max_frac)
        self.lovasz_num_points: int = int(getattr(base, "lovasz_num_points", 16384))
        self.lovasz_error_ordered: bool = bool(getattr(base, "lovasz_error_ordered", True))
        self.empty_topk_pixels: int = max(1, int(getattr(base, "empty_topk_pixels", 1024)))
        self.aux_native_res: bool = bool(getattr(base, "aux_native_res", True))
        self.distractor_guard_radius: int = max(0, int(getattr(base, "distractor_guard_radius", 2)))
        self.flicker_guard_radius: int = max(0, int(getattr(base, "flicker_guard_radius", _FLICKER_GUARD_RADIUS)))
        self._fixed_lovasz_seed: bool = bool(fixed_lovasz_seed)
        self._py_lov_seed: int = int(lovasz_seed)
        self._compile_core: bool = bool(compile_core)
        self._q4_native: bool = True

        explicit_overrides: dict[str, float] = {}
        if distractor_topk_blend is not None:
            explicit_overrides["distractor_topk_blend"] = max(0.0, min(1.0, float(distractor_topk_blend)))
        if distractor_min_pixels is not None:
            explicit_overrides["distractor_min_pixels"] = max(1.0, float(distractor_min_pixels))
        if proto_loss_weight is not None:
            explicit_overrides["proto_loss_weight"] = max(0.0, float(proto_loss_weight))
        if proto_margin_same is not None:
            explicit_overrides["proto_margin_same"] = float(proto_margin_same)
        if proto_margin_anc is not None:
            explicit_overrides["proto_margin_anc"] = float(proto_margin_anc)
        if flicker_loss_weight is not None:
            explicit_overrides["flicker_loss_weight"] = max(0.0, float(flicker_loss_weight))
        if flicker_occ_weight is not None:
            explicit_overrides["flicker_occ_weight"] = max(0.0, float(flicker_occ_weight))
        if occ_brier_weight is not None:
            explicit_overrides["occ_brier_weight"] = max(0.0, float(occ_brier_weight))

        for name in _VOS_Q4_SCALAR_FIELDS:
            if name in explicit_overrides:
                val = explicit_overrides[name]
            else:
                default_v = _Q4_SCALAR_DEFAULTS.get(name, 0.0)
                val = float(getattr(base, name, default_v))
                if name == "distractor_min_pixels":
                    val = max(1.0, val)
                elif name == "distractor_topk_blend":
                    val = max(0.0, min(1.0, val))
            self._py_scalars[name] = val
            self.register_buffer(
                f"_buf_{name}",
                torch.tensor(val, dtype=torch.float32, device=dev),
                persistent=False,
            )

        topk_k_init = max(
            0,
            int(distractor_topk_pixels if distractor_topk_pixels is not None else getattr(base, "distractor_topk_pixels", 0)),
        )
        object.__setattr__(self, "_py_distractor_topk_pixels", topk_k_init)
        self.register_buffer(
            "_buf_distractor_topk_pixels",
            torch.tensor(topk_k_init, dtype=torch.int32, device=dev),
            persistent=False,
        )

        w8_init = [
            self._py_scalars["ohem_weight"],
            self._py_scalars["lovasz_weight"],
            self._py_scalars["tversky_weight"],
            self._py_scalars["boundary_tversky_weight"],
            self._py_scalars["empty_max_logit_weight"],
            self._py_scalars["joint_empty_weight"],
            self._py_scalars["distractor_loss_weight"],
            self._py_scalars["occ_weight"],
        ]
        self.register_buffer("_buf_w8", torch.tensor(w8_init, dtype=torch.float32, device=dev), persistent=False)
        self.register_buffer("_buf_call_w8", torch.tensor(w8_init, dtype=torch.float32, device=dev), persistent=False)

        s4_w2_init = [self._py_scalars["pass1_aux_weight"], self._py_scalars["unc_weight"]]
        self.register_buffer("_buf_s4_w2", torch.tensor(s4_w2_init, dtype=torch.float32, device=dev), persistent=False)
        self.register_buffer("_buf_call_s4_w2", torch.tensor(s4_w2_init, dtype=torch.float32, device=dev), persistent=False)
        self.register_buffer("_buf_zero", torch.zeros((), dtype=torch.float32, device=dev), persistent=False)

        self.register_buffer(
            "_buf_call_corr_aux_weight",
            torch.tensor(self._py_scalars["corr_aux_weight"], dtype=torch.float32, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "_buf_call_pointrend_weight",
            torch.tensor(self._py_scalars["pointrend_weight"], dtype=torch.float32, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "_buf_call_proto_loss_weight",
            torch.tensor(self._py_scalars["proto_loss_weight"], dtype=torch.float32, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "_buf_call_flicker_loss_weight",
            torch.tensor(self._py_scalars["flicker_loss_weight"], dtype=torch.float32, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "_buf_call_flicker_occ_weight",
            torch.tensor(self._py_scalars["flicker_occ_weight"], dtype=torch.float32, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "_buf_call_occ_brier_weight",
            torch.tensor(self._py_scalars["occ_brier_weight"], dtype=torch.float32, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "_buf_lov_seed",
            torch.tensor(int(lovasz_seed), dtype=torch.int64, device=dev),
            persistent=False,
        )

        # Sticky pre-enable flags: schedules stay compiled with 0 Dynamo recompiles across 0.0 -> >0.0 -> 0.0 annealing!
        self._enable_boundary: bool = self._py_scalars["boundary_weight"] > 0.0
        self._enable_ohem: bool = self._py_scalars["ohem_weight"] > 0.0
        self._enable_ohem_ls: bool = self._py_scalars["ohem_label_smoothing"] > 0.0
        self._enable_lovasz: bool = self._py_scalars["lovasz_weight"] > 0.0
        self._enable_tversky: bool = self._py_scalars["tversky_weight"] > 0.0
        self._enable_bd_tversky: bool = self._py_scalars["boundary_tversky_weight"] > 0.0
        self._enable_empty: bool = self._py_scalars["empty_max_logit_weight"] > 0.0
        self._enable_prompt_recon: bool = self._py_scalars["prompt_recon_weight"] > 0.0
        self._enable_occ: bool = self._py_scalars["occ_weight"] > 0.0
        self._enable_occ_pw: bool = self._py_scalars["occ_pos_weight"] != 1.0
        self._enable_occ_focal: bool = self._py_scalars["occ_focal_gamma"] > 0.0
        self._enable_joint_empty: bool = self._py_scalars["joint_empty_weight"] > 0.0
        self._enable_aux: bool = self._py_scalars["aux_weight"] > 0.0
        self._enable_corr_aux: bool = self._py_scalars["corr_aux_weight"] > 0.0
        self._enable_pointrend: bool = self._py_scalars["pointrend_weight"] > 0.0
        self._enable_unc: bool = self._py_scalars["unc_weight"] > 0.0
        self._enable_pass1_aux: bool = self._py_scalars["pass1_aux_weight"] > 0.0
        self._enable_distractor: bool = bool(enable_distractor_schedule) or (self._py_scalars["distractor_loss_weight"] > 0.0)
        self._enable_distractor_topk: bool = bool(enable_distractor_schedule) or (topk_k_init > 0)
        self._enable_proto: bool = bool(enable_proto_schedule) or (self._py_scalars["proto_loss_weight"] > 0.0)
        self._enable_flicker: bool = bool(enable_flicker_schedule) or (self._py_scalars["flicker_loss_weight"] > 0.0)
        self._enable_flicker_occ: bool = bool(enable_flicker_schedule) or (self._py_scalars["flicker_occ_weight"] > 0.0)
        self._enable_occ_brier: bool = bool(enable_occ_brier_schedule) or (self._py_scalars["occ_brier_weight"] > 0.0)
        self._zero_distractor_cache: dict[tuple[int, int, int, int, str, int | None], torch.Tensor] = {}

        object.__setattr__(self, "_buffers_ready", True)
        _LIVE_Q4_INSTANCES.add(self)

        if compile_core:
            self._compiled_core = torch.compile(
                self._core_forward,
                mode=mode,
                dynamic=bool(dynamic),
                fullgraph=bool(fullgraph),
            )
        else:
            self._compiled_core = self._core_forward

    def __getattr__(self, name: str) -> Any:
        if name == "distractor_topk_pixels":
            val = self.__dict__.get("_py_distractor_topk_pixels")
            if val is not None:
                return val
        py_scalars = self.__dict__.get("_py_scalars")
        if py_scalars is not None and name in py_scalars:
            return py_scalars[name]
        return super().__getattr__(name)

    def _update_scalar(self, name: str, value: float) -> None:
        v = float(value)
        if name == "distractor_min_pixels":
            v = max(1.0, v)
        elif name == "distractor_topk_blend":
            v = max(0.0, min(1.0, v))
        self._py_scalars[name] = v
        buf: torch.Tensor = getattr(self, f"_buf_{name}")
        buf.fill_(v)
        w8_idx = _W8_INDEX.get(name)
        if w8_idx is not None:
            self._buf_w8[w8_idx].fill_(v)
        s4_idx = _S4_W2_INDEX.get(name)
        if s4_idx is not None:
            self._buf_s4_w2[s4_idx].fill_(v)
        if v > 0.0:
            if name == "boundary_weight":
                self._enable_boundary = True
            elif name == "ohem_weight":
                self._enable_ohem = True
            elif name == "ohem_label_smoothing":
                self._enable_ohem_ls = True
            elif name == "lovasz_weight":
                self._enable_lovasz = True
            elif name == "tversky_weight":
                self._enable_tversky = True
            elif name == "boundary_tversky_weight":
                self._enable_bd_tversky = True
            elif name == "empty_max_logit_weight":
                self._enable_empty = True
            elif name == "prompt_recon_weight":
                self._enable_prompt_recon = True
            elif name == "occ_weight":
                self._enable_occ = True
            elif name == "occ_focal_gamma":
                self._enable_occ_focal = True
            elif name == "joint_empty_weight":
                self._enable_joint_empty = True
            elif name == "aux_weight":
                self._enable_aux = True
            elif name == "corr_aux_weight":
                self._enable_corr_aux = True
            elif name == "pointrend_weight":
                self._enable_pointrend = True
            elif name == "unc_weight":
                self._enable_unc = True
            elif name == "pass1_aux_weight":
                self._enable_pass1_aux = True
            elif name == "distractor_loss_weight":
                self._enable_distractor = True
            elif name == "proto_loss_weight":
                self._enable_proto = True
            elif name == "flicker_loss_weight":
                self._enable_flicker = True
            elif name == "flicker_occ_weight":
                self._enable_flicker_occ = True
            elif name == "occ_brier_weight":
                self._enable_occ_brier = True
        if name == "occ_pos_weight" and v != 1.0:
            self._enable_occ_pw = True

    def __setattr__(self, name: str, value: Any) -> None:
        if self.__dict__.get("_buffers_ready", False):
            if name == "distractor_topk_pixels":
                self.set_distractor_topk_pixels(int(value))
                return
            if name in _VOS_Q4_SCALAR_FIELDS:
                self._update_scalar(name, float(value))
                return
        super().__setattr__(name, value)

    def set_lovasz_seed(self, seed: int, *, fixed: bool | None = None) -> None:
        self._py_lov_seed = int(seed)
        self._buf_lov_seed.fill_(int(seed))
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
        k_i = max(0, int(k))
        object.__setattr__(self, "_py_distractor_topk_pixels", k_i)
        self._buf_distractor_topk_pixels.fill_(k_i)
        if k_i > 0:
            self._enable_distractor_topk = True

    def set_distractor_topk_blend(self, blend: float) -> None:
        self._update_scalar("distractor_topk_blend", max(0.0, min(1.0, float(blend))))

    def set_distractor_min_pixels(self, min_pixels: float) -> None:
        self._update_scalar("distractor_min_pixels", max(1.0, float(min_pixels)))

    def set_proto_loss_weight(self, weight: float) -> None:
        self._update_scalar("proto_loss_weight", max(0.0, float(weight)))

    def set_proto_margin_same(self, margin: float) -> None:
        self._update_scalar("proto_margin_same", float(margin))

    def set_proto_margin_anc(self, margin: float) -> None:
        self._update_scalar("proto_margin_anc", float(margin))

    def set_flicker_loss_weight(self, weight: float) -> None:
        self._update_scalar("flicker_loss_weight", max(0.0, float(weight)))

    def set_flicker_occ_weight(self, weight: float) -> None:
        self._update_scalar("flicker_occ_weight", max(0.0, float(weight)))

    def set_occ_brier_weight(self, weight: float) -> None:
        self._update_scalar("occ_brier_weight", max(0.0, float(weight)))

    def clear_caches(self) -> None:
        """Clear this instance's zero-distractor cache and all global Q4 ephemeral scratch caches."""
        clear_vos_q4_caches()

    def _get_zero_distractor_mask(
        self, bsz: int, t_len: int, h: int, w: int, device: torch.device
    ) -> torch.Tensor:
        if not _can_use_cache(device, torch.compiler.is_compiling()):
            return torch.zeros((bsz, t_len, 1, h, w), dtype=torch.bool, device=device)
        key = (bsz, t_len, h, w, device.type, device.index)
        buf = self._zero_distractor_cache.get(key)
        if buf is None:
            with torch.inference_mode(False):  # G18-C: never cache an inference tensor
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

    def _call_flicker_mask(
        self,
        logits_prop: torch.Tensor,
        targets_prop: torch.Tensor,
        ign_prop: torch.Tensor,
        has_ign: bool,
        vf_prop: torch.Tensor,
        sw: torch.Tensor,
        guard_radius: int,
    ) -> torch.Tensor:
        loss, _, _, _ = _vos_q4_flicker_mask_fwd_op(logits_prop, targets_prop, ign_prop, has_ign, vf_prop, sw, guard_radius)
        return loss

    def _call_downsample_aux(
        self, targets_prop: torch.Tensor, ign_prop: torch.Tensor, has_ign: bool, ha: int, wa: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if torch.compiler.is_compiling():
            return _vos_q4_downsample_aux_op(targets_prop, ign_prop, has_ign, ha, wa)
        return _exec_downsample_aux(targets_prop, ign_prop, has_ign, ha, wa)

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
        eff_proto_w_buf: torch.Tensor,
        eff_flicker_w_buf: torch.Tensor,
        eff_flicker_occ_w_buf: torch.Tensor,
        eff_occ_brier_w_buf: torch.Tensor,
        aux_f16: torch.Tensor | None,
        lov_seed_buf: torch.Tensor,
        src_ign_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Pure-tensor zero-graph-break Q4 core (ZERO `.item()`, ZERO full-res FP32 copies, 1-dot 8-loss combine!)."""
        with torch.amp.autocast(device_type=mask_logits.device.type, enabled=False):
            logits_in = mask_logits.unsqueeze(2) if mask_logits.ndim == 4 else mask_logits
            targets_in = target_masks.unsqueeze(2) if target_masks.ndim == 4 else target_masks
            if logits_in.shape[:3] != targets_in.shape[:3]:
                raise ValueError(
                    f"mask_logits shape {logits_in.shape} incompatible with target_masks {targets_in.shape}"
                )

            bsz, t_len, _, h, w = targets_in.shape
            dev = logits_in.device
            compiling = torch.compiler.is_compiling()
            use_cache = _can_use_cache(dev, compiling)
            st = 0 if (compiling or dev.type != "cuda") else torch.cuda.current_stream(dev).cuda_stream
            zero = self._buf_zero

            if valid_frame_mask is None:
                vf_prop = _get_ones((bsz, max(0, t_len - 1)), dev, use_cache=use_cache)
                vf_t0 = _get_ones((bsz, min(1, t_len)), dev, use_cache=use_cache)
            else:
                vf_raw = valid_frame_mask.to(device=dev, dtype=torch.float32)
                vf_f = torch.where(torch.isfinite(vf_raw), vf_raw.clamp(0.0, 1.0), torch.zeros_like(vf_raw))
                vf_prop = vf_f[:, 1:].contiguous()
                vf_t0 = vf_f[:, :1].contiguous()

            if sample_weights is None:
                sw = _get_ones((bsz,), dev, use_cache=use_cache)
            else:
                sw_raw = sample_weights.to(device=dev, dtype=torch.float32)
                sw = torch.where(torch.isfinite(sw_raw) & (sw_raw > 0.0), sw_raw, torch.zeros_like(sw_raw)).contiguous()

            has_ign = ignore_pixel_mask is not None
            ign_full: torch.Tensor | None = None
            ign_src_clean: torch.Tensor | None = None
            if has_ign:
                assert ignore_pixel_mask is not None
                ign = ignore_pixel_mask.unsqueeze(2) if ignore_pixel_mask.ndim == 4 else ignore_pixel_mask
                ign_f = ign.to(device=dev, dtype=torch.float32)
                ign_f = torch.where(torch.isfinite(ign_f), ign_f.clamp(0.0, 1.0), torch.ones_like(ign_f))
                if src_ign_override is not None:
                    ign_ov = src_ign_override.unsqueeze(2) if src_ign_override.ndim == 4 else src_ign_override
                    ign_ov_f = ign_ov.to(device=dev, dtype=torch.float32)
                    ign_src_clean = torch.where(
                        torch.isfinite(ign_ov_f), ign_ov_f.clamp(0.0, 1.0), torch.ones_like(ign_ov_f)
                    )
                else:
                    ign_src_clean = ign_f
                if ign_f.shape[-2:] != (h, w):
                    ign_f = F.interpolate(
                        ign_f.reshape(bsz * t_len, 1, ign_f.shape[-2], ign_f.shape[-1]),
                        size=(h, w),
                        mode="nearest",
                    ).reshape(bsz, t_len, 1, h, w)
                ign_full = ign_f

            if logits_in.shape != targets_in.shape:
                logits_in, ign_eff = VOSLoss._mask_weighted_bilinear_resize(
                    logits_in, ign_full, (h, w), src_ign_5d=ign_src_clean
                )
                if ign_eff is not None:
                    ign_full = ign_eff
                    targets_in = torch.where(ign_eff < 1.0, targets_in, torch.zeros_like(targets_in))

            do_dist = (distractor_mask is not None) and self._enable_distractor and (t_len > 1)
            do_dist_topk = do_dist and self._enable_distractor_topk
            need_dist_full = (distractor_mask is not None) and (self._enable_distractor or self._enable_proto) and (t_len > 1)
            dist_full: torch.Tensor | None = None
            if need_dist_full:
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
            dist_prop = dist_full[:, 1:] if (do_dist and dist_full is not None) else empty_f

            occ_sub_all: torch.Tensor | None = None
            if occ_logits is not None and t_len > 1:
                occ_sub_all = occ_logits[:, 1:, 0] if occ_logits.ndim == 3 else occ_logits[:, 1:]

            do_jemp = (occ_logits is not None) and self._enable_joint_empty and (t_len > 1)
            do_occ = (occ_logits is not None) and self._enable_occ and (t_len > 1)
            need_occ = do_jemp or do_occ

            if not compiling:
                # Super-lean eager path: 0 SliceBackward0, 0 AddBackward0, 0 aten::dot, 0 aten::mul!
                if t_len > 1:
                    main_cfg = (
                        has_ign, need_occ, do_dist, do_dist_topk, self._enable_prompt_recon,
                        self.ohem_min_pixels, self.boundary_radius, self.empty_topk_pixels,
                        self.lovasz_num_points, self.distractor_guard_radius, self.lovasz_error_ordered,
                        self._enable_ohem, self._enable_boundary, self._enable_ohem_ls,
                        self._enable_tversky, self._enable_bd_tversky, self._enable_empty,
                        do_jemp, self._enable_lovasz, do_occ, self._enable_occ_focal,
                        self._py_lov_seed, st, use_cache,
                    )
                    total_loss, losses8_det, recon_det, gt_vis_prop, scale_w_prop = _VOSQ4MainLossFn.apply(
                        logits_in,
                        occ_logits if need_occ else empty_f,
                        targets_in,
                        ign_full if has_ign else empty_f,
                        dist_full if (do_dist and dist_full is not None) else empty_f,
                        vf_prop, vf_t0, sw, eff_w8_buf,
                        self._buf_ohem_weight, self._buf_ohem_top_frac, self._buf_ohem_pos_weight,
                        self._buf_boundary_weight, self._buf_ohem_label_smoothing, self._buf_tversky_weight,
                        self._buf_tversky_alpha, self._buf_tversky_beta, self._buf_dice_eps,
                        self._buf_empty_max_logit_weight, self._buf_empty_max_logit_margin,
                        self._buf_scale_area_beta, self._buf_scale_area_ref,
                        self._buf_scale_area_min, self._buf_scale_area_max,
                        self._buf_distractor_margin, self._buf_distractor_gamma,
                        self._buf_distractor_min_pixels, self._buf_distractor_topk_pixels,
                        self._buf_distractor_topk_blend,
                        self._buf_occ_pos_weight, self._buf_occ_focal_gamma,
                        self._buf_prompt_recon_weight, lov_seed_buf, main_cfg,
                    )
                else:
                    total_loss = logits_in.reshape(-1)[:0].sum().float() * 0.0
                    losses8_det = torch.zeros((8,), dtype=torch.float32, device=dev)
                    gt_vis_prop = None
                    scale_w_prop = None
                    if self._enable_prompt_recon:
                        recon_loss = self._call_lw_v2(
                            logits_in[:, :1], targets_in[:, :1], ign_t0, has_ign, vf_t0, sw,
                            empty_f, False, empty_f, False,
                            self._buf_ohem_weight, self._buf_ohem_pos_weight, self._buf_ohem_label_smoothing,
                            self._buf_tversky_weight, self._buf_tversky_alpha, self._buf_tversky_beta,
                            self._buf_dice_eps, self._buf_empty_max_logit_weight, self._buf_empty_max_logit_margin,
                            self._buf_scale_area_beta, self._buf_scale_area_ref,
                            self._buf_scale_area_min, self._buf_scale_area_max,
                            self.empty_topk_pixels, self._enable_ohem, self._enable_ohem_ls,
                            self._enable_tversky, self._enable_empty, False,
                        )
                        total_loss = total_loss + self._buf_prompt_recon_weight * recon_loss
                        recon_det = recon_loss.detach()
                    else:
                        recon_det = zero
            else:
                # Compiled custom-op path (`0` Dynamo recompiles, exact FakeTensor contracts!)
                logits_prop = logits_in[:, 1:]

                if t_len > 1:
                    losses8, gt_vis_prop, scale_w_prop = self._call_pixel_core(
                        logits_prop, targets_prop, ign_prop, has_ign,
                        occ_sub_all if (need_occ and occ_sub_all is not None) else empty_f, need_occ,
                        dist_prop, do_dist,
                        vf_prop, sw, empty_f, False, empty_f, False,
                        self._buf_ohem_top_frac, self._buf_ohem_pos_weight, self._buf_boundary_weight,
                        self._buf_ohem_label_smoothing, self._buf_tversky_alpha, self._buf_tversky_beta,
                        self._buf_dice_eps, self._buf_empty_max_logit_margin,
                        self._buf_scale_area_beta, self._buf_scale_area_ref,
                        self._buf_scale_area_min, self._buf_scale_area_max,
                        self._buf_distractor_margin, self._buf_distractor_gamma,
                        self._buf_distractor_min_pixels, self._buf_distractor_topk_pixels,
                        self._buf_distractor_topk_blend,
                        self._buf_occ_pos_weight, self._buf_occ_focal_gamma,
                        lov_seed_buf,
                        self.ohem_min_pixels, self.boundary_radius, self.empty_topk_pixels,
                        self.lovasz_num_points, self.distractor_guard_radius, self.lovasz_error_ordered,
                        self._enable_ohem, self._enable_boundary, self._enable_ohem_ls,
                        self._enable_tversky, self._enable_bd_tversky, self._enable_empty,
                        do_jemp, self._enable_lovasz, do_dist, do_dist_topk, do_occ, self._enable_occ_focal, False, False,
                    )
                    total_loss = torch.dot(losses8, eff_w8_buf)
                    losses8_det = losses8.detach()
                else:
                    total_loss = logits_in.reshape(-1)[:0].sum().float() * 0.0
                    losses8_det = torch.zeros((8,), dtype=torch.float32, device=dev)
                    gt_vis_prop = None
                    scale_w_prop = None

                if self._enable_prompt_recon:
                    recon_loss = self._call_lw_v2(
                        logits_in[:, :1], targets_in[:, :1], ign_t0, has_ign, vf_t0, sw,
                        empty_f, False, empty_f, False,
                        self._buf_ohem_weight, self._buf_ohem_pos_weight, self._buf_ohem_label_smoothing,
                        self._buf_tversky_weight, self._buf_tversky_alpha, self._buf_tversky_beta,
                        self._buf_dice_eps, self._buf_empty_max_logit_weight, self._buf_empty_max_logit_margin,
                        self._buf_scale_area_beta, self._buf_scale_area_ref,
                        self._buf_scale_area_min, self._buf_scale_area_max,
                        self.empty_topk_pixels, self._enable_ohem, self._enable_ohem_ls,
                        self._enable_tversky, self._enable_empty, False,
                    )
                    total_loss = total_loss + self._buf_prompt_recon_weight * recon_loss
                    recon_det = recon_loss.detach()
                else:
                    recon_det = zero

            if aux_mask_logits and self._enable_aux and t_len > 1:
                assert gt_vis_prop is not None and scale_w_prop is not None
                ign_src_prop = ign_src_clean[:, 1:] if ign_src_clean is not None else None
                n_aux = len(aux_mask_logits)
                inv_n_aux = 1.0 / float(n_aux)
                aux_raw_acc: torch.Tensor | None = None
                aux_comp_acc: torch.Tensor | None = None
                for aux in aux_mask_logits:
                    aux_in = aux.unsqueeze(2) if aux.ndim == 4 else aux
                    ha, wa = int(aux_in.shape[-2]), int(aux_in.shape[-1])
                    if self.aux_native_res and (ha, wa) != (h, w):
                        use_src_ign_native = bool(
                            has_ign and ign_src_prop is not None and ign_src_prop.shape[-2:] == (ha, wa)
                        )
                        if not compiling:
                            aux_cfg = (
                                has_ign, use_src_ign_native, ha, wa, self.empty_topk_pixels,
                                self._enable_ohem, self._enable_ohem_ls, self._enable_tversky, self._enable_empty,
                                inv_n_aux, st, use_cache,
                            )
                            a_weighted, a_raw = _VOSQ4AuxLwFn.apply(
                                aux_in, targets_prop, ign_prop,
                                ign_src_prop if use_src_ign_native else empty_f,
                                vf_prop, sw, gt_vis_prop, scale_w_prop,
                                self._buf_ohem_weight, self._buf_ohem_pos_weight, self._buf_ohem_label_smoothing,
                                self._buf_tversky_weight, self._buf_tversky_alpha, self._buf_tversky_beta,
                                self._buf_dice_eps, self._buf_empty_max_logit_weight, self._buf_empty_max_logit_margin,
                                self._buf_scale_area_beta, self._buf_scale_area_ref,
                                self._buf_scale_area_min, self._buf_scale_area_max,
                                self._buf_aux_weight, aux_cfg,
                            )
                            total_loss = total_loss + a_weighted
                            aux_raw_acc = a_raw if aux_raw_acc is None else (aux_raw_acc + a_raw)
                        else:
                            aux_prop = aux_in[:, 1:]
                            t_aux, ign_aux_buf = self._call_downsample_aux(targets_prop, ign_prop, has_ign, ha, wa)
                            ign_aux_in = (
                                ign_src_prop
                                if use_src_ign_native
                                else (ign_aux_buf if has_ign else empty_f)
                            )
                            a_loss = self._call_lw_v2(
                                aux_prop, t_aux, ign_aux_in, has_ign,
                                vf_prop, sw, gt_vis_prop, True, scale_w_prop, True,
                                self._buf_ohem_weight, self._buf_ohem_pos_weight, self._buf_ohem_label_smoothing,
                                self._buf_tversky_weight, self._buf_tversky_alpha, self._buf_tversky_beta,
                                self._buf_dice_eps, self._buf_empty_max_logit_weight, self._buf_empty_max_logit_margin,
                                self._buf_scale_area_beta, self._buf_scale_area_ref,
                                self._buf_scale_area_min, self._buf_scale_area_max,
                                self.empty_topk_pixels, self._enable_ohem, self._enable_ohem_ls,
                                self._enable_tversky, self._enable_empty, True,
                            )
                            aux_comp_acc = a_loss if aux_comp_acc is None else (aux_comp_acc + a_loss)
                    else:
                        aux_prop = aux_in[:, 1:]
                        ign_aux_core = ign_prop
                        if (ha, wa) != (h, w):
                            aux_prop, ign_aux_eff = VOSLoss._mask_weighted_bilinear_resize(
                                aux_prop, ign_prop if has_ign else None, (h, w), src_ign_5d=ign_src_prop
                            )
                            if ign_aux_eff is not None:
                                ign_aux_core = ign_aux_eff
                        al8, _, _ = self._call_pixel_core(
                            aux_prop, targets_prop, ign_aux_core, has_ign, empty_f, False, empty_f, False,
                            vf_prop, sw, gt_vis_prop, True, scale_w_prop, True,
                            self._buf_ohem_top_frac, self._buf_ohem_pos_weight, self._buf_boundary_weight,
                            self._buf_ohem_label_smoothing, self._buf_tversky_alpha, self._buf_tversky_beta,
                            self._buf_dice_eps, self._buf_empty_max_logit_margin,
                            self._buf_scale_area_beta, self._buf_scale_area_ref,
                            self._buf_scale_area_min, self._buf_scale_area_max,
                            self._buf_distractor_margin, self._buf_distractor_gamma,
                            self._buf_distractor_min_pixels, self._buf_distractor_topk_pixels,
                            self._buf_distractor_topk_blend,
                            self._buf_occ_pos_weight, self._buf_occ_focal_gamma,
                            lov_seed_buf,
                            self.ohem_min_pixels, self.boundary_radius, self.empty_topk_pixels,
                            self.lovasz_num_points, self.distractor_guard_radius, self.lovasz_error_ordered,
                            self._enable_ohem, self._enable_boundary, self._enable_ohem_ls,
                            self._enable_tversky, self._enable_bd_tversky, self._enable_empty,
                            False, self._enable_lovasz, False, False, False, False, False, False,
                        )
                        a_loss = torch.dot(al8, self._buf_w8)
                        aux_comp_acc = a_loss if aux_comp_acc is None else (aux_comp_acc + a_loss)
                if aux_comp_acc is not None:
                    aux_c = aux_comp_acc if n_aux == 1 else (aux_comp_acc * inv_n_aux)
                    total_loss = total_loss + self._buf_aux_weight * aux_c
                    aux_raw_acc = aux_c.detach() if aux_raw_acc is None else (aux_raw_acc * inv_n_aux + aux_c.detach())
                    aux_det = aux_raw_acc
                else:
                    assert aux_raw_acc is not None
                    aux_det = aux_raw_acc if n_aux == 1 else (aux_raw_acc * inv_n_aux)
            else:
                aux_det = zero

            if corr_aux_dict and self._enable_corr_aux and t_len > 1:
                corr_aux_loss = compute_corr_aux_loss(
                    corr_aux_dict, targets_in.float(), gt_vis_prop,
                    valid_frame_mask=vf_prop,
                    ignore_pixel_mask=ign_full if has_ign else None,
                    sample_weights=sw,
                    dice_eps=self._buf_dice_eps,  # type: ignore[arg-type]
                )
                total_loss = total_loss + eff_corr_w_buf * corr_aux_loss
                corr_det = corr_aux_loss.detach()
            else:
                corr_det = zero

            proto_src: dict[str, Any] | Sequence[Any] | None = corr_aux_dict
            if self._enable_proto and t_len > 1:
                raw_stages: list[dict[str, Any]] = []
                if isinstance(proto_src, dict):
                    if proto_src.get("q") is not None and proto_src.get("k") is not None:
                        raw_stages.append(proto_src)
                elif isinstance(proto_src, (list, tuple)):
                    for st_item in proto_src:
                        if isinstance(st_item, dict) and st_item.get("q") is not None and st_item.get("k") is not None:
                            raw_stages.append(st_item)
                if (not raw_stages) and (aux_f16 is not None) and (aux_f16.ndim == 5):
                    if (
                        int(aux_f16.shape[2]) > 0
                        and int(aux_f16.shape[3]) > 0
                        and (h % int(aux_f16.shape[2]) == 0)
                        and (w % int(aux_f16.shape[3]) == 0)
                        and not (
                            (h % int(aux_f16.shape[3]) == 0)
                            and (w % int(aux_f16.shape[4]) == 0)
                            and int(aux_f16.shape[2]) > int(aux_f16.shape[4])
                        )
                    ):
                        f16_hwc = aux_f16
                    else:
                        f16_hwc = aux_f16.permute(0, 1, 3, 4, 2)
                    raw_stages.append({"q": f16_hwc, "k": f16_hwc[:, 0], "hw": (int(f16_hwc.shape[2]), int(f16_hwc.shape[3]))})

                if raw_stages:
                    n_p_stages = len(raw_stages)
                    inv_n_p = 1.0 / float(n_p_stages)
                    mask_cache_p: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
                    proto_raw_acc: torch.Tensor | None = None
                    proto_comp_acc: torch.Tensor | None = None
                    for st_item in raw_stages:
                        q_raw = st_item["q"]
                        k_raw = st_item["k"]
                        hw_hint = st_item.get("hw")
                        hp = int(hw_hint[0]) if hw_hint is not None else 0
                        wp = int(hw_hint[1]) if hw_hint is not None else 0
                        if q_raw.ndim == 5:
                            if hp == 0:
                                hp, wp = int(q_raw.shape[2]), int(q_raw.shape[3])
                            n_tok = int(q_raw.shape[2]) * int(q_raw.shape[3])
                        elif q_raw.ndim == 4:
                            n_tok = int(q_raw.shape[2])
                            if hp == 0:
                                side = int(round(math.sqrt(n_tok)))
                                if side * side != n_tok:
                                    continue
                                hp, wp = side, side
                        else:
                            continue
                        if int(q_raw.shape[1]) not in (t_len, t_len - 1):
                            continue
                        c_dim = int(q_raw.shape[-1])
                        mkey = (hp, wp)
                        if mkey not in mask_cache_p:
                            with torch.no_grad():
                                y_a, i_a = self._call_downsample_aux(
                                    targets_in, ign_full if has_ign else empty_f, has_ign, hp, wp
                                )
                                has_d_local = dist_full is not None
                                if has_d_local:
                                    assert dist_full is not None
                                    d_a, _ = self._call_downsample_aux(dist_full, empty_f, False, hp, wp)
                                else:
                                    d_a = empty_f
                                cell_area = float(h * w) / float(max(1, hp * wp))
                                if compiling:
                                    y_s16, neg_s16 = _vos_q4_proto_prep_masks_op(
                                        y_a, i_a if has_ign else empty_f, has_ign, d_a, has_d_local, cell_area
                                    )
                                else:
                                    y_s16, neg_s16 = _exec_proto_prep_masks(
                                        y_a, i_a if has_ign else empty_f, has_ign, d_a, has_d_local, cell_area,
                                        stream=st, compiling=False,
                                    )
                                mask_cache_p[mkey] = (y_s16[:, 0].contiguous(), y_s16[:, 1:].contiguous(), neg_s16[:, 1:].contiguous())
                        y_t0_p, y_prop_p, neg_prop_p = mask_cache_p[mkey]
                        if not compiling:
                            p_cfg = (t_len, n_tok, inv_n_p, st, use_cache)
                            p_weighted, p_raw = _VOSQ4ProtoStageFn.apply(
                                q_raw, k_raw, y_t0_p, y_prop_p, neg_prop_p, vf_prop, sw,
                                self._buf_proto_margin_same, self._buf_proto_margin_anc, eff_proto_w_buf, p_cfg,
                            )
                            total_loss = total_loss + p_weighted
                            proto_raw_acc = p_raw if proto_raw_acc is None else (proto_raw_acc + p_raw)
                        else:
                            q_4d = q_raw.reshape(bsz, int(q_raw.shape[1]), n_tok, c_dim) if q_raw.ndim == 5 else q_raw
                            q_sub = q_4d[:, 1:] if int(q_4d.shape[1]) == t_len else q_4d
                            if k_raw.ndim == 5:
                                k_sub = k_raw[:, 0].reshape(bsz, n_tok, c_dim)
                            elif k_raw.ndim == 4:
                                if int(k_raw.shape[1]) in (1, t_len) and int(k_raw.shape[2]) == n_tok:
                                    k_sub = k_raw[:, 0]
                                else:
                                    k_sub = k_raw.reshape(bsz, n_tok, c_dim)
                            else:
                                k_sub = k_raw
                            p_l, _, _, _ = _vos_q4_proto_stage_fwd_op(
                                q_sub, k_sub, y_t0_p, y_prop_p, neg_prop_p, vf_prop, sw,
                                self._buf_proto_margin_same, self._buf_proto_margin_anc,
                            )
                            proto_comp_acc = p_l if proto_comp_acc is None else (proto_comp_acc + p_l)
                    if proto_comp_acc is not None:
                        p_c = proto_comp_acc if n_p_stages == 1 else (proto_comp_acc * inv_n_p)
                        total_loss = total_loss + eff_proto_w_buf * p_c
                        proto_det = p_c.detach()
                    elif proto_raw_acc is not None:
                        proto_det = proto_raw_acc if n_p_stages == 1 else (proto_raw_acc * inv_n_p)
                    else:
                        proto_det = zero
                else:
                    proto_det = zero
            else:
                proto_det = zero

            if point_logits is not None and point_coords is not None and self._enable_pointrend and t_len > 1:
                pointrend_loss = compute_pointrend_loss(
                    point_logits, point_coords, targets_in.float(), gt_vis=gt_vis_prop,
                    valid_frame_mask=vf_prop,
                    ignore_pixel_mask=ign_full.float().clamp(0.0, 1.0) if ign_full is not None else None,
                    point_valid=point_valid, sample_weights=sw,
                )
                total_loss = total_loss + eff_pr_w_buf * pointrend_loss
                pr_det = pointrend_loss.detach()
            else:
                pr_det = zero

            want_p1 = (pass1_mask_logits_s4 is not None) and self._enable_pass1_aux and (t_len > 1)
            want_unc = (
                (unc_logits is not None)
                and (pass1_mask_logits_s4 is not None)
                and self._enable_unc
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

                ign_src_prop_s4 = ign_src_clean[:, 1:] if ign_src_clean is not None else None
                ign_s4_p1 = (
                    ign_src_prop_s4
                    if (has_ign and ign_src_prop_s4 is not None and ign_src_prop_s4.shape[-2:] == p1_in.shape[-2:])
                    else ign_prop
                )
                if ul_in.shape == p1_in.shape:
                    if not compiling:
                        s4_cfg = (
                            has_ign, self.empty_topk_pixels, want_p1,
                            self._enable_ohem, self._enable_tversky, self._enable_empty, want_unc,
                            st, use_cache,
                        )
                        s4_total, s4_l2_det = _VOSQ4S4FullFn.apply(
                            p1_in, ul_in, targets_prop, ign_s4_p1, vf_prop, sw, gt_vis_prop, scale_w_prop,
                            eff_s4_w2_buf,
                            self._buf_ohem_weight, self._buf_ohem_pos_weight, self._buf_tversky_weight,
                            self._buf_tversky_alpha, self._buf_tversky_beta, self._buf_dice_eps,
                            self._buf_empty_max_logit_weight, self._buf_empty_max_logit_margin,
                            s4_cfg,
                        )
                        total_loss = total_loss + s4_total
                    else:
                        l2_s4 = self._call_s4_unc_pass1(
                            p1_in[:, 1:], ul_in[:, 1:], targets_prop, ign_s4_p1, has_ign, vf_prop, sw,
                            gt_vis_prop, scale_w_prop,
                            self._buf_ohem_weight, self._buf_ohem_pos_weight, self._buf_tversky_weight,
                            self._buf_tversky_alpha, self._buf_tversky_beta, self._buf_dice_eps,
                            self._buf_empty_max_logit_weight, self._buf_empty_max_logit_margin,
                            self.empty_topk_pixels, want_p1, self._enable_ohem, self._enable_tversky,
                            self._enable_empty, want_unc,
                        )
                        total_loss = total_loss + torch.dot(l2_s4, eff_s4_w2_buf)
                        s4_l2_det = l2_s4.detach()
                else:
                    p1_sub = p1_in[:, 1:]
                    if want_p1:
                        l2_p1 = self._call_s4_unc_pass1(
                            p1_sub, p1_sub.detach(), targets_prop, ign_s4_p1, has_ign, vf_prop, sw,
                            gt_vis_prop, scale_w_prop,
                            self._buf_ohem_weight, self._buf_ohem_pos_weight, self._buf_tversky_weight,
                            self._buf_tversky_alpha, self._buf_tversky_beta, self._buf_dice_eps,
                            self._buf_empty_max_logit_weight, self._buf_empty_max_logit_margin,
                            self.empty_topk_pixels, True, self._enable_ohem, self._enable_tversky,
                            self._enable_empty, False,
                        )
                        p1_val = l2_p1[0]
                        total_loss = total_loss + eff_s4_w2_buf[0] * p1_val
                    else:
                        p1_val = zero
                    if want_unc:
                        assert unc_logits is not None
                        ign_unc_mm = (
                            ign_src_clean
                            if (
                                ign_src_clean is not None
                                and (
                                    ign_src_clean.shape[-2:] == ul_in.shape[-2:]
                                    or ign_src_clean.shape[-2:] == p1_in.shape[-2:]
                                )
                            )
                            else (ign_full.float().clamp(0.0, 1.0) if ign_full is not None else None)
                        )
                        unc_val = compute_uncertainty_loss(
                            unc_logits, pass1_mask_logits_s4, targets_in.float(),
                            gt_vis=gt_vis_prop, valid_frame_mask=vf_prop,
                            ignore_pixel_mask=ign_unc_mm,
                            sample_weights=sw,
                        )
                        total_loss = total_loss + eff_s4_w2_buf[1] * unc_val
                    else:
                        unc_val = zero
                    s4_l2_det = torch.stack([p1_val.detach(), unc_val.detach()], dim=0)
            else:
                s4_l2_det = torch.zeros((2,), dtype=torch.float32, device=dev)

            # Gen 9 GT-gated static-support Charbonnier mask flicker (0 full-res FP32 copy, 0 atomics!)
            if self._enable_flicker and t_len > 2:
                if not compiling:
                    fl_cfg = (has_ign, self.flicker_guard_radius, st, use_cache)
                    fl_weighted, flicker_det, _ = _VOSQ4FlickerMaskFn.apply(
                        logits_in, targets_in, ign_full if has_ign else empty_f,
                        vf_prop, sw, eff_flicker_w_buf, fl_cfg,
                    )
                    total_loss = total_loss + fl_weighted
                else:
                    fl_loss = self._call_flicker_mask(
                        logits_in[:, 1:], targets_prop, ign_prop, has_ign, vf_prop, sw, self.flicker_guard_radius
                    )
                    total_loss = total_loss + eff_flicker_w_buf * fl_loss
                    flicker_det = fl_loss.detach()
            else:
                flicker_det = zero

            # Gen 9 Fused 1-CTA `L_flicker_occ + L_occ_brier` (0 SliceBackward0, 100% FP32!)
            do_fl_occ_now = self._enable_flicker_occ and (occ_sub_all is not None) and (t_len > 2)
            do_brier_now = self._enable_occ_brier and (occ_sub_all is not None) and (t_len > 1)
            if do_fl_occ_now or do_brier_now:
                assert occ_logits is not None and occ_sub_all is not None and gt_vis_prop is not None
                if not compiling:
                    oa_cfg = (do_fl_occ_now, do_brier_now, st, use_cache)
                    oa_weighted, oa_l2 = _VOSQ4OccAuxFn.apply(
                        occ_logits, gt_vis_prop, vf_prop, sw,
                        eff_flicker_occ_w_buf, eff_occ_brier_w_buf, oa_cfg,
                    )
                    total_loss = total_loss + oa_weighted
                    flicker_occ_det = oa_l2[0] if do_fl_occ_now else zero
                    occ_brier_det = oa_l2[1] if do_brier_now else zero
                else:
                    oa_l2, _ = _vos_q4_occ_aux_fwd_op(
                        occ_sub_all, gt_vis_prop, vf_prop, sw, do_fl_occ_now, do_brier_now
                    )
                    if do_fl_occ_now:
                        total_loss = total_loss + eff_flicker_occ_w_buf * oa_l2[0]
                        flicker_occ_det = oa_l2[0].detach()
                    else:
                        flicker_occ_det = zero
                    if do_brier_now:
                        total_loss = total_loss + eff_occ_brier_w_buf * oa_l2[1]
                        occ_brier_det = oa_l2[1].detach()
                    else:
                        occ_brier_det = zero
            else:
                flicker_occ_det = zero
                occ_brier_det = zero

            return (
                total_loss, losses8_det, s4_l2_det, recon_det, aux_det, corr_det, pr_det,
                proto_det, flicker_det, flicker_occ_det, occ_brier_det,
            )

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
        aux_f16: torch.Tensor | None = None,
        proto_loss_weight: float | None = None,
        flicker_loss_weight: float | None = None,
        flicker_occ_weight: float | None = None,
        occ_brier_weight: float | None = None,
        return_metrics: bool = True,
        _src_ign_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if self.loss_version != "v2":
            base_v1 = self.__dict__.get("_base_v1")
            if base_v1 is None:
                base_v1 = VOSLoss(
                    loss_version="v1", bce_weight=self.bce_weight, focal_weight=self.focal_weight,
                    focal_gamma=self.focal_gamma, focal_alpha=self.focal_alpha, dice_weight=self.dice_weight,
                    boundary_weight=self.boundary_weight, boundary_radius=self.boundary_radius,
                    occ_weight=self.occ_weight, prompt_recon_weight=self.prompt_recon_weight,
                    aux_weight=self.aux_weight, dice_eps=self.dice_eps, corr_aux_weight=self.corr_aux_weight,
                    occ_pos_weight=self.occ_pos_weight, occ_focal_gamma=self.occ_focal_gamma,
                    joint_empty_weight=self.joint_empty_weight, pointrend_weight=self.pointrend_weight,
                    unc_weight=self.unc_weight, pass1_aux_weight=self.pass1_aux_weight,
                    distractor_loss_weight=self.distractor_loss_weight,
                    distractor_margin=self.distractor_margin,
                    distractor_gamma=self.distractor_gamma,
                    distractor_guard_radius=self.distractor_guard_radius,
                )
            return base_v1(
                mask_logits, target_masks, occ_logits=occ_logits, valid_frame_mask=valid_frame_mask,
                ignore_pixel_mask=ignore_pixel_mask, sample_weights=sample_weights,
                aux_mask_logits=aux_mask_logits, corr_aux_dict=corr_aux_dict, corr_aux_weight=corr_aux_weight,
                point_logits=point_logits, point_coords=point_coords, point_valid=point_valid,
                pointrend_weight=pointrend_weight, unc_logits=unc_logits,
                pass1_mask_logits_s4=pass1_mask_logits_s4, unc_weight=unc_weight,
                pass1_aux_weight=pass1_aux_weight, distractor_mask=distractor_mask,
                distractor_loss_weight=distractor_loss_weight, return_metrics=return_metrics,
            )

        if self._buf_aux_weight.device != mask_logits.device:
            self.to(mask_logits.device)

        if self._enable_lovasz and not self._fixed_lovasz_seed:
            self._py_lov_seed += 1
            if self._compile_core or torch.compiler.is_compiling():
                self._buf_lov_seed.add_(1)

        if corr_aux_weight is None:
            eff_corr_buf = self._buf_corr_aux_weight
        else:
            cw = max(0.0, float(corr_aux_weight))
            if cw > 0.0:
                self._enable_corr_aux = True
            with torch.no_grad():
                self._buf_call_corr_aux_weight.fill_(cw)
                eff_corr_buf = self._buf_call_corr_aux_weight.clone()

        if pointrend_weight is None:
            eff_pr_buf = self._buf_pointrend_weight
        else:
            pw = max(0.0, float(pointrend_weight))
            if pw > 0.0:
                self._enable_pointrend = True
            with torch.no_grad():
                self._buf_call_pointrend_weight.fill_(pw)
                eff_pr_buf = self._buf_call_pointrend_weight.clone()

        if pass1_aux_weight is None and unc_weight is None:
            eff_s4_w2_buf = self._buf_s4_w2
        else:
            with torch.no_grad():
                self._buf_call_s4_w2.copy_(self._buf_s4_w2)
                if pass1_aux_weight is not None:
                    p1w = max(0.0, float(pass1_aux_weight))
                    if p1w > 0.0:
                        self._enable_pass1_aux = True
                    self._buf_call_s4_w2[0].fill_(p1w)
                if unc_weight is not None:
                    uw = max(0.0, float(unc_weight))
                    if uw > 0.0:
                        self._enable_unc = True
                    self._buf_call_s4_w2[1].fill_(uw)
                eff_s4_w2_buf = self._buf_call_s4_w2.clone()

        if distractor_loss_weight is None:
            eff_w8_buf = self._buf_w8
        else:
            dw = max(0.0, float(distractor_loss_weight))
            if dw > 0.0:
                self._enable_distractor = True
            with torch.no_grad():
                self._buf_call_w8.copy_(self._buf_w8)
                self._buf_call_w8[6].fill_(dw)
                eff_w8_buf = self._buf_call_w8.clone()

        if proto_loss_weight is None:
            eff_proto_buf = self._buf_proto_loss_weight
        else:
            prw = max(0.0, float(proto_loss_weight))
            if prw > 0.0:
                self._enable_proto = True
            with torch.no_grad():
                self._buf_call_proto_loss_weight.fill_(prw)
                eff_proto_buf = self._buf_call_proto_loss_weight.clone()

        if flicker_loss_weight is None:
            eff_flicker_buf = self._buf_flicker_loss_weight
        else:
            flw = max(0.0, float(flicker_loss_weight))
            if flw > 0.0:
                self._enable_flicker = True
            with torch.no_grad():
                self._buf_call_flicker_loss_weight.fill_(flw)
                eff_flicker_buf = self._buf_call_flicker_loss_weight.clone()

        if flicker_occ_weight is None:
            eff_flicker_occ_buf = self._buf_flicker_occ_weight
        else:
            fow = max(0.0, float(flicker_occ_weight))
            if fow > 0.0:
                self._enable_flicker_occ = True
            with torch.no_grad():
                self._buf_call_flicker_occ_weight.fill_(fow)
                eff_flicker_occ_buf = self._buf_call_flicker_occ_weight.clone()

        if occ_brier_weight is None:
            eff_occ_brier_buf = self._buf_occ_brier_weight
        else:
            obw = max(0.0, float(occ_brier_weight))
            if obw > 0.0:
                self._enable_occ_brier = True
            with torch.no_grad():
                self._buf_call_occ_brier_weight.fill_(obw)
                eff_occ_brier_buf = self._buf_call_occ_brier_weight.clone()

        # Uniform bool tensor whenever distractor OR proto is active -> 0 Dynamo recompiles on None/Tensor alternation!
        eff_dist_mask: torch.Tensor | None
        if self._enable_distractor or self._enable_proto:
            t_shape = target_masks.shape
            t_bsz, t_t = int(t_shape[0]), int(t_shape[1])
            t_h, t_w = int(t_shape[-2]), int(t_shape[-1])
            if distractor_mask is None:
                eff_dist_mask = self._get_zero_distractor_mask(t_bsz, t_t, t_h, t_w, mask_logits.device)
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

        (
            total_loss, losses8_det, s4_l2_det, recon_det, aux_det, corr_det, pr_det,
            proto_det, flicker_det, flicker_occ_det, occ_brier_det,
        ) = self._compiled_core(
            mask_logits, target_masks, occ_logits, valid_frame_mask, ignore_pixel_mask,
            sample_weights, aux_mask_logits, corr_aux_dict, eff_corr_buf,
            point_logits, point_coords, point_valid, eff_pr_buf,
            unc_logits, pass1_mask_logits_s4, eff_s4_w2_buf,
            eff_dist_mask, eff_w8_buf, eff_proto_buf, eff_flicker_buf,
            eff_flicker_occ_buf, eff_occ_brier_buf, aux_f16, self._buf_lov_seed,
            _src_ign_override,
        )

        if not return_metrics:
            return total_loss, {}

        vals = torch.cat(
            [
                losses8_det,
                s4_l2_det,
                torch.stack(
                    [
                        total_loss.detach(), recon_det, aux_det, corr_det, pr_det,
                        proto_det, flicker_det, flicker_occ_det, occ_brier_det,
                    ],
                    dim=0,
                ),
            ],
            dim=0,
        ).tolist()
        return total_loss, {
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
            "loss_ohem_bce": float(vals[0]),
            "loss_lovasz": float(vals[1]),
            "loss_tversky": float(vals[2]),
            "loss_bd_tversky": float(vals[3]),
            "loss_empty": float(vals[4]),
            "loss_proto": float(vals[15]),
            "loss_flicker": float(vals[16]),
            "loss_flicker_occ": float(vals[17]),
            "loss_occ_brier": float(vals[18]),
        }


def make_vos_loss_q4(
    base: VOSLoss | nn.Module,
    *,
    device: torch.device | str | None = None,
    compile_core: bool = False,
    mode: str = "default",
    dynamic: bool = False,
    fullgraph: bool = True,
    ohem_max_frac: float | None = None,
    lovasz_seed: int = 1337,
    fixed_lovasz_seed: bool = False,
    enable_distractor_schedule: bool = False,
    enable_proto_schedule: bool = False,
    enable_flicker_schedule: bool = False,
    enable_occ_brier_schedule: bool = False,
    distractor_topk_pixels: int = 0,
    distractor_topk_blend: float = 0.5,
    distractor_min_pixels: float = 4.0,
    proto_loss_weight: float = 0.0,
    proto_margin_same: float = 0.25,
    proto_margin_anc: float = 0.20,
    flicker_loss_weight: float = 0.0,
    flicker_occ_weight: float = 0.0,
    occ_brier_weight: float = 0.0,
) -> VOSLossQ4:
    """Wrap any `VOSLoss` (or `CompilableVOSLoss`) into a native Gen 9 `VOSLossQ4` drop-in."""
    return VOSLossQ4(
        base,
        device=device,
        compile_core=compile_core,
        mode=mode,
        dynamic=dynamic,
        fullgraph=fullgraph,
        ohem_max_frac=ohem_max_frac,
        lovasz_seed=lovasz_seed,
        fixed_lovasz_seed=fixed_lovasz_seed,
        enable_distractor_schedule=enable_distractor_schedule,
        enable_proto_schedule=enable_proto_schedule,
        enable_flicker_schedule=enable_flicker_schedule,
        enable_occ_brier_schedule=enable_occ_brier_schedule,
        distractor_topk_pixels=distractor_topk_pixels,
        distractor_topk_blend=distractor_topk_blend,
        distractor_min_pixels=distractor_min_pixels,
        proto_loss_weight=proto_loss_weight,
        proto_margin_same=proto_margin_same,
        proto_margin_anc=proto_margin_anc,
        flicker_loss_weight=flicker_loss_weight,
        flicker_occ_weight=flicker_occ_weight,
        occ_brier_weight=occ_brier_weight,
    )


def unpatch_vos_loss_q4(criterion: VOSLossQ4) -> VOSLoss:
    """Reconstruct a stock `VOSLoss` with identical core hyperparameters from a `VOSLossQ4`."""
    return VOSLoss(
        loss_version=criterion.loss_version,
        bce_weight=criterion.bce_weight,
        focal_weight=criterion.focal_weight,
        focal_gamma=criterion.focal_gamma,
        focal_alpha=criterion.focal_alpha,
        dice_weight=criterion.dice_weight,
        boundary_weight=criterion.boundary_weight,
        boundary_radius=criterion.boundary_radius,
        occ_weight=criterion.occ_weight,
        prompt_recon_weight=criterion.prompt_recon_weight,
        aux_weight=criterion.aux_weight,
        dice_eps=criterion.dice_eps,
        ohem_weight=criterion.ohem_weight,
        ohem_top_frac=criterion.ohem_top_frac,
        ohem_min_pixels=criterion.ohem_min_pixels,
        ohem_pos_weight=criterion.ohem_pos_weight,
        ohem_label_smoothing=criterion.ohem_label_smoothing,
        lovasz_weight=criterion.lovasz_weight,
        lovasz_num_points=criterion.lovasz_num_points,
        lovasz_error_ordered=criterion.lovasz_error_ordered,
        tversky_weight=criterion.tversky_weight,
        tversky_alpha=criterion.tversky_alpha,
        tversky_beta=criterion.tversky_beta,
        boundary_tversky_weight=criterion.boundary_tversky_weight,
        corr_aux_weight=criterion.corr_aux_weight,
        empty_max_logit_weight=criterion.empty_max_logit_weight,
        empty_max_logit_margin=criterion.empty_max_logit_margin,
        empty_topk_pixels=criterion.empty_topk_pixels,
        scale_area_beta=criterion.scale_area_beta,
        scale_area_ref=criterion.scale_area_ref,
        scale_area_min=criterion.scale_area_min,
        scale_area_max=criterion.scale_area_max,
        occ_pos_weight=criterion.occ_pos_weight,
        occ_focal_gamma=criterion.occ_focal_gamma,
        joint_empty_weight=criterion.joint_empty_weight,
        pointrend_weight=criterion.pointrend_weight,
        unc_weight=criterion.unc_weight,
        pass1_aux_weight=criterion.pass1_aux_weight,
        distractor_loss_weight=criterion.distractor_loss_weight,
        distractor_margin=criterion.distractor_margin,
        distractor_gamma=criterion.distractor_gamma,
        distractor_guard_radius=criterion.distractor_guard_radius,
        aux_native_res=criterion.aux_native_res,
    )


# ---------------------------------------------------------------------------
# Gen 10A Pillar 1 (`G10-M1`): Multi-Object Soft-Aggregation, Zero-FP32-Copy
# Fused `(K+1)`-Way CE + Sibling Competition Margin (`vos_q4_mo_ce_fwd/bwd`),
# & `VOSMultiObjLossQ4(VOSLossQ4)` (`0` spills, `0.0` det, exact `K=1` compat)
# ---------------------------------------------------------------------------

NEG_INF_LOGIT: float = -1e4
_MO_CE_COMPILED_KERNELS: dict[str, Any] = {}


def get_vos_mo_ce_compiled_kernels() -> dict[str, dict[str, int]]:
    """Return `{name: {n_spills, shared_bytes, n_regs}}` for all compiled multi-object CE/compete kernels."""
    out: dict[str, dict[str, int]] = {}
    for kname, ck in _MO_CE_COMPILED_KERNELS.items():
        meta = getattr(ck, "metadata", None)
        n_spills = int(getattr(ck, "n_spills", 0))
        shared = int(
            getattr(meta, "shared", getattr(ck, "shared", 0))
            if meta is not None
            else getattr(ck, "shared", 0)
        )
        n_regs = int(getattr(ck, "n_regs", 0))
        out[kname] = {"n_spills": n_spills, "shared_bytes": shared, "n_regs": n_regs}
    return out


def soft_aggregate_logits(
    obj_logits: torch.Tensor,
    valid_objects: torch.Tensor | None = None,
    neg_fill: float = NEG_INF_LOGIT,
    *,
    seen_objects: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact log-space Bayes soft-aggregation `[B, (T,) K, H, W] -> [B, (T,) K+1, H, W] = [BG=0, l_1..l_K]`."""
    masked = obj_logits
    active: torch.Tensor | None = None

    if valid_objects is not None:
        v = valid_objects.to(dtype=torch.bool, device=obj_logits.device)
        while v.ndim < obj_logits.ndim - 2:
            v = v.unsqueeze(1)
        active = v

    if seen_objects is not None:
        s = seen_objects.to(dtype=torch.bool, device=obj_logits.device)
        while s.ndim < obj_logits.ndim - 2:
            s = s.unsqueeze(1)
        active = s if active is None else (active & s)

    if active is not None:
        masked = torch.where(active.unsqueeze(-1).unsqueeze(-1), masked, masked.new_full((), float(neg_fill)))

    bg_zeros = torch.zeros_like(masked[..., :1, :, :])
    return torch.cat([bg_zeros, masked], dim=-3)


def compute_other_masks(
    masks: torch.Tensor,
    valid_objects: torch.Tensor | None = None,
    *,
    k_dim: int = -3,
) -> torch.Tensor:
    """Compute clamped union/sum of all OTHER valid objects' masks per object slot."""
    kd = k_dim if k_dim >= 0 else masks.ndim + k_dim
    if valid_objects is not None:
        v = valid_objects.to(dtype=masks.dtype, device=masks.device)
        shape = [1] * masks.ndim
        shape[0] = int(v.shape[0])
        shape[kd] = int(v.shape[1])
        m = masks * v.reshape(shape)
    else:
        m = masks

    if int(m.shape[kd]) <= 1:
        return torch.zeros_like(m)

    total = m.sum(dim=kd, keepdim=True)
    return (total - m).clamp(0.0, 1.0)


def vos_q4_mo_ce_pytorch_ref(
    obj_logits: torch.Tensor,            # [B, T, K, H, W]
    target_masks: torch.Tensor,          # [B, T, K, H, W]
    valid_objects: torch.Tensor,         # [B, K] bool
    valid_frame_mask: torch.Tensor,      # [B, T] float32
    sample_weights: torch.Tensor,        # [B] float32
    ignore_pixel_mask: torch.Tensor,     # [B, T, H, W] or dummy
    has_ign: bool,
    margin: float = 2.0,
    prompt_ce_scale: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch FP32 reference for `second_opt::vos_q4_mo_ce_fwd` (CPU fallback & parity oracle)."""
    B, T, K, H, W = obj_logits.shape
    HW = H * W
    dev = obj_logits.device
    l_f_raw = obj_logits.float().reshape(B, T, K, HW)
    y_f_raw = target_masks.float().reshape(B, T, K, HW)
    val_bk = valid_objects.to(dtype=torch.bool, device=dev)  # [B, K]
    vf_raw = valid_frame_mask.float().reshape(B, T)
    vf = torch.where(torch.isfinite(vf_raw), vf_raw.clamp(0.0, 1.0), torch.zeros_like(vf_raw))
    sw_raw = sample_weights.float().reshape(B)
    sw = torch.where(torch.isfinite(sw_raw) & (sw_raw > 0.0), sw_raw, torch.zeros_like(sw_raw))

    if has_ign:
        ign = ignore_pixel_mask.float().reshape(B, T, HW)
        is_valid_pix = torch.isfinite(ign) & (ign <= 0.5)  # [B, T, HW]
    else:
        is_valid_pix = torch.ones((B, T, HW), dtype=torch.bool, device=dev)

    pix_obj_valid = is_valid_pix.unsqueeze(2) & val_bk[:, None, :, None]
    l_f_val = torch.where(pix_obj_valid, l_f_raw, torch.zeros_like(l_f_raw))
    y_f = torch.where(pix_obj_valid, y_f_raw, torch.zeros_like(y_f_raw))

    # First valid object with y > 0.5 owns the pixel; otherwise BG (-1)
    fg_valid = (y_f > 0.5) & val_bk[:, None, :, None]  # [B, T, K, HW]
    has_fg = fg_valid.any(dim=2)                       # [B, T, HW]
    owner_k = fg_valid.to(dtype=torch.int64).argmax(dim=2)  # [B, T, HW]
    owner = torch.where(has_fg, owner_k, torch.full_like(owner_k, -1))

    # Online detached IoU & GT visibility per (B, T, K)
    pred_pos = (l_f_val.detach() > 0.0) & is_valid_pix.unsqueeze(2)
    gt_pos = (y_f > 0.5) & is_valid_pix.unsqueeze(2)
    inter = (pred_pos & gt_pos).float().sum(dim=-1)
    union = (pred_pos | gt_pos).float().sum(dim=-1)
    gt_area = gt_pos.float().sum(dim=-1)
    iou_gt = (inter / (union + 1e-4)) * val_bk[:, None, :].float()
    gt_vis = (gt_area > 0.5) & val_bk[:, None, :]

    # Frame weights (t=0 gets prompt_ce_scale when T > 1)
    t_scale = torch.ones((T,), dtype=torch.float32, device=dev)
    if T > 1:
        t_scale[0] = float(prompt_ce_scale)
    fw = vf * sw[:, None] * t_scale[None, :]                      # [B, T]
    frame_act = fw > 0.0
    l_f = torch.where(frame_act[:, :, None, None], l_f_val, torch.zeros_like(l_f_val))

    # Term 1: (K+1)-way log-softmax CE (BG=0, inactive=-inf)
    bg_zero = torch.zeros((B, T, 1, HW), dtype=torch.float32, device=dev)
    l_masked = torch.where(val_bk[:, None, :, None], l_f, torch.full_like(l_f, -1e20))
    all_logits = torch.cat([bg_zero, l_masked], dim=2)  # [B, T, K+1, HW]
    lse = torch.logsumexp(all_logits, dim=2)            # [B, T, HW]
    owner_cls = owner + 1                               # 0 = BG, k+1 = obj k
    owner_l = torch.gather(all_logits, 2, owner_cls.unsqueeze(2)).squeeze(2)
    ce_pix = torch.where(is_valid_pix, lse - owner_l, torch.zeros_like(lse))
    ce_sum = ce_pix.sum(dim=-1)                                   # [B, T]
    valid_cnt = is_valid_pix.float().sum(dim=-1)                  # [B, T]

    has_vp = (valid_cnt > 0.5).float()
    ce_fw = fw * has_vp
    ce_frame = ce_sum / valid_cnt.clamp_min(1.0)
    loss_ce = torch.where(ce_fw > 0.0, ce_fw * ce_frame, torch.zeros_like(ce_frame)).sum() / ce_fw.sum().clamp_min(1e-6)

    # Term 3: Sibling competition margin softplus(margin - (l_owner - rival_max))
    n_active = val_bk.to(dtype=torch.int32).sum(dim=1)            # [B]
    multi_b = (n_active >= 2)[:, None, None]                      # [B, 1, 1]
    if K >= 2:
        k_ids = torch.arange(K, device=dev).view(1, 1, K, 1)
        rival_mask = val_bk[:, None, :, None] & (k_ids != owner.unsqueeze(2))
        rival_logits = torch.where(rival_mask, l_f, torch.full_like(l_f, -1e20))
        rival_max = rival_logits.max(dim=2).values                # [B, T, HW]
        comp_mask = is_valid_pix & has_fg & multi_b
        comp_pix = torch.where(
            comp_mask,
            F.softplus(float(margin) - (owner_l - rival_max)),
            torch.zeros_like(owner_l),
        )
        comp_sum = comp_pix.sum(dim=-1)                           # [B, T]
        comp_cnt = comp_mask.float().sum(dim=-1)                  # [B, T]
        comp_fw = fw * (comp_cnt > 0.5).float()
        comp_frame = comp_sum / comp_cnt.clamp_min(1.0)
        loss_comp = torch.where(comp_fw > 0.0, comp_fw * comp_frame, torch.zeros_like(comp_frame)).sum() / comp_fw.sum().clamp_min(1e-6)
    else:
        loss_comp = l_f.reshape(-1)[:0].sum() * 0.0

    return loss_ce, loss_comp, iou_gt, gt_vis


@triton.jit
def _vos_q4_mo_ce_tile_stats_kernel(
    logits_ptr,      # [B, T, K, H, W] strided bf16/fp16/fp32
    targets_ptr,     # [B, T, K, H, W] strided
    ign_ptr,         # [B, T, H, W] strided (or dummy)
    valid_obj_ptr,   # [B, K] uint8
    tile_stats_ptr,  # [B*T, N_TILES, 4] fp32: [ce_sum, valid_cnt, comp_sum, comp_fg_cnt]
    iou_tiles_ptr,   # [B*T, N_TILES, K, 3] fp32: [inter, union, gt_area]
    T,
    K,
    H,
    W,
    HW,
    N_TILES,
    stride_lb,
    stride_lt,
    stride_lk,
    stride_lh,
    stride_lw,
    stride_tb,
    stride_tt,
    stride_tk,
    stride_th,
    stride_tw,
    stride_ib,
    stride_it,
    stride_ih,
    stride_iw,
    margin,
    HAS_IGN: tl.constexpr,
    K_STATIC: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    tile_id = tl.program_id(0).to(tl.int64)
    bt = tl.program_id(1).to(tl.int64)
    t_i64 = tl.full((), 0, tl.int64) + T
    k_i64 = tl.full((), 0, tl.int64) + K
    w_i64 = tl.full((), 0, tl.int64) + W
    nt_i64 = tl.full((), 0, tl.int64) + N_TILES
    b = bt // t_i64
    t = bt - b * t_i64

    offs = tile_id * BLOCK_HW + tl.arange(0, BLOCK_HW)
    in_bounds = offs < HW
    oh = offs // w_i64
    ow = offs - oh * w_i64

    if HAS_IGN:
        ign_v = tl.load(
            ign_ptr + b * stride_ib + t * stride_it + oh * stride_ih + ow * stride_iw,
            mask=in_bounds,
            other=1.0,
        ).to(tl.float32)
        is_valid = in_bounds & (tl.abs(ign_v) <= 3.4028234663852886e38) & (ign_v <= 0.5)
    else:
        is_valid = in_bounds

    l_bt_base = logits_ptr + b * stride_lb + t * stride_lt
    t_bt_base = targets_ptr + b * stride_tb + t * stride_tt
    pix_l_off = oh * stride_lh + ow * stride_lw
    pix_t_off = oh * stride_th + ow * stride_tw

    max_l = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    owner = tl.full((BLOCK_HW,), -1, dtype=tl.int32)
    owner_l = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    top1_l = tl.full((BLOCK_HW,), -1.0e20, dtype=tl.float32)
    top2_l = tl.full((BLOCK_HW,), -1.0e20, dtype=tl.float32)
    top1_k = tl.full((BLOCK_HW,), -1, dtype=tl.int32)
    n_active = tl.zeros((), dtype=tl.int32)

    iou_tile_base = (bt * nt_i64 + tile_id) * k_i64 * 3

    # Pass 1 over K: max_l, owner, top-2 active logits, & online detached IoU stats
    for k_idx in tl.static_range(0, K_STATIC):
        if k_idx < K:
            vk = tl.load(valid_obj_ptr + b * k_i64 + k_idx).to(tl.int32)
            if vk != 0:
                n_active += 1
                lk = tl.load(l_bt_base + k_idx * stride_lk + pix_l_off, mask=is_valid, other=0.0).to(tl.float32)
                yk = tl.load(t_bt_base + k_idx * stride_tk + pix_t_off, mask=is_valid, other=0.0).to(tl.float32)

                max_l = tl.maximum(max_l, lk)
                is_fg = yk > 0.5
                take_owner = is_fg & (owner < 0)
                owner = tl.where(take_owner, k_idx, owner)
                owner_l = tl.where(take_owner, lk, owner_l)

                gt1 = lk > top1_l
                top2_l = tl.where(gt1, top1_l, tl.maximum(top2_l, lk))
                top1_k = tl.where(gt1, k_idx, top1_k)
                top1_l = tl.where(gt1, lk, top1_l)

                pred_pos = is_valid & (lk > 0.0)
                gt_pos = is_valid & is_fg
                inter_s = tl.sum(tl.where(pred_pos & gt_pos, 1.0, 0.0), axis=0)
                union_s = tl.sum(tl.where(pred_pos | gt_pos, 1.0, 0.0), axis=0)
                gt_s = tl.sum(tl.where(gt_pos, 1.0, 0.0), axis=0)
                tl.store(iou_tiles_ptr + iou_tile_base + k_idx * 3 + 0, inter_s)
                tl.store(iou_tiles_ptr + iou_tile_base + k_idx * 3 + 1, union_s)
                tl.store(iou_tiles_ptr + iou_tile_base + k_idx * 3 + 2, gt_s)
            else:
                tl.store(iou_tiles_ptr + iou_tile_base + k_idx * 3 + 0, 0.0)
                tl.store(iou_tiles_ptr + iou_tile_base + k_idx * 3 + 1, 0.0)
                tl.store(iou_tiles_ptr + iou_tile_base + k_idx * 3 + 2, 0.0)

    # Pass 2 over K: exact overflow-free LogSumExp
    sum_exp = tl.exp(0.0 - max_l)
    for k_idx in tl.static_range(0, K_STATIC):
        if k_idx < K:
            vk = tl.load(valid_obj_ptr + b * k_i64 + k_idx).to(tl.int32)
            if vk != 0:
                lk = tl.load(l_bt_base + k_idx * stride_lk + pix_l_off, mask=is_valid, other=0.0).to(tl.float32)
                sum_exp += tl.exp(lk - max_l)

    lse = max_l + tl.log(sum_exp)
    ce_pix = tl.where(is_valid, lse - owner_l, 0.0)
    ce_sum = tl.sum(ce_pix, axis=0)
    valid_cnt = tl.sum(tl.where(is_valid, 1.0, 0.0), axis=0)

    comp_mask = is_valid & (owner >= 0) & (n_active >= 2)
    rival_max = tl.where(owner == top1_k, top2_l, top1_l)
    comp_pix = tl.where(comp_mask, _q4_softplus(margin - (owner_l - rival_max)), 0.0)
    comp_sum = tl.sum(comp_pix, axis=0)
    comp_cnt = tl.sum(tl.where(comp_mask, 1.0, 0.0), axis=0)

    st_off = (bt * nt_i64 + tile_id) * 4
    tl.store(tile_stats_ptr + st_off + 0, ce_sum)
    tl.store(tile_stats_ptr + st_off + 1, valid_cnt)
    tl.store(tile_stats_ptr + st_off + 2, comp_sum)
    tl.store(tile_stats_ptr + st_off + 3, comp_cnt)


@triton.jit
def _vos_q4_mo_ce_frame_reduce_kernel(
    tile_stats_ptr,   # [B*T, N_TILES, 4]
    iou_tiles_ptr,    # [B*T, N_TILES, K, 3]
    valid_obj_ptr,    # [B, K] uint8
    frame_stats_ptr,  # [B*T, 4] fp32
    iou_gt_ptr,       # [B*T, K] fp32
    gt_vis_ptr,       # [B*T, K] uint8
    T,
    K,
    N_TILES,
    K_STATIC: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    bt = tl.program_id(0).to(tl.int64)
    t_i64 = tl.full((), 0, tl.int64) + T
    k_i64 = tl.full((), 0, tl.int64) + K
    nt_i64 = tl.full((), 0, tl.int64) + N_TILES
    b = bt // t_i64

    ce_s = tl.zeros((), dtype=tl.float32)
    vc_s = tl.zeros((), dtype=tl.float32)
    cp_s = tl.zeros((), dtype=tl.float32)
    cc_s = tl.zeros((), dtype=tl.float32)

    base_st = bt * nt_i64 * 4
    for t0 in range(0, N_TILES, BLOCK_T):
        offs = t0 + tl.arange(0, BLOCK_T)
        m = offs < N_TILES
        o64 = offs.to(tl.int64) * 4
        ce_s += tl.sum(tl.load(tile_stats_ptr + base_st + o64 + 0, mask=m, other=0.0), axis=0)
        vc_s += tl.sum(tl.load(tile_stats_ptr + base_st + o64 + 1, mask=m, other=0.0), axis=0)
        cp_s += tl.sum(tl.load(tile_stats_ptr + base_st + o64 + 2, mask=m, other=0.0), axis=0)
        cc_s += tl.sum(tl.load(tile_stats_ptr + base_st + o64 + 3, mask=m, other=0.0), axis=0)

    tl.store(frame_stats_ptr + bt * 4 + 0, ce_s)
    tl.store(frame_stats_ptr + bt * 4 + 1, vc_s)
    tl.store(frame_stats_ptr + bt * 4 + 2, cp_s)
    tl.store(frame_stats_ptr + bt * 4 + 3, cc_s)

    base_iou = bt * nt_i64 * k_i64 * 3
    for k_idx in tl.static_range(0, K_STATIC):
        if k_idx < K:
            vk = tl.load(valid_obj_ptr + b * k_i64 + k_idx).to(tl.int32)
            if vk != 0:
                inter = tl.zeros((), dtype=tl.float32)
                union = tl.zeros((), dtype=tl.float32)
                gt_a = tl.zeros((), dtype=tl.float32)
                for t0 in range(0, N_TILES, BLOCK_T):
                    offs = t0 + tl.arange(0, BLOCK_T)
                    m = offs < N_TILES
                    o_i = offs.to(tl.int64) * (k_i64 * 3) + k_idx * 3
                    inter += tl.sum(tl.load(iou_tiles_ptr + base_iou + o_i + 0, mask=m, other=0.0), axis=0)
                    union += tl.sum(tl.load(iou_tiles_ptr + base_iou + o_i + 1, mask=m, other=0.0), axis=0)
                    gt_a += tl.sum(tl.load(iou_tiles_ptr + base_iou + o_i + 2, mask=m, other=0.0), axis=0)
                tl.store(iou_gt_ptr + bt * k_i64 + k_idx, inter / (union + 1e-4))
                tl.store(gt_vis_ptr + bt * k_i64 + k_idx, tl.where(gt_a > 0.5, 1, 0).to(tl.uint8))
            else:
                tl.store(iou_gt_ptr + bt * k_i64 + k_idx, 0.0)
                tl.store(gt_vis_ptr + bt * k_i64 + k_idx, tl.full((), 0, dtype=tl.uint8))


@triton.jit
def _vos_q4_mo_ce_bwd_kernel(
    logits_ptr,      # [B, T, K, H, W] strided
    targets_ptr,     # [B, T, K, H, W] strided
    ign_ptr,         # [B, T, H, W] strided (or dummy)
    valid_obj_ptr,   # [B, K] uint8
    ce_scale_ptr,    # [B*T] fp32 (dL_ce * ce_fw / valid_cnt / ce_fw_sum)
    comp_scale_ptr,  # [B*T] fp32 (dL_comp * comp_fw / comp_cnt / comp_fw_sum)
    dlogits_ptr,     # [B, T, K, H, W] contiguous native dtype (out)
    T,
    K,
    H,
    W,
    HW,
    stride_lb,
    stride_lt,
    stride_lk,
    stride_lh,
    stride_lw,
    stride_tb,
    stride_tt,
    stride_tk,
    stride_th,
    stride_tw,
    stride_ib,
    stride_it,
    stride_ih,
    stride_iw,
    margin,
    HAS_IGN: tl.constexpr,
    K_STATIC: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    tile_id = tl.program_id(0).to(tl.int64)
    bt = tl.program_id(1).to(tl.int64)
    t_i64 = tl.full((), 0, tl.int64) + T
    k_i64 = tl.full((), 0, tl.int64) + K
    w_i64 = tl.full((), 0, tl.int64) + W
    hw_i64 = tl.full((), 0, tl.int64) + HW
    b = bt // t_i64
    t = bt - b * t_i64

    ce_sc = tl.load(ce_scale_ptr + bt)
    cp_sc = tl.load(comp_scale_ptr + bt)

    offs = tile_id * BLOCK_HW + tl.arange(0, BLOCK_HW)
    in_bounds = offs < HW
    oh = offs // w_i64
    ow = offs - oh * w_i64

    dl_bt_base = dlogits_ptr + bt * k_i64 * hw_i64
    if (ce_sc == 0.0) & (cp_sc == 0.0):
        zeros_v = tl.zeros((BLOCK_HW,), dtype=tl.float32)
        for k_idx in tl.static_range(0, K_STATIC):
            if k_idx < K:
                tl.store(dl_bt_base + k_idx * hw_i64 + offs, zeros_v, mask=in_bounds)
        return

    if HAS_IGN:
        ign_v = tl.load(
            ign_ptr + b * stride_ib + t * stride_it + oh * stride_ih + ow * stride_iw,
            mask=in_bounds,
            other=1.0,
        ).to(tl.float32)
        is_valid = in_bounds & (tl.abs(ign_v) <= 3.4028234663852886e38) & (ign_v <= 0.5)
    else:
        is_valid = in_bounds

    l_bt_base = logits_ptr + b * stride_lb + t * stride_lt
    t_bt_base = targets_ptr + b * stride_tb + t * stride_tt
    pix_l_off = oh * stride_lh + ow * stride_lw
    pix_t_off = oh * stride_th + ow * stride_tw

    max_l = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    owner = tl.full((BLOCK_HW,), -1, dtype=tl.int32)
    owner_l = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    top1_l = tl.full((BLOCK_HW,), -1.0e20, dtype=tl.float32)
    top2_l = tl.full((BLOCK_HW,), -1.0e20, dtype=tl.float32)
    top1_k = tl.full((BLOCK_HW,), -1, dtype=tl.int32)
    top2_k = tl.full((BLOCK_HW,), -1, dtype=tl.int32)
    n_active = tl.zeros((), dtype=tl.int32)

    for k_idx in tl.static_range(0, K_STATIC):
        if k_idx < K:
            vk = tl.load(valid_obj_ptr + b * k_i64 + k_idx).to(tl.int32)
            if vk != 0:
                n_active += 1
                lk = tl.load(l_bt_base + k_idx * stride_lk + pix_l_off, mask=is_valid, other=0.0).to(tl.float32)
                yk = tl.load(t_bt_base + k_idx * stride_tk + pix_t_off, mask=is_valid, other=0.0).to(tl.float32)

                max_l = tl.maximum(max_l, lk)
                take_owner = (yk > 0.5) & (owner < 0)
                owner = tl.where(take_owner, k_idx, owner)
                owner_l = tl.where(take_owner, lk, owner_l)

                gt1 = lk > top1_l
                gt2 = (~gt1) & (lk > top2_l)
                top2_k = tl.where(gt1, top1_k, tl.where(gt2, k_idx, top2_k))
                top2_l = tl.where(gt1, top1_l, tl.where(gt2, lk, top2_l))
                top1_k = tl.where(gt1, k_idx, top1_k)
                top1_l = tl.where(gt1, lk, top1_l)

    sum_exp = tl.exp(0.0 - max_l)
    for k_idx in tl.static_range(0, K_STATIC):
        if k_idx < K:
            vk = tl.load(valid_obj_ptr + b * k_i64 + k_idx).to(tl.int32)
            if vk != 0:
                lk = tl.load(l_bt_base + k_idx * stride_lk + pix_l_off, mask=is_valid, other=0.0).to(tl.float32)
                sum_exp += tl.exp(lk - max_l)

    lse = max_l + tl.log(sum_exp)
    comp_mask = is_valid & (owner >= 0) & (n_active >= 2)
    rival_l = tl.where(owner == top1_k, top2_l, top1_l)
    rival_k = tl.where(owner == top1_k, top2_k, top1_k)
    s_comp = tl.where(comp_mask, cp_sc * tl.sigmoid(margin - (owner_l - rival_l)), 0.0)

    for k_idx in tl.static_range(0, K_STATIC):
        if k_idx < K:
            vk = tl.load(valid_obj_ptr + b * k_i64 + k_idx).to(tl.int32)
            if vk != 0:
                lk = tl.load(l_bt_base + k_idx * stride_lk + pix_l_off, mask=is_valid, other=0.0).to(tl.float32)
                pk = tl.exp(lk - lse)
                g_ce = tl.where(is_valid, ce_sc * (pk - tl.where(owner == k_idx, 1.0, 0.0)), 0.0)
                g_comp = tl.where(owner == k_idx, -s_comp, 0.0) + tl.where(rival_k == k_idx, s_comp, 0.0)
                tl.store(dl_bt_base + k_idx * hw_i64 + offs, g_ce + g_comp, mask=in_bounds)
            else:
                tl.store(dl_bt_base + k_idx * hw_i64 + offs, tl.zeros((BLOCK_HW,), dtype=tl.float32), mask=in_bounds)


def _mo_ce_k_static(k: int) -> int:
    if k <= 4:
        return k
    if k <= 8:
        return 8
    return 16


def _use_triton_mo_ce(obj_logits: torch.Tensor) -> bool:
    if not obj_logits.is_cuda or obj_logits.numel() == 0:
        return False
    k = int(obj_logits.shape[2])
    return 1 <= k <= 16


@torch.library.custom_op("second_opt::vos_q4_mo_ce_fwd", mutates_args=())
def _vos_q4_mo_ce_fwd_op(
    obj_logits: torch.Tensor,
    target_masks: torch.Tensor,
    valid_objects: torch.Tensor,
    valid_frame_mask: torch.Tensor,
    sample_weights: torch.Tensor,
    ignore_pixel_mask: torch.Tensor,
    has_ign: bool,
    margin: float,
    prompt_ce_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, K, H, W = obj_logits.shape
    dev = obj_logits.device
    if not _use_triton_mo_ce(obj_logits):
        l_ce, l_cp, iou_gt, gt_vis = vos_q4_mo_ce_pytorch_ref(
            obj_logits,
            target_masks,
            valid_objects,
            valid_frame_mask,
            sample_weights,
            ignore_pixel_mask,
            has_ign,
            margin,
            prompt_ce_scale,
        )
        return (
            l_ce,
            l_cp,
            iou_gt,
            gt_vis.to(dtype=torch.uint8),
            torch.zeros((B * T,), device=dev, dtype=torch.float32),
            torch.zeros((B * T,), device=dev, dtype=torch.float32),
        )

    HW = H * W
    BT = B * T
    block_hw = 512
    n_tiles = (HW + block_hw - 1) // block_hw
    k_static = _mo_ce_k_static(K)

    val_u8 = valid_objects.to(device=dev, dtype=torch.uint8).contiguous()
    tile_stats = torch.empty((BT, n_tiles, 4), device=dev, dtype=torch.float32)
    iou_tiles = torch.empty((BT, n_tiles, K, 3), device=dev, dtype=torch.float32)
    frame_stats = torch.empty((BT, 4), device=dev, dtype=torch.float32)
    iou_gt_flat = torch.empty((BT, K), device=dev, dtype=torch.float32)
    gt_vis_flat = torch.empty((BT, K), device=dev, dtype=torch.uint8)

    slb, slt, slk, slh, slw = obj_logits.stride()
    stb, stt, stk, sth, stw = target_masks.stride()
    if has_ign:
        ign_4d = ignore_pixel_mask.squeeze(2) if ignore_pixel_mask.ndim == 5 else ignore_pixel_mask
        sib, sit, sih, siw = ign_4d.stride()
    else:
        ign_4d = ignore_pixel_mask
        sib = sit = sih = siw = 0

    ck1 = _vos_q4_mo_ce_tile_stats_kernel[(n_tiles, BT)](
        obj_logits,
        target_masks,
        ign_4d,
        val_u8,
        tile_stats,
        iou_tiles,
        T,
        K,
        H,
        W,
        HW,
        n_tiles,
        slb,
        slt,
        slk,
        slh,
        slw,
        stb,
        stt,
        stk,
        sth,
        stw,
        sib,
        sit,
        sih,
        siw,
        float(margin),
        HAS_IGN=bool(has_ign),
        K_STATIC=k_static,
        BLOCK_HW=block_hw,
        num_warps=4,
    )
    _MO_CE_COMPILED_KERNELS[f"vos_q4_mo_ce_fwd_k{k_static}_ign{int(has_ign)}"] = ck1

    ck2 = _vos_q4_mo_ce_frame_reduce_kernel[(BT,)](
        tile_stats,
        iou_tiles,
        val_u8,
        frame_stats,
        iou_gt_flat,
        gt_vis_flat,
        T,
        K,
        n_tiles,
        K_STATIC=k_static,
        BLOCK_T=256,
        num_warps=4,
    )
    _MO_CE_COMPILED_KERNELS[f"vos_q4_mo_ce_reduce_k{k_static}"] = ck2

    ce_sum = frame_stats[:, 0].reshape(B, T)
    valid_cnt = frame_stats[:, 1].reshape(B, T)
    comp_sum = frame_stats[:, 2].reshape(B, T)
    comp_cnt = frame_stats[:, 3].reshape(B, T)

    t_scale = torch.ones((T,), dtype=torch.float32, device=dev)
    if T > 1:
        t_scale[0] = float(prompt_ce_scale)
    vf_raw = valid_frame_mask.float().reshape(B, T)
    vf_clean = torch.where(torch.isfinite(vf_raw), vf_raw.clamp(0.0, 1.0), torch.zeros_like(vf_raw))
    sw_raw = sample_weights.float().reshape(B, 1)
    sw_clean = torch.where(torch.isfinite(sw_raw) & (sw_raw > 0.0), sw_raw, torch.zeros_like(sw_raw))
    fw = vf_clean * sw_clean * t_scale[None, :]

    ce_fw = fw * (valid_cnt > 0.5).float()
    ce_fw_den = ce_fw.sum().clamp_min(1e-6)
    ce_fr = ce_sum / valid_cnt.clamp_min(1.0)
    loss_ce = torch.where(ce_fw > 0.0, ce_fw * ce_fr, torch.zeros_like(ce_fr)).sum() / ce_fw_den
    ce_norm_bt = (ce_fw / (valid_cnt.clamp_min(1.0) * ce_fw_den)).reshape(BT).contiguous()

    comp_fw = fw * (comp_cnt > 0.5).float()
    comp_fw_den = comp_fw.sum().clamp_min(1e-6)
    comp_fr = comp_sum / comp_cnt.clamp_min(1.0)
    loss_comp = torch.where(comp_fw > 0.0, comp_fw * comp_fr, torch.zeros_like(comp_fr)).sum() / comp_fw_den
    comp_norm_bt = (comp_fw / (comp_cnt.clamp_min(1.0) * comp_fw_den)).reshape(BT).contiguous()

    return (
        loss_ce,
        loss_comp,
        iou_gt_flat.reshape(B, T, K),
        gt_vis_flat.reshape(B, T, K),
        ce_norm_bt,
        comp_norm_bt,
    )


@torch.library.custom_op("second_opt::vos_q4_mo_ce_bwd", mutates_args=())
def _vos_q4_mo_ce_bwd_op(
    d_loss_ce: torch.Tensor,
    d_loss_comp: torch.Tensor,
    obj_logits: torch.Tensor,
    target_masks: torch.Tensor,
    valid_objects: torch.Tensor,
    valid_frame_mask: torch.Tensor,
    sample_weights: torch.Tensor,
    ignore_pixel_mask: torch.Tensor,
    ce_norm_bt: torch.Tensor,
    comp_norm_bt: torch.Tensor,
    has_ign: bool,
    margin: float,
    prompt_ce_scale: float,
) -> torch.Tensor:
    if not _use_triton_mo_ce(obj_logits):
        with torch.enable_grad():
            l_ = obj_logits.detach().float().requires_grad_(True)
            l_ce, l_cp, _, _ = vos_q4_mo_ce_pytorch_ref(
                l_,
                target_masks,
                valid_objects,
                valid_frame_mask,
                sample_weights,
                ignore_pixel_mask,
                has_ign,
                margin,
                prompt_ce_scale,
            )
            g = torch.autograd.grad((l_ce, l_cp), (l_,), (d_loss_ce.float(), d_loss_comp.float()), allow_unused=True)[0]
            return (g if g is not None else torch.zeros_like(l_)).to(dtype=obj_logits.dtype)

    B, T, K, H, W = obj_logits.shape
    HW = H * W
    BT = B * T
    dev = obj_logits.device
    block_hw = 512
    n_tiles = (HW + block_hw - 1) // block_hw
    k_static = _mo_ce_k_static(K)

    ce_n = ce_norm_bt.float()
    d_ce = d_loss_ce.float()
    ce_scale = torch.where((ce_n != 0.0) & (d_ce != 0.0), ce_n * d_ce, torch.zeros_like(ce_n)).contiguous()
    cp_n = comp_norm_bt.float()
    d_cp = d_loss_comp.float()
    comp_scale = torch.where((cp_n != 0.0) & (d_cp != 0.0), cp_n * d_cp, torch.zeros_like(cp_n)).contiguous()
    val_u8 = valid_objects.to(device=dev, dtype=torch.uint8).contiguous()
    d_logits = torch.empty((B, T, K, H, W), device=dev, dtype=obj_logits.dtype)

    slb, slt, slk, slh, slw = obj_logits.stride()
    stb, stt, stk, sth, stw = target_masks.stride()
    if has_ign:
        ign_4d = ignore_pixel_mask.squeeze(2) if ignore_pixel_mask.ndim == 5 else ignore_pixel_mask
        sib, sit, sih, siw = ign_4d.stride()
    else:
        ign_4d = ignore_pixel_mask
        sib = sit = sih = siw = 0

    ck = _vos_q4_mo_ce_bwd_kernel[(n_tiles, BT)](
        obj_logits,
        target_masks,
        ign_4d,
        val_u8,
        ce_scale,
        comp_scale,
        d_logits,
        T,
        K,
        H,
        W,
        HW,
        slb,
        slt,
        slk,
        slh,
        slw,
        stb,
        stt,
        stk,
        sth,
        stw,
        sib,
        sit,
        sih,
        siw,
        float(margin),
        HAS_IGN=bool(has_ign),
        K_STATIC=k_static,
        BLOCK_HW=block_hw,
        num_warps=4,
    )
    _MO_CE_COMPILED_KERNELS[f"vos_q4_mo_ce_bwd_k{k_static}_ign{int(has_ign)}"] = ck
    return d_logits


def _vos_q4_mo_ce_fwd_fake(
    obj_logits: torch.Tensor,
    target_masks: torch.Tensor,
    valid_objects: torch.Tensor,
    valid_frame_mask: torch.Tensor,
    sample_weights: torch.Tensor,
    ignore_pixel_mask: torch.Tensor,
    has_ign: bool,
    margin: float,
    prompt_ce_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, K = int(obj_logits.shape[0]), int(obj_logits.shape[1]), int(obj_logits.shape[2])
    return (
        obj_logits.new_empty((), dtype=torch.float32),
        obj_logits.new_empty((), dtype=torch.float32),
        obj_logits.new_empty((B, T, K), dtype=torch.float32),
        obj_logits.new_empty((B, T, K), dtype=torch.uint8),
        obj_logits.new_empty((B * T,), dtype=torch.float32),
        obj_logits.new_empty((B * T,), dtype=torch.float32),
    )


def _vos_q4_mo_ce_bwd_fake(
    d_loss_ce: torch.Tensor,
    d_loss_comp: torch.Tensor,
    obj_logits: torch.Tensor,
    target_masks: torch.Tensor,
    valid_objects: torch.Tensor,
    valid_frame_mask: torch.Tensor,
    sample_weights: torch.Tensor,
    ignore_pixel_mask: torch.Tensor,
    ce_norm_bt: torch.Tensor,
    comp_norm_bt: torch.Tensor,
    has_ign: bool,
    margin: float,
    prompt_ce_scale: float,
) -> torch.Tensor:
    return obj_logits.new_empty(obj_logits.shape)


def _vos_q4_mo_ce_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, ...]) -> None:
    (
        obj_logits,
        target_masks,
        valid_objects,
        valid_frame_mask,
        sample_weights,
        ignore_pixel_mask,
        has_ign,
        margin,
        prompt_ce_scale,
    ) = inputs
    _l_ce, _l_cp, _iou_gt, _gt_vis, ce_norm_bt, comp_norm_bt = output
    ctx.save_for_backward(
        obj_logits,
        target_masks,
        valid_objects,
        valid_frame_mask,
        sample_weights,
        ignore_pixel_mask,
        ce_norm_bt,
        comp_norm_bt,
    )
    ctx.has_ign = bool(has_ign)
    ctx.margin = float(margin)
    ctx.prompt_ce_scale = float(prompt_ce_scale)


def _vos_q4_mo_ce_autograd_bwd(
    ctx: Any,
    d_loss_ce: torch.Tensor | None,
    d_loss_comp: torch.Tensor | None,
    _d_iou: torch.Tensor | None = None,
    _d_vis: torch.Tensor | None = None,
    _d_cn: torch.Tensor | None = None,
    _d_pn: torch.Tensor | None = None,
) -> tuple[Any, ...]:
    if d_loss_ce is None and d_loss_comp is None:
        return (None,) * 9
    (
        obj_logits,
        target_masks,
        valid_objects,
        valid_frame_mask,
        sample_weights,
        ignore_pixel_mask,
        ce_norm_bt,
        comp_norm_bt,
    ) = ctx.saved_tensors
    if d_loss_ce is None:
        d_loss_ce = torch.zeros((), device=obj_logits.device, dtype=torch.float32)
    if d_loss_comp is None:
        d_loss_comp = torch.zeros((), device=obj_logits.device, dtype=torch.float32)
    if not _use_triton_mo_ce(obj_logits):
        with torch.enable_grad():
            l_ = obj_logits.detach().float().requires_grad_(True)
            l_ce, l_cp, _, _ = vos_q4_mo_ce_pytorch_ref(
                l_,
                target_masks,
                valid_objects,
                valid_frame_mask,
                sample_weights,
                ignore_pixel_mask,
                ctx.has_ign,
                ctx.margin,
                ctx.prompt_ce_scale,
            )
            g = torch.autograd.grad((l_ce, l_cp), (l_,), (d_loss_ce.float(), d_loss_comp.float()), allow_unused=True)[0]
            d_logits = (g if g is not None else torch.zeros_like(l_)).to(dtype=obj_logits.dtype)
        return d_logits, None, None, None, None, None, None, None, None
    d_logits = torch.ops.second_opt.vos_q4_mo_ce_bwd(
        d_loss_ce,
        d_loss_comp,
        obj_logits,
        target_masks,
        valid_objects,
        valid_frame_mask,
        sample_weights,
        ignore_pixel_mask,
        ce_norm_bt,
        comp_norm_bt,
        ctx.has_ign,
        ctx.margin,
        ctx.prompt_ce_scale,
    )
    return d_logits, None, None, None, None, None, None, None, None


def _vos_q4_mo_ce_autocast(
    obj_logits: torch.Tensor,
    target_masks: torch.Tensor,
    valid_objects: torch.Tensor,
    valid_frame_mask: torch.Tensor,
    sample_weights: torch.Tensor,
    ignore_pixel_mask: torch.Tensor,
    has_ign: bool,
    margin: float,
    prompt_ce_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return torch.ops.second_opt.vos_q4_mo_ce_fwd(
            obj_logits,
            target_masks,
            valid_objects,
            valid_frame_mask,
            sample_weights,
            ignore_pixel_mask,
            has_ign,
            margin,
            prompt_ce_scale,
        )


_vos_q4_mo_ce_fwd_op.register_fake(_vos_q4_mo_ce_fwd_fake)
_vos_q4_mo_ce_fwd_op.register_autograd(_vos_q4_mo_ce_autograd_bwd, setup_context=_vos_q4_mo_ce_setup_context)
_SECOND_OPT_Q4_AUTOCAST_LIB.impl("vos_q4_mo_ce_fwd", _vos_q4_mo_ce_autocast, "AutocastCUDA")
_vos_q4_mo_ce_bwd_op.register_fake(_vos_q4_mo_ce_bwd_fake)


def _align_btk_tensor(t: torch.Tensor, B: int, T: int, K: int) -> torch.Tensor:
    """Align `[B, T, K]`, `[B, K, T]`, or `[B, T]` (when K==1) cleanly to `[B, T, K]`."""
    if t.ndim == 2 and K == 1 and tuple(t.shape) == (B, T):
        return t.unsqueeze(-1)
    if t.ndim == 3:
        if tuple(t.shape) == (B, T, K):
            return t
        if tuple(t.shape) == (B, K, T):
            return t.transpose(1, 2)
    raise ValueError(f"Expected tensor of shape ({B}, {T}, {K}) or ({B}, {K}, {T}), got {tuple(t.shape)}")


_MO_CORR_AUX_BATCH_KEYS: tuple[str, ...] = ("p_fwd", "p_warp", "p_bwd", "sim", "q", "k", "lse_col")
_MO_CORR_AUX_STAGE_KEYS: tuple[str, ...] = ("q", "k", "sim", "p_fwd", "p_warp", "p_bwd", "hw")


def _prepare_mo_corr_aux(
    corr_aux_dict: dict[str, Any] | Sequence[Any],
    targets_bk: torch.Tensor,
    valid_bk: torch.Tensor,
    B: int,
    K: int,
    *,
    keep_proto_feats: bool = False,
    ign_bk: torch.Tensor | None = None,
) -> list[dict[str, Any]]:
    """Align `K`-batched `corr_aux` stages to `(B*K, ...)` and attach per-object `p_bwd` (Tier-1, `#933`).

    Producers (`anchor_cv_in` / `anchor_cv_mid`) already emit `B*K`-row stages in `[B, K]` row-major
    order for `K > 1`; `B`-row stages are expanded the same way. Any other leading dimension raises
    `ValueError` before a kernel launches (`#926` zero-OOB contract). The backward warp
    `p_bwd = A_{0->t}^T y_t` uses each object's own target masks, with invalid (padded) slots
    zeroed before the area downsample, so padded slots carry zero supervision and zero gradient.

    Unless `keep_proto_feats=True`, `q`/`k`/`lse_col` are dropped from the returned stages after
    enrichment so the prototype loss stays off for `K > 1` (it only reads `q`/`k`).
    """
    from second_opt.vos.corr_kernels import triton_anchor_bwd_warp

    BK = int(B) * int(K)
    if targets_bk.ndim != 5 or int(targets_bk.shape[0]) != BK:
        raise ValueError(
            f"_prepare_mo_corr_aux targets_bk shape mismatch: {tuple(targets_bk.shape)} "
            f"vs expected (B*K={BK}, T, 1, H, W)"
        )
    if tuple(valid_bk.shape) != (int(B), int(K)):
        raise ValueError(
            f"_prepare_mo_corr_aux valid_bk shape mismatch: {tuple(valid_bk.shape)} vs expected ({B}, {K})"
        )
    t_len = int(targets_bk.shape[1])
    h_in, w_in = int(targets_bk.shape[-2]), int(targets_bk.shape[-1])

    raw_stages: list[dict[str, Any]] = []
    if isinstance(corr_aux_dict, dict):
        if any(key in corr_aux_dict for key in _MO_CORR_AUX_STAGE_KEYS):
            raw_stages.append(corr_aux_dict)
        else:
            raw_stages.extend(v for v in corr_aux_dict.values() if isinstance(v, dict))
    elif isinstance(corr_aux_dict, (list, tuple)):
        raw_stages.extend(v for v in corr_aux_dict if isinstance(v, dict))
    else:
        raise TypeError(f"Unsupported corr_aux_dict type: {type(corr_aux_dict).__name__}")

    valid_f = valid_bk.reshape(BK, 1, 1, 1, 1).to(device=targets_bk.device, dtype=torch.bool)
    if ign_bk is not None:
        ign_raw = ign_bk.to(device=targets_bk.device, dtype=torch.float32)
        if ign_raw.ndim == 4:
            ign_raw = ign_raw.unsqueeze(2)
        if ign_raw.shape[-2:] != (h_in, w_in):
            ign_raw = F.interpolate(
                ign_raw.reshape(BK * t_len, 1, ign_raw.shape[-2], ign_raw.shape[-1]),
                size=(h_in, w_in),
                mode="nearest",
            ).reshape(BK, t_len, 1, h_in, w_in)
        ign_ok = torch.isfinite(ign_raw) & (ign_raw < 1.0)
        t_mask = valid_f & ign_ok
    else:
        t_mask = valid_f
    t_clean = torch.where(t_mask, targets_bk.float(), torch.zeros_like(targets_bk, dtype=torch.float32))
    ds_cache: dict[tuple[int, int], torch.Tensor] = {}
    out_stages: list[dict[str, Any]] = []
    for st in raw_stages:
        st_new = dict(st)
        for key in _MO_CORR_AUX_BATCH_KEYS:
            t = st_new.get(key)
            if not isinstance(t, torch.Tensor):
                continue
            nb = int(t.shape[0])
            if nb == BK:
                continue
            if nb == int(B) and K > 1:
                st_new[key] = t.unsqueeze(1).expand(int(B), int(K), *t.shape[1:]).reshape(BK, *t.shape[1:])
            else:
                raise ValueError(
                    f"VOSMultiObjLossQ4 corr_aux batch mismatch: stage[{key!r}].shape={tuple(t.shape)} "
                    f"vs expected leading dim B*K={BK} (or B={B})"
                )

        q_t = st_new.get("q")
        k_t = st_new.get("k")
        ls_t = st_new.get("logit_scale")
        hw = st_new.get("hw")
        if (
            "p_bwd" not in st_new
            and "sim" not in st_new
            and q_t is not None
            and k_t is not None
            and ls_t is not None
            and hw is not None
        ):
            if q_t.ndim != 4 or int(q_t.shape[1]) != t_len:
                raise ValueError(
                    f"VOSMultiObjLossQ4 corr_aux time mismatch: stage['q'].shape={tuple(q_t.shape)} "
                    f"vs expected (B*K={BK}, T={t_len}, N, C)"
                )
            hp, wp = int(hw[0]), int(hw[1])
            yt_ds = ds_cache.get((hp, wp))
            if yt_ds is None:
                yt_ds = F.interpolate(
                    t_clean.reshape(BK * t_len, 1, h_in, w_in),
                    size=(hp, wp),
                    mode="area",
                ).view(BK, t_len, hp * wp)
                ds_cache[(hp, wp)] = yt_ds
            st_new["p_bwd"] = triton_anchor_bwd_warp(q_t, k_t, yt_ds, ls_t, lse_col=st_new.get("lse_col"))

        if not keep_proto_feats:
            for key in ("q", "k", "lse_col"):
                st_new.pop(key, None)
        out_stages.append(st_new)
    return out_stages


class VOSMultiObjLossQ4(VOSLossQ4):
    """Gen 10A Multi-Object `VOSMultiObjLossQ4(VOSLossQ4)` with Zero-FP32-Copy Fused CE + Competition Margin.

    Combines 4 terms with exact `K=1` == padded `K=3` (`valid=[[True, False, False]]`) invariance:
      1. `(K+1)`-way soft-aggregated pixel CE (`mo_ce_weight=1.0`, fused zero-FP32-copy Triton kernel).
      2. Per-valid-object binary `VOSLossQ4` (`mo_obj_weight=1.0`, `1 / sqrt(K_active)` clip normalization),
         including the `R5-4` cost-volume `corr_aux` term for `K > 1` (Gen 10B Tier-1 `#933`).
      3. Explicit sibling competition margin (`mo_compete_weight=0.25, mo_compete_margin=2.0`, fused in Term 1).
      4. `MemQualityHead` Smooth-L1 `pred_iou` (`mo_iou_weight=0.20`) + Focal/Brier `pred_occ` (`mo_occ_weight=0.25`).
    """

    def __init__(
        self,
        base: VOSLoss | nn.Module,
        *,
        mo_ce_weight: float = 1.0,
        mo_obj_weight: float = 1.0,
        mo_compete_weight: float = 0.25,
        mo_compete_margin: float = 2.0,
        mo_iou_weight: float = 0.20,
        mo_occ_weight: float = 0.25,
        mo_prompt_ce_scale: float = 0.25,
        mo_occ_focal_gamma: float = 1.5,
        mo_occ_brier_weight: float = 0.25,
        mo_corr_aux_proto: bool = False,
        **q4_kwargs: Any,
    ) -> None:
        super().__init__(base, **q4_kwargs)
        self.mo_ce_weight: float = max(0.0, float(mo_ce_weight))
        self.mo_obj_weight: float = max(0.0, float(mo_obj_weight))
        self.mo_compete_weight: float = max(0.0, float(mo_compete_weight))
        self.mo_compete_margin: float = float(mo_compete_margin)
        self.mo_iou_weight: float = max(0.0, float(mo_iou_weight))
        self.mo_occ_weight: float = max(0.0, float(mo_occ_weight))
        self.mo_prompt_ce_scale: float = max(0.0, float(mo_prompt_ce_scale))
        self.mo_occ_focal_gamma: float = max(0.0, float(mo_occ_focal_gamma))
        self.mo_occ_brier_weight: float = max(0.0, float(mo_occ_brier_weight))
        self.mo_corr_aux_proto: bool = bool(mo_corr_aux_proto)

    def forward(
        self,
        mask_logits: torch.Tensor,
        target_masks: torch.Tensor,
        *,
        valid_objects: torch.Tensor | None = None,
        pred_iou: torch.Tensor | None = None,
        pred_occ: torch.Tensor | None = None,
        present_masks_k: torch.Tensor | None = None,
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
        aux_f16: torch.Tensor | None = None,
        proto_loss_weight: float | None = None,
        flicker_loss_weight: float | None = None,
        flicker_occ_weight: float | None = None,
        occ_brier_weight: float | None = None,
        return_metrics: bool = True,
        _src_ign_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # [AMP-P2-4]: Keep multi-object CE, competition margin, IoU/occ, and corr_aux strictly FP32 under outer autocast.
        with torch.amp.autocast(device_type=mask_logits.device.type, enabled=False):
            return self._forward_multiobj_fp32(
                mask_logits,
                target_masks,
                valid_objects=valid_objects,
                pred_iou=pred_iou,
                pred_occ=pred_occ,
                present_masks_k=present_masks_k,
                occ_logits=occ_logits,
                valid_frame_mask=valid_frame_mask,
                ignore_pixel_mask=ignore_pixel_mask,
                sample_weights=sample_weights,
                aux_mask_logits=aux_mask_logits,
                corr_aux_dict=corr_aux_dict,
                corr_aux_weight=corr_aux_weight,
                point_logits=point_logits,
                point_coords=point_coords,
                point_valid=point_valid,
                pointrend_weight=pointrend_weight,
                unc_logits=unc_logits,
                pass1_mask_logits_s4=pass1_mask_logits_s4,
                unc_weight=unc_weight,
                pass1_aux_weight=pass1_aux_weight,
                distractor_mask=distractor_mask,
                distractor_loss_weight=distractor_loss_weight,
                aux_f16=aux_f16,
                proto_loss_weight=proto_loss_weight,
                flicker_loss_weight=flicker_loss_weight,
                flicker_occ_weight=flicker_occ_weight,
                occ_brier_weight=occ_brier_weight,
                return_metrics=return_metrics,
                _src_ign_override=_src_ign_override,
            )

    def _forward_multiobj_fp32(
        self,
        mask_logits: torch.Tensor,
        target_masks: torch.Tensor,
        *,
        valid_objects: torch.Tensor | None = None,
        pred_iou: torch.Tensor | None = None,
        pred_occ: torch.Tensor | None = None,
        present_masks_k: torch.Tensor | None = None,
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
        aux_f16: torch.Tensor | None = None,
        proto_loss_weight: float | None = None,
        flicker_loss_weight: float | None = None,
        flicker_occ_weight: float | None = None,
        occ_brier_weight: float | None = None,
        return_metrics: bool = True,
        _src_ign_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        logits_5d = mask_logits.unsqueeze(2) if mask_logits.ndim == 4 else mask_logits
        targets_5d = target_masks.unsqueeze(2) if target_masks.ndim == 4 else target_masks
        if logits_5d.shape[:3] != targets_5d.shape[:3]:
            raise ValueError(
                f"mask_logits shape {tuple(logits_5d.shape)} incompatible with target_masks {tuple(targets_5d.shape)}"
            )

        B, T, K, H, W = targets_5d.shape
        dev = logits_5d.device
        zero = logits_5d.reshape(-1)[:0].sum().float() * 0.0

        if valid_objects is None:
            valid_bk = torch.ones((B, K), dtype=torch.bool, device=dev)
        else:
            valid_bk = valid_objects.to(dtype=torch.bool, device=dev)
        k_active = valid_bk.float().sum(dim=1).clamp_min(1.0)  # [B]
        inv_sqrt_k = torch.rsqrt(k_active)                     # [B]

        if valid_frame_mask is None:
            vf_bt = torch.ones((B, T), dtype=torch.float32, device=dev)
        else:
            vf_raw = valid_frame_mask.to(device=dev, dtype=torch.float32).reshape(B, T)
            vf_bt = torch.where(torch.isfinite(vf_raw), vf_raw.clamp(0.0, 1.0), torch.zeros_like(vf_raw))
        if sample_weights is None:
            sw_b = torch.ones((B,), dtype=torch.float32, device=dev)
        else:
            sw_raw = sample_weights.to(device=dev, dtype=torch.float32).reshape(B)
            sw_b = torch.where(torch.isfinite(sw_raw) & (sw_raw > 0.0), sw_raw, torch.zeros_like(sw_raw))

        has_ign = ignore_pixel_mask is not None
        ign_src_5d: torch.Tensor | None = None
        if has_ign:
            assert ignore_pixel_mask is not None
            ign_in = ignore_pixel_mask.squeeze(2) if ignore_pixel_mask.ndim == 5 else ignore_pixel_mask
            ign_raw = ign_in.to(device=dev, dtype=torch.float32)
            ign_clean = torch.where(torch.isfinite(ign_raw), ign_raw.clamp(0.0, 1.0), torch.ones_like(ign_raw))
            ign_src_5d = ign_clean.unsqueeze(2)
            if ign_clean.shape[-2:] != (H, W):
                ign_4d = F.interpolate(
                    ign_clean.reshape(B * T, 1, ign_clean.shape[-2], ign_clean.shape[-1]),
                    size=(H, W),
                    mode="nearest",
                ).reshape(B, T, H, W)
            else:
                ign_4d = ign_clean
        else:
            ign_4d = _get_dummies(dev)[0]

        obj_fr_act = (
            valid_bk[:, None, :, None, None]
            & (vf_bt[:, :, None, None, None] > 0.0)
            & (sw_b[:, None, None, None, None] > 0.0)
        )
        logits_5d = torch.where(obj_fr_act, logits_5d, torch.zeros_like(logits_5d))
        if logits_5d.shape[-2:] != (H, W):
            logits_5d, ign_eff = VOSLoss._mask_weighted_bilinear_resize(
                logits_5d,
                ign_4d.unsqueeze(2) if has_ign else None,
                (H, W),
                src_ign_5d=ign_src_5d,
            )
            if ign_eff is not None:
                ign_4d = ign_eff.squeeze(2)

        if has_ign:
            pix_ok = obj_fr_act & (ign_4d[:, :, None, :, :] < 1.0)
            logits_5d = torch.where(pix_ok, logits_5d, torch.zeros_like(logits_5d))
            targets_5d = torch.where(pix_ok, targets_5d, torch.zeros_like(targets_5d))
        else:
            targets_5d = torch.where(obj_fr_act, targets_5d, torch.zeros_like(targets_5d))

        total_loss = zero

        # --- Term 1 (`(K+1)`-way CE) & Term 3 (`L_compete` margin) + online detached IoU/vis ---
        need_mo_ce = (self.mo_ce_weight > 0.0) or (self.mo_compete_weight > 0.0) or (pred_iou is not None) or (pred_occ is not None)
        if need_mo_ce:
            loss_ce, loss_comp, iou_gt, gt_vis_u8, _, _ = torch.ops.second_opt.vos_q4_mo_ce_fwd(
                logits_5d,
                targets_5d,
                valid_bk,
                vf_bt,
                sw_b,
                ign_4d,
                has_ign,
                self.mo_compete_margin,
                self.mo_prompt_ce_scale,
            )
            gt_vis_btk = gt_vis_u8.to(dtype=torch.bool)
            if self.mo_ce_weight > 0.0:
                total_loss = total_loss + self.mo_ce_weight * loss_ce
            if self.mo_compete_weight > 0.0:
                total_loss = total_loss + self.mo_compete_weight * loss_comp
        else:
            loss_ce = zero
            loss_comp = zero
            iou_gt = None
            gt_vis_btk = None

        # --- Term 2: Per-valid-object binary VOSLossQ4 (`1 / sqrt(K_active)` clip-normalized) ---
        obj_metrics: dict[str, float] = {}
        if self.mo_obj_weight > 0.0:
            if K == 1:
                logits_bk = logits_5d
                targets_bk = targets_5d
                ign_bk = ign_4d.unsqueeze(2) if has_ign else None
                ign_src_bk = ign_src_5d if has_ign else None
                dist_bk = distractor_mask
                occ_bk = occ_logits
                aux_bk = aux_mask_logits
                p1_bk = pass1_mask_logits_s4
                unc_bk = unc_logits
            else:
                logits_bk = logits_5d.permute(0, 2, 1, 3, 4).reshape(B * K, T, 1, H, W)
                targets_bk = targets_5d.permute(0, 2, 1, 3, 4).reshape(B * K, T, 1, H, W)
                ign_bk = (
                    ign_4d.unsqueeze(1).expand(B, K, T, H, W).reshape(B * K, T, 1, H, W)
                    if has_ign
                    else None
                )
                ign_src_bk = (
                    ign_src_5d.unsqueeze(1)
                    .expand(B, K, T, 1, ign_src_5d.shape[-2], ign_src_5d.shape[-1])
                    .reshape(B * K, T, 1, ign_src_5d.shape[-2], ign_src_5d.shape[-1])
                    if (has_ign and ign_src_5d is not None)
                    else None
                )
                if distractor_mask is not None:
                    dm = distractor_mask.unsqueeze(2) if distractor_mask.ndim == 4 else distractor_mask
                    if dm.shape[2] == K:
                        dist_bk = dm.permute(0, 2, 1, 3, 4).reshape(B * K, T, 1, dm.shape[-2], dm.shape[-1])
                    else:
                        dist_bk = dm.unsqueeze(1).expand(B, K, T, 1, dm.shape[-2], dm.shape[-1]).reshape(
                            B * K, T, 1, dm.shape[-2], dm.shape[-1]
                        )
                else:
                    dist_bk = None
                if occ_logits is not None:
                    ol = _align_btk_tensor(occ_logits, B, T, K) if occ_logits.ndim == 3 and occ_logits.shape[2] == K else None
                    occ_bk = ol.permute(0, 2, 1).reshape(B * K, T, 1) if ol is not None else None
                else:
                    occ_bk = None
                if aux_mask_logits is not None:
                    aux_bk = [
                        (
                            a.permute(0, 2, 1, 3, 4).reshape(B * K, T, 1, a.shape[-2], a.shape[-1])
                            if a.ndim == 5 and a.shape[2] == K
                            else a.unsqueeze(1).expand(B, K, *a.shape[1:]).reshape(B * K, *a.shape[1:])
                        )
                        for a in aux_mask_logits
                    ]
                else:
                    aux_bk = None
                if pass1_mask_logits_s4 is not None:
                    p1 = pass1_mask_logits_s4
                    p1_bk = (
                        p1.permute(0, 2, 1, 3, 4).reshape(B * K, T, 1, p1.shape[-2], p1.shape[-1])
                        if p1.ndim == 5 and p1.shape[2] == K
                        else p1.unsqueeze(1).expand(B, K, *p1.shape[1:]).reshape(B * K, *p1.shape[1:])
                    )
                else:
                    p1_bk = None
                if unc_logits is not None:
                    ul = unc_logits
                    unc_bk = (
                        ul.permute(0, 2, 1, 3, 4).reshape(B * K, T, 1, ul.shape[-2], ul.shape[-1])
                        if ul.ndim == 5 and ul.shape[2] == K
                        else ul.unsqueeze(1).expand(B, K, *ul.shape[1:]).reshape(B * K, *ul.shape[1:])
                    )
                else:
                    unc_bk = None

            vf_bk = (vf_bt[:, None, :] * valid_bk[:, :, None].float()).reshape(B * K, T).contiguous()
            sw_bk = (sw_b[:, None] * valid_bk.float() * inv_sqrt_k[:, None]).reshape(B * K).contiguous()

            # Gen 10B Tier-1 (`#933`): K>1 `corr_aux` on (B*K)-aligned stages with per-object `p_bwd`.
            corr_aux_k: dict[str, Any] | Sequence[Any] | None = corr_aux_dict if K == 1 else None
            corr_w_k: float | None = corr_aux_weight if K == 1 else None
            if K > 1 and corr_aux_dict and T > 1:
                want_corr = (
                    (float(corr_aux_weight) > 0.0)
                    if corr_aux_weight is not None
                    else bool(self._enable_corr_aux)
                )
                want_proto = bool(self.mo_corr_aux_proto and self._enable_proto)
                if want_corr or want_proto:
                    corr_aux_k = _prepare_mo_corr_aux(
                        corr_aux_dict,
                        targets_bk,
                        valid_bk,
                        B,
                        K,
                        keep_proto_feats=self.mo_corr_aux_proto,
                        ign_bk=ign_bk,
                    )
                    corr_w_k = corr_aux_weight
            proto_w_k = proto_loss_weight if (K == 1 or self.mo_corr_aux_proto) else None

            loss_obj, obj_metrics = super().forward(
                logits_bk,
                targets_bk,
                occ_logits=occ_bk,
                valid_frame_mask=vf_bk,
                ignore_pixel_mask=ign_bk,
                sample_weights=sw_bk,
                aux_mask_logits=aux_bk,
                corr_aux_dict=corr_aux_k,
                corr_aux_weight=corr_w_k,
                point_logits=point_logits if K == 1 else None,
                point_coords=point_coords if K == 1 else None,
                point_valid=point_valid if K == 1 else None,
                pointrend_weight=pointrend_weight if K == 1 else None,
                unc_logits=unc_bk,
                pass1_mask_logits_s4=p1_bk,
                unc_weight=unc_weight,
                pass1_aux_weight=pass1_aux_weight,
                distractor_mask=dist_bk,
                distractor_loss_weight=distractor_loss_weight,
                aux_f16=aux_f16 if K == 1 else None,
                proto_loss_weight=proto_w_k,
                flicker_loss_weight=flicker_loss_weight,
                flicker_occ_weight=flicker_occ_weight,
                occ_brier_weight=occ_brier_weight,
                return_metrics=return_metrics,
                _src_ign_override=ign_src_bk,
            )
            total_loss = total_loss + self.mo_obj_weight * loss_obj
        else:
            loss_obj = zero

        # --- Term 4: MemQualityHead Supervision (`pred_iou` Smooth-L1 + `pred_occ` Focal/Brier) ---
        want_iou = (pred_iou is not None) and (self.mo_iou_weight > 0.0)
        want_occ = (pred_occ is not None) and (self.mo_occ_weight > 0.0)
        if want_iou or want_occ:
            t_start = 1 if T > 1 else 0
            if present_masks_k is not None:
                pres_btk = _align_btk_tensor(present_masks_k, B, T, K).to(dtype=torch.bool, device=dev)
            else:
                assert gt_vis_btk is not None
                pres_btk = gt_vis_btk

            base_w_btk = (
                (vf_bt[:, t_start:, None] > 0.5).float()
                * valid_bk[:, None, :].float()
                * (sw_b * inv_sqrt_k)[:, None, None]
            )  # [B, T_eval, K]

            if want_iou:
                assert pred_iou is not None and iou_gt is not None
                piou_btk = _align_btk_tensor(pred_iou, B, T, K).float()[:, t_start:, :]
                vis_w = base_w_btk * pres_btk[:, t_start:, :].float()
                piou_safe = torch.where(vis_w > 0.0, piou_btk, torch.zeros_like(piou_btk))
                iou_elem = F.smooth_l1_loss(piou_safe, iou_gt[:, t_start:, :].detach(), beta=0.1, reduction="none")
                loss_iou = torch.where(vis_w > 0.0, iou_elem * vis_w, torch.zeros_like(iou_elem)).sum() / vis_w.sum().clamp_min(1e-6)
                total_loss = total_loss + self.mo_iou_weight * loss_iou
            else:
                loss_iou = zero

            if want_occ:
                assert pred_occ is not None
                pocc_btk = _align_btk_tensor(pred_occ, B, T, K).float()[:, t_start:, :]
                y_occ = pres_btk[:, t_start:, :].float()
                pocc_safe = torch.where(base_w_btk > 0.0, pocc_btk, torch.zeros_like(pocc_btk))
                bce_o = F.binary_cross_entropy_with_logits(pocc_safe, y_occ, reduction="none")
                p_o = torch.sigmoid(pocc_safe)
                pt_o = torch.where(y_occ > 0.5, p_o, 1.0 - p_o)
                focal_o = ((1.0 - pt_o).clamp_min(0.0) ** self.mo_occ_focal_gamma) * bce_o
                brier_o = (p_o - y_occ).square()
                occ_elem = focal_o + self.mo_occ_brier_weight * brier_o
                loss_occ_mo = torch.where(base_w_btk > 0.0, occ_elem * base_w_btk, torch.zeros_like(occ_elem)).sum() / base_w_btk.sum().clamp_min(1e-6)
                total_loss = total_loss + self.mo_occ_weight * loss_occ_mo
            else:
                loss_occ_mo = zero
        else:
            loss_iou = zero
            loss_occ_mo = zero

        if not return_metrics:
            return total_loss, {}

        vals = torch.stack(
            [
                total_loss.detach(),
                loss_ce.detach(),
                loss_obj.detach(),
                loss_comp.detach(),
                loss_iou.detach(),
                loss_occ_mo.detach(),
            ],
            dim=0,
        ).tolist()
        metrics = dict(obj_metrics)
        metrics["loss_total"] = float(vals[0])
        metrics["loss_mo_ce"] = float(vals[1])
        metrics["loss_mo_obj"] = float(vals[2])
        metrics["loss_mo_compete"] = float(vals[3])
        metrics["loss_mo_iou"] = float(vals[4])
        metrics["loss_mo_occ"] = float(vals[5])
        return total_loss, metrics


def make_vos_multi_obj_loss_q4(
    base: VOSLoss | nn.Module,
    *,
    mo_ce_weight: float = 1.0,
    mo_obj_weight: float = 1.0,
    mo_compete_weight: float = 0.25,
    mo_compete_margin: float = 2.0,
    mo_iou_weight: float = 0.20,
    mo_occ_weight: float = 0.25,
    mo_prompt_ce_scale: float = 0.25,
    mo_occ_focal_gamma: float = 1.5,
    mo_occ_brier_weight: float = 0.25,
    mo_corr_aux_proto: bool = False,
    **q4_kwargs: Any,
) -> VOSMultiObjLossQ4:
    """Wrap any `VOSLoss` (or `CompilableVOSLoss`) into a Gen 10A `VOSMultiObjLossQ4`."""
    return VOSMultiObjLossQ4(
        base,
        mo_ce_weight=mo_ce_weight,
        mo_obj_weight=mo_obj_weight,
        mo_compete_weight=mo_compete_weight,
        mo_compete_margin=mo_compete_margin,
        mo_iou_weight=mo_iou_weight,
        mo_occ_weight=mo_occ_weight,
        mo_prompt_ce_scale=mo_prompt_ce_scale,
        mo_occ_focal_gamma=mo_occ_focal_gamma,
        mo_occ_brier_weight=mo_occ_brier_weight,
        mo_corr_aux_proto=mo_corr_aux_proto,
        **q4_kwargs,
    )


__all__ = [
    "NEG_INF_LOGIT",
    "VOSLossQ4",
    "VOSMultiObjLossQ4",
    "clear_vos_q4_caches",
    "compute_distractor_v2_loss",
    "compute_flicker_loss",
    "compute_occ_brier_loss",
    "compute_other_masks",
    "compute_proto_margin_loss",
    "get_vos_mo_ce_compiled_kernels",
    "make_vos_loss_q4",
    "make_vos_multi_obj_loss_q4",
    "soft_aggregate_logits",
    "unpatch_vos_loss_q4",
    "vos_q4_mo_ce_pytorch_ref",
]
